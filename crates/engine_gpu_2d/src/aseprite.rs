//! Hardened native Aseprite (`.ase` / `.aseprite` v1) binary importer and encoder for `engine_gpu_2d`.
//!
//! Enforces explicit fixed-width `u64`/`u32` policy caps (pointer-width clean per `AGENTS.md`
//! Rule #10) including bounded zlib decompression against zip bombs, and supports:
//! - RGBA (32-bit), Grayscale (16-bit), and Indexed (8-bit + `0x2019`/`0x0004` palettes + transparent index)
//! - Multi-layer visibility, opacity, z-index ordering, and blend modes (`Normal`, `Multiply`, `Screen`, `Addition`)
//! - Raw (`0`), Linked (`1`), and zlib-Compressed (`2`) Cel chunks (`0x2005`)
//! - Frame Tags (`0x2018`) converted directly into fixed-tick `u64` [`SpriteClip2d`] animations
//! - Slices (`0x2022`, including 9-patch center insets & pivots) converted directly into [`NineSlice2d`]
//! - Direct multi-frame composition & edge-extruded atlas packing via [`crate::atlas::pack_sprite_atlas`].

use std::collections::BTreeMap;
use std::fmt;
use std::io::{Read, Write};

use engine_gpu::TextureSlotHandle;
use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use serde::{Deserialize, Serialize};

use crate::anim::{ClipFrame2d, FrameRect2d, LoopMode2d, SpriteClip2d};
use crate::atlas::{
    AtlasError, AtlasPackConfig2d, AtlasSpriteInput, PackedAtlas2d, pack_sprite_atlas,
};
use crate::ui::NineSlice2d;

/// Explicit policy cap on total `.aseprite` input byte length (`32 MiB`).
pub const MAX_ASE_BYTES: u64 = 32 * 1024 * 1024;
/// Explicit policy cap on canvas width/height (`4096` px).
pub const MAX_ASE_DIM: u32 = 4096;
/// Explicit policy cap on frames per `.aseprite` document (`2048`).
pub const MAX_ASE_FRAMES: u32 = 2048;
/// Explicit policy cap on layers per `.aseprite` document (`256`).
pub const MAX_ASE_LAYERS: u32 = 256;
/// Explicit policy cap on uncompressed bytes per compressed cel (`16 MiB` zip-bomb guard).
pub const MAX_ASE_UNCOMPRESSED_CEL_BYTES: u64 = 16 * 1024 * 1024;
/// Explicit policy cap on cumulative expanded RGBA8 cel bytes across all frames (including linked cels, `64 MiB`).
pub const MAX_ASE_TOTAL_CEL_BYTES: u64 = 64 * 1024 * 1024;

const ASE_FILE_MAGIC: u16 = 0xA5E0;
const ASE_FRAME_MAGIC: u16 = 0xF1FA;

const CHUNK_OLD_PALETTE: u16 = 0x0004;
const CHUNK_LAYER: u16 = 0x2004;
const CHUNK_CEL: u16 = 0x2005;
const CHUNK_TAGS: u16 = 0x2018;
const CHUNK_PALETTE: u16 = 0x2019;
const CHUNK_SLICE: u16 = 0x2022;

/// Structured error returned by [`parse_aseprite`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AseError {
    /// Input or decoded buffer exceeded an explicit policy limit.
    TooLarge {
        /// Policy context label.
        context: &'static str,
        /// Actual size encountered.
        actual: u64,
        /// Enforced policy limit.
        limit: u64,
    },
    /// 128-byte `.aseprite` header magic, size, or dimensions were invalid.
    InvalidHeader {
        /// Diagnostic detail.
        detail: String,
    },
    /// A frame header or frame byte span was truncated or malformed.
    InvalidFrame {
        /// Diagnostic detail.
        detail: String,
    },
    /// A chunk header or payload was truncated or malformed.
    InvalidChunk {
        /// Diagnostic detail.
        detail: String,
    },
    /// Zlib decompression failed or exceeded [`MAX_ASE_UNCOMPRESSED_CEL_BYTES`].
    DecompressionFailed {
        /// Diagnostic detail.
        detail: String,
    },
    /// Valid Aseprite feature not supported by this lean importer.
    UnsupportedFormat {
        /// Diagnostic detail.
        detail: String,
    },
}

impl fmt::Display for AseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge {
                context,
                actual,
                limit,
            } => write!(f, "aseprite `{context}` size {actual} exceeds cap {limit}"),
            Self::InvalidHeader { detail } => write!(f, "invalid aseprite header: {detail}"),
            Self::InvalidFrame { detail } => write!(f, "invalid aseprite frame: {detail}"),
            Self::InvalidChunk { detail } => write!(f, "invalid aseprite chunk: {detail}"),
            Self::DecompressionFailed { detail } => {
                write!(f, "aseprite zlib decompression failed: {detail}")
            }
            Self::UnsupportedFormat { detail } => {
                write!(f, "unsupported aseprite format: {detail}")
            }
        }
    }
}

impl std::error::Error for AseError {}

/// Color depth declared in the Aseprite file header.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AseColorDepth {
    /// 8-bit palette-indexed pixels (`bpp = 1`).
    Indexed8,
    /// 16-bit luminance + alpha (`bpp = 2`).
    Grayscale16,
    /// 32-bit RGBA8 pixels (`bpp = 4`, default).
    #[default]
    Rgba32,
}

impl AseColorDepth {
    const fn bits(self) -> u16 {
        match self {
            Self::Indexed8 => 8,
            Self::Grayscale16 => 16,
            Self::Rgba32 => 32,
        }
    }

    const fn bytes_per_pixel(self) -> u64 {
        match self {
            Self::Indexed8 => 1,
            Self::Grayscale16 => 2,
            Self::Rgba32 => 4,
        }
    }
}

/// Layer blend mode parsed from an Aseprite `0x2004` Layer Chunk.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AseBlendMode {
    /// Standard Porter-Duff alpha-over (`0`).
    #[default]
    Normal,
    /// Multiplicative dark shading (`1`).
    Multiply,
    /// Inverse-multiply screen brighten (`2`).
    Screen,
    /// Additive glow (`16`).
    Addition,
    /// Other Aseprite blend mode ID (composited as Normal fallback).
    Other(u16),
}

impl AseBlendMode {
    const fn from_raw(raw: u16) -> Self {
        match raw {
            0 => Self::Normal,
            1 => Self::Multiply,
            2 => Self::Screen,
            16 => Self::Addition,
            other => Self::Other(other),
        }
    }

    const fn to_raw(self) -> u16 {
        match self {
            Self::Normal => 0,
            Self::Multiply => 1,
            Self::Screen => 2,
            Self::Addition => 16,
            Self::Other(v) => v,
        }
    }
}

/// Playback direction of an Aseprite Frame Tag (`0x2018`).
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AseTagDirection {
    /// Forward `from_frame..=to_frame` (`0`).
    #[default]
    Forward,
    /// Reverse `to_frame..=from_frame` (`1`).
    Reverse,
    /// Ping-pong bounce (`2` or `3`).
    PingPong,
}

impl AseTagDirection {
    const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::Reverse,
            2 | 3 => Self::PingPong,
            _ => Self::Forward,
        }
    }

    const fn to_raw(self) -> u8 {
        match self {
            Self::Forward => 0,
            Self::Reverse => 1,
            Self::PingPong => 2,
        }
    }
}

/// Parsed layer descriptor from an Aseprite `0x2004` chunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AseLayer2d {
    /// Zero-based layer index in document order.
    pub index: u32,
    /// UTF-8 layer name.
    pub name: String,
    /// Whether the layer is visible (`flags & 1 != 0`).
    pub visible: bool,
    /// Whether this layer is a folder/group container (`layer_type == 1`).
    pub is_group: bool,
    /// Layer compositing blend mode.
    pub blend_mode: AseBlendMode,
    /// Layer opacity (`0..=255`).
    pub opacity: u8,
}

/// One decoded cel image inside an [`AseFrame2d`], already expanded to RGBA8.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AseCel2d {
    /// Target layer index in [`AsepriteDoc2d::layers`].
    pub layer_index: u16,
    /// Top-left X offset on the document canvas (may be negative).
    pub x: i16,
    /// Top-left Y offset on the document canvas (may be negative).
    pub y: i16,
    /// Cel opacity (`0..=255`).
    pub opacity: u8,
    /// Aseprite z-index offset (`order = layer_index + z_index`).
    pub z_index: i16,
    /// Cel pixel width.
    pub width: u16,
    /// Cel pixel height.
    pub height: u16,
    /// Decoded row-major RGBA8 pixel payload (`width * height * 4` bytes).
    pub rgba8: Vec<u8>,
}

/// One animation frame inside an [`AsepriteDoc2d`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AseFrame2d {
    /// Frame duration in milliseconds (`>= 1` typically).
    pub duration_ms: u16,
    /// Cels present on this frame (including resolved linked cels).
    pub cels: Vec<AseCel2d>,
}

/// Named animation frame tag parsed from an Aseprite `0x2018` chunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AseTag2d {
    /// Tag / clip name (e.g. `"idle"`, `"run"`, `"attack"`).
    pub name: String,
    /// Inclusive starting frame index.
    pub from_frame: u16,
    /// Inclusive ending frame index.
    pub to_frame: u16,
    /// Playback direction (`Forward`, `Reverse`, or `PingPong`).
    pub direction: AseTagDirection,
}

/// Named slice (including optional 9-patch center and pivot) parsed from an Aseprite `0x2022` chunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AseSlice2d {
    /// UTF-8 slice name.
    pub name: String,
    /// Slice bounding rectangle in canvas pixels.
    pub bounds: FrameRect2d,
    /// Optional 9-slice center rectangle relative to `bounds` origin (`(x, y, w, h)`).
    pub nine_slice_center: Option<FrameRect2d>,
    /// Optional pivot point `[x, y]` relative to `bounds` origin.
    pub pivot: Option<[i32; 2]>,
}

/// Complete parsed Aseprite `.ase` / `.aseprite` document ready for frame compositing,
/// atlas packing, fixed-tick animation clips, and 9-slice UI panels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsepriteDoc2d {
    /// Canvas width in pixels (`1..=MAX_ASE_DIM`).
    pub width: u16,
    /// Canvas height in pixels (`1..=MAX_ASE_DIM`).
    pub height: u16,
    /// Source file color depth.
    pub color_depth: AseColorDepth,
    /// Transparent palette index (used when `color_depth == Indexed8`).
    pub transparent_index: u8,
    /// RGBA8 palette entries (populated from `0x2019` or `0x0004` chunks).
    pub palette: Vec<[u8; 4]>,
    /// Document layers in bottom-to-top order.
    pub layers: Vec<AseLayer2d>,
    /// Animation frames in timeline order.
    pub frames: Vec<AseFrame2d>,
    /// Named frame tags (animation clips).
    pub tags: Vec<AseTag2d>,
    /// Named slices (including 9-patch UI panels and pivots).
    pub slices: Vec<AseSlice2d>,
}

impl AsepriteDoc2d {
    /// Composites all visible non-group cels of `frame_index` into a tightly packed canvas-sized
    /// RGBA8 buffer (`width * height * 4` bytes), honoring Aseprite z-index order, layer/cel
    /// opacity, and blend modes (`Normal`, `Multiply`, `Screen`, `Addition`).
    #[must_use]
    pub fn composite_frame(&self, frame_index: usize) -> Option<Vec<u8>> {
        let frame = self.frames.get(frame_index)?;
        let w = usize::from(self.width);
        let h = usize::from(self.height);
        let mut out = vec![0u8; w.checked_mul(h)?.checked_mul(4)?];

        let mut order: Vec<(i32, u16, usize)> = frame
            .cels
            .iter()
            .enumerate()
            .filter_map(|(ci, cel)| {
                let layer = self.layers.get(usize::from(cel.layer_index));
                let (visible, is_group) = layer.map_or((true, false), |l| (l.visible, l.is_group));
                if !visible || is_group {
                    return None;
                }
                let sort_order = i32::from(cel.layer_index) + i32::from(cel.z_index);
                Some((sort_order, cel.layer_index, ci))
            })
            .collect();
        order.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        for (_, _, ci) in order {
            let cel = &frame.cels[ci];
            let (layer_opacity, blend) = self
                .layers
                .get(usize::from(cel.layer_index))
                .map_or((255u8, AseBlendMode::Normal), |l| (l.opacity, l.blend_mode));
            let combined_opacity =
                u16::try_from((u32::from(layer_opacity) * u32::from(cel.opacity) + 127) / 255)
                    .unwrap_or(255);
            if combined_opacity == 0 {
                continue;
            }
            let cw = usize::from(cel.width);
            let ch = usize::from(cel.height);
            let Some(expected_cel_bytes) = cw.checked_mul(ch).and_then(|px| px.checked_mul(4))
            else {
                continue;
            };
            if cel.rgba8.len() < expected_cel_bytes {
                continue;
            }
            for cy in 0..ch {
                let dy = i32::from(cel.y) + i32::try_from(cy).unwrap_or(0);
                if dy < 0 || dy >= i32::from(self.height) {
                    continue;
                }
                let dy_u = usize::try_from(dy).unwrap_or(0);
                for cx in 0..cw {
                    let dx = i32::from(cel.x) + i32::try_from(cx).unwrap_or(0);
                    if dx < 0 || dx >= i32::from(self.width) {
                        continue;
                    }
                    let dx_u = usize::try_from(dx).unwrap_or(0);
                    let src_off = (cy * cw + cx) * 4;
                    let sr = cel.rgba8[src_off];
                    let sg = cel.rgba8[src_off + 1];
                    let sb = cel.rgba8[src_off + 2];
                    let sa_raw = cel.rgba8[src_off + 3];
                    let sa = u32::from(sa_raw) * u32::from(combined_opacity) / 255;
                    if sa == 0 {
                        continue;
                    }
                    let dst_off = (dy_u * w + dx_u) * 4;
                    let dr = u32::from(out[dst_off]);
                    let dg = u32::from(out[dst_off + 1]);
                    let db = u32::from(out[dst_off + 2]);
                    let da = u32::from(out[dst_off + 3]);

                    let (br, bg, bb) = if da == 0 {
                        (u32::from(sr), u32::from(sg), u32::from(sb))
                    } else {
                        match blend {
                            AseBlendMode::Normal | AseBlendMode::Other(_) => {
                                (u32::from(sr), u32::from(sg), u32::from(sb))
                            }
                            AseBlendMode::Multiply => (
                                (u32::from(sr) * dr + 127) / 255,
                                (u32::from(sg) * dg + 127) / 255,
                                (u32::from(sb) * db + 127) / 255,
                            ),
                            AseBlendMode::Screen => (
                                255 - ((255 - u32::from(sr)) * (255 - dr) + 127) / 255,
                                255 - ((255 - u32::from(sg)) * (255 - dg) + 127) / 255,
                                255 - ((255 - u32::from(sb)) * (255 - db) + 127) / 255,
                            ),
                            AseBlendMode::Addition => (
                                (u32::from(sr) + dr).min(255),
                                (u32::from(sg) + dg).min(255),
                                (u32::from(sb) + db).min(255),
                            ),
                        }
                    };

                    // Standard straight-alpha Porter-Duff Source-Over in integer arithmetic.
                    let inv_sa = 255 - sa;
                    let out_a = sa + (da * inv_sa + 127) / 255;
                    if out_a == 0 {
                        continue;
                    }
                    let out_r =
                        (br * sa * 255 + dr * da * inv_sa + (out_a * 255) / 2) / (out_a * 255);
                    let out_g =
                        (bg * sa * 255 + dg * da * inv_sa + (out_a * 255) / 2) / (out_a * 255);
                    let out_b =
                        (bb * sa * 255 + db * da * inv_sa + (out_a * 255) / 2) / (out_a * 255);
                    out[dst_off] = u8::try_from(out_r.min(255)).unwrap_or(255);
                    out[dst_off + 1] = u8::try_from(out_g.min(255)).unwrap_or(255);
                    out[dst_off + 2] = u8::try_from(out_b.min(255)).unwrap_or(255);
                    out[dst_off + 3] = u8::try_from(out_a.min(255)).unwrap_or(255);
                }
            }
        }
        Some(out)
    }

    /// Converts all Aseprite Frame Tags into deterministic fixed-tick `u64` [`SpriteClip2d`]
    /// animations at `tick_hz` (e.g. `60` Hz), using pure integer arithmetic (`(ms * hz + 500) / 1000`).
    ///
    /// If the document defines no tags, emits a single `"default"` clip spanning all frames.
    #[must_use]
    pub fn to_sprite_clips(&self, tick_hz: u32) -> BTreeMap<String, SpriteClip2d> {
        let hz = u64::from(tick_hz.max(1));
        let ms_to_ticks = |ms: u16| -> u64 { ((u64::from(ms) * hz + 500) / 1000).max(1) };
        let frame_count = self.frames.len();
        let mut clips = BTreeMap::new();
        if frame_count == 0 {
            return clips;
        }
        let max_frame_idx = u16::try_from(frame_count - 1).unwrap_or(u16::MAX);

        if self.tags.is_empty() {
            let frames = self
                .frames
                .iter()
                .enumerate()
                .map(|(i, f)| ClipFrame2d {
                    frame_index: u32::try_from(i).unwrap_or(0),
                    duration_ticks: ms_to_ticks(f.duration_ms),
                })
                .collect();
            clips.insert(
                "default".to_owned(),
                SpriteClip2d {
                    name: "default".to_owned(),
                    frames,
                    loop_mode: LoopMode2d::Loop,
                },
            );
            return clips;
        }

        for tag in &self.tags {
            let from = tag.from_frame.min(max_frame_idx);
            let to = tag.to_frame.min(max_frame_idx);
            let (lo, hi) = if from <= to { (from, to) } else { (to, from) };
            let mut indices: Vec<u16> = (lo..=hi).collect();
            let loop_mode = match tag.direction {
                AseTagDirection::Forward => LoopMode2d::Loop,
                AseTagDirection::Reverse => {
                    indices.reverse();
                    LoopMode2d::Loop
                }
                AseTagDirection::PingPong => LoopMode2d::PingPong,
            };
            let frames = indices
                .into_iter()
                .map(|fi| {
                    let dur = self
                        .frames
                        .get(usize::from(fi))
                        .map_or(100, |f| f.duration_ms);
                    ClipFrame2d {
                        frame_index: u32::from(fi),
                        duration_ticks: ms_to_ticks(dur),
                    }
                })
                .collect();
            clips.insert(
                tag.name.clone(),
                SpriteClip2d {
                    name: tag.name.clone(),
                    frames,
                    loop_mode,
                },
            );
        }
        clips
    }

    /// Composites every frame `0..frames.len()` and packs them into one edge-extruded
    /// [`PackedAtlas2d`] whose rect indices match frame indices `0..frames.len()` 1-to-1.
    pub fn pack_to_atlas(&self, config: &AtlasPackConfig2d) -> Result<PackedAtlas2d, AtlasError> {
        let mut composited = Vec::with_capacity(self.frames.len());
        let mut names = Vec::with_capacity(self.frames.len());
        for fi in 0..self.frames.len() {
            let pixels = self.composite_frame(fi).ok_or(AtlasError::EmptyInput)?;
            composited.push(pixels);
            names.push(format!("frame_{fi}"));
        }
        let inputs: Vec<AtlasSpriteInput<'_>> = composited
            .iter()
            .zip(names.iter())
            .map(|(px, name)| AtlasSpriteInput {
                name: name.as_str(),
                width: u32::from(self.width),
                height: u32::from(self.height),
                rgba8: px.as_slice(),
            })
            .collect();
        pack_sprite_atlas(&inputs, config)
    }

    /// Looks up a named Aseprite 9-patch slice and builds a ready-to-draw [`NineSlice2d`]
    /// bound to an uploaded texture of that slice (or full canvas when slice spans the canvas).
    #[must_use]
    pub fn nine_slice_by_name(
        &self,
        slice_name: &str,
        texture: TextureSlotHandle,
    ) -> Option<NineSlice2d> {
        let slice = self.slices.iter().find(|s| s.name == slice_name)?;
        let center = slice.nine_slice_center?;
        let left = center.x;
        let top = center.y;
        let right = slice
            .bounds
            .w
            .saturating_sub(center.x.saturating_add(center.w));
        let bottom = slice
            .bounds
            .h
            .saturating_sub(center.y.saturating_add(center.h));
        Some(NineSlice2d::new(
            texture,
            [slice.bounds.w, slice.bounds.h],
            [left, top, right, bottom],
        ))
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take_bytes(&mut self, n: usize, ctx: &'static str) -> Result<&'a [u8], AseError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| AseError::InvalidChunk {
                detail: format!("overflow reading {n} bytes for `{ctx}`"),
            })?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| AseError::InvalidChunk {
                detail: format!(
                    "unexpected EOF reading {n} bytes for `{ctx}` at offset {}",
                    self.pos
                ),
            })?;
        self.pos = end;
        Ok(slice)
    }

    fn skip(&mut self, n: usize, ctx: &'static str) -> Result<(), AseError> {
        let _ = self.take_bytes(n, ctx)?;
        Ok(())
    }

    fn read_u8(&mut self, ctx: &'static str) -> Result<u8, AseError> {
        Ok(self.take_bytes(1, ctx)?[0])
    }

    fn read_u16(&mut self, ctx: &'static str) -> Result<u16, AseError> {
        let b = self.take_bytes(2, ctx)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self, ctx: &'static str) -> Result<i16, AseError> {
        let b = self.take_bytes(2, ctx)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self, ctx: &'static str) -> Result<u32, AseError> {
        let b = self.take_bytes(4, ctx)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self, ctx: &'static str) -> Result<i32, AseError> {
        let b = self.take_bytes(4, ctx)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_string(&mut self, ctx: &'static str) -> Result<String, AseError> {
        let len = usize::from(self.read_u16(ctx)?);
        let raw = self.take_bytes(len, ctx)?;
        Ok(String::from_utf8_lossy(raw).into_owned())
    }
}

fn expand_cel_pixels_to_rgba8(
    raw: &[u8],
    depth: AseColorDepth,
    palette: &[[u8; 4]],
    transparent_index: u8,
) -> Vec<u8> {
    match depth {
        AseColorDepth::Rgba32 => raw.to_vec(),
        AseColorDepth::Grayscale16 => {
            let mut out = Vec::with_capacity(raw.len().saturating_mul(2));
            for px in raw.as_chunks::<2>().0 {
                out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
            out
        }
        AseColorDepth::Indexed8 => {
            let mut out = Vec::with_capacity(raw.len().saturating_mul(4));
            for &idx in raw {
                if idx == transparent_index {
                    out.extend_from_slice(&[0, 0, 0, 0]);
                } else {
                    let c = palette
                        .get(usize::from(idx))
                        .copied()
                        .unwrap_or([idx, idx, idx, 255]);
                    out.extend_from_slice(&c);
                }
            }
            out
        }
    }
}

/// Parses a spec-compliant Aseprite `.ase` / `.aseprite` v1 binary buffer with bounded memory caps.
pub fn parse_aseprite(bytes: &[u8]) -> Result<AsepriteDoc2d, AseError> {
    let total_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if total_len > MAX_ASE_BYTES {
        return Err(AseError::TooLarge {
            context: "ase_file",
            actual: total_len,
            limit: MAX_ASE_BYTES,
        });
    }
    if bytes.len() < 128 {
        return Err(AseError::InvalidHeader {
            detail: format!("file too small ({} bytes < 128)", bytes.len()),
        });
    }

    let mut cur = Cursor::new(bytes);
    let _declared_size = cur.read_u32("file_size")?;
    let magic = cur.read_u16("magic")?;
    if magic != ASE_FILE_MAGIC {
        return Err(AseError::InvalidHeader {
            detail: format!("bad magic {magic:#06x} (expected {ASE_FILE_MAGIC:#06x})"),
        });
    }
    let frame_count = cur.read_u16("frames")?;
    if frame_count == 0 {
        return Err(AseError::InvalidHeader {
            detail: "aseprite file declares 0 frames".to_owned(),
        });
    }
    if u32::from(frame_count) > MAX_ASE_FRAMES {
        return Err(AseError::TooLarge {
            context: "ase_frames",
            actual: u64::from(frame_count),
            limit: u64::from(MAX_ASE_FRAMES),
        });
    }
    let width = cur.read_u16("width")?;
    let height = cur.read_u16("height")?;
    if width == 0 || height == 0 {
        return Err(AseError::InvalidHeader {
            detail: format!("invalid zero canvas dimensions {width}x{height}"),
        });
    }
    if u32::from(width) > MAX_ASE_DIM || u32::from(height) > MAX_ASE_DIM {
        return Err(AseError::TooLarge {
            context: "ase_dim",
            actual: u64::from(width.max(height)),
            limit: u64::from(MAX_ASE_DIM),
        });
    }
    let depth_bits = cur.read_u16("color_depth")?;
    let color_depth = match depth_bits {
        8 => AseColorDepth::Indexed8,
        16 => AseColorDepth::Grayscale16,
        32 => AseColorDepth::Rgba32,
        other => {
            return Err(AseError::UnsupportedFormat {
                detail: format!("unsupported color depth {other} bpp"),
            });
        }
    };
    let header_flags = cur.read_u32("flags")?;
    let layer_opacity_valid = (header_flags & 1) != 0;
    let default_speed_ms = cur.read_u16("speed")?;
    cur.skip(8, "reserved_header_0")?;
    let transparent_index = cur.read_u8("transparent_index")?;
    cur.skip(3, "ignored_header")?;
    let num_colors = cur.read_u16("num_colors")?;
    cur.skip(94, "header_tail")?;

    let initial_pal_len = if num_colors == 0 {
        256usize
    } else {
        usize::from(num_colors)
    };
    let mut palette = vec![[0, 0, 0, 255]; initial_pal_len];
    let mut layers = Vec::<AseLayer2d>::new();
    let mut tags = Vec::<AseTag2d>::new();
    let mut slices = Vec::<AseSlice2d>::new();
    let mut frames = Vec::<AseFrame2d>::with_capacity(usize::from(frame_count));
    let mut cumulative_cel_bytes: u64 = 0;

    for frame_i in 0..usize::from(frame_count) {
        if cur.remaining() < 16 {
            return Err(AseError::InvalidFrame {
                detail: format!("truncated frame {frame_i} header"),
            });
        }
        let frame_start = cur.pos;
        let frame_bytes =
            usize::try_from(cur.read_u32("frame_bytes")?).map_err(|_| AseError::InvalidFrame {
                detail: "frame byte count overflow".to_owned(),
            })?;
        if frame_bytes < 16 {
            return Err(AseError::InvalidFrame {
                detail: format!("frame {frame_i} size {frame_bytes} < 16"),
            });
        }
        let frame_end =
            frame_start
                .checked_add(frame_bytes)
                .ok_or_else(|| AseError::InvalidFrame {
                    detail: "frame end offset overflow".to_owned(),
                })?;
        if frame_end > bytes.len() {
            return Err(AseError::InvalidFrame {
                detail: format!(
                    "frame {frame_i} spans {frame_end} > {} file bytes",
                    bytes.len()
                ),
            });
        }
        let f_magic = cur.read_u16("frame_magic")?;
        if f_magic != ASE_FRAME_MAGIC {
            return Err(AseError::InvalidFrame {
                detail: format!("frame {frame_i} bad magic {f_magic:#06x}"),
            });
        }
        let old_chunks = cur.read_u16("old_chunks")?;
        let raw_duration = cur.read_u16("duration_ms")?;
        let duration_ms = if raw_duration == 0 {
            default_speed_ms.max(1)
        } else {
            raw_duration
        };
        cur.skip(2, "frame_reserved")?;
        let new_chunks = cur.read_u32("new_chunks")?;
        let chunk_count = if new_chunks == 0 {
            u32::from(old_chunks)
        } else {
            new_chunks
        };

        struct DeferredRawCel {
            layer_index: u16,
            x: i16,
            y: i16,
            opacity: u8,
            z_index: i16,
            width: u16,
            height: u16,
            raw_pixels: Vec<u8>,
        }
        struct DeferredLinkedCel {
            layer_index: u16,
            x: i16,
            y: i16,
            opacity: u8,
            z_index: i16,
            linked_frame: u16,
        }
        let mut frame_cels = Vec::<AseCel2d>::new();
        let mut raw_cels_deferred: Vec<DeferredRawCel> = Vec::new();
        let mut linked_cels_deferred: Vec<DeferredLinkedCel> = Vec::new();

        for chunk_i in 0..chunk_count {
            if cur.pos.saturating_add(6) > frame_end {
                return Err(AseError::InvalidChunk {
                    detail: format!("frame {frame_i} chunk {chunk_i} header past frame end"),
                });
            }
            let chunk_start = cur.pos;
            let chunk_size = usize::try_from(cur.read_u32("chunk_size")?).map_err(|_| {
                AseError::InvalidChunk {
                    detail: "chunk size overflow".to_owned(),
                }
            })?;
            let chunk_type = cur.read_u16("chunk_type")?;
            if chunk_size < 6 {
                return Err(AseError::InvalidChunk {
                    detail: format!("chunk {chunk_type:#06x} size {chunk_size} < 6"),
                });
            }
            let chunk_end =
                chunk_start
                    .checked_add(chunk_size)
                    .ok_or_else(|| AseError::InvalidChunk {
                        detail: "chunk end offset overflow".to_owned(),
                    })?;
            if chunk_end > frame_end {
                return Err(AseError::InvalidChunk {
                    detail: format!(
                        "chunk {chunk_type:#06x} end {chunk_end} > frame end {frame_end}"
                    ),
                });
            }
            let payload = &bytes[chunk_start + 6..chunk_end];
            cur.pos = chunk_end;

            let mut cc = Cursor::new(payload);
            match chunk_type {
                CHUNK_LAYER => {
                    if u32::try_from(layers.len()).unwrap_or(u32::MAX) >= MAX_ASE_LAYERS {
                        return Err(AseError::TooLarge {
                            context: "ase_layers",
                            actual: u64::try_from(layers.len() + 1).unwrap_or(u64::MAX),
                            limit: u64::from(MAX_ASE_LAYERS),
                        });
                    }
                    let l_flags = cc.read_u16("layer_flags")?;
                    let l_type = cc.read_u16("layer_type")?;
                    let _child_level = cc.read_u16("child_level")?;
                    let _def_w = cc.read_u16("def_w")?;
                    let _def_h = cc.read_u16("def_h")?;
                    let blend = AseBlendMode::from_raw(cc.read_u16("blend_mode")?);
                    let raw_op = cc.read_u8("layer_opacity")?;
                    let opacity = if layer_opacity_valid { raw_op } else { 255 };
                    cc.skip(3, "layer_reserved")?;
                    let name = cc.read_string("layer_name")?;
                    layers.push(AseLayer2d {
                        index: u32::try_from(layers.len()).unwrap_or(0),
                        name,
                        visible: (l_flags & 1) != 0,
                        is_group: l_type == 1,
                        blend_mode: blend,
                        opacity,
                    });
                }
                CHUNK_PALETTE => {
                    let pal_size = cc.read_u32("pal_size")?;
                    let first = cc.read_u32("pal_first")?;
                    let last = cc.read_u32("pal_last")?;
                    cc.skip(8, "pal_reserved")?;
                    let target_len = usize::try_from(pal_size.min(65_536)).unwrap_or(256);
                    if palette.len() < target_len {
                        palette.resize(target_len, [0, 0, 0, 255]);
                    }
                    if first <= last && last < 65_536 {
                        for idx in first..=last {
                            let e_flags = cc.read_u16("pal_entry_flags")?;
                            let r = cc.read_u8("pal_r")?;
                            let g = cc.read_u8("pal_g")?;
                            let b = cc.read_u8("pal_b")?;
                            let a = cc.read_u8("pal_a")?;
                            if (e_flags & 1) != 0 {
                                let _ = cc.read_string("pal_entry_name")?;
                            }
                            let idx_u = usize::try_from(idx).unwrap_or(0);
                            if idx_u >= palette.len() {
                                palette.resize(idx_u + 1, [0, 0, 0, 255]);
                            }
                            palette[idx_u] = [r, g, b, a];
                        }
                    }
                }
                CHUNK_OLD_PALETTE => {
                    let num_packets = cc.read_u16("old_pal_packets")?;
                    let mut pal_cursor = 0usize;
                    for _ in 0..num_packets {
                        let skip_entries = usize::from(cc.read_u8("old_pal_skip")?);
                        let count_raw = cc.read_u8("old_pal_count")?;
                        let count = if count_raw == 0 {
                            256usize
                        } else {
                            usize::from(count_raw)
                        };
                        pal_cursor = pal_cursor.saturating_add(skip_entries);
                        for _ in 0..count {
                            let r = cc.read_u8("old_pal_r")?;
                            let g = cc.read_u8("old_pal_g")?;
                            let b = cc.read_u8("old_pal_b")?;
                            if pal_cursor < 256 {
                                if pal_cursor >= palette.len() {
                                    palette.resize(pal_cursor + 1, [0, 0, 0, 255]);
                                }
                                palette[pal_cursor] = [r, g, b, 255];
                            }
                            pal_cursor = pal_cursor.saturating_add(1);
                        }
                    }
                }
                CHUNK_TAGS => {
                    let num_tags = cc.read_u16("num_tags")?;
                    cc.skip(8, "tags_reserved")?;
                    for _ in 0..num_tags {
                        let from_frame = cc.read_u16("tag_from")?;
                        let to_frame = cc.read_u16("tag_to")?;
                        let direction = AseTagDirection::from_raw(cc.read_u8("tag_dir")?);
                        let _repeat = cc.read_u16("tag_repeat")?;
                        cc.skip(6, "tag_reserved")?;
                        cc.skip(4, "tag_color_extra")?;
                        let name = cc.read_string("tag_name")?;
                        tags.push(AseTag2d {
                            name,
                            from_frame,
                            to_frame,
                            direction,
                        });
                    }
                }
                CHUNK_SLICE => {
                    let num_keys = cc.read_u32("slice_keys")?;
                    let s_flags = cc.read_u32("slice_flags")?;
                    let _reserved = cc.read_u32("slice_reserved")?;
                    let name = cc.read_string("slice_name")?;
                    let has_nine = (s_flags & 1) != 0;
                    let has_pivot = (s_flags & 2) != 0;
                    let mut first_slice: Option<AseSlice2d> = None;
                    for _ in 0..num_keys.min(1024) {
                        let _frame_num = cc.read_u32("slice_frame_num")?;
                        let sx = cc.read_i32("slice_x")?;
                        let sy = cc.read_i32("slice_y")?;
                        let sw = cc.read_u32("slice_w")?;
                        let sh = cc.read_u32("slice_h")?;
                        let nine_slice_center = if has_nine {
                            let cx = cc.read_i32("slice_cx")?;
                            let cy = cc.read_i32("slice_cy")?;
                            let cw = cc.read_u32("slice_cw")?;
                            let ch = cc.read_u32("slice_ch")?;
                            Some(FrameRect2d {
                                x: u32::try_from(cx.max(0)).unwrap_or(0),
                                y: u32::try_from(cy.max(0)).unwrap_or(0),
                                w: cw,
                                h: ch,
                            })
                        } else {
                            None
                        };
                        let pivot = if has_pivot {
                            let px = cc.read_i32("slice_px")?;
                            let py = cc.read_i32("slice_py")?;
                            Some([px, py])
                        } else {
                            None
                        };
                        if first_slice.is_none() {
                            first_slice = Some(AseSlice2d {
                                name: name.clone(),
                                bounds: FrameRect2d {
                                    x: u32::try_from(sx.max(0)).unwrap_or(0),
                                    y: u32::try_from(sy.max(0)).unwrap_or(0),
                                    w: sw,
                                    h: sh,
                                },
                                nine_slice_center,
                                pivot,
                            });
                        }
                    }
                    if let Some(s) = first_slice {
                        slices.push(s);
                    }
                }
                CHUNK_CEL => {
                    let layer_index = cc.read_u16("cel_layer")?;
                    let x = cc.read_i16("cel_x")?;
                    let y = cc.read_i16("cel_y")?;
                    let opacity = cc.read_u8("cel_opacity")?;
                    let cel_type = cc.read_u16("cel_type")?;
                    let z_index = cc.read_i16("cel_z_index")?;
                    cc.skip(5, "cel_reserved")?;
                    match cel_type {
                        0 | 2 => {
                            let cw = cc.read_u16("cel_w")?;
                            let ch = cc.read_u16("cel_h")?;
                            if u32::from(cw) > MAX_ASE_DIM || u32::from(ch) > MAX_ASE_DIM {
                                return Err(AseError::TooLarge {
                                    context: "cel_dim",
                                    actual: u64::from(cw.max(ch)),
                                    limit: u64::from(MAX_ASE_DIM),
                                });
                            }
                            let expected_u64 = u64::from(cw)
                                .checked_mul(u64::from(ch))
                                .and_then(|p| p.checked_mul(color_depth.bytes_per_pixel()))
                                .ok_or(AseError::TooLarge {
                                    context: "cel_bytes",
                                    actual: u64::MAX,
                                    limit: MAX_ASE_UNCOMPRESSED_CEL_BYTES,
                                })?;
                            if expected_u64 > MAX_ASE_UNCOMPRESSED_CEL_BYTES {
                                return Err(AseError::TooLarge {
                                    context: "cel_bytes",
                                    actual: expected_u64,
                                    limit: MAX_ASE_UNCOMPRESSED_CEL_BYTES,
                                });
                            }
                            let expected_usize =
                                usize::try_from(expected_u64).map_err(|_| AseError::TooLarge {
                                    context: "cel_bytes_usize",
                                    actual: expected_u64,
                                    limit: MAX_ASE_UNCOMPRESSED_CEL_BYTES,
                                })?;
                            let raw_pixels = if cel_type == 0 {
                                cc.take_bytes(expected_usize, "cel_raw_pixels")?.to_vec()
                            } else {
                                let compressed = &payload[cc.pos..];
                                let mut decoder = ZlibDecoder::new(compressed)
                                    .take(expected_u64.saturating_add(1));
                                let mut buf = Vec::with_capacity(expected_usize);
                                decoder.read_to_end(&mut buf).map_err(|e| {
                                    AseError::DecompressionFailed {
                                        detail: e.to_string(),
                                    }
                                })?;
                                if u64::try_from(buf.len()).unwrap_or(u64::MAX) > expected_u64 {
                                    return Err(AseError::TooLarge {
                                        context: "cel_zlib_uncompressed",
                                        actual: u64::try_from(buf.len()).unwrap_or(u64::MAX),
                                        limit: expected_u64,
                                    });
                                }
                                if buf.len() != expected_usize {
                                    return Err(AseError::DecompressionFailed {
                                        detail: format!(
                                            "decompressed cel size {} != expected {}",
                                            buf.len(),
                                            expected_usize
                                        ),
                                    });
                                }
                                buf
                            };
                            raw_cels_deferred.push(DeferredRawCel {
                                layer_index,
                                x,
                                y,
                                opacity,
                                z_index,
                                width: cw,
                                height: ch,
                                raw_pixels,
                            });
                        }
                        1 => {
                            let linked_frame = cc.read_u16("cel_linked_frame")?;
                            linked_cels_deferred.push(DeferredLinkedCel {
                                layer_index,
                                x,
                                y,
                                opacity,
                                z_index,
                                linked_frame,
                            });
                        }
                        3 => {
                            // Compressed tilemap cel not required for sprite frames; skip cleanly.
                        }
                        other => {
                            return Err(AseError::UnsupportedFormat {
                                detail: format!("unsupported cel type {other}"),
                            });
                        }
                    }
                }
                _ => {
                    // Unknown/metadata Aseprite chunks (user data, color profile, etc.) skipped safely.
                }
            }
        }

        // Expand raw/compressed cels after the frame's palette chunk has been parsed!
        for c in raw_cels_deferred {
            let expanded_bytes = u64::from(c.width) * u64::from(c.height) * 4;
            cumulative_cel_bytes = cumulative_cel_bytes.saturating_add(expanded_bytes);
            if cumulative_cel_bytes > MAX_ASE_TOTAL_CEL_BYTES {
                return Err(AseError::TooLarge {
                    context: "total_cel_bytes",
                    actual: cumulative_cel_bytes,
                    limit: MAX_ASE_TOTAL_CEL_BYTES,
                });
            }
            let rgba8 =
                expand_cel_pixels_to_rgba8(&c.raw_pixels, color_depth, &palette, transparent_index);
            frame_cels.push(AseCel2d {
                layer_index: c.layer_index,
                x: c.x,
                y: c.y,
                opacity: c.opacity,
                z_index: c.z_index,
                width: c.width,
                height: c.height,
                rgba8,
            });
        }
        // Resolve linked cels referencing earlier frames on the same layer.
        for c in linked_cels_deferred {
            let src_frame =
                frames
                    .get(usize::from(c.linked_frame))
                    .ok_or_else(|| AseError::InvalidChunk {
                        detail: format!(
                            "linked cel references out-of-range frame {} (current {frame_i})",
                            c.linked_frame
                        ),
                    })?;
            if let Some(src_cel) = src_frame
                .cels
                .iter()
                .find(|s| s.layer_index == c.layer_index)
            {
                let linked_bytes = u64::try_from(src_cel.rgba8.len()).unwrap_or(u64::MAX);
                cumulative_cel_bytes = cumulative_cel_bytes.saturating_add(linked_bytes);
                if cumulative_cel_bytes > MAX_ASE_TOTAL_CEL_BYTES {
                    return Err(AseError::TooLarge {
                        context: "total_cel_bytes",
                        actual: cumulative_cel_bytes,
                        limit: MAX_ASE_TOTAL_CEL_BYTES,
                    });
                }
                frame_cels.push(AseCel2d {
                    layer_index: c.layer_index,
                    x: c.x,
                    y: c.y,
                    opacity: c.opacity,
                    z_index: c.z_index,
                    width: src_cel.width,
                    height: src_cel.height,
                    rgba8: src_cel.rgba8.clone(),
                });
            }
        }

        cur.pos = frame_end;
        frames.push(AseFrame2d {
            duration_ms,
            cels: frame_cels,
        });
    }

    Ok(AsepriteDoc2d {
        width,
        height,
        color_depth,
        transparent_index,
        palette,
        layers,
        frames,
        tags,
        slices,
    })
}

fn push_ase_string(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = u16::try_from(bytes.len().min(usize::from(u16::MAX))).unwrap_or(u16::MAX);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&bytes[..usize::from(len)]);
}

fn wrap_chunk(chunk_type: u16, payload: &[u8]) -> Vec<u8> {
    let total = u32::try_from(payload.len().saturating_add(6)).unwrap_or(u32::MAX);
    let mut buf = Vec::with_capacity(payload.len().saturating_add(6));
    buf.extend_from_slice(&total.to_le_bytes());
    buf.extend_from_slice(&chunk_type.to_le_bytes());
    buf.extend_from_slice(payload);
    buf
}

/// Encodes an [`AsepriteDoc2d`] into a spec-compliant `.aseprite` v1 binary buffer (32-bit RGBA
/// cels, optional zlib compression, layers, palette, tags, and 9-patch slices).
#[must_use]
pub fn encode_aseprite(doc: &AsepriteDoc2d, compress_cels: bool) -> Vec<u8> {
    let mut frames_buf = Vec::<u8>::new();
    let frame_count = u16::try_from(doc.frames.len()).unwrap_or(u16::MAX);

    for (fi, frame) in doc.frames.iter().enumerate() {
        let mut chunks: Vec<Vec<u8>> = Vec::new();
        if fi == 0 {
            if !doc.palette.is_empty() {
                let pal_len = u32::try_from(doc.palette.len()).unwrap_or(0);
                let mut p = Vec::new();
                p.extend_from_slice(&pal_len.to_le_bytes());
                p.extend_from_slice(&0u32.to_le_bytes());
                p.extend_from_slice(&pal_len.saturating_sub(1).to_le_bytes());
                p.extend_from_slice(&[0u8; 8]);
                for c in &doc.palette {
                    p.extend_from_slice(&0u16.to_le_bytes());
                    p.extend_from_slice(c);
                }
                chunks.push(wrap_chunk(CHUNK_PALETTE, &p));
            }
            for layer in &doc.layers {
                let mut p = Vec::new();
                let flags = u16::from(layer.visible);
                let l_type = if layer.is_group { 1u16 } else { 0u16 };
                p.extend_from_slice(&flags.to_le_bytes());
                p.extend_from_slice(&l_type.to_le_bytes());
                p.extend_from_slice(&0u16.to_le_bytes()); // child_level
                p.extend_from_slice(&0u16.to_le_bytes()); // def_w
                p.extend_from_slice(&0u16.to_le_bytes()); // def_h
                p.extend_from_slice(&layer.blend_mode.to_raw().to_le_bytes());
                p.push(layer.opacity);
                p.extend_from_slice(&[0u8; 3]);
                push_ase_string(&mut p, &layer.name);
                chunks.push(wrap_chunk(CHUNK_LAYER, &p));
            }
            if !doc.tags.is_empty() {
                let mut p = Vec::new();
                let num = u16::try_from(doc.tags.len()).unwrap_or(0);
                p.extend_from_slice(&num.to_le_bytes());
                p.extend_from_slice(&[0u8; 8]);
                for tag in &doc.tags {
                    p.extend_from_slice(&tag.from_frame.to_le_bytes());
                    p.extend_from_slice(&tag.to_frame.to_le_bytes());
                    p.push(tag.direction.to_raw());
                    p.extend_from_slice(&0u16.to_le_bytes()); // repeat
                    p.extend_from_slice(&[0u8; 6]);
                    p.extend_from_slice(&[0x40, 0xA0, 0xFF, 0]);
                    push_ase_string(&mut p, &tag.name);
                }
                chunks.push(wrap_chunk(CHUNK_TAGS, &p));
            }
            for slice in &doc.slices {
                let mut p = Vec::new();
                let mut flags = 0u32;
                if slice.nine_slice_center.is_some() {
                    flags |= 1;
                }
                if slice.pivot.is_some() {
                    flags |= 2;
                }
                p.extend_from_slice(&1u32.to_le_bytes()); // 1 key
                p.extend_from_slice(&flags.to_le_bytes());
                p.extend_from_slice(&0u32.to_le_bytes());
                push_ase_string(&mut p, &slice.name);
                p.extend_from_slice(&0u32.to_le_bytes()); // frame 0
                p.extend_from_slice(&i32::try_from(slice.bounds.x).unwrap_or(0).to_le_bytes());
                p.extend_from_slice(&i32::try_from(slice.bounds.y).unwrap_or(0).to_le_bytes());
                p.extend_from_slice(&slice.bounds.w.to_le_bytes());
                p.extend_from_slice(&slice.bounds.h.to_le_bytes());
                if let Some(c) = slice.nine_slice_center {
                    p.extend_from_slice(&i32::try_from(c.x).unwrap_or(0).to_le_bytes());
                    p.extend_from_slice(&i32::try_from(c.y).unwrap_or(0).to_le_bytes());
                    p.extend_from_slice(&c.w.to_le_bytes());
                    p.extend_from_slice(&c.h.to_le_bytes());
                }
                if let Some(piv) = slice.pivot {
                    p.extend_from_slice(&piv[0].to_le_bytes());
                    p.extend_from_slice(&piv[1].to_le_bytes());
                }
                chunks.push(wrap_chunk(CHUNK_SLICE, &p));
            }
        }

        for cel in &frame.cels {
            let mut p = Vec::new();
            p.extend_from_slice(&cel.layer_index.to_le_bytes());
            p.extend_from_slice(&cel.x.to_le_bytes());
            p.extend_from_slice(&cel.y.to_le_bytes());
            p.push(cel.opacity);
            let cel_type = if compress_cels { 2u16 } else { 0u16 };
            p.extend_from_slice(&cel_type.to_le_bytes());
            p.extend_from_slice(&cel.z_index.to_le_bytes());
            p.extend_from_slice(&[0u8; 5]);
            p.extend_from_slice(&cel.width.to_le_bytes());
            p.extend_from_slice(&cel.height.to_le_bytes());
            if compress_cels {
                let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
                enc.write_all(&cel.rgba8).expect("zlib encode cel");
                let compressed = enc.finish().expect("zlib finish cel");
                p.extend_from_slice(&compressed);
            } else {
                p.extend_from_slice(&cel.rgba8);
            }
            chunks.push(wrap_chunk(CHUNK_CEL, &p));
        }

        let chunks_bytes: usize = chunks.iter().map(Vec::len).sum();
        let frame_total = u32::try_from(16 + chunks_bytes).unwrap_or(u32::MAX);
        let chunk_count_u32 = u32::try_from(chunks.len()).unwrap_or(0);
        let old_chunks = u16::try_from(chunk_count_u32).unwrap_or(0xFFFF);

        frames_buf.extend_from_slice(&frame_total.to_le_bytes());
        frames_buf.extend_from_slice(&ASE_FRAME_MAGIC.to_le_bytes());
        frames_buf.extend_from_slice(&old_chunks.to_le_bytes());
        frames_buf.extend_from_slice(&frame.duration_ms.to_le_bytes());
        frames_buf.extend_from_slice(&[0u8; 2]);
        frames_buf.extend_from_slice(&chunk_count_u32.to_le_bytes());
        for c in chunks {
            frames_buf.extend_from_slice(&c);
        }
    }

    let total_file_size = u32::try_from(128 + frames_buf.len()).unwrap_or(u32::MAX);
    let mut header = vec![0u8; 128];
    header[0..4].copy_from_slice(&total_file_size.to_le_bytes());
    header[4..6].copy_from_slice(&ASE_FILE_MAGIC.to_le_bytes());
    header[6..8].copy_from_slice(&frame_count.to_le_bytes());
    header[8..10].copy_from_slice(&doc.width.to_le_bytes());
    header[10..12].copy_from_slice(&doc.height.to_le_bytes());
    header[12..14].copy_from_slice(&AseColorDepth::Rgba32.bits().to_le_bytes());
    header[14..18].copy_from_slice(&1u32.to_le_bytes()); // layer opacity valid
    header[18..20].copy_from_slice(&100u16.to_le_bytes());
    header[28] = doc.transparent_index;
    let num_colors = u16::try_from(doc.palette.len().min(usize::from(u16::MAX))).unwrap_or(0);
    header[32..34].copy_from_slice(&num_colors.to_le_bytes());
    header[34] = 1;
    header[35] = 1;

    header.extend_from_slice(&frames_buf);
    header
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aseprite_zlib_roundtrip_composites_layers_converts_tags_and_slices_and_packs_atlas() {
        // 8x8 3-frame animated sprite with 2 layers (visible body + hidden guide + additive glow)
        let body_f0 = [220, 60, 40, 255].repeat(8 * 8);
        let body_f1 = [40, 210, 80, 255].repeat(8 * 8);
        let body_f2 = [50, 110, 240, 255].repeat(8 * 8);
        let guide_hidden = [255, 0, 255, 255].repeat(8 * 8);
        let glow = [40, 40, 20, 255].repeat(4 * 4);

        let doc = AsepriteDoc2d {
            width: 8,
            height: 8,
            color_depth: AseColorDepth::Rgba32,
            transparent_index: 0,
            palette: vec![[0, 0, 0, 0], [220, 60, 40, 255], [40, 210, 80, 255]],
            layers: vec![
                AseLayer2d {
                    index: 0,
                    name: "body".to_owned(),
                    visible: true,
                    is_group: false,
                    blend_mode: AseBlendMode::Normal,
                    opacity: 255,
                },
                AseLayer2d {
                    index: 1,
                    name: "hidden_guide".to_owned(),
                    visible: false,
                    is_group: false,
                    blend_mode: AseBlendMode::Normal,
                    opacity: 255,
                },
                AseLayer2d {
                    index: 2,
                    name: "glow".to_owned(),
                    visible: true,
                    is_group: false,
                    blend_mode: AseBlendMode::Addition,
                    opacity: 255,
                },
            ],
            frames: vec![
                AseFrame2d {
                    duration_ms: 100,
                    cels: vec![
                        AseCel2d {
                            layer_index: 0,
                            x: 0,
                            y: 0,
                            opacity: 255,
                            z_index: 0,
                            width: 8,
                            height: 8,
                            rgba8: body_f0,
                        },
                        AseCel2d {
                            layer_index: 1,
                            x: 0,
                            y: 0,
                            opacity: 255,
                            z_index: 0,
                            width: 8,
                            height: 8,
                            rgba8: guide_hidden,
                        },
                        AseCel2d {
                            layer_index: 2,
                            x: 2,
                            y: 2,
                            opacity: 255,
                            z_index: 0,
                            width: 4,
                            height: 4,
                            rgba8: glow,
                        },
                    ],
                },
                AseFrame2d {
                    duration_ms: 200,
                    cels: vec![AseCel2d {
                        layer_index: 0,
                        x: 0,
                        y: 0,
                        opacity: 255,
                        z_index: 0,
                        width: 8,
                        height: 8,
                        rgba8: body_f1,
                    }],
                },
                AseFrame2d {
                    duration_ms: 150,
                    cels: vec![AseCel2d {
                        layer_index: 0,
                        x: 0,
                        y: 0,
                        opacity: 255,
                        z_index: 0,
                        width: 8,
                        height: 8,
                        rgba8: body_f2,
                    }],
                },
            ],
            tags: vec![
                AseTag2d {
                    name: "idle".to_owned(),
                    from_frame: 0,
                    to_frame: 1,
                    direction: AseTagDirection::Forward,
                },
                AseTag2d {
                    name: "pulse".to_owned(),
                    from_frame: 0,
                    to_frame: 2,
                    direction: AseTagDirection::PingPong,
                },
            ],
            slices: vec![AseSlice2d {
                name: "ui_panel".to_owned(),
                bounds: FrameRect2d {
                    x: 0,
                    y: 0,
                    w: 8,
                    h: 8,
                },
                nine_slice_center: Some(FrameRect2d {
                    x: 2,
                    y: 2,
                    w: 4,
                    h: 4,
                }),
                pivot: Some([4, 4]),
            }],
        };

        // Round-trip via zlib-compressed .aseprite binary!
        let bytes = encode_aseprite(&doc, true);
        let parsed = parse_aseprite(&bytes).expect("valid zlib .aseprite must parse cleanly");
        assert_eq!(parsed, doc);

        // Verify compositing skips hidden_guide and adds additive glow in center (2..6, 2..6)!
        let f0 = parsed.composite_frame(0).expect("frame 0");
        assert_eq!(&f0[0..4], &[220, 60, 40, 255]); // corner: body only
        let center_off = (3 * 8 + 3) * 4;
        assert_eq!(&f0[center_off..center_off + 4], &[255, 100, 60, 255]); // body + glow clamped to 255!

        // Verify deterministic fixed-tick clip conversion at 60 Hz!
        let clips = parsed.to_sprite_clips(60);
        let idle = clips.get("idle").expect("idle tag clip");
        assert_eq!(idle.loop_mode, LoopMode2d::Loop);
        assert_eq!(idle.frames.len(), 2);
        assert_eq!(idle.frames[0].duration_ticks, 6); // 100ms @ 60Hz = 6 ticks
        assert_eq!(idle.frames[1].duration_ticks, 12); // 200ms @ 60Hz = 12 ticks
        let pulse = clips.get("pulse").expect("pulse tag clip");
        assert_eq!(pulse.loop_mode, LoopMode2d::PingPong);
        assert_eq!(pulse.frames.len(), 3);

        // Verify edge-extruded atlas packing!
        let atlas = parsed
            .pack_to_atlas(&AtlasPackConfig2d::default())
            .expect("pack_to_atlas must succeed");
        assert_eq!(atlas.rects.len(), 3);
        assert_eq!(atlas.rect_by_name("frame_0"), Some(atlas.rects[0]));
        assert_eq!(atlas.rect_by_name("frame_2"), Some(atlas.rects[2]));
    }

    #[test]
    fn malformed_and_corrupt_zlib_aseprite_inputs_fail_safely() {
        assert!(matches!(
            parse_aseprite(b"short"),
            Err(AseError::InvalidHeader { .. })
        ));
        let mut bad_magic = vec![0u8; 128];
        bad_magic[4..6].copy_from_slice(&0xBEEFu16.to_le_bytes());
        assert!(matches!(
            parse_aseprite(&bad_magic),
            Err(AseError::InvalidHeader { .. })
        ));

        // Corrupt zlib stream inside a compressed cel must return DecompressionFailed cleanly!
        let doc = AsepriteDoc2d {
            width: 4,
            height: 4,
            color_depth: AseColorDepth::Rgba32,
            transparent_index: 0,
            palette: Vec::new(),
            layers: vec![AseLayer2d {
                index: 0,
                name: "l0".to_owned(),
                visible: true,
                is_group: false,
                blend_mode: AseBlendMode::Normal,
                opacity: 255,
            }],
            frames: vec![AseFrame2d {
                duration_ms: 100,
                cels: vec![AseCel2d {
                    layer_index: 0,
                    x: 0,
                    y: 0,
                    opacity: 255,
                    z_index: 0,
                    width: 4,
                    height: 4,
                    rgba8: [128, 128, 128, 255].repeat(16),
                }],
            }],
            tags: Vec::new(),
            slices: Vec::new(),
        };
        let mut corrupt = encode_aseprite(&doc, true);
        let len = corrupt.len();
        corrupt[len - 4..len].copy_from_slice(&[0xFF, 0x00, 0xAA, 0x55]);
        assert!(matches!(
            parse_aseprite(&corrupt),
            Err(AseError::DecompressionFailed { .. })
        ));
    }
}
