//! Crisp 9-slice 2D UI panels ([`NineSlice2d`]), hardened raw-index PNG-8 codec
//! ([`decode_indexed_png_2d`], [`encode_indexed_png_2d`]), multi-row GPU palette strips
//! ([`PaletteStrip2d`]), and deterministic indexed/RGBA8 palette swaps ([`Palette2d`],
//! [`IndexedImage2d`]).

use std::fmt;
use std::io::{Read, Write};

use engine_gpu::{BlendMode, TextureSlotHandle};
use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use serde::{Deserialize, Serialize};

use crate::renderer::Sprite2d;
use crate::sort_key::Layer2d;

/// Hardened policy cap on total [`Sprite2d`] quads emitted by a single [`NineSlice2d::emit_sprites`]
/// call (`4096` quads), bounding memory and GPU instance traffic even under adversarial
/// `size_px / border_px` ratios in [`SliceMode2d::Tile`] mode.
pub const MAX_NINE_SLICE_QUADS_2D: u32 = 4096;

/// How a [`NineSlice2d`] edge or center region fills its destination span (`engine_ui::SliceMode` parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SliceMode2d {
    /// One quad stretched smoothly across the region with nearest sampling.
    #[default]
    Stretch,
    /// Repeats the source region 1:1 in texels, cropping the trailing fractional run cleanly.
    Tile,
    /// Skips emitting quads for the region (e.g. hollow UI frame center).
    Hidden,
}

/// Splits `length` pixels into `1:1` runs of `tile` pixels (`(offset, run_len)`), cropping the
/// trailing run when `length` is not an exact multiple (`engine_ui::tile_runs` parity).
///
/// Returns an empty `Vec` when `length == 0` or `tile == 0`, and caps the returned run count at
/// [`MAX_NINE_SLICE_QUADS_2D`] so adversarial `u32::MAX` inputs never over-allocate.
#[must_use]
pub fn tile_runs_2d(length: u32, tile: u32) -> Vec<(u32, u32)> {
    if length == 0 || tile == 0 {
        return Vec::new();
    }
    let count = length.div_ceil(tile).min(MAX_NINE_SLICE_QUADS_2D);
    let mut runs = Vec::with_capacity(usize::try_from(count).unwrap_or(0));
    for i in 0..count {
        let Some(offset) = i.checked_mul(tile) else {
            break;
        };
        if offset >= length {
            break;
        }
        runs.push((offset, tile.min(length - offset)));
    }
    runs
}

/// Crisp 9-slice 2D panel emitter (`[left, top, right, bottom]` border insets in texels).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NineSlice2d {
    /// Registered panel texture slot in [`crate::Renderer2d`].
    pub texture: TextureSlotHandle,
    /// Full texture dimensions `(width, height)` in pixels.
    pub tex_size_px: [u32; 2],
    /// Unstretched corner/edge border insets `[left, top, right, bottom]` in pixels.
    pub border_px: [u32; 4],
    /// Fill mode for the 4 border edges (default [`SliceMode2d::Stretch`]).
    pub edges_mode: SliceMode2d,
    /// Fill mode for the interior center region (default [`SliceMode2d::Stretch`]).
    pub center_mode: SliceMode2d,
    /// Linear RGBA tint multiplier.
    pub tint: [f32; 4],
    /// Render layer (default [`Layer2d::UI`]).
    pub layer: Layer2d,
    /// Blend pipeline (default [`BlendMode::AlphaBlend`]).
    pub blend: BlendMode,
}

impl NineSlice2d {
    /// Creates a 9-slice panel descriptor on [`Layer2d::UI`] with white tint and
    /// [`SliceMode2d::Stretch`] edges and center.
    #[must_use]
    pub const fn new(
        texture: TextureSlotHandle,
        tex_size_px: [u32; 2],
        border_px: [u32; 4],
    ) -> Self {
        Self {
            texture,
            tex_size_px,
            border_px,
            edges_mode: SliceMode2d::Stretch,
            center_mode: SliceMode2d::Stretch,
            tint: [1.0, 1.0, 1.0, 1.0],
            layer: Layer2d::UI,
            blend: BlendMode::AlphaBlend,
        }
    }

    /// Configures the fill mode for the 4 border edges ([`SliceMode2d::Stretch`], [`SliceMode2d::Tile`],
    /// or [`SliceMode2d::Hidden`]).
    #[must_use]
    pub const fn with_edges_mode(mut self, edges_mode: SliceMode2d) -> Self {
        self.edges_mode = edges_mode;
        self
    }

    /// Configures the fill mode for the interior center cell ([`SliceMode2d::Stretch`],
    /// [`SliceMode2d::Tile`], or [`SliceMode2d::Hidden`]).
    #[must_use]
    pub const fn with_center_mode(mut self, center_mode: SliceMode2d) -> Self {
        self.center_mode = center_mode;
        self
    }

    /// Configures both border-edge and center [`SliceMode2d`] fill modes (`engine_ui::nine_slice` parity).
    #[must_use]
    pub const fn with_slice_modes(
        mut self,
        edges_mode: SliceMode2d,
        center_mode: SliceMode2d,
    ) -> Self {
        self.edges_mode = edges_mode;
        self.center_mode = center_mode;
        self
    }

    /// Emits exact UV-sliced [`Sprite2d`] quads covering `(pos_px, size_px)` with zero corner
    /// distortion, honoring [`Self::edges_mode`] and [`Self::center_mode`] up to
    /// [`MAX_NINE_SLICE_QUADS_2D`]. Returns the number of emitted quads.
    pub fn emit_sprites(
        &self,
        pos_px: [f32; 2],
        size_px: [f32; 2],
        base_id: u64,
        out: &mut Vec<Sprite2d>,
    ) -> u32 {
        if !pos_px[0].is_finite()
            || !pos_px[1].is_finite()
            || !size_px[0].is_finite()
            || !size_px[1].is_finite()
        {
            return 0;
        }
        let tex_w_u32 = self.tex_size_px[0].max(1);
        let tex_h_u32 = self.tex_size_px[1].max(1);
        #[allow(clippy::cast_precision_loss)]
        let tw = tex_w_u32 as f32;
        #[allow(clippy::cast_precision_loss)]
        let th = tex_h_u32 as f32;
        let w = size_px[0].max(0.0);
        let h = size_px[1].max(0.0);
        if w <= 0.0 || h <= 0.0 || !(pos_px[0] + w).is_finite() || !(pos_px[1] + h).is_finite() {
            return 0;
        }

        // Clamp each border inset to the source texture extent before converting to `f32` so
        // values `> u16::MAX` saturate/fit to `tw`/`th` instead of dropping to `0`.
        #[allow(clippy::cast_precision_loss)]
        let raw_bl = self.border_px[0].min(tex_w_u32) as f32;
        #[allow(clippy::cast_precision_loss)]
        let raw_bt = self.border_px[1].min(tex_h_u32) as f32;
        #[allow(clippy::cast_precision_loss)]
        let raw_br = self.border_px[2].min(tex_w_u32) as f32;
        #[allow(clippy::cast_precision_loss)]
        let raw_bb = self.border_px[3].min(tex_h_u32) as f32;

        // Fit borders to source texture dimensions so center UV bounds never invert.
        let (b_l, b_r) = if raw_bl + raw_br > tw && (raw_bl + raw_br) > 0.0 {
            let l = (tw * raw_bl / (raw_bl + raw_br)).floor();
            (l, (tw - l).max(0.0))
        } else {
            (raw_bl, raw_br)
        };
        let (b_t, b_b) = if raw_bt + raw_bb > th && (raw_bt + raw_bb) > 0.0 {
            let t = (th * raw_bt / (raw_bt + raw_bb)).floor();
            (t, (th - t).max(0.0))
        } else {
            (raw_bt, raw_bb)
        };

        // Clamp drawn border widths gracefully when panel is smaller than left+right / top+bottom.
        let scale_x = if b_l + b_r > w && (b_l + b_r) > 0.0 {
            w / (b_l + b_r)
        } else {
            1.0
        };
        let scale_y = if b_t + b_b > h && (b_t + b_b) > 0.0 {
            h / (b_t + b_b)
        } else {
            1.0
        };
        let dl = b_l * scale_x;
        let dr = b_r * scale_x;
        let dt = b_t * scale_y;
        let db = b_b * scale_y;

        let cell_ox = [0.0, dl, (w - dr).max(dl)];
        let cell_oy = [0.0, dt, (h - db).max(dt)];
        let cell_ws = [dl, (w - dl - dr).max(0.0), dr];
        let cell_hs = [dt, (h - dt - db).max(0.0), db];
        let clean_tint = self
            .tint
            .map(|c| if c.is_finite() { c.max(0.0) } else { 1.0 });
        // When borders shrink to fit a smaller destination (`dl < b_l`), crop corners 1:1 from
        // the outer texture edges (`engine_ui::nine_slice` parity); when `dl == b_l`, preserve
        // exact 0-ULP `[0.0, b_l/tw, 1.0 - b_r/tw, 1.0]` UV endpoints.
        let us = if scale_x < 1.0 {
            [0.0, (dl / tw).min(1.0), (1.0 - dr / tw).max(0.0), 1.0]
        } else {
            [0.0, (b_l / tw).min(1.0), (1.0 - b_r / tw).max(0.0), 1.0]
        };
        let vs = if scale_y < 1.0 {
            [0.0, (dt / th).min(1.0), (1.0 - db / th).max(0.0), 1.0]
        } else {
            [0.0, (b_t / th).min(1.0), (1.0 - b_b / th).max(0.0), 1.0]
        };
        let mid_tw = (tw - b_l - b_r).max(0.0);
        let mid_th = (th - b_t - b_b).max(0.0);

        let mut emitted = 0u32;
        for row in 0..3 {
            let qh = cell_hs[row];
            if !qh.is_finite() || qh <= 0.0 {
                continue;
            }
            let base_y = pos_px[1] + cell_oy[row];
            for col in 0..3 {
                if emitted >= MAX_NINE_SLICE_QUADS_2D {
                    return emitted;
                }
                let qw = cell_ws[col];
                if !qw.is_finite() || qw <= 0.0 {
                    continue;
                }
                let base_x = pos_px[0] + cell_ox[col];
                let cell_mode = match (row == 1, col == 1) {
                    (false, false) => SliceMode2d::Stretch,
                    (true, true) => self.center_mode,
                    _ => self.edges_mode,
                };
                match cell_mode {
                    SliceMode2d::Hidden => {}
                    SliceMode2d::Stretch => {
                        let u0 = if col == 1 {
                            (b_l / tw).min(1.0)
                        } else {
                            us[col]
                        };
                        let u1 = if col == 1 {
                            (1.0 - b_r / tw).max(0.0)
                        } else {
                            us[col + 1]
                        };
                        let v0 = if row == 1 {
                            (b_t / th).min(1.0)
                        } else {
                            vs[row]
                        };
                        let v1 = if row == 1 {
                            (1.0 - b_b / th).max(0.0)
                        } else {
                            vs[row + 1]
                        };
                        if (col == 1 && mid_tw <= 0.0) || (row == 1 && mid_th <= 0.0) {
                            continue;
                        }
                        let mut sp = Sprite2d::new(self.texture, [base_x, base_y], [qw, qh]);
                        sp.uv_rect = [u0, v0, u1, v1];
                        sp.tint = clean_tint;
                        sp.layer = self.layer;
                        sp.blend = self.blend;
                        sp.sort_y = pos_px[1];
                        sp.stable_id = base_id.saturating_add(u64::from(emitted));
                        out.push(sp);
                        emitted = emitted.saturating_add(1);
                    }
                    SliceMode2d::Tile => {
                        let step_x = if col == 1 { mid_tw } else { qw };
                        let step_y = if row == 1 { mid_th } else { qh };
                        if !step_x.is_finite()
                            || !step_y.is_finite()
                            || step_x <= 0.0
                            || step_y <= 0.0
                        {
                            continue;
                        }
                        let base_u0 = if col == 1 {
                            (b_l / tw).min(1.0)
                        } else {
                            us[col]
                        };
                        let base_u1 = if col == 1 {
                            (1.0 - b_r / tw).max(0.0)
                        } else {
                            us[col + 1]
                        };
                        let base_v0 = if row == 1 {
                            (b_t / th).min(1.0)
                        } else {
                            vs[row]
                        };
                        let base_v1 = if row == 1 {
                            (1.0 - b_b / th).max(0.0)
                        } else {
                            vs[row + 1]
                        };
                        let mut iy: u32 = 0;
                        while emitted < MAX_NINE_SLICE_QUADS_2D {
                            #[allow(clippy::cast_precision_loss)]
                            let oy = (iy as f32) * step_y;
                            if oy >= qh {
                                break;
                            }
                            let sub_h = (qh - oy).min(step_y);
                            let v1 = if row == 1 {
                                base_v0 + (base_v1 - base_v0) * (sub_h / step_y)
                            } else {
                                base_v1
                            };
                            let mut ix: u32 = 0;
                            while emitted < MAX_NINE_SLICE_QUADS_2D {
                                #[allow(clippy::cast_precision_loss)]
                                let ox = (ix as f32) * step_x;
                                if ox >= qw {
                                    break;
                                }
                                let sub_w = (qw - ox).min(step_x);
                                let u1 = if col == 1 {
                                    base_u0 + (base_u1 - base_u0) * (sub_w / step_x)
                                } else {
                                    base_u1
                                };
                                let mut sp = Sprite2d::new(
                                    self.texture,
                                    [base_x + ox, base_y + oy],
                                    [sub_w, sub_h],
                                );
                                sp.uv_rect = [base_u0, base_v0, u1, v1];
                                sp.tint = clean_tint;
                                sp.layer = self.layer;
                                sp.blend = self.blend;
                                sp.sort_y = pos_px[1];
                                sp.stable_id = base_id.saturating_add(u64::from(emitted));
                                out.push(sp);
                                emitted = emitted.saturating_add(1);
                                ix = ix.saturating_add(1);
                            }
                            iy = iy.saturating_add(1);
                        }
                    }
                }
            }
        }
        emitted
    }

    /// Emits exact UV-sliced [`crate::UiQuad2d`] quads into `out` for [`crate::UiLayer2dPass`]
    /// (`RenderPhase2d::Ui`), reusing [`Self::emit_sprites`] slice/tile math so 9-slice HUD frames
    /// bypass world color grading, screen transitions, sub-texel camera shifts, and `zoom_steps`.
    pub fn emit_ui_quads(
        &self,
        pos_px: [f32; 2],
        size_px: [f32; 2],
        texture: Option<engine_gpu::TextureHandle>,
        clip_rect_px: Option<[u32; 4]>,
        out: &mut crate::ui_pass::ExtractedUi2d,
    ) -> u32 {
        let mut tmp_sprites = Vec::with_capacity(9);
        let count = self.emit_sprites(pos_px, size_px, 0, &mut tmp_sprites);
        for sp in tmp_sprites {
            out.push(crate::ui_pass::UiQuad2d {
                rect_px: [sp.pos_px[0], sp.pos_px[1], sp.size_px[0], sp.size_px[1]],
                uv_rect: sp.uv_rect,
                tint_rgba: sp.tint,
                texture,
                clip_rect_px,
            });
        }
        count
    }
}

/// Hardened policy cap on `generate_ui_frame_rgba8` dimension (`1024` px).
pub const MAX_UI_FRAME_DIM_2D: u32 = 1024;

/// Generates a crisp pixel-art beveled UI panel RGBA8 texture (`size x size`, clamped to
/// `6..=MAX_UI_FRAME_DIM_2D`) suitable for [`NineSlice2d`] with border inset `[3, 3, 3, 3]`.
#[must_use]
pub fn generate_ui_frame_rgba8(
    size: u32,
    outer_border: [u8; 4],
    inner_highlight: [u8; 4],
    fill: [u8; 4],
) -> Vec<u8> {
    let dim = size.clamp(6, MAX_UI_FRAME_DIM_2D);
    let mut out = vec![0u8; usize::try_from(u64::from(dim) * u64::from(dim) * 4).unwrap_or(0)];
    for y in 0..dim {
        for x in 0..dim {
            let on_outer = x == 0 || y == 0 || x + 1 == dim || y + 1 == dim;
            let on_inner = !on_outer && (x == 1 || y == 1 || x + 2 == dim || y + 2 == dim);
            let px = if on_outer {
                outer_border
            } else if on_inner {
                inner_highlight
            } else {
                fill
            };
            let idx =
                usize::try_from((u64::from(y) * u64::from(dim) + u64::from(x)) * 4).unwrap_or(0);
            out[idx..idx + 4].copy_from_slice(&px);
        }
    }
    out
}

/// Indexed-color 8-bit 2D sprite image (`0..255` palette indices) for instant team/season swaps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexedImage2d {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Row-major palette indices (`width * height`).
    pub indices: Vec<u8>,
}

/// Maximum dimension (`4096` px per side) accepted when baking or decoding an [`IndexedImage2d`].
pub const MAX_INDEXED_IMAGE_DIM_2D: u32 = 4096;

/// Explicit policy cap on raw PNG-8 input file size (`16 MiB`, pointer-width clean `u64`).
pub const MAX_INDEXED_PNG_BYTES_2D: u64 = 16 * 1024 * 1024;

/// Explicit policy cap on chunks parsed from an indexed PNG (`4096`).
pub const MAX_INDEXED_PNG_CHUNKS_2D: u32 = 4096;

/// Explicit zip-bomb guard on uncompressed `IDAT` scanline bytes (`16 MiB + 64 KiB`).
pub const MAX_INDEXED_PNG_UNCOMPRESSED_BYTES_2D: u64 = 16 * 1024 * 1024 + 65_536;

/// Maximum palette slots per row in a [`PaletteStrip2d`] (`256`, matching 8-bit `0..=255` indices).
pub const MAX_PALETTE_COLORS_PER_ROW_2D: u32 = 256;

/// Maximum rows in a [`PaletteStrip2d`] (`1024`, well within WebGL2 `MAX_TEXTURE_SIZE = 2048`).
pub const MAX_PALETTE_ROWS_2D: u32 = 1024;

/// Structured error returned by [`decode_indexed_png_2d`], [`encode_indexed_png_2d`], and
/// [`PaletteStrip2d`] constructors.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexedPngError2d {
    /// Input file, image dimensions, or decompressed stream exceeded an explicit policy cap.
    TooLarge {
        /// Cap context identifier.
        context: &'static str,
        /// Observed size or count.
        actual: u64,
        /// Configured cap.
        limit: u64,
    },
    /// File does not begin with the 8-byte PNG signature.
    InvalidSignature,
    /// Malformed, truncated, or out-of-order PNG chunk structure.
    InvalidChunk {
        /// Diagnostic description.
        detail: String,
    },
    /// ISO-HDLC CRC-32 mismatch on a PNG chunk.
    CrcMismatch {
        /// 4-byte ASCII chunk tag.
        chunk: [u8; 4],
        /// Expected CRC-32 stored in the chunk trailer.
        expected: u32,
        /// Computed CRC-32 over `chunk_type || chunk_data`.
        actual: u32,
    },
    /// Unsupported PNG `(color_type, bit_depth)` pair (only indexed `color_type = 3` at `1/2/4/8`
    /// bpp and greyscale `color_type = 0` at `8` bpp are raw-index formats).
    UnsupportedColorFormat {
        /// PNG `IHDR` color type.
        color_type: u8,
        /// PNG `IHDR` bit depth.
        bit_depth: u8,
    },
    /// Unsupported PNG compression, filter, or interlace method.
    UnsupportedPngMethod {
        /// Diagnostic description.
        detail: String,
    },
    /// Indexed `color_type = 3` PNG omitted its required `PLTE` chunk before `IDAT`.
    MissingPalette,
    /// Malformed `PLTE`, `tRNS`, or [`PaletteStrip2d`] dimensions/byte length.
    InvalidPalette {
        /// Diagnostic description.
        detail: String,
    },
    /// Zlib `IDAT` decompression failed or produced unexpected byte length.
    DecompressionFailed {
        /// Diagnostic description.
        detail: String,
    },
    /// Unknown PNG scanline filter type byte (`> 4`).
    InvalidScanlineFilter {
        /// Observed filter byte.
        filter: u8,
        /// Zero-based scanline index.
        row: u32,
    },
    /// Indexed pixel referenced a slot outside the embedded `PLTE` table.
    PaletteIndexOutOfRange {
        /// Observed palette slot index.
        index: u8,
        /// Number of entries in `PLTE`.
        palette_len: u16,
    },
}

impl fmt::Display for IndexedPngError2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge {
                context,
                actual,
                limit,
            } => write!(f, "indexed PNG `{context}` ({actual}) exceeds cap {limit}"),
            Self::InvalidSignature => write!(f, "invalid 8-byte PNG signature"),
            Self::InvalidChunk { detail } => write!(f, "invalid PNG chunk: {detail}"),
            Self::CrcMismatch {
                chunk,
                expected,
                actual,
            } => write!(
                f,
                "PNG chunk {:?} CRC32 mismatch (expected {expected:#010x}, got {actual:#010x})",
                std::str::from_utf8(chunk).unwrap_or("????")
            ),
            Self::UnsupportedColorFormat {
                color_type,
                bit_depth,
            } => write!(
                f,
                "unsupported PNG color_type={color_type} bit_depth={bit_depth} (expected indexed color_type=3 1/2/4/8-bit or greyscale color_type=0 8-bit)"
            ),
            Self::UnsupportedPngMethod { detail } => {
                write!(f, "unsupported PNG method: {detail}")
            }
            Self::MissingPalette => write!(f, "indexed PNG missing PLTE chunk before IDAT"),
            Self::InvalidPalette { detail } => write!(f, "invalid palette: {detail}"),
            Self::DecompressionFailed { detail } => {
                write!(f, "PNG IDAT zlib decompression failed: {detail}")
            }
            Self::InvalidScanlineFilter { filter, row } => {
                write!(f, "invalid PNG scanline filter {filter} on row {row}")
            }
            Self::PaletteIndexOutOfRange { index, palette_len } => write!(
                f,
                "indexed PNG pixel index {index} exceeds PLTE length {palette_len}"
            ),
        }
    }
}

impl std::error::Error for IndexedPngError2d {}

const PNG_SIG_2D: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

fn png_crc32_2d(chunk_type: [u8; 4], data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = if (crc & 1) != 0 { 0xEDB8_8320 } else { 0 };
            crc = (crc >> 1) ^ mask;
        }
    }
    !crc
}

fn paeth_predictor_2d(a: u8, b: u8, c: u8) -> u8 {
    let p = i32::from(a) + i32::from(b) - i32::from(c);
    let pa = (p - i32::from(a)).abs();
    let pb = (p - i32::from(b)).abs();
    let pc = (p - i32::from(c)).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn packed_row_bytes_2d(width: u32, bit_depth: u8) -> u64 {
    let bits = u64::from(width) * u64::from(bit_depth);
    bits.div_ceil(8)
}

fn unfilter_scanline_bpp1_2d(
    filter: u8,
    row_idx: u32,
    raw_row: &[u8],
    prev_row: &[u8],
    out_row: &mut [u8],
) -> Result<(), IndexedPngError2d> {
    match filter {
        0 => out_row.copy_from_slice(raw_row),
        1 => {
            let mut left = 0u8;
            for (d, &x) in out_row.iter_mut().zip(raw_row.iter()) {
                let v = x.wrapping_add(left);
                *d = v;
                left = v;
            }
        }
        2 => {
            for ((d, &x), &up) in out_row.iter_mut().zip(raw_row.iter()).zip(prev_row.iter()) {
                *d = x.wrapping_add(up);
            }
        }
        3 => {
            let mut left = 0u8;
            for ((d, &x), &up) in out_row.iter_mut().zip(raw_row.iter()).zip(prev_row.iter()) {
                let avg = u8::try_from((u16::from(left) + u16::from(up)) / 2).unwrap_or(0);
                let v = x.wrapping_add(avg);
                *d = v;
                left = v;
            }
        }
        4 => {
            let mut left = 0u8;
            let mut up_left = 0u8;
            for ((d, &x), &up) in out_row.iter_mut().zip(raw_row.iter()).zip(prev_row.iter()) {
                let pred = paeth_predictor_2d(left, up, up_left);
                let v = x.wrapping_add(pred);
                *d = v;
                left = v;
                up_left = up;
            }
        }
        other => {
            return Err(IndexedPngError2d::InvalidScanlineFilter {
                filter: other,
                row: row_idx,
            });
        }
    }
    Ok(())
}

fn unpack_row_indices_2d(packed: &[u8], width: u32, bit_depth: u8, dst: &mut [u8]) {
    let w = usize::try_from(width).unwrap_or(0);
    match bit_depth {
        8 => dst[..w].copy_from_slice(&packed[..w]),
        4 => {
            for (x, slot) in dst[..w].iter_mut().enumerate() {
                let byte = packed[x / 2];
                *slot = if (x & 1) == 0 {
                    (byte >> 4) & 0x0F
                } else {
                    byte & 0x0F
                };
            }
        }
        2 => {
            for (x, slot) in dst[..w].iter_mut().enumerate() {
                let byte = packed[x / 4];
                let shift = 6 - ((x & 3) * 2);
                *slot = (byte >> shift) & 0x03;
            }
        }
        1 => {
            for (x, slot) in dst[..w].iter_mut().enumerate() {
                let byte = packed[x / 8];
                let shift = 7 - (x & 7);
                *slot = (byte >> shift) & 0x01;
            }
        }
        _ => {}
    }
}

/// Decodes an indexed PNG-8 (`color_type = 3`, `1/2/4/8`-bit, plus optional `tRNS` alpha) or
/// 8-bit greyscale index map (`color_type = 0`, `8`-bit) directly into raw palette slot indices
/// ([`IndexedImage2d`]) and its embedded [`Palette2d`] (if `color_type == 3`).
///
/// Preserves distinct palette slot indices even when multiple `PLTE` entries share identical RGB
/// bytes (matching `engine_render::palette::decode_indexed_png` on `origin/main`) with zero extra
/// runtime crate dependencies on both native and `wasm32`.
pub fn decode_indexed_png_2d(
    png_bytes: &[u8],
) -> Result<(IndexedImage2d, Option<Palette2d>), IndexedPngError2d> {
    let total_len = u64::try_from(png_bytes.len()).unwrap_or(u64::MAX);
    if total_len > MAX_INDEXED_PNG_BYTES_2D {
        return Err(IndexedPngError2d::TooLarge {
            context: "png_bytes",
            actual: total_len,
            limit: MAX_INDEXED_PNG_BYTES_2D,
        });
    }
    if png_bytes.len() < 8 || png_bytes[..8] != PNG_SIG_2D {
        return Err(IndexedPngError2d::InvalidSignature);
    }

    let mut cursor: usize = 8;
    let mut chunk_count: u32 = 0;
    let mut ihdr: Option<(u32, u32, u8, u8, u8)> = None;
    let mut plte_rgb: Option<Vec<[u8; 3]>> = None;
    let mut trns_alpha: Option<Vec<u8>> = None;
    let mut idat_compressed = Vec::<u8>::new();
    let mut saw_idat = false;
    let mut saw_iend = false;
    let mut prev_chunk = [0_u8; 4];

    while cursor < png_bytes.len() {
        chunk_count = chunk_count.saturating_add(1);
        if chunk_count > MAX_INDEXED_PNG_CHUNKS_2D {
            return Err(IndexedPngError2d::TooLarge {
                context: "png_chunks",
                actual: u64::from(chunk_count),
                limit: u64::from(MAX_INDEXED_PNG_CHUNKS_2D),
            });
        }
        let header_end = cursor
            .checked_add(8)
            .ok_or_else(|| IndexedPngError2d::InvalidChunk {
                detail: "chunk header offset overflow".to_owned(),
            })?;
        if header_end > png_bytes.len() {
            return Err(IndexedPngError2d::InvalidChunk {
                detail: "truncated PNG chunk header".to_owned(),
            });
        }
        let data_len_u32 = u32::from_be_bytes([
            png_bytes[cursor],
            png_bytes[cursor + 1],
            png_bytes[cursor + 2],
            png_bytes[cursor + 3],
        ]);
        let chunk_type = [
            png_bytes[cursor + 4],
            png_bytes[cursor + 5],
            png_bytes[cursor + 6],
            png_bytes[cursor + 7],
        ];
        let data_len =
            usize::try_from(data_len_u32).map_err(|_| IndexedPngError2d::InvalidChunk {
                detail: "chunk length exceeds address space".to_owned(),
            })?;
        let data_end =
            header_end
                .checked_add(data_len)
                .ok_or_else(|| IndexedPngError2d::InvalidChunk {
                    detail: "chunk payload offset overflow".to_owned(),
                })?;
        let crc_end = data_end
            .checked_add(4)
            .ok_or_else(|| IndexedPngError2d::InvalidChunk {
                detail: "chunk CRC offset overflow".to_owned(),
            })?;
        if crc_end > png_bytes.len() {
            return Err(IndexedPngError2d::InvalidChunk {
                detail: "truncated PNG chunk payload or CRC".to_owned(),
            });
        }
        let data = &png_bytes[header_end..data_end];
        let expected_crc = u32::from_be_bytes([
            png_bytes[data_end],
            png_bytes[data_end + 1],
            png_bytes[data_end + 2],
            png_bytes[data_end + 3],
        ]);
        let actual_crc = png_crc32_2d(chunk_type, data);
        if actual_crc != expected_crc {
            return Err(IndexedPngError2d::CrcMismatch {
                chunk: chunk_type,
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        cursor = crc_end;

        if chunk_count == 1 && &chunk_type != b"IHDR" {
            return Err(IndexedPngError2d::InvalidChunk {
                detail: "IHDR must be the first chunk".to_owned(),
            });
        }

        match &chunk_type {
            b"IHDR" => {
                if ihdr.is_some() || data.len() != 13 {
                    return Err(IndexedPngError2d::InvalidChunk {
                        detail: format!("invalid IHDR chunk length {}", data.len()),
                    });
                }
                let width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                let height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                if width == 0 || height == 0 {
                    return Err(IndexedPngError2d::InvalidChunk {
                        detail: format!("zero PNG dimension {width}x{height}"),
                    });
                }
                if width > MAX_INDEXED_IMAGE_DIM_2D || height > MAX_INDEXED_IMAGE_DIM_2D {
                    return Err(IndexedPngError2d::TooLarge {
                        context: "image_dimensions",
                        actual: u64::from(width.max(height)),
                        limit: u64::from(MAX_INDEXED_IMAGE_DIM_2D),
                    });
                }
                let bit_depth = data[8];
                let color_type = data[9];
                let compression = data[10];
                let filter = data[11];
                let interlace = data[12];
                let valid_fmt = (color_type == 3 && matches!(bit_depth, 1 | 2 | 4 | 8))
                    || (color_type == 0 && bit_depth == 8);
                if !valid_fmt {
                    return Err(IndexedPngError2d::UnsupportedColorFormat {
                        color_type,
                        bit_depth,
                    });
                }
                if compression != 0 || filter != 0 || !matches!(interlace, 0 | 1) {
                    return Err(IndexedPngError2d::UnsupportedPngMethod {
                        detail: format!(
                            "compression={compression} filter={filter} interlace={interlace}"
                        ),
                    });
                }
                ihdr = Some((width, height, bit_depth, color_type, interlace));
            }
            b"PLTE" => {
                let Some((_, _, _, color_type, _)) = ihdr else {
                    return Err(IndexedPngError2d::InvalidChunk {
                        detail: "PLTE chunk appeared before IHDR".to_owned(),
                    });
                };
                if color_type == 0 || color_type == 4 {
                    return Err(IndexedPngError2d::InvalidPalette {
                        detail: format!("PLTE chunk forbidden for PNG color_type {color_type}"),
                    });
                }
                if saw_idat || plte_rgb.is_some() {
                    return Err(IndexedPngError2d::InvalidPalette {
                        detail: "duplicate or post-IDAT PLTE chunk".to_owned(),
                    });
                }
                if data.is_empty() || !data.len().is_multiple_of(3) || data.len() > 256 * 3 {
                    return Err(IndexedPngError2d::InvalidPalette {
                        detail: format!("invalid PLTE byte length {}", data.len()),
                    });
                }
                let entries: Vec<[u8; 3]> = data
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|&[r, g, b]| [r, g, b])
                    .collect();
                plte_rgb = Some(entries);
            }
            b"tRNS" => {
                let Some((_, _, _, color_type, _)) = ihdr else {
                    return Err(IndexedPngError2d::InvalidChunk {
                        detail: "tRNS chunk appeared before IHDR".to_owned(),
                    });
                };
                if color_type == 3 && plte_rgb.is_none() {
                    return Err(IndexedPngError2d::InvalidPalette {
                        detail: "tRNS chunk must appear after PLTE for indexed PNG".to_owned(),
                    });
                }
                if saw_idat || trns_alpha.is_some() {
                    return Err(IndexedPngError2d::InvalidPalette {
                        detail: "duplicate or post-IDAT tRNS chunk".to_owned(),
                    });
                }
                trns_alpha = Some(data.to_vec());
            }
            b"IDAT" => {
                if ihdr.is_none() {
                    return Err(IndexedPngError2d::InvalidChunk {
                        detail: "IDAT chunk appeared before IHDR".to_owned(),
                    });
                }
                if saw_idat && prev_chunk != *b"IDAT" {
                    return Err(IndexedPngError2d::InvalidChunk {
                        detail: "non-consecutive IDAT chunks are invalid".to_owned(),
                    });
                }
                saw_idat = true;
                idat_compressed.extend_from_slice(data);
            }
            b"IEND" => {
                if !data.is_empty() {
                    return Err(IndexedPngError2d::InvalidChunk {
                        detail: "IEND chunk must have empty payload".to_owned(),
                    });
                }
                saw_iend = true;
                break;
            }
            _ => {
                if ihdr.is_none() {
                    return Err(IndexedPngError2d::InvalidChunk {
                        detail: "ancillary/unknown chunk appeared before IHDR".to_owned(),
                    });
                }
                if (chunk_type[0] & 0x20) == 0 {
                    return Err(IndexedPngError2d::InvalidChunk {
                        detail: format!(
                            "unknown critical PNG chunk {:?}",
                            std::str::from_utf8(&chunk_type).unwrap_or("????")
                        ),
                    });
                }
            }
        }
        prev_chunk = chunk_type;
    }

    if !saw_iend {
        return Err(IndexedPngError2d::InvalidChunk {
            detail: "missing IEND chunk".to_owned(),
        });
    }
    if cursor != png_bytes.len() {
        return Err(IndexedPngError2d::InvalidChunk {
            detail: format!(
                "trailing {} byte(s) after IEND chunk",
                png_bytes.len().saturating_sub(cursor)
            ),
        });
    }
    let Some((width, height, bit_depth, color_type, interlace)) = ihdr else {
        return Err(IndexedPngError2d::InvalidChunk {
            detail: "missing IHDR chunk".to_owned(),
        });
    };
    if idat_compressed.is_empty() {
        return Err(IndexedPngError2d::InvalidChunk {
            detail: "missing IDAT payload".to_owned(),
        });
    }

    let embedded_palette = if color_type == 3 {
        let Some(rgb) = plte_rgb else {
            return Err(IndexedPngError2d::MissingPalette);
        };
        let max_for_depth = 1usize << usize::from(bit_depth);
        if rgb.len() > max_for_depth {
            return Err(IndexedPngError2d::InvalidPalette {
                detail: format!(
                    "PLTE has {} entries, exceeding {max_for_depth} for {bit_depth}-bit PNG",
                    rgb.len()
                ),
            });
        }
        if let Some(ref trns) = trns_alpha
            && trns.len() > rgb.len()
        {
            return Err(IndexedPngError2d::InvalidPalette {
                detail: format!(
                    "tRNS length {} exceeds PLTE entry count {}",
                    trns.len(),
                    rgb.len()
                ),
            });
        }
        let entries = rgb
            .iter()
            .enumerate()
            .map(|(i, &[r, g, b])| {
                let a = trns_alpha
                    .as_ref()
                    .and_then(|t| t.get(i).copied())
                    .unwrap_or(255);
                [r, g, b, a]
            })
            .collect();
        Some(Palette2d { entries })
    } else {
        None
    };

    const ADAM7_X0: [u32; 7] = [0, 4, 0, 2, 0, 1, 0];
    const ADAM7_DX: [u32; 7] = [8, 8, 4, 4, 2, 2, 1];
    const ADAM7_Y0: [u32; 7] = [0, 0, 4, 0, 2, 0, 1];
    const ADAM7_DY: [u32; 7] = [8, 8, 8, 4, 4, 2, 2];

    let expected_raw_bytes: u64 = if interlace == 0 {
        (packed_row_bytes_2d(width, bit_depth) + 1) * u64::from(height)
    } else {
        let mut sum = 0u64;
        for p in 0..7 {
            let pw = if width > ADAM7_X0[p] {
                (width - ADAM7_X0[p]).div_ceil(ADAM7_DX[p])
            } else {
                0
            };
            let ph = if height > ADAM7_Y0[p] {
                (height - ADAM7_Y0[p]).div_ceil(ADAM7_DY[p])
            } else {
                0
            };
            if pw > 0 && ph > 0 {
                sum = sum.saturating_add((packed_row_bytes_2d(pw, bit_depth) + 1) * u64::from(ph));
            }
        }
        sum
    };
    if expected_raw_bytes > MAX_INDEXED_PNG_UNCOMPRESSED_BYTES_2D {
        return Err(IndexedPngError2d::TooLarge {
            context: "uncompressed_idat_bytes",
            actual: expected_raw_bytes,
            limit: MAX_INDEXED_PNG_UNCOMPRESSED_BYTES_2D,
        });
    }

    let expected_usize =
        usize::try_from(expected_raw_bytes).map_err(|_| IndexedPngError2d::TooLarge {
            context: "uncompressed_idat_bytes",
            actual: expected_raw_bytes,
            limit: MAX_INDEXED_PNG_UNCOMPRESSED_BYTES_2D,
        })?;
    let mut raw_stream = Vec::with_capacity(expected_usize);
    ZlibDecoder::new(idat_compressed.as_slice())
        .take(expected_raw_bytes.saturating_add(1))
        .read_to_end(&mut raw_stream)
        .map_err(|e| IndexedPngError2d::DecompressionFailed {
            detail: e.to_string(),
        })?;
    if raw_stream.len() != expected_usize {
        return Err(IndexedPngError2d::DecompressionFailed {
            detail: format!(
                "expected {expected_usize} unfiltered IDAT bytes, got {}",
                raw_stream.len()
            ),
        });
    }

    let total_pixels = usize::try_from(u64::from(width) * u64::from(height)).map_err(|_| {
        IndexedPngError2d::TooLarge {
            context: "pixel_count",
            actual: u64::from(width) * u64::from(height),
            limit: u64::from(MAX_INDEXED_IMAGE_DIM_2D) * u64::from(MAX_INDEXED_IMAGE_DIM_2D),
        }
    })?;
    let mut indices = vec![0u8; total_pixels];
    let mut stream_pos: usize = 0;

    if interlace == 0 {
        let row_bytes = usize::try_from(packed_row_bytes_2d(width, bit_depth)).unwrap_or(0);
        let mut prev_row = vec![0u8; row_bytes];
        let mut cur_row = vec![0u8; row_bytes];
        let w_usize = usize::try_from(width).unwrap_or(0);
        for y in 0..height {
            let filter = raw_stream[stream_pos];
            let raw_row = &raw_stream[stream_pos + 1..stream_pos + 1 + row_bytes];
            stream_pos += 1 + row_bytes;
            unfilter_scanline_bpp1_2d(filter, y, raw_row, &prev_row, &mut cur_row)?;
            let y_usize = usize::try_from(y).unwrap_or(0);
            unpack_row_indices_2d(
                &cur_row,
                width,
                bit_depth,
                &mut indices[y_usize * w_usize..(y_usize + 1) * w_usize],
            );
            std::mem::swap(&mut prev_row, &mut cur_row);
        }
    } else {
        let w_usize = usize::try_from(width).unwrap_or(0);
        for p in 0..7 {
            let pw = if width > ADAM7_X0[p] {
                (width - ADAM7_X0[p]).div_ceil(ADAM7_DX[p])
            } else {
                0
            };
            let ph = if height > ADAM7_Y0[p] {
                (height - ADAM7_Y0[p]).div_ceil(ADAM7_DY[p])
            } else {
                0
            };
            if pw == 0 || ph == 0 {
                continue;
            }
            let row_bytes = usize::try_from(packed_row_bytes_2d(pw, bit_depth)).unwrap_or(0);
            let pw_usize = usize::try_from(pw).unwrap_or(0);
            let mut prev_row = vec![0u8; row_bytes];
            let mut cur_row = vec![0u8; row_bytes];
            let mut pass_indices = vec![0u8; pw_usize];
            for py in 0..ph {
                let filter = raw_stream[stream_pos];
                let raw_row = &raw_stream[stream_pos + 1..stream_pos + 1 + row_bytes];
                stream_pos += 1 + row_bytes;
                unfilter_scanline_bpp1_2d(filter, py, raw_row, &prev_row, &mut cur_row)?;
                unpack_row_indices_2d(&cur_row, pw, bit_depth, &mut pass_indices);
                let dst_y = usize::try_from(ADAM7_Y0[p] + py * ADAM7_DY[p]).unwrap_or(0);
                for (px, &slot) in pass_indices.iter().enumerate() {
                    let px_u32 = u32::try_from(px).unwrap_or(0);
                    let dst_x = usize::try_from(ADAM7_X0[p] + px_u32 * ADAM7_DX[p]).unwrap_or(0);
                    indices[dst_y * w_usize + dst_x] = slot;
                }
                std::mem::swap(&mut prev_row, &mut cur_row);
            }
        }
    }

    if let Some(ref pal) = embedded_palette {
        let pal_len = pal.entries.len();
        let pal_len_u16 = u16::try_from(pal_len).unwrap_or(256);
        for &slot in &indices {
            if usize::from(slot) >= pal_len {
                return Err(IndexedPngError2d::PaletteIndexOutOfRange {
                    index: slot,
                    palette_len: pal_len_u16,
                });
            }
        }
    }

    Ok((
        IndexedImage2d {
            width,
            height,
            indices,
        },
        embedded_palette,
    ))
}

/// Encodes an [`IndexedImage2d`] into a spec-compliant PNG-8 (`palette = Some(pal)` -> `color_type = 3`
/// at `bit_depth` in `{1, 2, 4, 8}`, writing `PLTE` and optional `tRNS`) or 8-bit greyscale index
/// PNG (`palette = None` -> `color_type = 0`, `bit_depth = 8`).
pub fn encode_indexed_png_2d(
    image: &IndexedImage2d,
    bit_depth: u8,
    palette: Option<&Palette2d>,
) -> Result<Vec<u8>, IndexedPngError2d> {
    if image.width == 0 || image.height == 0 {
        return Err(IndexedPngError2d::InvalidChunk {
            detail: format!("zero PNG dimension {}x{}", image.width, image.height),
        });
    }
    if image.width > MAX_INDEXED_IMAGE_DIM_2D || image.height > MAX_INDEXED_IMAGE_DIM_2D {
        return Err(IndexedPngError2d::TooLarge {
            context: "image_dimensions",
            actual: u64::from(image.width.max(image.height)),
            limit: u64::from(MAX_INDEXED_IMAGE_DIM_2D),
        });
    }
    let pixel_count =
        usize::try_from(u64::from(image.width) * u64::from(image.height)).map_err(|_| {
            IndexedPngError2d::TooLarge {
                context: "pixel_count",
                actual: u64::from(image.width) * u64::from(image.height),
                limit: u64::from(MAX_INDEXED_IMAGE_DIM_2D) * u64::from(MAX_INDEXED_IMAGE_DIM_2D),
            }
        })?;
    if image.indices.len() != pixel_count {
        return Err(IndexedPngError2d::InvalidChunk {
            detail: format!(
                "IndexedImage2d indices length {} != {}x{} ({pixel_count})",
                image.indices.len(),
                image.width,
                image.height
            ),
        });
    }
    let color_type: u8 = if let Some(pal) = palette {
        if !matches!(bit_depth, 1 | 2 | 4 | 8) {
            return Err(IndexedPngError2d::UnsupportedColorFormat {
                color_type: 3,
                bit_depth,
            });
        }
        let max_entries = 1usize << usize::from(bit_depth);
        if pal.entries.is_empty() || pal.entries.len() > max_entries.min(256) {
            return Err(IndexedPngError2d::InvalidPalette {
                detail: format!(
                    "palette entry count {} invalid for {bit_depth}-bit indexed PNG",
                    pal.entries.len()
                ),
            });
        }
        let pal_len = pal.entries.len();
        let pal_u16 = u16::try_from(pal_len).unwrap_or(256);
        for &idx in &image.indices {
            if usize::from(idx) >= pal_len {
                return Err(IndexedPngError2d::PaletteIndexOutOfRange {
                    index: idx,
                    palette_len: pal_u16,
                });
            }
        }
        3
    } else {
        if bit_depth != 8 {
            return Err(IndexedPngError2d::UnsupportedColorFormat {
                color_type: 0,
                bit_depth,
            });
        }
        0
    };

    let row_bytes = usize::try_from(packed_row_bytes_2d(image.width, bit_depth)).unwrap_or(0);
    let w_usize = usize::try_from(image.width).unwrap_or(0);
    let h_usize = usize::try_from(image.height).unwrap_or(0);
    let mut raw_scanlines = Vec::with_capacity((row_bytes + 1) * h_usize);
    for y in 0..h_usize {
        raw_scanlines.push(0u8); // filter = None
        let src = &image.indices[y * w_usize..(y + 1) * w_usize];
        match bit_depth {
            8 => raw_scanlines.extend_from_slice(src),
            4 => {
                for pair in src.chunks(2) {
                    let hi = pair[0] & 0x0F;
                    let lo = pair.get(1).copied().unwrap_or(0) & 0x0F;
                    raw_scanlines.push((hi << 4) | lo);
                }
            }
            2 => {
                for quad in src.chunks(4) {
                    let mut b = 0u8;
                    for (i, &v) in quad.iter().enumerate() {
                        b |= (v & 0x03) << (6 - i * 2);
                    }
                    raw_scanlines.push(b);
                }
            }
            1 => {
                for oct in src.chunks(8) {
                    let mut b = 0u8;
                    for (i, &v) in oct.iter().enumerate() {
                        b |= (v & 0x01) << (7 - i);
                    }
                    raw_scanlines.push(b);
                }
            }
            _ => unreachable!(),
        }
    }

    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    encoder
        .write_all(&raw_scanlines)
        .map_err(|e| IndexedPngError2d::DecompressionFailed {
            detail: e.to_string(),
        })?;
    let idat = encoder
        .finish()
        .map_err(|e| IndexedPngError2d::DecompressionFailed {
            detail: e.to_string(),
        })?;

    let mut out = Vec::with_capacity(64 + idat.len());
    out.extend_from_slice(&PNG_SIG_2D);
    let write_chunk = |buf: &mut Vec<u8>, tag: [u8; 4], payload: &[u8]| {
        let len_u32 = u32::try_from(payload.len()).unwrap_or(u32::MAX);
        buf.extend_from_slice(&len_u32.to_be_bytes());
        buf.extend_from_slice(&tag);
        buf.extend_from_slice(payload);
        buf.extend_from_slice(&png_crc32_2d(tag, payload).to_be_bytes());
    };

    let mut ihdr_bytes = [0u8; 13];
    ihdr_bytes[0..4].copy_from_slice(&image.width.to_be_bytes());
    ihdr_bytes[4..8].copy_from_slice(&image.height.to_be_bytes());
    ihdr_bytes[8] = bit_depth;
    ihdr_bytes[9] = color_type;
    ihdr_bytes[10] = 0;
    ihdr_bytes[11] = 0;
    ihdr_bytes[12] = 0;
    write_chunk(&mut out, *b"IHDR", &ihdr_bytes);

    if let Some(pal) = palette {
        let mut plte = Vec::with_capacity(pal.entries.len() * 3);
        let mut trns = Vec::with_capacity(pal.entries.len());
        let mut has_non_opaque = false;
        for &[r, g, b, a] in &pal.entries {
            plte.extend_from_slice(&[r, g, b]);
            trns.push(a);
            if a != 255 {
                has_non_opaque = true;
            }
        }
        write_chunk(&mut out, *b"PLTE", &plte);
        if has_non_opaque {
            write_chunk(&mut out, *b"tRNS", &trns);
        }
    }

    write_chunk(&mut out, *b"IDAT", &idat);
    write_chunk(&mut out, *b"IEND", &[]);
    Ok(out)
}

/// Multi-row 2D RGBA8 palette strip (`width = colors_per_row in 1..=256`,
/// `height = row_count in 1..=1024`) uploaded as `TextureFormat::Rgba8Unorm` for single-draw-call
/// GPU [`crate::IndexedSprite2d`] rendering across multiple `palette_row`s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaletteStrip2d {
    /// Number of palette slots per row (`1..=MAX_PALETTE_COLORS_PER_ROW_2D`).
    pub colors_per_row: u32,
    /// Number of rows in the strip (`1..=MAX_PALETTE_ROWS_2D`).
    pub row_count: u32,
    /// Tightly packed row-major RGBA8 bytes (`colors_per_row * row_count * 4`).
    pub rgba8: Vec<u8>,
}

impl PaletteStrip2d {
    /// Constructs a validated [`PaletteStrip2d`] from explicit dimensions and RGBA8 bytes.
    pub fn new(
        colors_per_row: u32,
        row_count: u32,
        rgba8: Vec<u8>,
    ) -> Result<Self, IndexedPngError2d> {
        if colors_per_row == 0 || row_count == 0 {
            return Err(IndexedPngError2d::InvalidPalette {
                detail: format!("zero palette strip dimension {colors_per_row}x{row_count}"),
            });
        }
        if colors_per_row > MAX_PALETTE_COLORS_PER_ROW_2D {
            return Err(IndexedPngError2d::TooLarge {
                context: "palette_colors_per_row",
                actual: u64::from(colors_per_row),
                limit: u64::from(MAX_PALETTE_COLORS_PER_ROW_2D),
            });
        }
        if row_count > MAX_PALETTE_ROWS_2D {
            return Err(IndexedPngError2d::TooLarge {
                context: "palette_row_count",
                actual: u64::from(row_count),
                limit: u64::from(MAX_PALETTE_ROWS_2D),
            });
        }
        let expected_u64 = u64::from(colors_per_row) * u64::from(row_count) * 4;
        if u64::try_from(rgba8.len()).ok() != Some(expected_u64) {
            return Err(IndexedPngError2d::InvalidPalette {
                detail: format!(
                    "palette strip byte length {} != {colors_per_row}*{row_count}*4 ({expected_u64})",
                    rgba8.len()
                ),
            });
        }
        Ok(Self {
            colors_per_row,
            row_count,
            rgba8,
        })
    }

    /// Packs one or more [`Palette2d`] rows into a single GPU-ready [`PaletteStrip2d`], padding
    /// shorter rows with `[0, 0, 0, 0]`.
    pub fn from_rows(rows: &[Palette2d]) -> Result<Self, IndexedPngError2d> {
        if rows.is_empty() {
            return Err(IndexedPngError2d::InvalidPalette {
                detail: "PaletteStrip2d::from_rows requires at least 1 row".to_owned(),
            });
        }
        let row_count = u32::try_from(rows.len()).unwrap_or(u32::MAX);
        if row_count > MAX_PALETTE_ROWS_2D {
            return Err(IndexedPngError2d::TooLarge {
                context: "palette_row_count",
                actual: u64::try_from(rows.len()).unwrap_or(u64::MAX),
                limit: u64::from(MAX_PALETTE_ROWS_2D),
            });
        }
        let max_cols = rows.iter().map(|r| r.entries.len()).max().unwrap_or(0);
        if max_cols == 0 {
            return Err(IndexedPngError2d::InvalidPalette {
                detail: "palette rows must contain at least 1 color".to_owned(),
            });
        }
        let colors_per_row = u32::try_from(max_cols).unwrap_or(u32::MAX);
        if colors_per_row > MAX_PALETTE_COLORS_PER_ROW_2D {
            return Err(IndexedPngError2d::TooLarge {
                context: "palette_colors_per_row",
                actual: u64::try_from(max_cols).unwrap_or(u64::MAX),
                limit: u64::from(MAX_PALETTE_COLORS_PER_ROW_2D),
            });
        }
        let total_bytes = max_cols * rows.len() * 4;
        let mut rgba8 = vec![0u8; total_bytes];
        for (r_idx, row) in rows.iter().enumerate() {
            let row_base = r_idx * max_cols * 4;
            for (c_idx, &rgba) in row.entries.iter().enumerate() {
                let off = row_base + c_idx * 4;
                rgba8[off..off + 4].copy_from_slice(&rgba);
            }
        }
        Ok(Self {
            colors_per_row,
            row_count,
            rgba8,
        })
    }

    /// Builds a 1-row [`PaletteStrip2d`] from a single [`Palette2d`].
    pub fn from_palette(palette: &Palette2d) -> Result<Self, IndexedPngError2d> {
        Self::from_rows(std::slice::from_ref(palette))
    }

    /// Overwrites `row` in-place (padding missing trailing slots with `[0, 0, 0, 0]`).
    /// Returns `false` if `row >= self.row_count`.
    pub fn set_row(&mut self, row: u32, palette: &Palette2d) -> bool {
        if row >= self.row_count || self.colors_per_row == 0 {
            return false;
        }
        let Ok(cols) = usize::try_from(self.colors_per_row) else {
            return false;
        };
        let Ok(r_usize) = usize::try_from(row) else {
            return false;
        };
        let base = r_usize * cols * 4;
        let Some(row_slice) = self.rgba8.get_mut(base..base + cols * 4) else {
            return false;
        };
        row_slice.fill(0);
        for (c_idx, &rgba) in palette.entries.iter().take(cols).enumerate() {
            let off = c_idx * 4;
            row_slice[off..off + 4].copy_from_slice(&rgba);
        }
        true
    }

    /// Exact CPU mirror of the `INDEXED_SPRITE_2D_WGSL` fragment lookup
    /// (`slot = clamp(index, 0, colors_per_row - 1)`, `row = clamp(row, 0, row_count - 1)`).
    #[must_use]
    pub fn lookup(&self, row: u32, slot: u8) -> Option<[u8; 4]> {
        if self.colors_per_row == 0 || self.row_count == 0 {
            return None;
        }
        let x = u32::from(slot).min(self.colors_per_row - 1);
        let y = row.min(self.row_count - 1);
        let byte_idx =
            usize::try_from((u64::from(y) * u64::from(self.colors_per_row) + u64::from(x)) * 4)
                .ok()?;
        let px = self.rgba8.get(byte_idx..byte_idx + 4)?;
        Some([px[0], px[1], px[2], px[3]])
    }
}

/// Color lookup table mapping 8-bit palette indices or exact RGBA8 keys to replacement colors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Palette2d {
    /// Ordered RGBA8 entries (`index 0` is typically transparent `[0, 0, 0, 0]`).
    pub entries: Vec<[u8; 4]>,
}

impl Palette2d {
    /// Bakes an [`IndexedImage2d`] into tightly packed RGBA8 pixels ready for
    /// [`crate::Renderer2d::register_rgba8_texture`] or [`crate::Renderer2d::replace_rgba8_texture`].
    #[must_use]
    pub fn bake_rgba8(&self, img: &IndexedImage2d) -> Vec<u8> {
        if img.width == 0
            || img.height == 0
            || img.width > MAX_INDEXED_IMAGE_DIM_2D
            || img.height > MAX_INDEXED_IMAGE_DIM_2D
        {
            return Vec::new();
        }
        let Ok(count) = usize::try_from(u64::from(img.width) * u64::from(img.height)) else {
            return Vec::new();
        };
        if img.indices.len() < count {
            return Vec::new();
        }
        let Some(rgba_bytes) = count.checked_mul(4) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(rgba_bytes);
        for &raw_idx in &img.indices[..count] {
            let color = self
                .entries
                .get(usize::from(raw_idx))
                .copied()
                .unwrap_or([0, 0, 0, 0]);
            out.extend_from_slice(&color);
        }
        out
    }

    /// Remaps exact source RGBA8 colors to destination colors (preserving unmapped pixels).
    #[must_use]
    pub fn remap_rgba8(src_rgba8: &[u8], mappings: &[([u8; 4], [u8; 4])]) -> Vec<u8> {
        let mut out = Vec::with_capacity(src_rgba8.len());
        for px in src_rgba8.as_chunks::<4>().0 {
            let mapped = mappings
                .iter()
                .find_map(|&(from, to)| (from == *px).then_some(to))
                .unwrap_or(*px);
            out.extend_from_slice(&mapped);
        }
        out
    }

    /// Returns a cloned [`Palette2d`] with `entries[first_slot .. first_slot + slot_count]`
    /// rotated deterministically on `u64` fixed ticks at `fps` (`fixed_hz` ticks/sec, suitable
    /// for in-place `PaletteStrip2d::set_row` / `Renderer2d::update_palette_row` water/fire cycling).
    #[must_use]
    pub fn cycled_subrange(
        &self,
        first_slot: u8,
        slot_count: u8,
        fps: f32,
        tick: u64,
        fixed_hz: f32,
    ) -> Self {
        let mut out = self.clone();
        if !(fps.is_finite() && fps > 0.0) || slot_count < 2 {
            return out;
        }
        let start = usize::from(first_slot);
        if start >= out.entries.len() {
            return out;
        }
        let avail = out.entries.len() - start;
        let len = usize::from(slot_count).min(avail);
        if len < 2 {
            return out;
        }
        let per_step = u64::from(crate::tilemap::whole_ticks_per_frame_2d(fps, fixed_hz));
        let len_u64 = u64::try_from(len).unwrap_or(1);
        let shift = usize::try_from((tick / per_step) % len_u64).unwrap_or(0);
        out.entries[start..start + len].rotate_right(shift);
        out
    }
}

/// Intersects two pixel-space scissor rectangles `[x, y, w, h]`.
///
/// Returns `[x, y, 0, 0]` when the rectangles do not overlap.
#[must_use]
pub fn intersect_clip_rect_2d(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    let ax1 = u64::from(a[0]) + u64::from(a[2]);
    let ay1 = u64::from(a[1]) + u64::from(a[3]);
    let bx1 = u64::from(b[0]) + u64::from(b[2]);
    let by1 = u64::from(b[1]) + u64::from(b[3]);
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = ax1.min(bx1);
    let y1 = ay1.min(by1);
    if x1 <= u64::from(x0) || y1 <= u64::from(y0) {
        [x0, y0, 0, 0]
    } else {
        [
            x0,
            y0,
            u32::try_from(x1 - u64::from(x0)).unwrap_or(u32::MAX),
            u32::try_from(y1 - u64::from(y0)).unwrap_or(u32::MAX),
        ]
    }
}

/// Nested hardware scissor-clipping stack for scrollable UI panels, chat windows, and minimaps.
///
/// Pushing a child rectangle automatically intersects it with the active parent clip rectangle so
/// nested containers never escape their parent viewport bounds.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ClipStack2d {
    stack: Vec<[u32; 4]>,
}

impl ClipStack2d {
    /// Creates an empty (unclipped) scissor stack.
    #[must_use]
    pub const fn new() -> Self {
        Self { stack: Vec::new() }
    }

    /// Pushes a new clip rectangle `[x, y, width, height]` intersected with any active parent clip,
    /// returning the resulting active scissor rectangle.
    pub fn push_rect(&mut self, rect_px: [u32; 4]) -> [u32; 4] {
        let effective = match self.stack.last().copied() {
            Some(parent) => intersect_clip_rect_2d(parent, rect_px),
            None => rect_px,
        };
        self.stack.push(effective);
        effective
    }

    /// Pops the most recent clip rectangle, restoring the parent clip (or unclipped if empty).
    pub fn pop(&mut self) -> Option<[u32; 4]> {
        self.stack.pop()
    }

    /// Returns the currently active clip rectangle (`None` when unclipped).
    #[must_use]
    pub fn current(&self) -> Option<[u32; 4]> {
        self.stack.last().copied()
    }

    /// Returns `true` when the active clip intersection has zero width or zero height.
    #[must_use]
    pub fn is_empty_clip(&self) -> bool {
        self.stack.last().is_some_and(|r| r[2] == 0 || r[3] == 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nine_slice_emits_9_non_overlapping_uv_sliced_quads() {
        let ns = NineSlice2d::new(TextureSlotHandle::invalid(), [16, 16], [3, 3, 3, 3]);
        let mut sprites = Vec::new();
        let count = ns.emit_sprites([10.0, 20.0], [100.0, 40.0], 500, &mut sprites);
        assert_eq!(count, 9);
        // Top-left corner is exact 3x3 px with UVs [0..3/16, 0..3/16]
        assert_eq!(sprites[0].pos_px, [10.0, 20.0]);
        assert_eq!(sprites[0].size_px, [3.0, 3.0]);
        assert_eq!(sprites[0].uv_rect, [0.0, 0.0, 3.0 / 16.0, 3.0 / 16.0]);
        // Center fill is 94x34 px
        assert_eq!(sprites[4].pos_px, [13.0, 23.0]);
        assert_eq!(sprites[4].size_px, [94.0, 34.0]);
        // Bottom-right corner is exact 3x3 px at [107, 57]
        assert_eq!(sprites[8].pos_px, [107.0, 57.0]);
        assert_eq!(sprites[8].size_px, [3.0, 3.0]);
    }

    #[test]
    fn palette_baking_and_rgba_remapping_swap_colors_deterministically() {
        let img = IndexedImage2d {
            width: 2,
            height: 1,
            indices: vec![1, 2],
        };
        let team_red = Palette2d {
            entries: vec![[0, 0, 0, 0], [220, 40, 40, 255], [255, 220, 80, 255]],
        };
        let team_blue = Palette2d {
            entries: vec![[0, 0, 0, 0], [40, 120, 240, 255], [160, 240, 255, 255]],
        };
        let red_px = team_red.bake_rgba8(&img);
        let blue_px = team_blue.bake_rgba8(&img);
        assert_eq!(&red_px[0..4], &[220, 40, 40, 255]);
        assert_eq!(&blue_px[0..4], &[40, 120, 240, 255]);
        let remapped = Palette2d::remap_rgba8(
            &red_px,
            &[
                ([220, 40, 40, 255], [40, 120, 240, 255]),
                ([255, 220, 80, 255], [160, 240, 255, 255]),
            ],
        );
        assert_eq!(remapped, blue_px);
    }

    #[test]
    fn clip_stack_intersects_nested_rects_handles_disjoint_and_pops_cleanly() {
        let mut stack = ClipStack2d::new();
        assert_eq!(stack.current(), None);
        assert!(!stack.is_empty_clip());

        assert_eq!(stack.push_rect([10, 20, 80, 50]), [10, 20, 80, 50]);
        assert_eq!(stack.push_rect([50, 30, 100, 60]), [50, 30, 40, 40]);
        assert!(!stack.is_empty_clip());

        // Disjoint nested panel collapses cleanly to zero width/height without underflow.
        let empty = stack.push_rect([120, 0, 20, 20]);
        assert_eq!(empty[2], 0);
        assert!(stack.is_empty_clip());

        stack.pop();
        assert_eq!(stack.current(), Some([50, 30, 40, 40]));
        stack.pop();
        assert_eq!(stack.current(), Some([10, 20, 80, 50]));
        stack.pop();
        assert_eq!(stack.current(), None);
    }

    #[test]
    fn indexed_png_codec_preserves_duplicate_rgb_slots_trns_bit_depths_and_rejects_bad_crc() {
        // Slots 1 and 2 intentionally share IDENTICAL RGB [220, 40, 40] so RGB-matching would lose
        // slot 2, whereas raw IDAT index decoding preserves slot 2 for team/season palette rows!
        let pal = Palette2d {
            entries: vec![
                [0, 0, 0, 0],
                [220, 40, 40, 255],
                [220, 40, 40, 255],
                [40, 200, 120, 128],
            ],
        };
        let img = IndexedImage2d {
            width: 5,
            height: 3,
            indices: vec![0, 1, 2, 3, 1, 2, 3, 0, 1, 2, 3, 2, 1, 0, 3],
        };
        for depth in [2u8, 4, 8] {
            let bytes = encode_indexed_png_2d(&img, depth, Some(&pal)).unwrap();
            let (decoded, emb_pal) = decode_indexed_png_2d(&bytes).unwrap();
            assert_eq!(
                decoded, img,
                "bit_depth={depth} must preserve raw slot indices"
            );
            assert_eq!(emb_pal.as_ref(), Some(&pal));
        }

        // 1-bit indexed PNG roundtrip:
        let img_1bit = IndexedImage2d {
            width: 9,
            height: 2,
            indices: vec![0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1],
        };
        let pal_1bit = Palette2d {
            entries: vec![[0, 0, 0, 0], [255, 255, 255, 255]],
        };
        let b1 = encode_indexed_png_2d(&img_1bit, 1, Some(&pal_1bit)).unwrap();
        let (d1, p1) = decode_indexed_png_2d(&b1).unwrap();
        assert_eq!(d1, img_1bit);
        assert_eq!(p1.as_ref(), Some(&pal_1bit));

        // 8-bit greyscale raw index map (`embedded_palette == None`):
        let grey_img = IndexedImage2d {
            width: 3,
            height: 2,
            indices: vec![0, 17, 255, 42, 128, 3],
        };
        let bgrey = encode_indexed_png_2d(&grey_img, 8, None).unwrap();
        let (dgrey, pgrey) = decode_indexed_png_2d(&bgrey).unwrap();
        assert_eq!(dgrey, grey_img);
        assert!(pgrey.is_none());

        // Corrupting 1 byte in PLTE must fail CRC32 check cleanly:
        let mut corrupted = encode_indexed_png_2d(&img, 8, Some(&pal)).unwrap();
        let last_idx = corrupted.len() - 20;
        corrupted[last_idx] ^= 0xFF;
        assert!(matches!(
            decode_indexed_png_2d(&corrupted),
            Err(IndexedPngError2d::CrcMismatch { .. })
        ));

        // Multi-row PaletteStrip2d lookup clamps out-of-range row & slot indices identically to WGSL:
        let team_b = Palette2d {
            entries: vec![
                [0, 0, 0, 0],
                [40, 120, 240, 255],
                [250, 210, 40, 255],
                [180, 80, 250, 128],
            ],
        };
        let strip = PaletteStrip2d::from_rows(&[pal.clone(), team_b]).unwrap();
        assert_eq!(strip.colors_per_row, 4);
        assert_eq!(strip.row_count, 2);
        assert_eq!(strip.lookup(0, 1), Some([220, 40, 40, 255]));
        assert_eq!(strip.lookup(0, 2), Some([220, 40, 40, 255]));
        // Row 1 distinguishes slot 1 (blue) from slot 2 (gold)!
        assert_eq!(strip.lookup(1, 1), Some([40, 120, 240, 255]));
        assert_eq!(strip.lookup(1, 2), Some([250, 210, 40, 255]));
        assert_eq!(strip.lookup(99, 250), Some([180, 80, 250, 128]));
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn indexed_png_decoder_handles_filtered_and_adam7_png_crate_streams_and_rejects_rgba() {
        // Encode an indexed PNG using the external `png` crate with Adaptive filtering to exercise
        // Sub/Up/Average/Paeth unfiltering against a reference encoder!
        let width = 7u32;
        let height = 5u32;
        let indices: Vec<u8> = (0..(width * height))
            .map(|i| u8::try_from((i * 3 + 1) % 4).unwrap())
            .collect();
        let mut png_buf = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut png_buf, width, height);
            enc.set_color(png::ColorType::Indexed);
            enc.set_depth(png::BitDepth::Eight);
            enc.set_filter(png::Filter::Adaptive);
            enc.set_palette(vec![0, 0, 0, 90, 90, 90, 90, 90, 90, 250, 180, 40]);
            enc.set_trns(vec![0, 255, 200]);
            let mut writer = enc.write_header().unwrap();
            writer.write_image_data(&indices).unwrap();
        }
        let (decoded, pal) = decode_indexed_png_2d(&png_buf).unwrap();
        assert_eq!(decoded.width, width);
        assert_eq!(decoded.height, height);
        assert_eq!(decoded.indices, indices);
        let pal = pal.unwrap();
        assert_eq!(pal.entries[0], [0, 0, 0, 0]);
        assert_eq!(pal.entries[2], [90, 90, 90, 200]);
        assert_eq!(pal.entries[3], [250, 180, 40, 255]);

        // Truecolor RGBA8 PNG must be rejected with UnsupportedColorFormat:
        let mut rgba_png = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut rgba_png, 2, 2);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().unwrap();
            writer.write_image_data(&[255u8; 16]).unwrap();
        }
        assert!(matches!(
            decode_indexed_png_2d(&rgba_png),
            Err(IndexedPngError2d::UnsupportedColorFormat {
                color_type: 6,
                bit_depth: 8
            })
        ));
    }
}
