//! Zero-dependency built-in crisp 5x7 pixel-art bitmap font and deterministic 2D text layout.
//!
//! Emits standard [`Sprite2d`] glyph quads into [`Renderer2d`], automatically inheriting
//! `NativeBindingArray` single-draw-call batching, pixel-perfect camera snapping, tinting,
//! drop shadows, and Y/layer sorting with zero extra pipelines or third-party font crates.

use engine_gpu::{BlendMode, GpuDevice, GpuError, TextureSlotHandle};
use serde::{Deserialize, Serialize};

use crate::renderer::{Renderer2d, Sprite2d};
use crate::sort_key::Layer2d;

/// Width in pixels of each built-in glyph cell in the atlas (`5px` glyph + `3px` padding).
pub const FONT_CELL_W: u32 = 8;
/// Height in pixels of each built-in glyph cell in the atlas (`7px` glyph + `1px` padding).
pub const FONT_CELL_H: u32 = 8;
/// Default horizontal advance in pixels per character at `scale = 1`.
pub const FONT_ADVANCE_X: u32 = 6;
/// Default line height in pixels at `scale = 1`.
pub const FONT_LINE_HEIGHT: u32 = 9;
/// Columns in the built-in ASCII glyph atlas (`16 x 6 = 96` cells for `0x20..=0x7F`).
pub const FONT_ATLAS_COLS: u32 = 16;
/// Rows in the built-in ASCII glyph atlas.
pub const FONT_ATLAS_ROWS: u32 = 6;

/// Horizontal alignment for multi-line 2D text layout.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TextAlign2d {
    /// Align each line flush with `pos_px[0]` (default).
    #[default]
    Left,
    /// Center each line horizontally around `pos_px[0]` (or within `max_width_px`).
    Center,
    /// Right-align each line against `pos_px[0]` (or `pos_px[0] + max_width_px`).
    Right,
}

/// Visual and layout styling for 2D bitmap text emitted by [`PixelFont2d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TextStyle2d {
    /// Integer pixel scale multiplier (`>= 1`, default `1`).
    pub scale: u32,
    /// Linear RGBA glyph tint multiplier.
    pub color: [f32; 4],
    /// Horizontal text alignment.
    pub align: TextAlign2d,
    /// Optional word-wrap maximum width in pixels (`None` disables automatic wrapping).
    pub max_width_px: Option<f32>,
    /// Extra vertical spacing added between lines in pixels.
    pub extra_line_spacing_px: f32,
    /// Optional crisp pixel drop shadow `(offset_px, rgba_color)`.
    pub drop_shadow: Option<([f32; 2], [f32; 4])>,
    /// Render layer for emitted glyph sprites (default [`Layer2d::UI`]).
    pub layer: Layer2d,
}

impl Default for TextStyle2d {
    fn default() -> Self {
        Self {
            scale: 1,
            color: [1.0, 1.0, 1.0, 1.0],
            align: TextAlign2d::Left,
            max_width_px: None,
            extra_line_spacing_px: 0.0,
            drop_shadow: Some(([1.0, 1.0], [0.05, 0.07, 0.12, 0.85])),
            layer: Layer2d::UI,
        }
    }
}

/// Compact 5x7 monochrome glyph bitmaps for printable ASCII `0x20..=0x7E` (95 glyphs).
/// Each row stores 5 bits in `bit 4` (leftmost) .. `bit 0` (rightmost).
const FONT_5X7_ASCII: [[u8; 7]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // ' '
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04], // '!'
    [0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00], // '"'
    [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A], // '#'
    [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04], // '$'
    [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03], // '%'
    [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D], // '&'
    [0x06, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00], // '\''
    [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02], // '('
    [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08], // ')'
    [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00], // '*'
    [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00], // '+'
    [0x00, 0x00, 0x00, 0x00, 0x06, 0x04, 0x08], // ','
    [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00], // '-'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C], // '.'
    [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00], // '/'
    [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E], // '0'
    [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E], // '1'
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F], // '2'
    [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E], // '3'
    [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02], // '4'
    [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E], // '5'
    [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E], // '6'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08], // '7'
    [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E], // '8'
    [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C], // '9'
    [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00], // ':'
    [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x04, 0x08], // ';'
    [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02], // '<'
    [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00], // '='
    [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08], // '>'
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04], // '?'
    [0x0E, 0x11, 0x01, 0x0D, 0x15, 0x15, 0x0E], // '@'
    [0x0E, 0x11, 0x11, 0x11, 0x1F, 0x11, 0x11], // 'A'
    [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E], // 'B'
    [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E], // 'C'
    [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C], // 'D'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F], // 'E'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10], // 'F'
    [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F], // 'G'
    [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // 'H'
    [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 'I'
    [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C], // 'J'
    [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11], // 'K'
    [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F], // 'L'
    [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11], // 'M'
    [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11], // 'N'
    [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 'O'
    [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10], // 'P'
    [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D], // 'Q'
    [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11], // 'R'
    [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E], // 'S'
    [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // 'T'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 'U'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04], // 'V'
    [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A], // 'W'
    [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11], // 'X'
    [0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04], // 'Y'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F], // 'Z'
    [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E], // '['
    [0x00, 0x10, 0x08, 0x04, 0x02, 0x01, 0x00], // '\\'
    [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E], // ']'
    [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00], // '^'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F], // '_'
    [0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00], // '`'
    [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F], // 'a'
    [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E], // 'b'
    [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E], // 'c'
    [0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F], // 'd'
    [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E], // 'e'
    [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08], // 'f'
    [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E], // 'g'
    [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11], // 'h'
    [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E], // 'i'
    [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C], // 'j'
    [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12], // 'k'
    [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 'l'
    [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11], // 'm'
    [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11], // 'n'
    [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E], // 'o'
    [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10], // 'p'
    [0x00, 0x00, 0x0D, 0x13, 0x0F, 0x01, 0x01], // 'q'
    [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10], // 'r'
    [0x00, 0x00, 0x0E, 0x10, 0x0E, 0x01, 0x1E], // 's'
    [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06], // 't'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D], // 'u'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04], // 'v'
    [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A], // 'w'
    [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11], // 'x'
    [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E], // 'y'
    [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F], // 'z'
    [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02], // '{'
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // '|'
    [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08], // '}'
    [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00], // '~'
];

/// Returns the 5×7 monochrome bitmap rows for a printable ASCII character (falling back to `?`).
#[must_use]
pub(crate) fn ascii_5x7_bitmap(ch: char) -> [u8; 7] {
    let code = u32::from(ch);
    let idx = if (0x20..=0x7E).contains(&code) {
        usize::try_from(code - 0x20).unwrap_or(0)
    } else {
        usize::from(b'?' - 0x20)
    };
    FONT_5X7_ASCII[idx]
}

/// Uploaded crisp 2D bitmap font atlas ready to emit word-wrapped [`Sprite2d`] glyph quads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixelFont2d {
    /// Registered atlas texture slot in [`Renderer2d`].
    pub texture: TextureSlotHandle,
}

impl PixelFont2d {
    /// Generates the built-in `128 x 48` RGBA8 printable ASCII bitmap font atlas CPU-side.
    #[must_use]
    pub fn builtin_atlas_rgba8() -> (u32, u32, Vec<u8>) {
        let atlas_w = FONT_ATLAS_COLS * FONT_CELL_W;
        let atlas_h = FONT_ATLAS_ROWS * FONT_CELL_H;
        let byte_len = usize::try_from(u64::from(atlas_w) * u64::from(atlas_h) * 4).unwrap_or(0);
        let mut rgba = vec![0u8; byte_len];

        for (glyph_idx, rows) in FONT_5X7_ASCII.iter().enumerate() {
            let idx_u32 = u32::try_from(glyph_idx).unwrap_or(0);
            let cell_x = (idx_u32 % FONT_ATLAS_COLS) * FONT_CELL_W;
            let cell_y = (idx_u32 / FONT_ATLAS_COLS) * FONT_CELL_H;
            for (ry, &bits) in rows.iter().enumerate() {
                let py = cell_y + u32::try_from(ry).unwrap_or(0);
                for rx in 0u32..5u32 {
                    if (bits & (1u8 << (4 - rx))) != 0 {
                        let px = cell_x + rx;
                        let off = usize::try_from((py * atlas_w + px) * 4).unwrap_or(0);
                        rgba[off..off + 4].copy_from_slice(&[255, 255, 255, 255]);
                    }
                }
            }
        }
        (atlas_w, atlas_h, rgba)
    }

    /// Uploads the built-in crisp 5x7 ASCII font atlas into `renderer` and returns [`PixelFont2d`].
    pub fn upload_builtin(
        renderer: &mut Renderer2d,
        gpu: &mut GpuDevice,
    ) -> Result<Self, GpuError> {
        let (w, h, rgba) = Self::builtin_atlas_rgba8();
        let texture = renderer.register_rgba8_texture(gpu, "pixel_font_5x7_ascii", w, h, &rgba)?;
        Ok(Self { texture })
    }

    /// Wraps `text` deterministically into visual lines honoring explicit `\n` and `max_width_px`.
    #[must_use]
    pub fn wrap_lines(text: &str, style: &TextStyle2d) -> Vec<String> {
        let scale = style.scale.clamp(1, 256);
        let adv_x = f32::from(u16::try_from(FONT_ADVANCE_X.saturating_mul(scale)).unwrap_or(6));
        let max_chars = style.max_width_px.filter(|mw| mw.is_finite()).map(|mw| {
            let ratio = (mw.max(adv_x) / adv_x).floor();
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let chars_u32 = if ratio >= f32::from(u16::MAX) {
                u32::from(u16::MAX)
            } else if ratio >= 1.0 {
                ratio as u32
            } else {
                1
            };
            usize::try_from(chars_u32).unwrap_or(1).max(1)
        });

        let mut lines = Vec::new();
        for raw_paragraph in text.split('\n') {
            let paragraph: std::borrow::Cow<'_, str> = if raw_paragraph.contains('\r') {
                std::borrow::Cow::Owned(raw_paragraph.chars().filter(|&c| c != '\r').collect())
            } else {
                std::borrow::Cow::Borrowed(raw_paragraph)
            };
            let Some(limit) = max_chars else {
                lines.push(paragraph.into_owned());
                continue;
            };
            if paragraph.trim().is_empty() {
                lines.push(String::new());
                continue;
            }
            // Tokenize into `(preceding_whitespace_chars, word_str)` pairs so interior multi-space
            // HUD columns (e.g. `"HP   100"`) preserve exact spacing when they fit on one line,
            // while line-breaks cleanly discard inter-word separator whitespace.
            let mut tokens: Vec<(usize, &str)> = Vec::new();
            let mut ws_count = 0_usize;
            let mut word_start: Option<usize> = None;
            for (byte_idx, ch) in paragraph.char_indices() {
                if ch.is_whitespace() {
                    if let Some(ws) = word_start.take() {
                        tokens.push((ws_count, &paragraph[ws..byte_idx]));
                        ws_count = 1;
                    } else {
                        ws_count += 1;
                    }
                } else if word_start.is_none() {
                    word_start = Some(byte_idx);
                }
            }
            if let Some(ws) = word_start {
                tokens.push((ws_count, &paragraph[ws..]));
            }

            let mut cur = String::new();
            let mut cur_len = 0_usize;
            for (sep_spaces, word) in tokens {
                let w_len = word.chars().count();
                if cur.is_empty() {
                    if w_len <= limit {
                        cur.push_str(word);
                        cur_len = w_len;
                    } else {
                        for ch in word.chars() {
                            if cur_len >= limit {
                                lines.push(std::mem::take(&mut cur));
                                cur_len = 0;
                            }
                            cur.push(ch);
                            cur_len += 1;
                        }
                    }
                } else if cur_len + sep_spaces.max(1) + w_len <= limit {
                    let spaces = sep_spaces.max(1);
                    for _ in 0..spaces {
                        cur.push(' ');
                    }
                    cur.push_str(word);
                    cur_len += spaces + w_len;
                } else {
                    lines.push(std::mem::take(&mut cur));
                    cur_len = 0;
                    if w_len <= limit {
                        cur.push_str(word);
                        cur_len = w_len;
                    } else {
                        for ch in word.chars() {
                            if cur_len >= limit {
                                lines.push(std::mem::take(&mut cur));
                                cur_len = 0;
                            }
                            cur.push(ch);
                            cur_len += 1;
                        }
                    }
                }
            }
            if !cur.is_empty() {
                lines.push(cur);
            }
        }
        if lines.is_empty() {
            lines.push(String::new());
        }
        lines
    }

    /// Measures wrapped `(width_px, height_px)` bounding box for `text` under `style`.
    #[must_use]
    pub fn measure_text(text: &str, style: &TextStyle2d) -> [f32; 2] {
        let lines = Self::wrap_lines(text, style);
        let scale = style.scale.clamp(1, 256);
        let adv_x = f32::from(u16::try_from(FONT_ADVANCE_X.saturating_mul(scale)).unwrap_or(6));
        let extra_spacing = if style.extra_line_spacing_px.is_finite() {
            style.extra_line_spacing_px.clamp(-1.0e6, 1.0e6)
        } else {
            0.0
        };
        let line_h =
            (f32::from(u16::try_from(FONT_LINE_HEIGHT.saturating_mul(scale)).unwrap_or(9))
                + extra_spacing)
                .max(0.0);
        let max_cols = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0);
        let w = f32::from(u16::try_from(max_cols).unwrap_or(u16::MAX)) * adv_x;
        let h = f32::from(u16::try_from(lines.len()).unwrap_or(u16::MAX)) * line_h;
        [w, h]
    }

    /// Emits batched [`Sprite2d`] glyph quads (plus optional drop shadows) for `text` into `out`.
    ///
    /// Returns the number of sprites appended to `out`.
    pub fn emit_sprites(
        &self,
        text: &str,
        pos_px: [f32; 2],
        style: &TextStyle2d,
        base_id: u64,
        out: &mut Vec<Sprite2d>,
    ) -> u32 {
        let lines = Self::wrap_lines(text, style);
        let scale = style.scale.clamp(1, 256);
        let cell_w = f32::from(u16::try_from(FONT_CELL_W.saturating_mul(scale)).unwrap_or(8));
        let cell_h = f32::from(u16::try_from(FONT_CELL_H.saturating_mul(scale)).unwrap_or(8));
        let adv_x = f32::from(u16::try_from(FONT_ADVANCE_X.saturating_mul(scale)).unwrap_or(6));
        let extra_spacing = if style.extra_line_spacing_px.is_finite() {
            style.extra_line_spacing_px.clamp(-1.0e6, 1.0e6)
        } else {
            0.0
        };
        let line_h =
            (f32::from(u16::try_from(FONT_LINE_HEIGHT.saturating_mul(scale)).unwrap_or(9))
                + extra_spacing)
                .max(0.0);
        let inv_cols = 1.0 / f32::from(u16::try_from(FONT_ATLAS_COLS).unwrap_or(16));
        let inv_rows = 1.0 / f32::from(u16::try_from(FONT_ATLAS_ROWS).unwrap_or(6));
        let align_box_w = style
            .max_width_px
            .filter(|mw| mw.is_finite())
            .map_or(0.0, |mw| mw.max(0.0));
        let clean_color = style.color.map(|c| {
            if c.is_finite() {
                c.clamp(0.0, 1.0)
            } else {
                1.0
            }
        });
        let clean_shadow = style.drop_shadow.map(|(sh_off, sh_col)| {
            let off = sh_off.map(|o| {
                if o.is_finite() {
                    o.clamp(-1.0e6, 1.0e6)
                } else {
                    0.0
                }
            });
            let col = sh_col.map(|c| {
                if c.is_finite() {
                    c.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            });
            (off, col)
        });
        let base_x = if pos_px[0].is_finite() {
            pos_px[0]
        } else {
            0.0
        };
        let base_y = if pos_px[1].is_finite() {
            pos_px[1]
        } else {
            0.0
        };

        let mut emitted = 0u32;
        let mut glyph_seq = 0u64;

        for (line_i, line) in lines.iter().enumerate() {
            let line_chars = line.chars().count();
            let line_w = f32::from(u16::try_from(line_chars).unwrap_or(u16::MAX)) * adv_x;
            let start_x = match style.align {
                TextAlign2d::Left => base_x,
                TextAlign2d::Center => base_x + (align_box_w - line_w) * 0.5,
                TextAlign2d::Right => base_x + (align_box_w - line_w),
            };
            let y = base_y + f32::from(u16::try_from(line_i).unwrap_or(u16::MAX)) * line_h;

            for (col_i, ch) in line.chars().enumerate() {
                let code = ch as u32;
                if code == 0x20 {
                    continue;
                }
                let glyph_idx = if (0x20..=0x7E).contains(&code) {
                    code - 0x20
                } else {
                    u32::from(b'?' - 0x20)
                };
                let gx = glyph_idx % FONT_ATLAS_COLS;
                let gy = glyph_idx / FONT_ATLAS_COLS;
                let u0 = f32::from(u16::try_from(gx).unwrap_or(0)) * inv_cols;
                let v0 = f32::from(u16::try_from(gy).unwrap_or(0)) * inv_rows;
                let uv_rect = [u0, v0, u0 + inv_cols, v0 + inv_rows];
                let x = start_x + f32::from(u16::try_from(col_i).unwrap_or(u16::MAX)) * adv_x;

                if let Some((sh_off, sh_col)) = clean_shadow {
                    let mut sh = Sprite2d::new(
                        self.texture,
                        [x + sh_off[0], y + sh_off[1]],
                        [cell_w, cell_h],
                    );
                    sh.uv_rect = uv_rect;
                    sh.tint = sh_col;
                    sh.layer = style.layer;
                    sh.blend = BlendMode::AlphaBlend;
                    sh.sort_y = y + cell_h - 0.5;
                    sh.stable_id = base_id.saturating_add(glyph_seq.saturating_mul(2));
                    out.push(sh);
                    emitted = emitted.saturating_add(1);
                }

                let mut sp = Sprite2d::new(self.texture, [x, y], [cell_w, cell_h]);
                sp.uv_rect = uv_rect;
                sp.tint = clean_color;
                sp.layer = style.layer;
                sp.blend = BlendMode::AlphaBlend;
                sp.sort_y = y + cell_h;
                sp.stable_id = base_id.saturating_add(glyph_seq.saturating_mul(2) + 1);
                out.push(sp);
                emitted = emitted.saturating_add(1);
                glyph_seq = glyph_seq.saturating_add(1);
            }
        }
        emitted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_font_atlas_has_expected_size_and_wraps_and_emits_drop_shadow_sprites() {
        let (w, h, rgba) = PixelFont2d::builtin_atlas_rgba8();
        assert_eq!((w, h), (128, 48));
        assert_eq!(rgba.len(), 128 * 48 * 4);
        assert!(rgba.contains(&255));

        let style = TextStyle2d {
            scale: 1,
            max_width_px: Some(48.0), // 8 chars per line
            ..TextStyle2d::default()
        };
        let lines = PixelFont2d::wrap_lines("HELLO PATINA 2D!", &style);
        assert_eq!(lines, vec!["HELLO", "PATINA", "2D!"]);

        let font = PixelFont2d {
            texture: TextureSlotHandle::invalid(),
        };
        let mut sprites = Vec::new();
        let count = font.emit_sprites("HI!", [10.0, 20.0], &style, 100, &mut sprites);
        // 3 visible glyphs x 2 (shadow + foreground) = 6 sprites
        assert_eq!(count, 6);
        assert_eq!(sprites.len(), 6);
        assert_eq!(sprites[1].pos_px, [10.0, 20.0]);
        assert_eq!(sprites[0].pos_px, [11.0, 21.0]); // drop shadow offset
    }
}
