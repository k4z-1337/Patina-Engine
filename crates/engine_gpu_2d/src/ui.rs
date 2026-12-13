//! Crisp 9-slice 2D UI panels ([`NineSlice2d`]) and deterministic indexed/RGBA8 palette swaps
//! ([`Palette2d`], [`IndexedImage2d`]).

use engine_gpu::{BlendMode, TextureSlotHandle};

use crate::renderer::Sprite2d;
use crate::sort_key::Layer2d;

/// Crisp 9-slice 2D panel emitter (`[left, top, right, bottom]` border insets in texels).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NineSlice2d {
    /// Registered panel texture slot in [`crate::Renderer2d`].
    pub texture: TextureSlotHandle,
    /// Full texture dimensions `(width, height)` in pixels.
    pub tex_size_px: [u32; 2],
    /// Unstretched corner/edge border insets `[left, top, right, bottom]` in pixels.
    pub border_px: [u32; 4],
    /// Linear RGBA tint multiplier.
    pub tint: [f32; 4],
    /// Render layer (default [`Layer2d::UI`]).
    pub layer: Layer2d,
    /// Blend pipeline (default [`BlendMode::AlphaBlend`]).
    pub blend: BlendMode,
}

impl NineSlice2d {
    /// Creates a 9-slice panel descriptor on [`Layer2d::UI`] with white tint.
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
            tint: [1.0, 1.0, 1.0, 1.0],
            layer: Layer2d::UI,
            blend: BlendMode::AlphaBlend,
        }
    }

    /// Emits up to 9 exact UV-sliced [`Sprite2d`] quads covering `(pos_px, size_px)` with zero
    /// corner distortion. Returns the number of emitted quads.
    pub fn emit_sprites(
        &self,
        pos_px: [f32; 2],
        size_px: [f32; 2],
        base_id: u64,
        out: &mut Vec<Sprite2d>,
    ) -> u32 {
        let tw = f32::from(u16::try_from(self.tex_size_px[0].max(1)).unwrap_or(16));
        let th = f32::from(u16::try_from(self.tex_size_px[1].max(1)).unwrap_or(16));
        let w = size_px[0].max(0.0);
        let h = size_px[1].max(0.0);
        if w <= 0.0 || h <= 0.0 {
            return 0;
        }

        let b_l = f32::from(u16::try_from(self.border_px[0]).unwrap_or(0));
        let b_t = f32::from(u16::try_from(self.border_px[1]).unwrap_or(0));
        let b_r = f32::from(u16::try_from(self.border_px[2]).unwrap_or(0));
        let b_b = f32::from(u16::try_from(self.border_px[3]).unwrap_or(0));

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

        let xs = [pos_px[0], pos_px[0] + dl, pos_px[0] + w - dr, pos_px[0] + w];
        let ys = [pos_px[1], pos_px[1] + dt, pos_px[1] + h - db, pos_px[1] + h];
        let us = [0.0, (b_l / tw).min(1.0), (1.0 - b_r / tw).max(0.0), 1.0];
        let vs = [0.0, (b_t / th).min(1.0), (1.0 - b_b / th).max(0.0), 1.0];

        let mut emitted = 0u32;
        for row in 0..3 {
            let qh = ys[row + 1] - ys[row];
            if qh <= 0.0 {
                continue;
            }
            for col in 0..3 {
                let qw = xs[col + 1] - xs[col];
                if qw <= 0.0 {
                    continue;
                }
                let mut sp = Sprite2d::new(self.texture, [xs[col], ys[row]], [qw, qh]);
                sp.uv_rect = [us[col], vs[row], us[col + 1], vs[row + 1]];
                sp.tint = self.tint;
                sp.layer = self.layer;
                sp.blend = self.blend;
                sp.sort_y = pos_px[1];
                sp.stable_id = base_id.saturating_add(u64::from(emitted));
                out.push(sp);
                emitted = emitted.saturating_add(1);
            }
        }
        emitted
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

/// Maximum dimension (`4096` px per side) accepted when baking an [`IndexedImage2d`] to RGBA8.
pub const MAX_INDEXED_IMAGE_DIM_2D: u32 = 4096;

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
}

/// Intersects two pixel-space scissor rectangles `[x, y, w, h]`.
///
/// Returns `[x, y, 0, 0]` when the rectangles do not overlap.
#[must_use]
pub fn intersect_clip_rect_2d(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    let ax1 = a[0].saturating_add(a[2]);
    let ay1 = a[1].saturating_add(a[3]);
    let bx1 = b[0].saturating_add(b[2]);
    let by1 = b[1].saturating_add(b[3]);
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = ax1.min(bx1);
    let y1 = ay1.min(by1);
    if x1 <= x0 || y1 <= y0 {
        [x0, y0, 0, 0]
    } else {
        [x0, y0, x1 - x0, y1 - y0]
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
}
