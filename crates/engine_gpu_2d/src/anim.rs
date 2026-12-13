//! Deterministic fixed-tick (`u64`) 2D sprite-sheet slicing and frame animation.
//!
//! Supports both uniform grid slicing and arbitrary pixel-rectangle slicing (`FrameRect2d`),
//! matching Patina's plain-slicing workflow with zero floating-point timing drift across
//! native 64-bit and 32-bit Wasm targets.

use engine_gpu::TextureSlotHandle;
use serde::{Deserialize, Serialize};

use crate::renderer::Sprite2d;

/// Pixel rectangle `[x, y, w, h]` inside a sprite-sheet texture.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FrameRect2d {
    /// Left pixel coordinate in the atlas.
    pub x: u32,
    /// Top pixel coordinate in the atlas.
    pub y: u32,
    /// Frame width in pixels.
    pub w: u32,
    /// Frame height in pixels.
    pub h: u32,
}

/// Sliced 2D sprite sheet mapping logical frame indices to exact normalized UV rects.
#[derive(Debug, Clone, PartialEq)]
pub struct SpriteSheet2d {
    /// Registered sprite-sheet texture slot in [`crate::Renderer2d`].
    pub texture: TextureSlotHandle,
    /// Texture dimensions `(width, height)` in pixels.
    pub tex_size_px: [u32; 2],
    /// Ordered frame rectangles (`0..frames.len()`).
    pub frames: Vec<FrameRect2d>,
}

/// Hardened policy cap on `SpriteSheet2d::from_grid` columns or rows (`1024` per axis).
pub const MAX_SPRITE_GRID_DIM_2D: u32 = 1024;

impl SpriteSheet2d {
    /// Slices a uniform `cols x rows` grid across a texture of size `tex_size_px`.
    #[must_use]
    pub fn from_grid(
        texture: TextureSlotHandle,
        tex_size_px: [u32; 2],
        cols: u32,
        rows: u32,
    ) -> Self {
        let c = cols.clamp(1, MAX_SPRITE_GRID_DIM_2D);
        let r = rows.clamp(1, MAX_SPRITE_GRID_DIM_2D);
        let tw = tex_size_px[0].max(1);
        let th = tex_size_px[1].max(1);
        let total = usize::try_from(u64::from(c).saturating_mul(u64::from(r))).unwrap_or(0);
        let mut frames = Vec::with_capacity(total);
        for row in 0..r {
            let y0 = u32::try_from((u64::from(row) * u64::from(th)) / u64::from(r)).unwrap_or(0);
            let y1 = u32::try_from((u64::from(row + 1) * u64::from(th)) / u64::from(r))
                .unwrap_or(th)
                .min(th);
            for col in 0..c {
                let x0 =
                    u32::try_from((u64::from(col) * u64::from(tw)) / u64::from(c)).unwrap_or(0);
                let x1 = u32::try_from((u64::from(col + 1) * u64::from(tw)) / u64::from(c))
                    .unwrap_or(tw)
                    .min(tw);
                frames.push(FrameRect2d {
                    x: x0.min(tw),
                    y: y0.min(th),
                    w: x1.saturating_sub(x0),
                    h: y1.saturating_sub(y0),
                });
            }
        }
        Self {
            texture,
            tex_size_px: [tw, th],
            frames,
        }
    }

    /// Creates a sprite sheet from explicit per-frame pixel rectangles (arbitrary plain slicing).
    #[must_use]
    pub fn from_rects(
        texture: TextureSlotHandle,
        tex_size_px: [u32; 2],
        frames: Vec<FrameRect2d>,
    ) -> Self {
        Self {
            texture,
            tex_size_px: [tex_size_px[0].max(1), tex_size_px[1].max(1)],
            frames,
        }
    }

    /// Resolves normalized `[u0, v0, u1, v1]` for `frame_index` (clamped safely to valid range).
    #[must_use]
    pub fn frame_uv(&self, frame_index: u32) -> [f32; 4] {
        if self.frames.is_empty() {
            return [0.0, 0.0, 1.0, 1.0];
        }
        let idx = usize::try_from(frame_index)
            .unwrap_or(0)
            .min(self.frames.len() - 1);
        let rect = self.frames[idx];
        let w = f64::from(self.tex_size_px[0].max(1));
        let h = f64::from(self.tex_size_px[1].max(1));
        #[allow(clippy::cast_possible_truncation)]
        let u0 = (f64::from(rect.x) / w).clamp(0.0, 1.0) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let v0 = (f64::from(rect.y) / h).clamp(0.0, 1.0) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let u1 = (f64::from(rect.x.saturating_add(rect.w)) / w).clamp(f64::from(u0), 1.0) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let v1 = (f64::from(rect.y.saturating_add(rect.h)) / h).clamp(f64::from(v0), 1.0) as f32;
        [u0, v0, u1, v1]
    }

    /// Creates a [`Sprite2d`] configured with this sheet's texture and `frame_index` UV rect.
    #[must_use]
    pub fn sprite_for_frame(
        &self,
        frame_index: u32,
        pos_px: [f32; 2],
        size_px: [f32; 2],
    ) -> Sprite2d {
        let mut sp = Sprite2d::new(self.texture, pos_px, size_px);
        sp.uv_rect = self.frame_uv(frame_index);
        sp
    }
}

/// Playback loop policy for [`SpriteClip2d`].
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LoopMode2d {
    /// Wrap continuously from end back to frame `0`.
    #[default]
    Loop,
    /// Play once and hold on the final frame.
    Once,
    /// Bounce cleanly forward and backward (`0, 1, 2, 1, 0, ...`).
    PingPong,
}

/// One frame entry in a [`SpriteClip2d`] with fixed-tick `u64` duration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ClipFrame2d {
    /// Index into [`SpriteSheet2d::frames`].
    pub frame_index: u32,
    /// Duration of this frame in fixed simulation ticks (`>= 1`).
    pub duration_ticks: u64,
}

/// Deterministic fixed-tick 2D sprite animation clip.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpriteClip2d {
    /// Debug/clip name.
    pub name: String,
    /// Ordered frame entries.
    pub frames: Vec<ClipFrame2d>,
    /// Looping policy.
    pub loop_mode: LoopMode2d,
}

impl SpriteClip2d {
    /// Builds a uniform-tempo clip from a slice of frame indices with `ticks_per_frame` each.
    #[must_use]
    pub fn uniform(
        name: impl Into<String>,
        frame_indices: &[u32],
        ticks_per_frame: u64,
        loop_mode: LoopMode2d,
    ) -> Self {
        let dur = ticks_per_frame.max(1);
        Self {
            name: name.into(),
            frames: frame_indices
                .iter()
                .map(|&frame_index| ClipFrame2d {
                    frame_index,
                    duration_ticks: dur,
                })
                .collect(),
            loop_mode,
        }
    }

    /// Evaluates the active [`SpriteSheet2d`] frame index at exact fixed-tick timestamp `elapsed_ticks`.
    #[must_use]
    pub fn sample_frame_at_tick(&self, elapsed_ticks: u64) -> u32 {
        if self.frames.is_empty() {
            return 0;
        }
        if self.frames.len() == 1 {
            return self.frames[0].frame_index;
        }
        let total: u128 = self
            .frames
            .iter()
            .map(|f| u128::from(f.duration_ticks.max(1)))
            .fold(0u128, u128::saturating_add)
            .max(1);
        let elapsed = u128::from(elapsed_ticks);

        let local_tick = match self.loop_mode {
            LoopMode2d::Loop => elapsed % total,
            LoopMode2d::Once => elapsed.min(total - 1),
            LoopMode2d::PingPong => {
                // Full ping-pong cycle over `[0..n-1, n-2..1]` in exact ticks.
                let mut expanded: Vec<ClipFrame2d> = Vec::with_capacity(self.frames.len() * 2);
                expanded.extend_from_slice(&self.frames);
                for &f in self.frames[1..self.frames.len() - 1].iter().rev() {
                    expanded.push(f);
                }
                let pp_total: u128 = expanded
                    .iter()
                    .map(|f| u128::from(f.duration_ticks.max(1)))
                    .fold(0u128, u128::saturating_add)
                    .max(1);
                let mut rem = elapsed % pp_total;
                for f in &expanded {
                    let d = u128::from(f.duration_ticks.max(1));
                    if rem < d {
                        return f.frame_index;
                    }
                    rem -= d;
                }
                return expanded.last().map_or(0, |f| f.frame_index);
            }
        };

        let mut rem = local_tick;
        for f in &self.frames {
            let d = u128::from(f.duration_ticks.max(1));
            if rem < d {
                return f.frame_index;
            }
            rem -= d;
        }
        self.frames.last().map_or(0, |f| f.frame_index)
    }
}

/// Stateful fixed-tick (`u64`) animator advancing deterministically across frames.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpriteAnimator2d {
    /// Accumulated elapsed simulation ticks.
    pub elapsed_ticks: u64,
    /// Whether playback is currently paused.
    pub paused: bool,
}

impl SpriteAnimator2d {
    /// Advances animation clock by `dt_ticks` (no-op when paused).
    pub const fn advance_ticks(&mut self, dt_ticks: u64) {
        if !self.paused {
            self.elapsed_ticks = self.elapsed_ticks.saturating_add(dt_ticks);
        }
    }

    /// Resets playback to tick `0`.
    pub const fn reset(&mut self) {
        self.elapsed_ticks = 0;
    }

    /// Samples the active frame index in `clip`.
    #[must_use]
    pub fn current_frame(&self, clip: &SpriteClip2d) -> u32 {
        clip.sample_frame_at_tick(self.elapsed_ticks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sprite_sheet_slicing_and_fixed_tick_loop_once_pingpong_are_deterministic() {
        let sheet = SpriteSheet2d::from_grid(TextureSlotHandle::invalid(), [64, 32], 4, 2);
        assert_eq!(sheet.frames.len(), 8);
        assert_eq!(sheet.frame_uv(0), [0.0, 0.0, 0.25, 0.5]);
        assert_eq!(sheet.frame_uv(5), [0.25, 0.5, 0.5, 1.0]);

        let clip_loop = SpriteClip2d::uniform("walk", &[0, 1, 2, 3], 6, LoopMode2d::Loop);
        let mut anim = SpriteAnimator2d::default();
        assert_eq!(anim.current_frame(&clip_loop), 0);
        anim.advance_ticks(6);
        assert_eq!(anim.current_frame(&clip_loop), 1);
        anim.advance_ticks(18); // tick 24 wraps back to 0
        assert_eq!(anim.current_frame(&clip_loop), 0);

        let clip_once = SpriteClip2d::uniform("die", &[4, 5, 6], 4, LoopMode2d::Once);
        assert_eq!(clip_once.sample_frame_at_tick(0), 4);
        assert_eq!(clip_once.sample_frame_at_tick(100), 6);

        let clip_pp = SpriteClip2d::uniform("idle", &[0, 1, 2], 5, LoopMode2d::PingPong);
        let seq: Vec<u32> = (0..5)
            .map(|step| clip_pp.sample_frame_at_tick(step * 5))
            .collect();
        assert_eq!(seq, vec![0, 1, 2, 1, 0]);
    }
}
