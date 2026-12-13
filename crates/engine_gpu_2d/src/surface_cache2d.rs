//! `64 MiB`-budgeted GPU `Stage::Surface` shaded sprite-frame cache (`SurfaceCache2d`) with
//! deterministic LRU eviction and physical caster separation (`origin/main:engine_render::material::surface`
//! & `dye_house` parity, `#![forbid(unsafe_code)]`, pointer-width clean).
//!
//! Applying a dye, tint, or dissolve `Stage::Surface` material repaints only the displayed
//! [`LitSpriteInput2d`] albedo passed to [`crate::Lit2dPass`] while leaving the authored unshaded
//! sprite textures fed into [`crate::Shadow2dPass`], [`crate::ProxyMask2dPass`], and
//! [`crate::OcclusionMap2dPass`] untouched.

use std::collections::BTreeMap;

use engine_gpu::{
    FrameEncoder, GpuDevice, GpuError, TextureDesc, TextureFormat, TextureHandle, TextureUsage,
};
use engine_material::{Parameter, Stage};
use serde::{Deserialize, Serialize};

use crate::lit_pass2d::LitSpriteInput2d;
use crate::material2d::{MaterialLibrary2d, SurfaceShadeRequest2d};
use crate::proxy_occlusion2d::ProxySpriteSource2d;

/// Default GPU memory cap for cached `Stage::Surface` shaded sprite pages (`64 MiB`, `u64` policy cap).
pub const DEFAULT_SURFACE_BUDGET_BYTES_2D: u64 = 64 * 1024 * 1024;

/// Fixed-width GPU byte cap for [`SurfaceCache2d`] (`0` disables caching and forces zero-allocation
/// unshaded fallback).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SurfaceBudget2d(pub u64);

impl Default for SurfaceBudget2d {
    fn default() -> Self {
        Self(DEFAULT_SURFACE_BUDGET_BYTES_2D)
    }
}

/// Serializable `Stage::Surface` material binding (`origin/main` `SurfaceMaterialBinding` parity).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceBinding2d {
    /// Registered `Stage::Surface` material ID in [`MaterialLibrary2d`].
    pub material_id: String,
    /// Per-instance uniform overrides (validated against the material's [`engine_material::MaterialDef`]).
    #[serde(default)]
    pub overrides: BTreeMap<String, Parameter>,
}

impl SurfaceBinding2d {
    /// Constructs a [`SurfaceBinding2d`] with no overrides.
    #[must_use]
    pub fn new(material_id: impl Into<String>) -> Self {
        Self {
            material_id: material_id.into(),
            overrides: BTreeMap::new(),
        }
    }

    /// Inserts or replaces one typed parameter override.
    #[must_use]
    pub fn with_override(mut self, name: impl Into<String>, value: Parameter) -> Self {
        self.overrides.insert(name.into(), value);
        self
    }
}

/// Contiguous range `[start, end)` (`u32`, never `usize`) of [`LitSpriteInput2d`] entries sharing
/// one [`SurfaceBinding2d`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceSpan2d {
    /// Half-open `[start, end)` indices into the frame's `LitSpriteInput2d` slice.
    pub sprite_range: [u32; 2],
    /// Bound `Stage::Surface` material and overrides.
    pub binding: SurfaceBinding2d,
}

impl SurfaceSpan2d {
    /// Convenience constructor for a single sprite index `idx` (`[idx, idx + 1)`).
    #[must_use]
    pub fn single(idx: u32, binding: SurfaceBinding2d) -> Self {
        Self {
            sprite_range: [idx, idx.saturating_add(1)],
            binding,
        }
    }
}

/// Fixed-width telemetry & cross-width deterministic report emitted by [`SurfaceCache2d`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SurfaceCacheReport2d {
    /// Total live cached surface pages currently resident in GPU memory.
    pub active_pages: u32,
    /// Total GPU bytes currently consumed by resident surface pages (`<= budget.0`).
    pub total_bytes: u64,
    /// Pages newly shaded on the GPU during this frame.
    pub repainted_frames: u32,
    /// Pages reused from the cache with `0` GPU render passes during this frame.
    pub reused_frames: u32,
    /// Spans/sprites that fell back cleanly to unshaded raw art because of budget or missing material.
    pub budget_fallbacks: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct SurfacePageKey2d {
    material_id: String,
    material_revision: u64,
    overrides_digest: u64,
    source_tag: u8,
    source_tex_bits: u64,
    palette_tex_bits: u64,
    palette_row: u32,
    source_rect_px: [u32; 4],
}

impl SurfacePageKey2d {
    fn key_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        let id_len = u64::try_from(self.material_id.len()).unwrap_or(0);
        mix(&id_len.to_le_bytes());
        mix(self.material_id.as_bytes());
        mix(&self.material_revision.to_le_bytes());
        mix(&self.overrides_digest.to_le_bytes());
        mix(&[self.source_tag]);
        mix(&self.source_tex_bits.to_le_bytes());
        mix(&self.palette_tex_bits.to_le_bytes());
        mix(&self.palette_row.to_le_bytes());
        for c in self.source_rect_px {
            mix(&c.to_le_bytes());
        }
        h
    }
}

fn canonical_float_bits(v: f32) -> u32 {
    if v.is_nan() {
        0x7fc0_0000
    } else if v == 0.0 {
        0
    } else {
        v.to_bits()
    }
}

fn overrides_digest_u64(overrides: &BTreeMap<String, Parameter>) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    let count = u64::try_from(overrides.len()).unwrap_or(0);
    mix(&count.to_le_bytes());
    for (k, v) in overrides {
        let kl = u64::try_from(k.len()).unwrap_or(0);
        mix(&kl.to_le_bytes());
        mix(k.as_bytes());
        match *v {
            Parameter::Float(f) => {
                mix(&[1]);
                mix(&canonical_float_bits(f).to_le_bytes());
            }
            Parameter::Vec2(v2) => {
                mix(&[2]);
                for f in v2 {
                    mix(&canonical_float_bits(f).to_le_bytes());
                }
            }
            Parameter::Vec4(v4) => {
                mix(&[4]);
                for f in v4 {
                    mix(&canonical_float_bits(f).to_le_bytes());
                }
            }
        }
    }
    h
}

fn texture_handle_key_u64(h: TextureHandle) -> u64 {
    (u64::from(h.generation()) << 32) | u64::from(h.index())
}

struct CachedSurfacePage2d {
    texture: TextureHandle,
    size_px: [u32; 2],
    byte_size: u64,
    last_used_frame: u64,
    painted_in_epoch: u32,
    key_digest: u64,
}

/// Budgeted cross-frame GPU cache of `Stage::Surface`-shaded `Rgba8Unorm` sprite frames.
pub struct SurfaceCache2d {
    budget: SurfaceBudget2d,
    pages: BTreeMap<SurfacePageKey2d, CachedSurfacePage2d>,
    total_bytes: u64,
    frame_counter: u64,
    last_report: SurfaceCacheReport2d,
}

impl Default for SurfaceCache2d {
    fn default() -> Self {
        Self::new(SurfaceBudget2d::default())
    }
}

impl SurfaceCache2d {
    /// Creates an empty [`SurfaceCache2d`] (`0` GPU allocations until a valid surface span executes).
    #[must_use]
    pub const fn new(budget: SurfaceBudget2d) -> Self {
        Self {
            budget,
            pages: BTreeMap::new(),
            total_bytes: 0,
            frame_counter: 0,
            last_report: SurfaceCacheReport2d {
                active_pages: 0,
                total_bytes: 0,
                repainted_frames: 0,
                reused_frames: 0,
                budget_fallbacks: 0,
            },
        }
    }

    /// Configured GPU byte cap.
    #[must_use]
    pub const fn budget(&self) -> SurfaceBudget2d {
        self.budget
    }

    /// Updates the GPU byte cap, deterministically evicting LRU pages if `new_budget` is smaller
    /// than current resident usage.
    pub fn set_budget(&mut self, gpu: &mut GpuDevice, new_budget: SurfaceBudget2d) {
        self.budget = new_budget;
        self.evict_down_to(gpu, new_budget.0, u64::MAX);
        self.last_report.active_pages = u32::try_from(self.pages.len()).unwrap_or(u32::MAX);
        self.last_report.total_bytes = self.total_bytes;
    }

    /// Most recent per-frame cache report.
    #[must_use]
    pub const fn last_report(&self) -> SurfaceCacheReport2d {
        self.last_report
    }

    /// Total GPU bytes currently occupied by cached `Rgba8Unorm` surface pages.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Deterministic fixed-width `u64` digest of resident cache state (zero `usize` or pointer dependence).
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(&self.budget.0.to_le_bytes());
        mix(&self.total_bytes.to_le_bytes());
        let count = u64::try_from(self.pages.len()).unwrap_or(0);
        mix(&count.to_le_bytes());
        for page in self.pages.values() {
            mix(&page.key_digest.to_le_bytes());
            mix(&page.size_px[0].to_le_bytes());
            mix(&page.size_px[1].to_le_bytes());
            mix(&page.byte_size.to_le_bytes());
        }
        h
    }

    fn evict_down_to(&mut self, gpu: &mut GpuDevice, target_bytes: u64, protect_frame: u64) {
        if self.total_bytes <= target_bytes {
            return;
        }
        let mut candidates: Vec<(u64, u64, SurfacePageKey2d)> = self
            .pages
            .iter()
            .filter(|(_, p)| p.last_used_frame < protect_frame)
            .map(|(k, p)| (p.last_used_frame, p.key_digest, k.clone()))
            .collect();
        // Deterministic LRU: oldest `last_used_frame` first, tie-broken by fixed-width `key_digest`.
        candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        for (_, _, key) in candidates {
            if self.total_bytes <= target_bytes {
                break;
            }
            if let Some(removed) = self.pages.remove(&key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.byte_size);
                let _ = gpu.destroy_texture(removed.texture);
            }
        }
    }

    /// Prepares a `Lit2dPass`-only shaded sprite list into `out_sprites` while leaving `raw_sprites`
    /// untouched for `Shadow2dPass`, `ProxyMask2dPass`, and `OcclusionMap2dPass` (physical caster
    /// separation).
    ///
    /// When `spans` is empty, `out_sprites` is not populated and the caller should pass `raw_sprites`
    /// directly with zero allocations and zero clones.
    pub fn prepare_lit_sprites(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        materials: &mut MaterialLibrary2d,
        raw_sprites: &[LitSpriteInput2d],
        spans: &[SurfaceSpan2d],
        out_sprites: &mut Vec<LitSpriteInput2d>,
    ) -> Result<SurfaceCacheReport2d, GpuError> {
        self.frame_counter = self.frame_counter.saturating_add(1);
        let cur_frame = self.frame_counter;
        let cur_epoch = gpu.recovery_epoch();
        let mut repainted_frames = 0_u32;
        let mut reused_frames = 0_u32;
        let mut budget_fallbacks = 0_u32;

        out_sprites.clear();
        if spans.is_empty() || raw_sprites.is_empty() {
            let report = SurfaceCacheReport2d {
                active_pages: u32::try_from(self.pages.len()).unwrap_or(u32::MAX),
                total_bytes: self.total_bytes,
                repainted_frames: 0,
                reused_frames: 0,
                budget_fallbacks: 0,
            };
            self.last_report = report;
            return Ok(report);
        }

        out_sprites.extend_from_slice(raw_sprites);
        let sprite_len_u32 = u32::try_from(raw_sprites.len()).unwrap_or(u32::MAX);
        let max_dim = gpu.capabilities().max_texture_dimension_2d.max(1);

        // Resolve the last valid winning `SurfaceSpan2d` per sprite so overlapping spans override
        // cleanly against `&raw_sprites[idx]` (never double-shading transient cache pages or losing
        // `ProxySpriteSource2d::IndexedPalette`).
        let mut winning_span: Vec<Option<usize>> = vec![None; raw_sprites.len()];
        for (span_idx, span) in spans.iter().enumerate() {
            let start = span.sprite_range[0].min(sprite_len_u32);
            let end = span.sprite_range[1].min(sprite_len_u32);
            if start >= end {
                continue;
            }
            let Some(def) = materials.definition(&span.binding.material_id) else {
                budget_fallbacks = budget_fallbacks.saturating_add(end - start);
                continue;
            };
            if def.stage != Stage::Surface || def.parameters(&span.binding.overrides).is_err() {
                budget_fallbacks = budget_fallbacks.saturating_add(end - start);
                continue;
            }
            if materials.revision(&span.binding.material_id).is_none() {
                budget_fallbacks = budget_fallbacks.saturating_add(end - start);
                continue;
            }
            for idx_u32 in start..end {
                if let Ok(idx) = usize::try_from(idx_u32)
                    && idx < winning_span.len()
                {
                    winning_span[idx] = Some(span_idx);
                }
            }
        }

        for (idx, &win) in winning_span.iter().enumerate() {
            let Some(span_idx) = win else {
                continue;
            };
            let span = &spans[span_idx];
            let Some(revision) = materials.revision(&span.binding.material_id) else {
                budget_fallbacks = budget_fallbacks.saturating_add(1);
                continue;
            };
            let ov_digest = overrides_digest_u64(&span.binding.overrides);
            let raw_sp = &raw_sprites[idx];
            let [sx, sy, fw, fh] = raw_sp.source_rect;
            if fw == 0 || fh == 0 || fw > max_dim || fh > max_dim {
                budget_fallbacks = budget_fallbacks.saturating_add(1);
                continue;
            }
            let Some(page_bytes) = u64::from(fw)
                .checked_mul(u64::from(fh))
                .and_then(|px| px.checked_mul(4))
            else {
                budget_fallbacks = budget_fallbacks.saturating_add(1);
                continue;
            };

            let (source_tag, source_tex, palette_tex, palette_row) = match raw_sp.source {
                ProxySpriteSource2d::Rgba { texture } => (0_u8, texture, None, 0_u32),
                ProxySpriteSource2d::IndexedPalette {
                    index_texture,
                    palette_texture,
                    palette_row,
                } => (1_u8, index_texture, Some(palette_texture), palette_row),
            };
            let Ok(src_desc) = gpu.texture_desc(source_tex) else {
                budget_fallbacks = budget_fallbacks.saturating_add(1);
                continue;
            };
            if !src_desc.usage.contains(TextureUsage::SAMPLED)
                || sx.checked_add(fw).is_none_or(|ex| ex > src_desc.width)
                || sy.checked_add(fh).is_none_or(|ey| ey > src_desc.height)
            {
                budget_fallbacks = budget_fallbacks.saturating_add(1);
                continue;
            }
            if let Some(ptex) = palette_tex {
                let Ok(pal_desc) = gpu.texture_desc(ptex) else {
                    budget_fallbacks = budget_fallbacks.saturating_add(1);
                    continue;
                };
                if !pal_desc.usage.contains(TextureUsage::SAMPLED)
                    || pal_desc.width == 0
                    || palette_row >= pal_desc.height
                    || u16::try_from(palette_row).is_err()
                {
                    budget_fallbacks = budget_fallbacks.saturating_add(1);
                    continue;
                }
            }
            let pal_row_u16 = u16::try_from(palette_row).unwrap_or(u16::MAX);

            let key = SurfacePageKey2d {
                material_id: span.binding.material_id.clone(),
                material_revision: revision,
                overrides_digest: ov_digest,
                source_tag,
                source_tex_bits: texture_handle_key_u64(source_tex),
                palette_tex_bits: palette_tex.map_or(0, texture_handle_key_u64),
                palette_row,
                source_rect_px: [sx, sy, fw, fh],
            };

            if let Some(existing) = self.pages.get_mut(&key) {
                existing.last_used_frame = cur_frame;
                let page_tex = existing.texture;
                if existing.painted_in_epoch != cur_epoch {
                    if materials
                        .encode_surface_request(
                            gpu,
                            enc,
                            &SurfaceShadeRequest2d {
                                material_id: &span.binding.material_id,
                                overrides: &span.binding.overrides,
                                source_tex,
                                palette_tex,
                                palette_row: palette_tex.map(|_| pal_row_u16),
                                source_rect_px: [sx, sy, fw, fh],
                                dst_origin_px: [0, 0],
                            },
                            page_tex,
                        )
                        .is_err()
                    {
                        budget_fallbacks = budget_fallbacks.saturating_add(1);
                        continue;
                    }
                    existing.painted_in_epoch = cur_epoch;
                    repainted_frames = repainted_frames.saturating_add(1);
                } else {
                    reused_frames = reused_frames.saturating_add(1);
                }
                out_sprites[idx].source = ProxySpriteSource2d::Rgba { texture: page_tex };
                out_sprites[idx].texture_size = [fw, fh];
                out_sprites[idx].source_rect = [0, 0, fw, fh];
                continue;
            }

            if page_bytes > self.budget.0 {
                budget_fallbacks = budget_fallbacks.saturating_add(1);
                continue;
            }
            let max_before_insert = self.budget.0 - page_bytes;
            self.evict_down_to(gpu, max_before_insert, cur_frame);
            if self
                .total_bytes
                .checked_add(page_bytes)
                .is_none_or(|tot| tot > self.budget.0)
            {
                budget_fallbacks = budget_fallbacks.saturating_add(1);
                continue;
            }

            let page_tex = gpu.create_texture(&TextureDesc {
                label: format!("surface_cache2d_{}_{}x{}", span.binding.material_id, fw, fh),
                width: fw,
                height: fh,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT
                    | TextureUsage::SAMPLED
                    | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            })?;

            if materials
                .encode_surface_request(
                    gpu,
                    enc,
                    &SurfaceShadeRequest2d {
                        material_id: &span.binding.material_id,
                        overrides: &span.binding.overrides,
                        source_tex,
                        palette_tex,
                        palette_row: palette_tex.map(|_| pal_row_u16),
                        source_rect_px: [sx, sy, fw, fh],
                        dst_origin_px: [0, 0],
                    },
                    page_tex,
                )
                .is_err()
            {
                let _ = gpu.destroy_texture(page_tex);
                budget_fallbacks = budget_fallbacks.saturating_add(1);
                continue;
            }

            let key_digest = key.key_digest_u64();
            self.total_bytes = self.total_bytes.saturating_add(page_bytes);
            self.pages.insert(
                key,
                CachedSurfacePage2d {
                    texture: page_tex,
                    size_px: [fw, fh],
                    byte_size: page_bytes,
                    last_used_frame: cur_frame,
                    painted_in_epoch: cur_epoch,
                    key_digest,
                },
            );
            repainted_frames = repainted_frames.saturating_add(1);
            out_sprites[idx].source = ProxySpriteSource2d::Rgba { texture: page_tex };
            out_sprites[idx].texture_size = [fw, fh];
            out_sprites[idx].source_rect = [0, 0, fw, fh];
        }

        let report = SurfaceCacheReport2d {
            active_pages: u32::try_from(self.pages.len()).unwrap_or(u32::MAX),
            total_bytes: self.total_bytes,
            repainted_frames,
            reused_frames,
            budget_fallbacks,
        };
        self.last_report = report;
        Ok(report)
    }

    /// Destroys all cached GPU textures and resets byte accounting to `0`.
    pub fn clear(&mut self, gpu: &mut GpuDevice) {
        for (_, page) in std::mem::take(&mut self.pages) {
            let _ = gpu.destroy_texture(page.texture);
        }
        self.total_bytes = 0;
        self.last_report = SurfaceCacheReport2d::default();
    }

    /// Releases all GPU resources owned by this [`SurfaceCache2d`].
    pub fn destroy(mut self, gpu: &mut GpuDevice) {
        self.clear(gpu);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_cache_key_canonicalizes_nan_and_signed_zero_overrides() {
        let mut a = BTreeMap::new();
        a.insert("shift".to_owned(), Parameter::Float(0.0));
        a.insert(
            "tint".to_owned(),
            Parameter::Vec2([f32::from_bits(0x7fc0_0001), -0.0]),
        );

        let mut b = BTreeMap::new();
        b.insert("shift".to_owned(), Parameter::Float(-0.0));
        b.insert(
            "tint".to_owned(),
            Parameter::Vec2([f32::from_bits(0xffc0_0042), 0.0]),
        );

        assert_eq!(overrides_digest_u64(&a), overrides_digest_u64(&b));
    }
}
