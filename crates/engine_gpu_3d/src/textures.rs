//! Deterministic procedural PBR texture sets (Albedo + Tangent-Space Normal + ORM).
//!
//! All textures are seamlessly tileable `Rgba8Unorm` byte buffers generated deterministically
//! with zero external asset files or platform RNG dependencies:
//! - `albedo_rgba8`: sRGB-encoded RGBA albedo (decoded to linear in fragment shader).
//! - `normal_rgba8`: linear tangent-space unit normal mapped to `[0..255]` (`[128, 128, 255]` = flat `+Z`).
//! - `orm_rgba8`: linear packed **O**cclusion (R), **R**oughness (G), **M**etallic (B).

/// Complete 3-map PBR texture bundle ready to upload into [`crate::Renderer3d`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PbrTextureSet {
    /// Width in texels (`>= 8`).
    pub width: u32,
    /// Height in texels (`>= 8`).
    pub height: u32,
    /// sRGB RGBA8 albedo bytes (`width * height * 4`).
    pub albedo_rgba8: Vec<u8>,
    /// Tangent-space RGBA8 normal bytes (`width * height * 4`).
    pub normal_rgba8: Vec<u8>,
    /// Linear RGBA8 packed Occlusion (R), Roughness (G), Metallic (B) (`width * height * 4`).
    pub orm_rgba8: Vec<u8>,
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#[inline]
fn f32_to_u8_clamped(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Hardened policy cap on `heightfield_to_normal_rgba8` width and height (`4096` texels).
pub const MAX_NORMAL_MAP_DIM_3D: u32 = 4096;

/// Converts a seamlessly tiled scalar heightfield (`0.0..=1.0`) into an RGBA8 tangent-space
/// normal map using a 3×3 wrap-around Sobel filter.
///
/// Returns an empty `Vec` if `width` or `height` is `0`, exceeds [`MAX_NORMAL_MAP_DIM_3D`], or
/// `heights.len() != width * height`.
#[must_use]
pub fn heightfield_to_normal_rgba8(
    width: u32,
    height: u32,
    heights: &[f32],
    strength: f32,
) -> Vec<u8> {
    if width == 0 || height == 0 || width > MAX_NORMAL_MAP_DIM_3D || height > MAX_NORMAL_MAP_DIM_3D
    {
        return Vec::new();
    }
    let Some(expected) = u64::from(width).checked_mul(u64::from(height)) else {
        return Vec::new();
    };
    if u64::try_from(heights.len()).ok() != Some(expected) {
        return Vec::new();
    }
    let Ok(w) = usize::try_from(width) else {
        return Vec::new();
    };
    let Ok(h) = usize::try_from(height) else {
        return Vec::new();
    };
    let Some(byte_len) = w.checked_mul(h).and_then(|px| px.checked_mul(4)) else {
        return Vec::new();
    };
    let clean_strength = if strength.is_finite() { strength } else { 0.0 };
    let mut out = vec![0u8; byte_len];
    let sample = |x: usize, y: usize| -> f32 {
        let sx = x % w;
        let sy = y % h;
        let v = heights.get(sy * w + sx).copied().unwrap_or(0.0);
        if v.is_finite() { v } else { 0.0 }
    };

    for y in 0..h {
        let ym = (y + h - 1) % h;
        let yp = (y + 1) % h;
        for x in 0..w {
            let xm = (x + w - 1) % w;
            let xp = (x + 1) % w;

            let tl = sample(xm, ym);
            let t = sample(x, ym);
            let tr = sample(xp, ym);
            let l = sample(xm, y);
            let r = sample(xp, y);
            let bl = sample(xm, yp);
            let b = sample(x, yp);
            let br = sample(xp, yp);

            let dx = f64::from(tr) + 2.0 * f64::from(r) + f64::from(br)
                - (f64::from(tl) + 2.0 * f64::from(l) + f64::from(bl));
            let dy = f64::from(bl) + 2.0 * f64::from(b) + f64::from(br)
                - (f64::from(tl) + 2.0 * f64::from(t) + f64::from(tr));

            let s_f64 = f64::from(clean_strength);
            let mut nx = -dx * s_f64;
            let mut ny = -dy * s_f64;
            let mut nz = 1.0_f64;
            let max_abs = nx.abs().max(ny.abs()).max(1.0);
            if max_abs > 1.0e100 {
                let inv_m = 1.0 / max_abs;
                nx *= inv_m;
                ny *= inv_m;
                nz *= inv_m;
            }
            let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();

            let base = (y * w + x) * 4;
            #[allow(clippy::cast_possible_truncation)]
            {
                out[base] = f32_to_u8_clamped((nx * inv_len * 0.5 + 0.5) as f32);
                out[base + 1] = f32_to_u8_clamped((ny * inv_len * 0.5 + 0.5) as f32);
                out[base + 2] = f32_to_u8_clamped((nz * inv_len * 0.5 + 0.5) as f32);
            }
            out[base + 3] = 255;
        }
    }
    out
}

/// Deterministic integer hash in `0.0..=1.0` for repeatable micro-surface grain.
fn hash2d(x: u32, y: u32) -> f32 {
    let mut n = x
        .wrapping_mul(374_761_393)
        .wrapping_add(y.wrapping_mul(668_265_263));
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    let bits = (n ^ (n >> 16)) & 0xFFFF;
    f32::from(u16::try_from(bits).unwrap_or(0)) / 65_535.0
}

/// Generates a carved masonry terracotta/stone PBR texture set with mortar bevel normals & AO.
#[must_use]
pub fn generate_brushed_stone_textures(size: u32) -> PbrTextureSet {
    let dim = size.clamp(16, 256);
    let dim_u = usize::try_from(dim).unwrap_or(64);
    let dim_f = f32::from(u16::try_from(dim).unwrap_or(64));

    let mut heights = vec![0.0f32; dim_u * dim_u];
    let mut albedo = vec![0u8; dim_u * dim_u * 4];
    let mut orm = vec![0u8; dim_u * dim_u * 4];

    for y in 0..dim {
        let v = f32::from(u16::try_from(y).unwrap_or(0)) / dim_f;
        let row_f = (v * 4.0).fract();
        let row_idx = y.saturating_mul(4) / dim;
        let stagger = if (row_idx & 1) == 1 { 0.5 } else { 0.0 };
        for x in 0..dim {
            let u = f32::from(u16::try_from(x).unwrap_or(0)) / dim_f;
            let col_f = (u * 4.0 + stagger).fract();

            // Smoothly beveled mortar joints around each tile
            let edge_x = col_f.min(1.0 - col_f);
            let edge_y = row_f.min(1.0 - row_f);
            let border = edge_x.min(edge_y);
            let bevel = ((border - 0.05) / 0.09).clamp(0.0, 1.0);
            let grain = (hash2d(x, y) - 0.5) * 0.10;
            let h = (bevel * 0.85 + grain + 0.15).clamp(0.0, 1.0);

            let idx = usize::try_from(y * dim + x).unwrap_or(0);
            heights[idx] = h;

            // Warm terracotta/sandstone stone color darkened in mortar joints
            let tone = 0.72 + 0.28 * bevel + grain * 0.45;
            let base = idx * 4;
            albedo[base] = f32_to_u8_clamped(0.95 * tone);
            albedo[base + 1] = f32_to_u8_clamped(0.78 * tone);
            albedo[base + 2] = f32_to_u8_clamped(0.70 * tone);
            albedo[base + 3] = 255;

            // ORM: R=AO (dark in mortar), G=roughness (higher in mortar), B=metallic (low)
            let ao = 0.45 + 0.55 * bevel;
            let roughness = 0.85 - 0.42 * bevel + grain * 0.15;
            let metallic = 0.08 * bevel;
            orm[base] = f32_to_u8_clamped(ao);
            orm[base + 1] = f32_to_u8_clamped(roughness);
            orm[base + 2] = f32_to_u8_clamped(metallic);
            orm[base + 3] = 255;
        }
    }

    let normal = heightfield_to_normal_rgba8(dim, dim, &heights, 2.8);
    PbrTextureSet {
        width: dim,
        height: dim,
        albedo_rgba8: albedo,
        normal_rgba8: normal,
        orm_rgba8: orm,
    }
}

/// Generates a riveted brushed-metal PBR texture set with domed rivet normals & high metallic ORM.
#[must_use]
pub fn generate_riveted_metal_textures(size: u32) -> PbrTextureSet {
    let dim = size.clamp(16, 256);
    let dim_u = usize::try_from(dim).unwrap_or(64);
    let dim_f = f32::from(u16::try_from(dim).unwrap_or(64));

    let mut heights = vec![0.0f32; dim_u * dim_u];
    let mut albedo = vec![0u8; dim_u * dim_u * 4];
    let mut orm = vec![0u8; dim_u * dim_u * 4];

    for y in 0..dim {
        let v = f32::from(u16::try_from(y).unwrap_or(0)) / dim_f;
        let streak = (hash2d(0, y) - 0.5) * 0.08;
        for x in 0..dim {
            let u = f32::from(u16::try_from(x).unwrap_or(0)) / dim_f;
            let cell_u = (u * 4.0).fract() - 0.5;
            let cell_v = (v * 4.0).fract() - 0.5;
            let dist = (cell_u * cell_u + cell_v * cell_v).sqrt();
            // Raised hemispherical rivet bump in the center of each 4x4 sub-panel
            let rivet = if dist < 0.22 {
                (1.0 - (dist / 0.22).powi(2)).sqrt() * 0.65
            } else {
                0.0
            };
            let seam_u = (u * 2.0).fract().min(1.0 - (u * 2.0).fract());
            let seam_v = (v * 2.0).fract().min(1.0 - (v * 2.0).fract());
            let seam = (seam_u.min(seam_v) / 0.05).clamp(0.0, 1.0);
            let h = (0.35 * seam + rivet + streak).clamp(0.0, 1.0);

            let idx = usize::try_from(y * dim + x).unwrap_or(0);
            heights[idx] = h;

            let tone = 0.78 + 0.22 * seam + rivet * 0.20 + streak * 0.5;
            let base = idx * 4;
            albedo[base] = f32_to_u8_clamped(0.92 * tone);
            albedo[base + 1] = f32_to_u8_clamped(0.94 * tone);
            albedo[base + 2] = f32_to_u8_clamped(0.98 * tone);
            albedo[base + 3] = 255;

            let ao = (0.55 + 0.45 * seam).min(1.0);
            let roughness = (0.45 - 0.20 * seam - 0.15 * rivet).clamp(0.12, 0.85);
            let metallic = (0.65 + 0.30 * seam).clamp(0.0, 1.0);
            orm[base] = f32_to_u8_clamped(ao);
            orm[base + 1] = f32_to_u8_clamped(roughness);
            orm[base + 2] = f32_to_u8_clamped(metallic);
            orm[base + 3] = 255;
        }
    }

    let normal = heightfield_to_normal_rgba8(dim, dim, &heights, 3.2);
    PbrTextureSet {
        width: dim,
        height: dim,
        albedo_rgba8: albedo,
        normal_rgba8: normal,
        orm_rgba8: orm,
    }
}

/// Generates a stylized painterly banded cel texture set with subtle beveled normal grooves.
#[must_use]
pub fn generate_painted_cel_textures(size: u32) -> PbrTextureSet {
    let dim = size.clamp(16, 256);
    let dim_u = usize::try_from(dim).unwrap_or(64);
    let dim_f = f32::from(u16::try_from(dim).unwrap_or(64));

    let mut heights = vec![0.0f32; dim_u * dim_u];
    let mut albedo = vec![0u8; dim_u * dim_u * 4];
    let mut orm = vec![0u8; dim_u * dim_u * 4];

    for y in 0..dim {
        let v = f32::from(u16::try_from(y).unwrap_or(0)) / dim_f;
        for x in 0..dim {
            let u = f32::from(u16::try_from(x).unwrap_or(0)) / dim_f;
            let wave = ((u * 2.0 + v * 2.0) * std::f32::consts::TAU).sin();
            let band = if wave > 0.25 { 1.0 } else { 0.84 };
            let h = 0.5 + 0.25 * wave;

            let idx = usize::try_from(y * dim + x).unwrap_or(0);
            heights[idx] = h;

            let base = idx * 4;
            albedo[base] = f32_to_u8_clamped(band);
            albedo[base + 1] = f32_to_u8_clamped(0.98 * band);
            albedo[base + 2] = f32_to_u8_clamped(1.0 * band);
            albedo[base + 3] = 255;

            orm[base] = 255;
            orm[base + 1] = 100;
            orm[base + 2] = 0;
            orm[base + 3] = 255;
        }
    }

    let normal = heightfield_to_normal_rgba8(dim, dim, &heights, 1.4);
    PbrTextureSet {
        width: dim,
        height: dim,
        albedo_rgba8: albedo,
        normal_rgba8: normal,
        orm_rgba8: orm,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procedural_pbr_textures_have_exact_sizes_and_non_flat_normals() {
        for set in [
            generate_brushed_stone_textures(32),
            generate_riveted_metal_textures(32),
            generate_painted_cel_textures(32),
        ] {
            let expected = 32 * 32 * 4;
            assert_eq!(set.albedo_rgba8.len(), expected);
            assert_eq!(set.normal_rgba8.len(), expected);
            assert_eq!(set.orm_rgba8.len(), expected);
            // Verify normal map has real non-flat X/Y slopes (not all [128, 128, 255]).
            let non_flat = set
                .normal_rgba8
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[0].abs_diff(128) > 12 || px[1].abs_diff(128) > 12)
                .count();
            assert!(
                non_flat > 64,
                "expected real normal-map slope texels, got {non_flat}"
            );
        }
    }
}
