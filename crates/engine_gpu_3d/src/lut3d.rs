//! Hardened Adobe `.cube` 3D Color-Grading LUT (`16×16×16` packed into a `256×16` WebGL2-safe
//! 2D strip texture) and built-in cinema grading presets for `TonemapPass`.
//!
//! - Uses a standard `256×16` `Rgba8Unorm` 2D texture (`16` blue slices side-by-side, `R` across
//!   each `16`-texel tile, `G` vertical) so trilinear 3D color grading works identically across
//!   WebGPU, Vulkan, GL, and WebGL2 (`GLSL ES 3.00`) without requiring 3D texture sampling.
//! - Parses standard Adobe `.cube` 3D LUT files (`TITLE`, `LUT_3D_SIZE`, `DOMAIN_MIN`,
//!   `DOMAIN_MAX`, comments) under explicit `u64` / `u32` policy caps (`AGENTS.md` Rule #10) and
//!   trilinearly resamples arbitrary cube sizes (`2..=64`, e.g. `17³` or `33³`) into our `16³`
//!   GPU strip deterministically.
//! - Encodes canonical `.cube` text and provides exact CPU trilinear lookup (`sample_cpu`) and a
//!   fixed-width cross-platform FNV-1a digest (`state_digest_u64`).

use std::fmt;

use serde::{Deserialize, Serialize};

/// Edge dimension `N` of the GPU 3D color LUT (`16×16×16 = 4,096` entries).
pub const COLOR_LUT_DIM_3D: u32 = 16;

/// Width in texels of the packed 2D LUT strip (`COLOR_LUT_DIM_3D * COLOR_LUT_DIM_3D = 256`).
pub const COLOR_LUT_STRIP_WIDTH_3D: u32 = COLOR_LUT_DIM_3D * COLOR_LUT_DIM_3D;

/// Height in texels of the packed 2D LUT strip (`16`).
pub const COLOR_LUT_STRIP_HEIGHT_3D: u32 = COLOR_LUT_DIM_3D;

/// Exact byte length of the tightly packed `Rgba8Unorm` 2D LUT strip (`256 × 16 × 4 = 16,384` B).
pub const COLOR_LUT_STRIP_BYTES_3D: usize = 256 * 16 * 4;

/// Hardened policy cap on untrusted `.cube` text input size (`2 MiB`, `AGENTS.md` Rule #10).
pub const MAX_CUBE_LUT_BYTES_3D: u64 = 2 * 1024 * 1024;

/// Hardened policy cap on `LUT_3D_SIZE` (`64` -> at most `262,144` entries).
pub const MAX_CUBE_LUT_DIM_3D: u32 = 64;

/// Built-in cinematic 3D color-grading LUT presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColorLutPreset3d {
    /// Neutral identity mapping (`output == input`).
    Identity,
    /// Blockbuster teal shadows & warm amber/orange highlights.
    TealOrange,
    /// Golden-hour warm sunlight wash with gentle filmic contrast.
    WarmGolden,
    /// High-contrast cinema noir monochrome with subtle cool shadow tint.
    Noir,
    /// High-saturation neon cyan/magenta split-tone look.
    Cyberpunk,
}

/// Structured error returned when parsing an untrusted Adobe `.cube` LUT fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ColorLutError3d {
    /// Input byte slice exceeded [`MAX_CUBE_LUT_BYTES_3D`].
    InputTooLarge {
        /// Actual byte length supplied.
        bytes: u64,
        /// Maximum allowed byte length.
        max_bytes: u64,
    },
    /// Input was not valid UTF-8 text.
    InvalidUtf8,
    /// File declared `LUT_1D_SIZE`, which is unsupported by the 3D LUT loader.
    Unsupported1dLut,
    /// `LUT_3D_SIZE` was missing, unparseable, or outside `2..=MAX_CUBE_LUT_DIM_3D`.
    InvalidDimension {
        /// Human-readable reason.
        detail: String,
    },
    /// `DOMAIN_MIN` / `DOMAIN_MAX` was malformed or inverted (`min >= max`).
    InvalidDomain {
        /// Human-readable reason.
        detail: String,
    },
    /// A data line did not contain 3 finite `f32` RGB values.
    MalformedEntry {
        /// 1-based source line number.
        line: u32,
        /// Human-readable reason.
        detail: String,
    },
    /// Total RGB entries did not match `dim³`.
    EntryCountMismatch {
        /// Expected `dim * dim * dim`.
        expected: u32,
        /// Actual number of parsed RGB triples.
        found: u32,
    },
}

impl fmt::Display for ColorLutError3d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputTooLarge { bytes, max_bytes } => write!(
                f,
                "cube LUT input ({bytes} bytes) exceeds maximum allowed ({max_bytes} bytes)"
            ),
            Self::InvalidUtf8 => write!(f, "cube LUT input is not valid UTF-8 text"),
            Self::Unsupported1dLut => write!(f, "1D cube LUTs (`LUT_1D_SIZE`) are not supported"),
            Self::InvalidDimension { detail } => write!(f, "invalid LUT_3D_SIZE: {detail}"),
            Self::InvalidDomain { detail } => write!(f, "invalid cube LUT domain: {detail}"),
            Self::MalformedEntry { line, detail } => {
                write!(f, "malformed cube LUT entry at line {line}: {detail}")
            }
            Self::EntryCountMismatch { expected, found } => {
                write!(
                    f,
                    "cube LUT entry count mismatch: expected {expected}, found {found}"
                )
            }
        }
    }
}

impl std::error::Error for ColorLutError3d {}

#[inline]
fn f32_to_u8_clamped(v: f32) -> u8 {
    let clamped = if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let scaled = (clamped * 255.0 + 0.5).floor();
    // Bounded to 0.0..=255.0 after clamp + floor.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let byte = scaled as u8;
    byte
}

#[inline]
fn dim_index_to_norm(idx: u32, dim: u32) -> f32 {
    let max_idx = dim.saturating_sub(1).max(1);
    let idx_f = f32::from(u16::try_from(idx).unwrap_or(u16::MAX));
    let max_f = f32::from(u16::try_from(max_idx).unwrap_or(u16::MAX));
    idx_f / max_f
}

/// Packed `16×16×16` 3D color-grading lookup table stored as a `256×16` `Rgba8Unorm` 2D strip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColorLut3d {
    title: String,
    rgba8_strip: Vec<u8>,
}

impl Default for ColorLut3d {
    fn default() -> Self {
        Self::identity()
    }
}

impl ColorLut3d {
    /// Builds an exact identity `16×16×16` LUT (`output == input`).
    #[must_use]
    pub fn identity() -> Self {
        Self::from_rgb_fn("Identity", |rgb| rgb)
    }

    /// Builds one of the built-in cinematic [`ColorLutPreset3d`] looks.
    #[must_use]
    pub fn preset(preset: ColorLutPreset3d) -> Self {
        match preset {
            ColorLutPreset3d::Identity => Self::identity(),
            ColorLutPreset3d::TealOrange => Self::from_rgb_fn("TealOrange", |rgb| {
                let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
                // Cool teal push in shadows, warm amber-orange push in midtones/highlights.
                let shadow_w = (1.0 - luma).powf(1.4);
                let high_w = luma.powf(1.2);
                let r = (rgb[0] * (1.0 + 0.24 * high_w - 0.30 * shadow_w) + 0.05 * high_w)
                    .clamp(0.0, 1.0);
                let g = (rgb[1] * (1.0 + 0.04 * high_w + 0.08 * shadow_w) + 0.02 * shadow_w)
                    .clamp(0.0, 1.0);
                let b = (rgb[2] * (1.0 - 0.36 * high_w + 0.34 * shadow_w) + 0.09 * shadow_w)
                    .clamp(0.0, 1.0);
                // Gentle filmic S-curve contrast.
                let scurve = |x: f32| {
                    let s = x * x * (3.0 - 2.0 * x);
                    x * 0.75 + s * 0.25
                };
                [scurve(r), scurve(g), scurve(b)]
            }),
            ColorLutPreset3d::WarmGolden => Self::from_rgb_fn("WarmGolden", |rgb| {
                let r = (rgb[0] * 1.16 + 0.04).clamp(0.0, 1.0);
                let g = (rgb[1] * 1.04 + 0.015).clamp(0.0, 1.0);
                let b = (rgb[2] * 0.76).clamp(0.0, 1.0);
                [r, g, b]
            }),
            ColorLutPreset3d::Noir => Self::from_rgb_fn("Noir", |rgb| {
                let luma = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]).clamp(0.0, 1.0);
                let contrasted = ((luma - 0.5) * 1.38 + 0.5).clamp(0.0, 1.0);
                let cool_shadow = (1.0 - contrasted) * 0.045;
                [
                    (contrasted * 0.96).clamp(0.0, 1.0),
                    (contrasted * 0.98 + cool_shadow * 0.35).clamp(0.0, 1.0),
                    (contrasted + cool_shadow).clamp(0.0, 1.0),
                ]
            }),
            ColorLutPreset3d::Cyberpunk => Self::from_rgb_fn("Cyberpunk", |rgb| {
                let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
                let high = luma.powf(0.85);
                let low = (1.0 - luma).powf(1.2);
                let r = (rgb[0] * (1.0 + 0.38 * high) + 0.07 * high).clamp(0.0, 1.0);
                let g = (rgb[1] * (0.72 + 0.24 * low) + 0.06 * low).clamp(0.0, 1.0);
                let b = (rgb[2] * 1.18 + 0.14 * low + 0.10 * high).clamp(0.0, 1.0);
                [r, g, b]
            }),
        }
    }

    /// Evaluates a deterministic sRGB color mapping function across the `16×16×16` lattice.
    #[must_use]
    pub fn from_rgb_fn(
        title: impl Into<String>,
        mut map_rgb: impl FnMut([f32; 3]) -> [f32; 3],
    ) -> Self {
        let mut rgba8_strip = vec![0u8; COLOR_LUT_STRIP_BYTES_3D];
        for b in 0..COLOR_LUT_DIM_3D {
            let bf = dim_index_to_norm(b, COLOR_LUT_DIM_3D);
            for g in 0..COLOR_LUT_DIM_3D {
                let gf = dim_index_to_norm(g, COLOR_LUT_DIM_3D);
                for r in 0..COLOR_LUT_DIM_3D {
                    let rf = dim_index_to_norm(r, COLOR_LUT_DIM_3D);
                    let out = map_rgb([rf, gf, bf]);
                    let x = b * COLOR_LUT_DIM_3D + r;
                    let y = g;
                    let px_idx = usize::try_from(y * COLOR_LUT_STRIP_WIDTH_3D + x)
                        .expect("256x16 LUT pixel index fits usize");
                    let byte_off = px_idx * 4;
                    rgba8_strip[byte_off] = f32_to_u8_clamped(out[0]);
                    rgba8_strip[byte_off + 1] = f32_to_u8_clamped(out[1]);
                    rgba8_strip[byte_off + 2] = f32_to_u8_clamped(out[2]);
                    rgba8_strip[byte_off + 3] = 255;
                }
            }
        }
        Self {
            title: title.into(),
            rgba8_strip,
        }
    }

    /// Hardened Adobe `.cube` 3D LUT parser (`LUT_3D_SIZE 2..=64`, optional `TITLE`, `DOMAIN_MIN`,
    /// `DOMAIN_MAX`). Automatically resamples arbitrary `N³` cubes via trilinear interpolation into
    /// our `16×16×16` GPU strip.
    pub fn parse_cube(bytes: &[u8]) -> Result<Self, ColorLutError3d> {
        let byte_len_u64 = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        if byte_len_u64 > MAX_CUBE_LUT_BYTES_3D {
            return Err(ColorLutError3d::InputTooLarge {
                bytes: byte_len_u64,
                max_bytes: MAX_CUBE_LUT_BYTES_3D,
            });
        }
        let text = std::str::from_utf8(bytes).map_err(|_| ColorLutError3d::InvalidUtf8)?;

        let mut title = String::from("ImportedCubeLut");
        let mut seen_title = false;
        let mut seen_domain_min = false;
        let mut seen_domain_max = false;
        let mut dim: Option<u32> = None;
        let mut domain_min = [0.0_f32; 3];
        let mut domain_max = [1.0_f32; 3];
        let mut entries: Vec<[f32; 3]> = Vec::new();
        let mut max_expected: Option<u32> = None;
        let mut data_started = false;

        for (line_idx, raw_line) in text.lines().enumerate() {
            let line_no = u32::try_from(line_idx.saturating_add(1)).unwrap_or(u32::MAX);
            let raw_trimmed = raw_line.trim();
            if raw_trimmed.is_empty() || raw_trimmed.starts_with('#') {
                continue;
            }
            if let Some(rest_raw) = raw_trimmed.strip_prefix("TITLE")
                && (rest_raw.is_empty() || rest_raw.starts_with(char::is_whitespace))
            {
                if data_started {
                    return Err(ColorLutError3d::MalformedEntry {
                        line: line_no,
                        detail: "TITLE directive cannot appear after LUT table data rows"
                            .to_owned(),
                    });
                }
                if seen_title {
                    return Err(ColorLutError3d::MalformedEntry {
                        line: line_no,
                        detail: "duplicate TITLE directive".to_owned(),
                    });
                }
                seen_title = true;
                let rest = rest_raw.trim_start();
                let extracted = if let Some(after_open) = rest.strip_prefix('"') {
                    let Some(end_q) = after_open.find('"') else {
                        return Err(ColorLutError3d::MalformedEntry {
                            line: line_no,
                            detail: "unterminated quote in TITLE directive".to_owned(),
                        });
                    };
                    let trailing = after_open[end_q + 1..].trim();
                    if !trailing.is_empty() && !trailing.starts_with('#') {
                        return Err(ColorLutError3d::MalformedEntry {
                            line: line_no,
                            detail: "unexpected trailing tokens after quoted TITLE".to_owned(),
                        });
                    }
                    after_open[..end_q].trim()
                } else {
                    let unquoted = rest.split('#').next().unwrap_or("").trim();
                    if unquoted.is_empty() || unquoted.contains('"') {
                        return Err(ColorLutError3d::MalformedEntry {
                            line: line_no,
                            detail: "malformed or empty TITLE directive".to_owned(),
                        });
                    }
                    unquoted
                };
                if !extracted.is_empty() {
                    title = extracted.to_owned();
                }
                continue;
            }
            let stripped = raw_trimmed.split('#').next().unwrap_or("").trim();
            if stripped.is_empty() {
                continue;
            }
            if stripped.starts_with("LUT_1D_SIZE") {
                return Err(ColorLutError3d::Unsupported1dLut);
            }
            if let Some(rest) = stripped.strip_prefix("LUT_3D_SIZE")
                && (rest.is_empty() || rest.starts_with(char::is_whitespace))
            {
                if data_started {
                    return Err(ColorLutError3d::MalformedEntry {
                        line: line_no,
                        detail: "LUT_3D_SIZE directive cannot appear after LUT table data rows"
                            .to_owned(),
                    });
                }
                if dim.is_some() {
                    return Err(ColorLutError3d::InvalidDimension {
                        detail: "duplicate LUT_3D_SIZE directive".to_owned(),
                    });
                }
                let parsed =
                    rest.trim()
                        .parse::<u32>()
                        .map_err(|_| ColorLutError3d::InvalidDimension {
                            detail: format!("cannot parse `{}` as u32", rest.trim()),
                        })?;
                if !(2..=MAX_CUBE_LUT_DIM_3D).contains(&parsed) {
                    return Err(ColorLutError3d::InvalidDimension {
                        detail: format!(
                            "size {parsed} outside allowed range 2..={MAX_CUBE_LUT_DIM_3D}"
                        ),
                    });
                }
                let total = parsed
                    .checked_mul(parsed)
                    .and_then(|v| v.checked_mul(parsed))
                    .ok_or_else(|| ColorLutError3d::InvalidDimension {
                        detail: "dimension cube overflowed u32".to_owned(),
                    })?;
                dim = Some(parsed);
                max_expected = Some(total);
                entries.reserve(usize::try_from(total).unwrap_or(0));
                continue;
            }
            if let Some(rest) = stripped.strip_prefix("DOMAIN_MIN")
                && (rest.is_empty() || rest.starts_with(char::is_whitespace))
            {
                if data_started {
                    return Err(ColorLutError3d::MalformedEntry {
                        line: line_no,
                        detail: "DOMAIN_MIN directive cannot appear after LUT table data rows"
                            .to_owned(),
                    });
                }
                if seen_domain_min {
                    return Err(ColorLutError3d::MalformedEntry {
                        line: line_no,
                        detail: "duplicate DOMAIN_MIN directive".to_owned(),
                    });
                }
                seen_domain_min = true;
                domain_min = parse_rgb_triple(rest, line_no)?;
                continue;
            }
            if let Some(rest) = stripped.strip_prefix("DOMAIN_MAX")
                && (rest.is_empty() || rest.starts_with(char::is_whitespace))
            {
                if data_started {
                    return Err(ColorLutError3d::MalformedEntry {
                        line: line_no,
                        detail: "DOMAIN_MAX directive cannot appear after LUT table data rows"
                            .to_owned(),
                    });
                }
                if seen_domain_max {
                    return Err(ColorLutError3d::MalformedEntry {
                        line: line_no,
                        detail: "duplicate DOMAIN_MAX directive".to_owned(),
                    });
                }
                seen_domain_max = true;
                domain_max = parse_rgb_triple(rest, line_no)?;
                continue;
            }

            let rgb = parse_rgb_triple(stripped, line_no)?;
            let Some(limit) = max_expected else {
                return Err(ColorLutError3d::InvalidDimension {
                    detail: format!("line {line_no}: LUT_3D_SIZE must precede RGB table data rows"),
                });
            };
            data_started = true;
            let current_len = u32::try_from(entries.len()).unwrap_or(u32::MAX);
            if current_len >= limit {
                return Err(ColorLutError3d::EntryCountMismatch {
                    expected: limit,
                    found: current_len.saturating_add(1),
                });
            }
            entries.push(rgb);
        }

        let Some(src_dim) = dim else {
            return Err(ColorLutError3d::InvalidDimension {
                detail: "missing LUT_3D_SIZE directive".to_owned(),
            });
        };
        let expected = max_expected.unwrap_or(0);
        let found = u32::try_from(entries.len()).unwrap_or(u32::MAX);
        if found != expected {
            return Err(ColorLutError3d::EntryCountMismatch { expected, found });
        }
        for c in 0..3 {
            if !domain_min[c].is_finite()
                || !domain_max[c].is_finite()
                || domain_max[c] <= domain_min[c]
            {
                return Err(ColorLutError3d::InvalidDomain {
                    detail: format!(
                        "channel {c} has invalid range [{}..{}]",
                        domain_min[c], domain_max[c]
                    ),
                });
            }
        }

        // Resample source N^3 lattice (R fastest, G middle, B slowest per Adobe .cube spec)
        // into our 16x16x16 GPU strip with exact domain mapping and trilinear interpolation.
        let sample_src = |rgb_in: [f32; 3]| -> [f32; 3] {
            let mut uvw = [0.0_f32; 3];
            for c in 0..3 {
                let lo = f64::from(domain_min[c]);
                let hi = f64::from(domain_max[c]);
                let span = hi - lo;
                #[allow(clippy::cast_possible_truncation)]
                {
                    uvw[c] = ((f64::from(rgb_in[c]) - lo) / span).clamp(0.0, 1.0) as f32;
                }
            }
            trilinear_sample_cube(&entries, src_dim, uvw)
        };

        Ok(Self::from_rgb_fn(title, sample_src))
    }

    /// Encodes this `16×16×16` LUT as canonical Adobe `.cube` text.
    #[must_use]
    pub fn encode_cube(&self) -> String {
        let mut out = String::with_capacity(COLOR_LUT_STRIP_BYTES_3D * 6);
        let safe_title: String = self
            .title
            .chars()
            .filter(|c| *c != '\r' && *c != '\n' && *c != '"')
            .collect();
        out.push_str("TITLE \"");
        out.push_str(if safe_title.is_empty() {
            "PatinaColorLut"
        } else {
            &safe_title
        });
        out.push_str("\"\nLUT_3D_SIZE 16\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n");

        for b in 0..COLOR_LUT_DIM_3D {
            for g in 0..COLOR_LUT_DIM_3D {
                for r in 0..COLOR_LUT_DIM_3D {
                    let x = b * COLOR_LUT_DIM_3D + r;
                    let y = g;
                    let off = usize::try_from(y * COLOR_LUT_STRIP_WIDTH_3D + x)
                        .expect("LUT index fits usize")
                        * 4;
                    let rf = f32::from(self.rgba8_strip[off]) / 255.0;
                    let gf = f32::from(self.rgba8_strip[off + 1]) / 255.0;
                    let bf = f32::from(self.rgba8_strip[off + 2]) / 255.0;
                    out.push_str(&format!("{rf:.6} {gf:.6} {bf:.6}\n"));
                }
            }
        }
        out
    }

    /// Human-readable title metadata from preset or `.cube` `TITLE` header.
    #[must_use]
    pub fn title(&self) -> &str {
        &self.title
    }

    /// Tightly packed `256×16` `Rgba8Unorm` strip bytes ready for `GpuDevice::write_texture_2d`.
    #[must_use]
    pub fn strip_rgba8(&self) -> &[u8] {
        &self.rgba8_strip
    }

    /// Exact CPU trilinear lookup matching `sample_color_lut_3d` inside `TONEMAP_WGSL`.
    #[must_use]
    pub fn sample_cpu(&self, srgb: [f32; 3]) -> [f32; 3] {
        let mut cube = Vec::with_capacity(4096);
        for b in 0..COLOR_LUT_DIM_3D {
            for g in 0..COLOR_LUT_DIM_3D {
                for r in 0..COLOR_LUT_DIM_3D {
                    let x = b * COLOR_LUT_DIM_3D + r;
                    let y = g;
                    let off = usize::try_from(y * COLOR_LUT_STRIP_WIDTH_3D + x)
                        .expect("LUT index fits usize")
                        * 4;
                    cube.push([
                        f32::from(self.rgba8_strip[off]) / 255.0,
                        f32::from(self.rgba8_strip[off + 1]) / 255.0,
                        f32::from(self.rgba8_strip[off + 2]) / 255.0,
                    ]);
                }
            }
        }
        trilinear_sample_cube(&cube, COLOR_LUT_DIM_3D, srgb)
    }

    /// Deterministic cross-width FNV-1a 64-bit digest over title metadata and the `16×16×16` strip bytes.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(&u64::try_from(self.title.len()).unwrap_or(0).to_le_bytes());
        mix(self.title.as_bytes());
        mix(&self.rgba8_strip);
        h
    }
}

fn parse_rgb_triple(s: &str, line: u32) -> Result<[f32; 3], ColorLutError3d> {
    let mut parts = s.split_whitespace();
    let mut vals = [0.0_f32; 3];
    for (idx, dst) in vals.iter_mut().enumerate() {
        let Some(tok) = parts.next() else {
            return Err(ColorLutError3d::MalformedEntry {
                line,
                detail: format!("expected 3 floats, got {idx}"),
            });
        };
        let v = tok
            .parse::<f32>()
            .map_err(|_| ColorLutError3d::MalformedEntry {
                line,
                detail: format!("invalid float `{tok}`"),
            })?;
        if !v.is_finite() {
            return Err(ColorLutError3d::MalformedEntry {
                line,
                detail: format!("non-finite float `{tok}`"),
            });
        }
        *dst = v;
    }
    if parts.next().is_some() {
        return Err(ColorLutError3d::MalformedEntry {
            line,
            detail: "unexpected trailing tokens on RGB line".to_owned(),
        });
    }
    Ok(vals)
}

fn trilinear_sample_cube(entries: &[[f32; 3]], dim: u32, uvw_in: [f32; 3]) -> [f32; 3] {
    let max_idx_u32 = dim.saturating_sub(1);
    let max_idx_f = f32::from(u16::try_from(max_idx_u32).unwrap_or(u16::MAX));

    let axis = |v: f32| -> (u32, u32, f32) {
        let vc = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
        let scaled = vc * max_idx_f;
        let lo_f = scaled.floor();
        // Bounded to 0.0..=max_idx_f (<= 63.0).
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let i0 = (lo_f as u32).min(max_idx_u32);
        let i1 = (i0 + 1).min(max_idx_u32);
        let frac = (scaled - lo_f).clamp(0.0, 1.0);
        (i0, i1, frac)
    };

    let (r0, r1, fr) = axis(uvw_in[0]);
    let (g0, g1, fg) = axis(uvw_in[1]);
    let (b0, b1, fb) = axis(uvw_in[2]);

    let at = |r: u32, g: u32, b: u32| -> [f64; 3] {
        let idx = usize::try_from((b * dim + g) * dim + r).expect("cube index fits usize");
        let e = entries[idx];
        [f64::from(e[0]), f64::from(e[1]), f64::from(e[2])]
    };

    let lerp3 = |a: [f64; 3], b: [f64; 3], t: f32| -> [f64; 3] {
        let td = f64::from(t);
        [
            a[0] * (1.0 - td) + b[0] * td,
            a[1] * (1.0 - td) + b[1] * td,
            a[2] * (1.0 - td) + b[2] * td,
        ]
    };

    let c000 = at(r0, g0, b0);
    let c100 = at(r1, g0, b0);
    let c010 = at(r0, g1, b0);
    let c110 = at(r1, g1, b0);
    let c001 = at(r0, g0, b1);
    let c101 = at(r1, g0, b1);
    let c011 = at(r0, g1, b1);
    let c111 = at(r1, g1, b1);

    let c00 = lerp3(c000, c100, fr);
    let c10 = lerp3(c010, c110, fr);
    let c01 = lerp3(c001, c101, fr);
    let c11 = lerp3(c011, c111, fr);

    let c0 = lerp3(c00, c10, fg);
    let c1 = lerp3(c01, c11, fg);
    let out = lerp3(c0, c1, fb);
    #[allow(clippy::cast_possible_truncation)]
    [
        out[0].clamp(0.0, 1.0) as f32,
        out[1].clamp(0.0, 1.0) as f32,
        out[2].clamp(0.0, 1.0) as f32,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_lut_roundtrips_cube_format_and_preserves_colors() {
        let id = ColorLut3d::identity();
        assert_eq!(id.strip_rgba8().len(), COLOR_LUT_STRIP_BYTES_3D);
        let cube_text = id.encode_cube();
        let reparsed = ColorLut3d::parse_cube(cube_text.as_bytes()).expect("reparse encoded .cube");
        assert_eq!(id.strip_rgba8(), reparsed.strip_rgba8());
        assert_eq!(id.state_digest_u64(), reparsed.state_digest_u64());

        for probe in [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.25, 0.50, 0.75],
            [0.83, 0.19, 0.42],
        ] {
            let sampled = reparsed.sample_cpu(probe);
            for c in 0..3 {
                assert!(
                    (sampled[c] - probe[c]).abs() <= 0.005,
                    "identity LUT drifted on channel {c}: in={} out={}",
                    probe[c],
                    sampled[c]
                );
            }
        }
    }

    #[test]
    fn arbitrary_17_cubed_lut_resamples_cleanly_and_presets_are_distinct() {
        // Synthesize a 17x17x17 .cube LUT with R<->B channel swap + comments + explicit domain.
        let mut cube = String::from(
            "# Synthetic 17^3 swap LUT\nTITLE \"SwapRB17\"\nLUT_3D_SIZE 17\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n",
        );
        for b in 0..17u32 {
            for g in 0..17u32 {
                for r in 0..17u32 {
                    let rf = f32::from(u16::try_from(r).unwrap()) / 16.0;
                    let gf = f32::from(u16::try_from(g).unwrap()) / 16.0;
                    let bf = f32::from(u16::try_from(b).unwrap()) / 16.0;
                    cube.push_str(&format!("{bf:.6} {gf:.6} {rf:.6}\n"));
                }
            }
        }
        let lut = ColorLut3d::parse_cube(cube.as_bytes()).expect("parse 17^3 .cube");
        assert_eq!(lut.title(), "SwapRB17");
        let out = lut.sample_cpu([0.90, 0.40, 0.15]);
        assert!(
            (out[0] - 0.15).abs() < 0.02,
            "expected swapped R~0.15, got {}",
            out[0]
        );
        assert!(
            (out[1] - 0.40).abs() < 0.02,
            "expected G~0.40, got {}",
            out[1]
        );
        assert!(
            (out[2] - 0.90).abs() < 0.02,
            "expected swapped B~0.90, got {}",
            out[2]
        );

        let presets = [
            ColorLutPreset3d::Identity,
            ColorLutPreset3d::TealOrange,
            ColorLutPreset3d::WarmGolden,
            ColorLutPreset3d::Noir,
            ColorLutPreset3d::Cyberpunk,
        ];
        let digests: Vec<u64> = presets
            .iter()
            .map(|&p| ColorLut3d::preset(p).state_digest_u64())
            .collect();
        for i in 0..digests.len() {
            for j in (i + 1)..digests.len() {
                assert_ne!(
                    digests[i], digests[j],
                    "presets {:?} and {:?} must have distinct LUT digests",
                    presets[i], presets[j]
                );
            }
        }
    }

    #[test]
    fn hardened_cube_parser_rejects_malformed_oversized_and_bad_dimension_inputs() {
        assert!(matches!(
            ColorLut3d::parse_cube(b"LUT_1D_SIZE 32\n0 0 0\n"),
            Err(ColorLutError3d::Unsupported1dLut)
        ));
        assert!(matches!(
            ColorLut3d::parse_cube(b"LUT_3D_SIZE 1\n0 0 0\n"),
            Err(ColorLutError3d::InvalidDimension { .. })
        ));
        assert!(matches!(
            ColorLut3d::parse_cube(b"LUT_3D_SIZE 65\n"),
            Err(ColorLutError3d::InvalidDimension { .. })
        ));
        assert!(matches!(
            ColorLut3d::parse_cube(b"LUT_3D_SIZE 2\n0 0 0\nNaN 0 0\n"),
            Err(ColorLutError3d::MalformedEntry { .. })
        ));
        assert!(matches!(
            ColorLut3d::parse_cube(b"LUT_3D_SIZE 2\n0 0 0\n"),
            Err(ColorLutError3d::EntryCountMismatch {
                expected: 8,
                found: 1
            })
        ));
        assert!(matches!(
            ColorLut3d::parse_cube(
                b"LUT_3D_SIZE 2\nDOMAIN_MIN 1.0 0.0 0.0\nDOMAIN_MAX 0.5 1.0 1.0\n\
                  0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n"
            ),
            Err(ColorLutError3d::InvalidDomain { .. })
        ));
        let oversized = vec![b' '; usize::try_from(MAX_CUBE_LUT_BYTES_3D + 1).unwrap()];
        assert!(matches!(
            ColorLut3d::parse_cube(&oversized),
            Err(ColorLutError3d::InputTooLarge { .. })
        ));
    }
}
