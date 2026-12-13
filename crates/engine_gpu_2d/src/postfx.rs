//! 2D Post-FX bloom glow, color grading, hardened `.cube` 3D color-grading LUTs (`16×16×16`
//! packed into a `256×16` WebGL2-safe strip), retro CRT scanlines & curvature, radial vignette,
//! and screen flash/fade passes (`ShaderTier::WebGl2Compat` — identical across Vulkan, GL, WebGPU,
//! and WebGL2).

use std::fmt;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// Edge dimension `N` of the 2D GPU 3D color-grading LUT (`16×16×16 = 4,096` entries).
pub const COLOR_LUT_DIM_2D: u32 = 16;

/// Width in texels of the packed 2D LUT strip (`16 × 16 = 256`).
pub const COLOR_LUT_STRIP_WIDTH_2D: u32 = COLOR_LUT_DIM_2D * COLOR_LUT_DIM_2D;

/// Height in texels of the packed 2D LUT strip (`16`).
pub const COLOR_LUT_STRIP_HEIGHT_2D: u32 = COLOR_LUT_DIM_2D;

/// Exact byte length of the packed `256×16` `Rgba8Unorm` LUT strip (`16,384` bytes).
pub const COLOR_LUT_STRIP_BYTES_2D: usize = 256 * 16 * 4;

/// Hardened policy cap on untrusted `.cube` input bytes (`2 MiB`, `AGENTS.md` Rule #10).
pub const MAX_CUBE_LUT_BYTES_2D: u64 = 2 * 1024 * 1024;

/// Hardened policy cap on `LUT_3D_SIZE` (`64` -> up to `262,144` source entries).
pub const MAX_CUBE_LUT_DIM_2D: u32 = 64;

/// Built-in 2D artistic & retro color-grading LUT presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColorLutPreset2d {
    /// Neutral mathematical identity (`output == input`).
    Identity,
    /// Iconic 4-shade olive-green retro handheld LCD palette (`#0f380f .. #9bbc0f`).
    GameBoyClassic,
    /// Warm golden-hour sunset wash.
    SunsetWarm,
    /// Cool moonlit midnight palette preserving bright highlights.
    MoonlitNight,
    /// High-contrast monochrome film noir.
    Noir,
    /// Synthwave magenta/cyan neon split-tone.
    CyberNeon,
}

/// Structured error returned when parsing an untrusted Adobe `.cube` 3D LUT fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ColorLutError2d {
    /// Input exceeded [`MAX_CUBE_LUT_BYTES_2D`].
    InputTooLarge {
        /// Actual byte length supplied.
        bytes: u64,
        /// Policy maximum in bytes.
        max_bytes: u64,
    },
    /// Input was not valid UTF-8 text.
    InvalidUtf8,
    /// `LUT_1D_SIZE` is unsupported by the 3D LUT loader.
    Unsupported1dLut,
    /// `LUT_3D_SIZE` was missing, unparseable, or outside `2..=MAX_CUBE_LUT_DIM_2D`.
    InvalidDimension {
        /// Human-readable detail.
        detail: String,
    },
    /// `DOMAIN_MIN` / `DOMAIN_MAX` was invalid or inverted.
    InvalidDomain {
        /// Human-readable detail.
        detail: String,
    },
    /// A data line did not contain 3 finite floats.
    MalformedEntry {
        /// 1-based line number.
        line: u32,
        /// Human-readable detail.
        detail: String,
    },
    /// Number of RGB triples did not match `dim³`.
    EntryCountMismatch {
        /// Expected entry count (`dim³`).
        expected: u32,
        /// Actual entry count parsed.
        found: u32,
    },
}

impl fmt::Display for ColorLutError2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputTooLarge { bytes, max_bytes } => {
                write!(
                    f,
                    "2D cube LUT ({bytes} bytes) exceeds cap ({max_bytes} bytes)"
                )
            }
            Self::InvalidUtf8 => write!(f, "2D cube LUT is not valid UTF-8"),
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

impl std::error::Error for ColorLutError2d {}

#[inline]
fn f32_to_u8_clamped_2d(v: f32) -> u8 {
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

/// Packed `16×16×16` 3D color-grading LUT stored as a WebGL2-safe `256×16` `Rgba8Unorm` 2D strip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColorLut2d {
    title: String,
    rgba8_strip: Vec<u8>,
}

impl Default for ColorLut2d {
    fn default() -> Self {
        Self::identity()
    }
}

impl ColorLut2d {
    /// Builds an exact identity `16×16×16` LUT (`output == input`).
    #[must_use]
    pub fn identity() -> Self {
        Self::from_rgb_fn("Identity", |rgb| rgb)
    }

    /// Builds one of the built-in 2D / retro [`ColorLutPreset2d`] looks.
    #[must_use]
    pub fn preset(preset: ColorLutPreset2d) -> Self {
        match preset {
            ColorLutPreset2d::Identity => Self::identity(),
            ColorLutPreset2d::GameBoyClassic => Self::from_rgb_fn("GameBoyClassic", |rgb| {
                // Smoothly quantized 4-shade classic handheld olive-green palette:
                // #0f380f -> #306230 -> #8bac0f -> #9bbc0f
                const PAL: [[f32; 3]; 4] = [
                    [15.0 / 255.0, 56.0 / 255.0, 15.0 / 255.0],
                    [48.0 / 255.0, 98.0 / 255.0, 48.0 / 255.0],
                    [139.0 / 255.0, 172.0 / 255.0, 15.0 / 255.0],
                    [155.0 / 255.0, 188.0 / 255.0, 15.0 / 255.0],
                ];
                let luma = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]).clamp(0.0, 1.0);
                let scaled = luma * 3.0;
                let idx_f = scaled.floor();
                // Bounded to 0.0..=3.0.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let i0 = (idx_f as usize).min(3);
                let i1 = (i0 + 1).min(3);
                let frac = (scaled - idx_f).clamp(0.0, 1.0);
                // Sigmoid-sharpened ramp preserves crisp pixel-art shade bands while avoiding harsh noise.
                let t = frac * frac * (3.0 - 2.0 * frac);
                [
                    PAL[i0][0] + (PAL[i1][0] - PAL[i0][0]) * t,
                    PAL[i0][1] + (PAL[i1][1] - PAL[i0][1]) * t,
                    PAL[i0][2] + (PAL[i1][2] - PAL[i0][2]) * t,
                ]
            }),
            ColorLutPreset2d::SunsetWarm => Self::from_rgb_fn("SunsetWarm", |rgb| {
                [
                    (rgb[0] * 1.18 + 0.05).clamp(0.0, 1.0),
                    (rgb[1] * 1.02 + 0.01).clamp(0.0, 1.0),
                    (rgb[2] * 0.72).clamp(0.0, 1.0),
                ]
            }),
            ColorLutPreset2d::MoonlitNight => Self::from_rgb_fn("MoonlitNight", |rgb| {
                let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
                let r = (rgb[0] * 0.56 + luma * 0.06).clamp(0.0, 1.0);
                let g = (rgb[1] * 0.72 + luma * 0.08).clamp(0.0, 1.0);
                let b = (rgb[2] * 1.08 + 0.14 * (1.0 - luma * 0.5)).clamp(0.0, 1.0);
                [r, g, b]
            }),
            ColorLutPreset2d::Noir => Self::from_rgb_fn("Noir", |rgb| {
                let luma = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]).clamp(0.0, 1.0);
                let c = ((luma - 0.5) * 1.35 + 0.5).clamp(0.0, 1.0);
                [c * 0.97, c * 0.98, c]
            }),
            ColorLutPreset2d::CyberNeon => Self::from_rgb_fn("CyberNeon", |rgb| {
                let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
                let r = (rgb[0] * (1.05 + 0.32 * luma) + 0.06 * luma).clamp(0.0, 1.0);
                let g =
                    (rgb[1] * (0.76 + 0.22 * (1.0 - luma)) + 0.05 * (1.0 - luma)).clamp(0.0, 1.0);
                let b = (rgb[2] * 1.18 + 0.12).clamp(0.0, 1.0);
                [r, g, b]
            }),
        }
    }

    /// Evaluates a deterministic sRGB mapping across the `16×16×16` lattice.
    #[must_use]
    pub fn from_rgb_fn(
        title: impl Into<String>,
        mut map_rgb: impl FnMut([f32; 3]) -> [f32; 3],
    ) -> Self {
        let mut rgba8_strip = vec![0u8; COLOR_LUT_STRIP_BYTES_2D];
        for b in 0..COLOR_LUT_DIM_2D {
            let bf = f32::from(u16::try_from(b).unwrap_or(0)) / 15.0;
            for g in 0..COLOR_LUT_DIM_2D {
                let gf = f32::from(u16::try_from(g).unwrap_or(0)) / 15.0;
                for r in 0..COLOR_LUT_DIM_2D {
                    let rf = f32::from(u16::try_from(r).unwrap_or(0)) / 15.0;
                    let out = map_rgb([rf, gf, bf]);
                    let x = b * COLOR_LUT_DIM_2D + r;
                    let y = g;
                    let off = usize::try_from(y * COLOR_LUT_STRIP_WIDTH_2D + x)
                        .expect("256x16 LUT index fits usize")
                        * 4;
                    rgba8_strip[off] = f32_to_u8_clamped_2d(out[0]);
                    rgba8_strip[off + 1] = f32_to_u8_clamped_2d(out[1]);
                    rgba8_strip[off + 2] = f32_to_u8_clamped_2d(out[2]);
                    rgba8_strip[off + 3] = 255;
                }
            }
        }
        Self {
            title: title.into(),
            rgba8_strip,
        }
    }

    /// Hardened Adobe `.cube` 3D LUT parser (`LUT_3D_SIZE 2..=64`), trilinearly resampling any
    /// source `N³` cube into our `16×16×16` WebGL2-safe strip texture.
    pub fn parse_cube(bytes: &[u8]) -> Result<Self, ColorLutError2d> {
        let byte_len_u64 = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        if byte_len_u64 > MAX_CUBE_LUT_BYTES_2D {
            return Err(ColorLutError2d::InputTooLarge {
                bytes: byte_len_u64,
                max_bytes: MAX_CUBE_LUT_BYTES_2D,
            });
        }
        let text = std::str::from_utf8(bytes).map_err(|_| ColorLutError2d::InvalidUtf8)?;
        let mut title = String::from("ImportedCubeLut2d");
        let mut dim: Option<u32> = None;
        let mut domain_min = [0.0_f32; 3];
        let mut domain_max = [1.0_f32; 3];
        let mut entries: Vec<[f32; 3]> = Vec::new();
        let mut max_expected: Option<u32> = None;

        for (line_idx, raw_line) in text.lines().enumerate() {
            let line_no = u32::try_from(line_idx.saturating_add(1)).unwrap_or(u32::MAX);
            // Strip `#` comments outside double quotes so `TITLE "Cinema #1"` is preserved intact.
            let mut in_quotes = false;
            let mut comment_pos = None;
            for (byte_idx, ch) in raw_line.char_indices() {
                if ch == '"' {
                    in_quotes = !in_quotes;
                } else if ch == '#' && !in_quotes {
                    comment_pos = Some(byte_idx);
                    break;
                }
            }
            let stripped = comment_pos.map_or(raw_line, |pos| &raw_line[..pos]).trim();
            if stripped.is_empty() {
                continue;
            }
            if let Some(rest) = stripped.strip_prefix("TITLE")
                && (rest.is_empty() || rest.starts_with(char::is_whitespace))
            {
                if !entries.is_empty() {
                    return Err(ColorLutError2d::MalformedEntry {
                        line: line_no,
                        detail: "TITLE directive cannot appear after RGB table data begins"
                            .to_owned(),
                    });
                }
                let trimmed = rest.trim().trim_matches('"').trim();
                if !trimmed.is_empty() {
                    title = trimmed.to_owned();
                }
                continue;
            }
            if stripped.starts_with("LUT_1D_SIZE") {
                return Err(ColorLutError2d::Unsupported1dLut);
            }
            if let Some(rest) = stripped.strip_prefix("LUT_3D_SIZE")
                && (rest.is_empty() || rest.starts_with(char::is_whitespace))
            {
                if !entries.is_empty() {
                    return Err(ColorLutError2d::InvalidDimension {
                        detail: "LUT_3D_SIZE must appear before RGB table data".to_owned(),
                    });
                }
                if dim.is_some() {
                    return Err(ColorLutError2d::InvalidDimension {
                        detail: "duplicate LUT_3D_SIZE".to_owned(),
                    });
                }
                let parsed =
                    rest.trim()
                        .parse::<u32>()
                        .map_err(|_| ColorLutError2d::InvalidDimension {
                            detail: format!("invalid u32 `{}`", rest.trim()),
                        })?;
                if !(2..=MAX_CUBE_LUT_DIM_2D).contains(&parsed) {
                    return Err(ColorLutError2d::InvalidDimension {
                        detail: format!("size {parsed} outside 2..={MAX_CUBE_LUT_DIM_2D}"),
                    });
                }
                let total = parsed
                    .checked_mul(parsed)
                    .and_then(|v| v.checked_mul(parsed))
                    .ok_or_else(|| ColorLutError2d::InvalidDimension {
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
                if !entries.is_empty() {
                    return Err(ColorLutError2d::MalformedEntry {
                        line: line_no,
                        detail: "DOMAIN_MIN cannot appear after RGB table data begins".to_owned(),
                    });
                }
                domain_min = parse_rgb_triple_2d(rest, line_no)?;
                continue;
            }
            if let Some(rest) = stripped.strip_prefix("DOMAIN_MAX")
                && (rest.is_empty() || rest.starts_with(char::is_whitespace))
            {
                if !entries.is_empty() {
                    return Err(ColorLutError2d::MalformedEntry {
                        line: line_no,
                        detail: "DOMAIN_MAX cannot appear after RGB table data begins".to_owned(),
                    });
                }
                domain_max = parse_rgb_triple_2d(rest, line_no)?;
                continue;
            }
            let Some(limit) = max_expected else {
                return Err(ColorLutError2d::InvalidDimension {
                    detail: format!("RGB table data at line {line_no} appeared before LUT_3D_SIZE"),
                });
            };
            let rgb = parse_rgb_triple_2d(stripped, line_no)?;
            let cur = u32::try_from(entries.len()).unwrap_or(u32::MAX);
            if cur >= limit {
                return Err(ColorLutError2d::EntryCountMismatch {
                    expected: limit,
                    found: cur.saturating_add(1),
                });
            }
            entries.push(rgb);
        }

        let Some(src_dim) = dim else {
            return Err(ColorLutError2d::InvalidDimension {
                detail: "missing LUT_3D_SIZE".to_owned(),
            });
        };
        let expected = max_expected.unwrap_or(0);
        let found = u32::try_from(entries.len()).unwrap_or(u32::MAX);
        if found != expected {
            return Err(ColorLutError2d::EntryCountMismatch { expected, found });
        }
        for c in 0..3 {
            if !domain_min[c].is_finite()
                || !domain_max[c].is_finite()
                || domain_max[c] <= domain_min[c]
            {
                return Err(ColorLutError2d::InvalidDomain {
                    detail: format!("channel {c} invalid domain"),
                });
            }
        }
        Ok(Self::from_rgb_fn(title, |rgb| {
            let mut uvw = [0.0_f32; 3];
            for c in 0..3 {
                let d_min = f64::from(domain_min[c]);
                let d_max = f64::from(domain_max[c]);
                let span = (d_max - d_min).max(1e-12);
                #[allow(clippy::cast_possible_truncation)]
                let norm = ((f64::from(rgb[c]) - d_min) / span).clamp(0.0, 1.0) as f32;
                uvw[c] = norm;
            }
            trilinear_sample_cube_2d(&entries, src_dim, uvw)
        }))
    }

    /// Encodes this `16×16×16` LUT as canonical Adobe `.cube` text.
    #[must_use]
    pub fn encode_cube(&self) -> String {
        let mut out = String::with_capacity(COLOR_LUT_STRIP_BYTES_2D * 6);
        let safe_title: String = self
            .title
            .chars()
            .filter(|c| *c != '\r' && *c != '\n' && *c != '"')
            .collect();
        out.push_str("TITLE \"");
        out.push_str(if safe_title.is_empty() {
            "PatinaLut2d"
        } else {
            &safe_title
        });
        out.push_str("\"\nLUT_3D_SIZE 16\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n");
        for b in 0..COLOR_LUT_DIM_2D {
            for g in 0..COLOR_LUT_DIM_2D {
                for r in 0..COLOR_LUT_DIM_2D {
                    let x = b * COLOR_LUT_DIM_2D + r;
                    let off = usize::try_from(g * COLOR_LUT_STRIP_WIDTH_2D + x)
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

    /// Title metadata string.
    #[must_use]
    pub fn title(&self) -> &str {
        &self.title
    }

    /// Tightly packed `256×16` `Rgba8Unorm` strip bytes ready for GPU upload.
    #[must_use]
    pub fn strip_rgba8(&self) -> &[u8] {
        &self.rgba8_strip
    }

    /// Exact CPU trilinear lookup mirror of `sample_color_lut_2d` in [`POSTFX_2D_COMPOSITE_WGSL`].
    #[must_use]
    pub fn sample_cpu(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mut cube = Vec::with_capacity(4096);
        for b in 0..COLOR_LUT_DIM_2D {
            for g in 0..COLOR_LUT_DIM_2D {
                for r in 0..COLOR_LUT_DIM_2D {
                    let x = b * COLOR_LUT_DIM_2D + r;
                    let off = usize::try_from(g * COLOR_LUT_STRIP_WIDTH_2D + x)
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
        trilinear_sample_cube_2d(&cube, COLOR_LUT_DIM_2D, rgb)
    }

    /// Deterministic cross-width FNV-1a 64-bit digest over title metadata and the `256×16` strip bytes.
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

fn parse_rgb_triple_2d(s: &str, line: u32) -> Result<[f32; 3], ColorLutError2d> {
    let mut parts = s.split_whitespace();
    let mut vals = [0.0_f32; 3];
    for (idx, dst) in vals.iter_mut().enumerate() {
        let Some(tok) = parts.next() else {
            return Err(ColorLutError2d::MalformedEntry {
                line,
                detail: format!("expected 3 floats, got {idx}"),
            });
        };
        let v = tok
            .parse::<f32>()
            .map_err(|_| ColorLutError2d::MalformedEntry {
                line,
                detail: format!("invalid float `{tok}`"),
            })?;
        if !v.is_finite() {
            return Err(ColorLutError2d::MalformedEntry {
                line,
                detail: format!("non-finite float `{tok}`"),
            });
        }
        *dst = v;
    }
    if parts.next().is_some() {
        return Err(ColorLutError2d::MalformedEntry {
            line,
            detail: "unexpected trailing tokens".to_owned(),
        });
    }
    Ok(vals)
}

fn trilinear_sample_cube_2d(entries: &[[f32; 3]], dim: u32, uvw_in: [f32; 3]) -> [f32; 3] {
    let max_idx_u32 = dim.saturating_sub(1);
    let max_idx_f = f32::from(u16::try_from(max_idx_u32).unwrap_or(u16::MAX));
    let axis = |v: f32| -> (u32, u32, f32) {
        let vc = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
        let scaled = vc * max_idx_f;
        let lo_f = scaled.floor();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let i0 = (lo_f as u32).min(max_idx_u32);
        let i1 = (i0 + 1).min(max_idx_u32);
        (i0, i1, (scaled - lo_f).clamp(0.0, 1.0))
    };
    let (r0, r1, fr) = axis(uvw_in[0]);
    let (g0, g1, fg) = axis(uvw_in[1]);
    let (b0, b1, fb) = axis(uvw_in[2]);
    let at = |r: u32, g: u32, b: u32| -> [f32; 3] {
        let idx = usize::try_from((b * dim + g) * dim + r).expect("cube index fits usize");
        entries[idx]
    };
    let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
    };
    let c00 = lerp3(at(r0, g0, b0), at(r1, g0, b0), fr);
    let c10 = lerp3(at(r0, g1, b0), at(r1, g1, b0), fr);
    let c01 = lerp3(at(r0, g0, b1), at(r1, g0, b1), fr);
    let c11 = lerp3(at(r0, g1, b1), at(r1, g1, b1), fr);
    lerp3(lerp3(c00, c10, fg), lerp3(c01, c11, fg), fb)
}

/// 2D post-processing controls for [`crate::Renderer2d::render_full`].
///
/// [`PostFx2dSettings::default`] is an exact identity (`is_identity() == true`) and skips every
/// post-FX render pass with zero runtime cost.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PostFx2dSettings {
    /// Bright-pass luminance threshold in `[0.0, 1.0]` for 2D bloom extraction (default `0.78`).
    pub bloom_threshold: f32,
    /// Additive 2D bloom glow intensity (`0.0` = off).
    pub bloom_intensity: f32,
    /// Rec.709 color saturation multiplier (`1.0` = neutral, `0.0` = grayscale).
    pub saturation: f32,
    /// Contrast multiplier pivoted around mid-gray `0.5` (`1.0` = neutral).
    pub contrast: f32,
    /// White-balance warmth/coolness shift in `[-1.0, 1.0]` (`0.0` = neutral).
    pub temperature: f32,
    /// White-balance green/magenta tint shift in `[-1.0, 1.0]` (`0.0` = neutral).
    pub tint: f32,
    /// Smooth radial corner vignette darkening strength in `[0.0, 1.0]` (`0.0` = off).
    pub vignette_intensity: f32,
    /// Radial vignette falloff smoothness in `[0.05, 1.0]` (default `0.45`).
    pub vignette_smoothness: f32,
    /// Full-screen color flash / cinematic fade overlay `[r, g, b, alpha]` (`alpha == 0.0` = off).
    pub screen_flash_rgba: [f32; 4],
    /// Blend intensity for the uploaded `16×16×16` [`ColorLut2d`] (`0.0` = bypassed, `1.0` = full).
    pub lut_intensity: f32,
    /// Retro horizontal CRT scanline darkening depth in `[0.0, 1.0]` (`0.0` = off).
    pub scanline_intensity: f32,
    /// Number of vertical CRT scanline cycles across the target height (default `90.0`).
    pub scanline_count: f32,
    /// Retro CRT barrel screen curvature in `[0.0, 0.35]` (`0.0` = flat, `0.12..=0.22` = classic CRT).
    pub crt_curvature: f32,
    /// When `false` (default), `Layer2d::UI` sprites and SDF vector UI composite crisp & un-bloomed
    /// AFTER post-FX; when `true`, post-FX/fade applies over UI as well.
    pub affect_ui: bool,
}

impl Default for PostFx2dSettings {
    fn default() -> Self {
        Self {
            bloom_threshold: 0.78,
            bloom_intensity: 0.0,
            saturation: 1.0,
            contrast: 1.0,
            temperature: 0.0,
            tint: 0.0,
            vignette_intensity: 0.0,
            vignette_smoothness: 0.45,
            screen_flash_rgba: [0.0, 0.0, 0.0, 0.0],
            lut_intensity: 0.0,
            scanline_intensity: 0.0,
            scanline_count: 90.0,
            crt_curvature: 0.0,
            affect_ui: false,
        }
    }
}

impl PostFx2dSettings {
    /// Returns a copy with every field clamped to a finite safe range (`NaN`/`Inf` fall back to
    /// neutral [`Self::default`] values so deserialized bad payloads never upload `NaN`/`Inf`).
    #[must_use]
    pub fn sanitized(&self) -> Self {
        let def = Self::default();
        let clean = |v: f32, lo: f32, hi: f32, fb: f32| -> f32 {
            if v.is_finite() { v.clamp(lo, hi) } else { fb }
        };
        Self {
            bloom_intensity: clean(self.bloom_intensity, 0.0, 16.0, def.bloom_intensity),
            bloom_threshold: clean(self.bloom_threshold, 0.0, 0.99, def.bloom_threshold),
            saturation: clean(self.saturation, 0.0, 8.0, def.saturation),
            contrast: clean(self.contrast, 0.0, 8.0, def.contrast),
            temperature: clean(self.temperature, -1.0, 1.0, def.temperature),
            tint: clean(self.tint, -1.0, 1.0, def.tint),
            vignette_intensity: clean(self.vignette_intensity, 0.0, 1.0, def.vignette_intensity),
            vignette_smoothness: clean(
                self.vignette_smoothness,
                0.05,
                1.0,
                def.vignette_smoothness,
            ),
            screen_flash_rgba: [
                clean(self.screen_flash_rgba[0], 0.0, 1.0, 0.0),
                clean(self.screen_flash_rgba[1], 0.0, 1.0, 0.0),
                clean(self.screen_flash_rgba[2], 0.0, 1.0, 0.0),
                clean(self.screen_flash_rgba[3], 0.0, 1.0, 0.0),
            ],
            lut_intensity: clean(self.lut_intensity, 0.0, 1.0, def.lut_intensity),
            scanline_intensity: clean(self.scanline_intensity, 0.0, 1.0, def.scanline_intensity),
            scanline_count: clean(self.scanline_count, 16.0, 1080.0, def.scanline_count),
            crt_curvature: clean(self.crt_curvature, 0.0, 0.35, def.crt_curvature),
            affect_ui: self.affect_ui,
        }
    }

    /// Returns `true` when all post-FX parameters are neutral and every pass can be skipped.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        let s = self.sanitized();
        s.bloom_intensity <= 0.0001
            && (s.saturation - 1.0).abs() <= 0.0001
            && (s.contrast - 1.0).abs() <= 0.0001
            && s.temperature.abs() <= 0.0001
            && s.tint.abs() <= 0.0001
            && s.vignette_intensity <= 0.0001
            && s.screen_flash_rgba[3] <= 0.0001
            && s.lut_intensity <= 0.0001
            && s.scanline_intensity <= 0.0001
            && s.crt_curvature <= 0.0001
    }

    /// Returns `true` when half-res bloom extraction & separable Gaussian blur should execute.
    #[must_use]
    pub fn uses_bloom(&self) -> bool {
        self.sanitized().bloom_intensity > 0.0001
    }

    /// Packs post-FX grading parameters into its 64-byte GPU uniform.
    #[must_use]
    pub fn to_uniform(&self) -> GpuPostFx2dUniform {
        let s = self.sanitized();
        GpuPostFx2dUniform {
            bloom_sat_contrast_temp: [s.bloom_intensity, s.saturation, s.contrast, s.temperature],
            tint_vig_smooth_pad: [s.tint, s.vignette_intensity, s.vignette_smoothness, 0.0],
            flash_rgba: s.screen_flash_rgba,
            lut_crt_params: [
                s.lut_intensity,
                s.scanline_intensity,
                s.scanline_count,
                s.crt_curvature,
            ],
        }
    }
}

/// Uniform for 2D bloom extract & separable Gaussian blur (`16` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuBloom2dUniform {
    /// Extract: `[threshold, knee, 0, 0]`; Blur: `[dir_x, dir_y, texel_x, texel_y]`.
    pub params: [f32; 4],
}

/// Uniform for 2D post-FX composite pass (`64` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuPostFx2dUniform {
    /// `[bloom_intensity, saturation, contrast, temperature]`.
    pub bloom_sat_contrast_temp: [f32; 4],
    /// `[tint, vignette_intensity, vignette_smoothness, 0.0]`.
    pub tint_vig_smooth_pad: [f32; 4],
    /// `[flash_r, flash_g, flash_b, flash_a]`.
    pub flash_rgba: [f32; 4],
    /// `[lut_intensity, scanline_intensity, scanline_count, crt_curvature]`.
    pub lut_crt_params: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<GpuBloom2dUniform>() == 16);
    assert!(std::mem::size_of::<GpuPostFx2dUniform>() == 64);
};

/// Half-res bright-pass extraction shader (`ShaderTier::WebGl2Compat`).
pub const POSTFX_2D_EXTRACT_WGSL: &str = r#"
struct GpuBloom2dUniform {
    params: vec4<f32>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;
@group(0) @binding(2) var<uniform> u: GpuBloom2dUniform;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0)
    );
    let p = pos[vid];
    var out: VsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_extract(in: VsOut) -> @location(0) vec4<f32> {
    let c = textureSample(src_tex, src_samp, in.uv).rgb;
    let peak = max(c.r, max(c.g, c.b));
    let thresh = clamp(u.params.x, 0.0, 0.99);
    let knee = max(u.params.y, 0.05);
    let soft = clamp((peak - thresh + knee) / (2.0 * knee), 0.0, 1.0);
    let contrib = max(peak - thresh, 0.0) + soft * soft * knee * 0.5;
    let scale = contrib / max(peak, 1e-4);
    return vec4<f32>(clamp(c * scale, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"#;

/// 5-tap separable Gaussian blur shader for 2D bloom glow (`ShaderTier::WebGl2Compat`).
pub const POSTFX_2D_BLUR_WGSL: &str = r#"
struct GpuBloom2dUniform {
    params: vec4<f32>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;
@group(0) @binding(2) var<uniform> u: GpuBloom2dUniform;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0)
    );
    let p = pos[vid];
    var out: VsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_blur(in: VsOut) -> @location(0) vec4<f32> {
    let step = u.params.xy * u.params.zw;
    let w0 = 0.227027;
    let w1 = 0.1945946;
    let w2 = 0.1216216;
    let w3 = 0.054054;
    let w4 = 0.016216;
    var acc = textureSample(src_tex, src_samp, in.uv).rgb * w0;
    acc = acc + textureSample(src_tex, src_samp, clamp(in.uv + step * 1.0, vec2<f32>(0.0), vec2<f32>(1.0))).rgb * w1;
    acc = acc + textureSample(src_tex, src_samp, clamp(in.uv - step * 1.0, vec2<f32>(0.0), vec2<f32>(1.0))).rgb * w1;
    acc = acc + textureSample(src_tex, src_samp, clamp(in.uv + step * 2.0, vec2<f32>(0.0), vec2<f32>(1.0))).rgb * w2;
    acc = acc + textureSample(src_tex, src_samp, clamp(in.uv - step * 2.0, vec2<f32>(0.0), vec2<f32>(1.0))).rgb * w2;
    acc = acc + textureSample(src_tex, src_samp, clamp(in.uv + step * 3.0, vec2<f32>(0.0), vec2<f32>(1.0))).rgb * w3;
    acc = acc + textureSample(src_tex, src_samp, clamp(in.uv - step * 3.0, vec2<f32>(0.0), vec2<f32>(1.0))).rgb * w3;
    acc = acc + textureSample(src_tex, src_samp, clamp(in.uv + step * 4.0, vec2<f32>(0.0), vec2<f32>(1.0))).rgb * w4;
    acc = acc + textureSample(src_tex, src_samp, clamp(in.uv - step * 4.0, vec2<f32>(0.0), vec2<f32>(1.0))).rgb * w4;
    return vec4<f32>(clamp(acc, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"#;

/// 2D post-FX composite shader: additive bloom + white balance + contrast + saturation + vignette +
/// 3D color-grading LUT + retro CRT scanlines & curvature + flash (`ShaderTier::WebGl2Compat`).
pub const POSTFX_2D_COMPOSITE_WGSL: &str = r#"
struct GpuPostFx2dUniform {
    bloom_sat_contrast_temp: vec4<f32>,
    tint_vig_smooth_pad: vec4<f32>,
    flash_rgba: vec4<f32>,
    lut_crt_params: vec4<f32>,
};

@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var bloom_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_samp: sampler;
@group(0) @binding(3) var<uniform> pfx: GpuPostFx2dUniform;
@group(0) @binding(4) var color_lut_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0)
    );
    let p = pos[vid];
    var out: VsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn sample_color_lut_2d(rgb_in: vec3<f32>) -> vec3<f32> {
    let c = clamp(rgb_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let blue_f = c.b * 15.0;
    let slice0 = floor(blue_f);
    let slice1 = min(slice0 + 1.0, 15.0);
    let frac_b = blue_f - slice0;
    let u_in_tile = (c.r * 15.0 + 0.5) / 256.0;
    let v = (c.g * 15.0 + 0.5) / 16.0;
    let uv0 = vec2<f32>(slice0 / 16.0 + u_in_tile, v);
    let uv1 = vec2<f32>(slice1 / 16.0 + u_in_tile, v);
    let s0 = textureSampleLevel(color_lut_tex, linear_samp, uv0, 0.0).rgb;
    let s1 = textureSampleLevel(color_lut_tex, linear_samp, uv1, 0.0).rgb;
    return mix(s0, s1, frac_b);
}

@fragment
fn fs_composite(in: VsOut) -> @location(0) vec4<f32> {
    var sample_uv = in.uv;
    var bezel_mask = 1.0;
    let curv = clamp(pfx.lut_crt_params.w, 0.0, 0.35);
    if (curv > 0.0001) {
        let cc = sample_uv * 2.0 - vec2<f32>(1.0, 1.0);
        let r2 = dot(cc, cc);
        let warped = cc * (1.0 + curv * r2);
        sample_uv = warped * 0.5 + vec2<f32>(0.5, 0.5);
        if (sample_uv.x < 0.0 || sample_uv.x > 1.0 || sample_uv.y < 0.0 || sample_uv.y > 1.0) {
            bezel_mask = 0.0;
        }
    }
    let clamped_uv = clamp(sample_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let base = textureSampleLevel(scene_tex, linear_samp, clamped_uv, 0.0);
    let bloom = textureSampleLevel(bloom_tex, linear_samp, clamped_uv, 0.0).rgb;
    var color = clamp(base.rgb + bloom * pfx.bloom_sat_contrast_temp.x, vec3<f32>(0.0), vec3<f32>(1.0));

    let temp = pfx.bloom_sat_contrast_temp.w;
    let tint = pfx.tint_vig_smooth_pad.x;
    if (abs(temp) > 0.0001 || abs(tint) > 0.0001) {
        let wb = vec3<f32>(
            max(1.0 + temp * 0.22 + tint * 0.08, 0.2),
            max(1.0 - tint * 0.14, 0.2),
            max(1.0 - temp * 0.22 + tint * 0.08, 0.2),
        );
        color = clamp(color * wb, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    let contrast = pfx.bloom_sat_contrast_temp.z;
    if (abs(contrast - 1.0) > 0.0001) {
        color = clamp((color - vec3<f32>(0.5)) * contrast + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    let sat = pfx.bloom_sat_contrast_temp.y;
    if (abs(sat - 1.0) > 0.0001) {
        let luma = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
        color = clamp(mix(vec3<f32>(luma), color, sat), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    let vig_i = pfx.tint_vig_smooth_pad.y;
    if (vig_i > 0.0001) {
        let v_uv = (clamped_uv - vec2<f32>(0.5, 0.5)) * 2.0;
        let r = length(v_uv);
        let smooth_w = max(pfx.tint_vig_smooth_pad.z, 0.05);
        let vig = 1.0 - vig_i * smoothstep(1.0 - smooth_w, 1.0 + smooth_w * 0.45, r);
        color = color * clamp(vig, 0.0, 1.0);
    }

    let lut_w = clamp(pfx.lut_crt_params.x, 0.0, 1.0);
    if (lut_w > 0.0001) {
        let graded = sample_color_lut_2d(color);
        color = clamp(mix(color, graded, lut_w), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    let scan_i = clamp(pfx.lut_crt_params.y, 0.0, 1.0);
    if (scan_i > 0.0001) {
        let wave = 0.5 + 0.5 * cos(clamped_uv.y * pfx.lut_crt_params.z * 6.2831853);
        let scan_mul = 1.0 - scan_i * (1.0 - wave);
        color = color * scan_mul;
    }

    let flash_a = clamp(pfx.flash_rgba.a, 0.0, 1.0);
    if (flash_a > 0.0001) {
        color = mix(color, pfx.flash_rgba.rgb, flash_a);
    }
    color = color * bezel_mask;
    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), base.a);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_postfx_2d_is_exact_identity_and_packs_clamped_uniforms() {
        let def = PostFx2dSettings::default();
        assert!(def.is_identity());
        assert!(!def.uses_bloom());

        let fx = PostFx2dSettings {
            bloom_intensity: 0.75,
            saturation: 0.0,
            vignette_intensity: 0.6,
            screen_flash_rgba: [1.0, 0.2, 0.2, 0.5],
            ..PostFx2dSettings::default()
        };
        assert!(!fx.is_identity());
        assert!(fx.uses_bloom());
        let u = fx.to_uniform();
        assert_eq!(u.bloom_sat_contrast_temp[0], 0.75);
        assert_eq!(u.bloom_sat_contrast_temp[1], 0.0);
        assert_eq!(u.tint_vig_smooth_pad[1], 0.6);
        assert_eq!(u.flash_rgba[3], 0.5);
    }

    #[test]
    fn color_lut_2d_cube_roundtrip_presets_and_hardened_rejection_work() {
        let id = ColorLut2d::identity();
        let reparsed = ColorLut2d::parse_cube(id.encode_cube().as_bytes()).expect("roundtrip cube");
        assert_eq!(id.strip_rgba8(), reparsed.strip_rgba8());
        assert_eq!(id.state_digest_u64(), reparsed.state_digest_u64());

        let gb = ColorLut2d::preset(ColorLutPreset2d::GameBoyClassic);
        let gb_sample = gb.sample_cpu([0.9, 0.1, 0.1]);
        assert!(
            gb_sample[1] > gb_sample[0] && gb_sample[1] > gb_sample[2],
            "GameBoyClassic must map red into olive green palette: {gb_sample:?}"
        );
        assert_ne!(id.state_digest_u64(), gb.state_digest_u64());
        assert_ne!(
            ColorLut2d::preset(ColorLutPreset2d::MoonlitNight).state_digest_u64(),
            ColorLut2d::preset(ColorLutPreset2d::SunsetWarm).state_digest_u64()
        );
        assert!(matches!(
            ColorLut2d::parse_cube(b"LUT_1D_SIZE 16\n"),
            Err(ColorLutError2d::Unsupported1dLut)
        ));
        assert!(matches!(
            ColorLut2d::parse_cube(b"LUT_3D_SIZE 2\n0 0 0\n"),
            Err(ColorLutError2d::EntryCountMismatch { .. })
        ));
    }
}
