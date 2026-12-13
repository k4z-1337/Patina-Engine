//! Hardened zero-dependency TrueType (`.ttf`) outline parser, minimal `.ttf` encoder, and
//! sharp-corner Multi-Channel Signed Distance Field (MSDF) font atlas baker for `engine_gpu_2d`.
//!
//! - **Zero extra dependencies, `#![forbid(unsafe_code)]`, pointer-width clean:** validates every
//!   table offset, glyph span, contour, point count, and composite recursion depth under explicit
//!   `u64`/`u32` policy caps (`AGENTS.md` Rule #10).
//! - **Spec-compliant TrueType `.ttf` parsing:** supports `head`, `maxp`, `hhea`, `hmtx`,
//!   `cmap` (Format 4 BMP and Format 12 full Unicode), `loca` (16-bit short and 32-bit long),
//!   and `glyf` (simple contours with implicit quadratic Bézier on-curve midpoints + composite
//!   glyphs with affine transforms).
//! - **Chlumský sharp-corner MSDF baking:** colors sharp contour corners across `(R, G, B)`
//!   channels (`Yellow = RG`, `Cyan = GB`, `Magenta = RB`), computes exact analytical line &
//!   quadratic Bézier signed distances with orthogonality tie-breaking and endpoint pseudo-distance,
//!   and packs directly into an `Rgba8Unorm` atlas consumed by `SDF_TEXT_2D_WGSL` (`median(r,g,b)`)
//!   with zero extra GPU pipelines.

use std::collections::BTreeMap;

use engine_gpu::{GpuDevice, GpuError};
use serde::{Deserialize, Serialize};

use crate::renderer::Renderer2d;
use crate::sdf_font::{SdfFontHandle2d, SdfGlyphQuad2d, SdfTextStyle2d};
use crate::text::TextAlign2d;

/// Maximum `.ttf` input file size in bytes (`16 MiB`).
pub const MAX_TTF_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum `sfnt` directory tables accepted.
pub const MAX_TTF_TABLES: u16 = 64;
/// Maximum glyphs accepted in `maxp`.
pub const MAX_TTF_GLYPHS: u32 = 65_535;
/// Maximum contours accepted in a single glyph.
pub const MAX_TTF_CONTOURS: u32 = 256;
/// Maximum outline points accepted in a single glyph.
pub const MAX_TTF_POINTS: u32 = 4_096;
/// Maximum composite glyph nesting depth (prevents cycles).
pub const MAX_TTF_COMPOSITE_DEPTH: u32 = 8;
/// Maximum cumulative composite component visits per glyph outline (prevents DAG amplification).
pub const MAX_TTF_COMPOSITE_COMPONENTS: u32 = 1024;
/// Maximum MSDF atlas texture dimension in texels.
pub const MAX_TTF_ATLAS_DIM: u32 = 2048;
/// Maximum `kern` Format 0 kerning pairs accepted across subtables.
pub const MAX_TTF_KERN_PAIRS: u32 = 65_536;
/// Maximum `cmap` codepoint-to-glyph entries accepted across subtables.
pub const MAX_TTF_CMAP_ENTRIES: u32 = 65_536;

/// Structured error returned by hardened TrueType `.ttf` parsing and MSDF baking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TtfError {
    /// Input exceeds an explicit policy cap (`MAX_TTF_BYTES`, `MAX_TTF_TABLES`, etc.).
    SizeLimitExceeded {
        /// Policy limit name.
        limit: &'static str,
        /// Observed untrusted value.
        got: u64,
        /// Configured cap.
        max: u64,
    },
    /// Buffer ended unexpectedly before completing a record or table.
    Truncated {
        /// Context where truncation occurred.
        context: &'static str,
    },
    /// Invalid TrueType `sfnt` header or field value.
    InvalidHeader(&'static str),
    /// Required OpenType/TrueType table was missing from the directory.
    MissingTable([u8; 4]),
    /// Unsupported table version or `cmap` subtable format.
    UnsupportedFormat(&'static str),
    /// Malformed glyph contour, point stream, or index.
    InvalidGlyph(&'static str),
    /// Composite glyph recursion exceeded [`MAX_TTF_COMPOSITE_DEPTH`].
    CompositeDepthExceeded,
    /// Checked `u64`/`usize` offset or length calculation overflowed.
    ArithmeticOverflow(&'static str),
}

impl std::fmt::Display for TtfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SizeLimitExceeded { limit, got, max } => {
                write!(f, "TTF limit exceeded ({limit}): got {got}, max {max}")
            }
            Self::Truncated { context } => write!(f, "TTF input truncated in {context}"),
            Self::InvalidHeader(msg) => write!(f, "invalid TTF header: {msg}"),
            Self::MissingTable(tag) => {
                let s = std::str::from_utf8(tag).unwrap_or("????");
                write!(f, "missing required TTF table `{s}`")
            }
            Self::UnsupportedFormat(msg) => write!(f, "unsupported TTF format: {msg}"),
            Self::InvalidGlyph(msg) => write!(f, "invalid TTF glyph: {msg}"),
            Self::CompositeDepthExceeded => {
                write!(
                    f,
                    "TTF composite glyph depth exceeded {MAX_TTF_COMPOSITE_DEPTH}"
                )
            }
            Self::ArithmeticOverflow(ctx) => write!(f, "TTF arithmetic overflow in {ctx}"),
        }
    }
}

impl std::error::Error for TtfError {}

/// One vector contour edge extracted from a TrueType `glyf` outline (Y-up font design units).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TtfEdge2d {
    /// Straight line segment from `p0` to `p1`.
    Line {
        /// Start point.
        p0: [f32; 2],
        /// End point.
        p1: [f32; 2],
    },
    /// Quadratic Bézier curve from `p0` through control `p1` to `p2`.
    Quad {
        /// Start point (on-curve).
        p0: [f32; 2],
        /// Control point (off-curve).
        p1: [f32; 2],
        /// End point (on-curve).
        p2: [f32; 2],
    },
}

/// One closed TrueType vector contour (CW = filled outer boundary, CCW = inner hole in Y-up space).
#[derive(Debug, Clone, PartialEq)]
pub struct TtfContour2d {
    /// Ordered edges forming a closed loop.
    pub edges: Vec<TtfEdge2d>,
}

/// Extracted vector outline and horizontal metrics for a single TrueType glyph.
#[derive(Debug, Clone, PartialEq)]
pub struct TtfGlyphOutline2d {
    /// Glyph index in the font.
    pub glyph_id: u16,
    /// Horizontal advance width in font design units.
    pub advance_width: u16,
    /// Left side bearing in font design units.
    pub left_side_bearing: i16,
    /// Bounding box `[x_min, y_min, x_max, y_max]` in font design units.
    pub bbox: [f32; 4],
    /// Closed contours (empty for whitespace glyphs such as `' '`).
    pub contours: Vec<TtfContour2d>,
}

/// Parsed TrueType `.ttf` font ready for outline inspection or MSDF atlas baking.
#[derive(Debug, Clone)]
pub struct TtfFont2d {
    data: Vec<u8>,
    /// Font design units per em (`head.unitsPerEm`).
    pub units_per_em: u16,
    /// Typographic ascender (`hhea.ascender`).
    pub ascender: i16,
    /// Typographic descender (`hhea.descender`, typically negative).
    pub descender: i16,
    /// Extra line gap (`hhea.lineGap`).
    pub line_gap: i16,
    /// Total glyphs declared in `maxp`.
    pub num_glyphs: u16,
    hmtx: Vec<(u16, i16)>,
    loca: Vec<u32>,
    glyf_span: (usize, usize),
    cmap: BTreeMap<u32, u16>,
    kern_pairs: BTreeMap<(u16, u16), i16>,
}

#[inline]
fn read_u16_be(data: &[u8], off: u64, ctx: &'static str) -> Result<u16, TtfError> {
    let end = off
        .checked_add(2)
        .ok_or(TtfError::ArithmeticOverflow(ctx))?;
    let s = usize::try_from(off).map_err(|_| TtfError::ArithmeticOverflow(ctx))?;
    let e = usize::try_from(end).map_err(|_| TtfError::ArithmeticOverflow(ctx))?;
    let slice = data.get(s..e).ok_or(TtfError::Truncated { context: ctx })?;
    Ok(u16::from_be_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_i16_be(data: &[u8], off: u64, ctx: &'static str) -> Result<i16, TtfError> {
    Ok(i16::from_be_bytes(
        read_u16_be(data, off, ctx)?.to_be_bytes(),
    ))
}

#[inline]
fn read_u32_be(data: &[u8], off: u64, ctx: &'static str) -> Result<u32, TtfError> {
    let end = off
        .checked_add(4)
        .ok_or(TtfError::ArithmeticOverflow(ctx))?;
    let s = usize::try_from(off).map_err(|_| TtfError::ArithmeticOverflow(ctx))?;
    let e = usize::try_from(end).map_err(|_| TtfError::ArithmeticOverflow(ctx))?;
    let slice = data.get(s..e).ok_or(TtfError::Truncated { context: ctx })?;
    Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn checked_slice<'a>(
    data: &'a [u8],
    off: u64,
    len: u64,
    ctx: &'static str,
) -> Result<&'a [u8], TtfError> {
    let end = off
        .checked_add(len)
        .ok_or(TtfError::ArithmeticOverflow(ctx))?;
    let s = usize::try_from(off).map_err(|_| TtfError::ArithmeticOverflow(ctx))?;
    let e = usize::try_from(end).map_err(|_| TtfError::ArithmeticOverflow(ctx))?;
    data.get(s..e).ok_or(TtfError::Truncated { context: ctx })
}

/// Parses an untrusted TrueType `.ttf` binary under strict `u64`/`u32` policy caps.
pub fn parse_ttf(bytes: &[u8]) -> Result<TtfFont2d, TtfError> {
    let total_u64 = u64::try_from(bytes.len()).map_err(|_| TtfError::ArithmeticOverflow("len"))?;
    if total_u64 > MAX_TTF_BYTES {
        return Err(TtfError::SizeLimitExceeded {
            limit: "MAX_TTF_BYTES",
            got: total_u64,
            max: MAX_TTF_BYTES,
        });
    }
    if total_u64 < 12 {
        return Err(TtfError::Truncated {
            context: "sfnt_header",
        });
    }
    let sfnt = read_u32_be(bytes, 0, "sfnt_version")?;
    if sfnt != 0x0001_0000 && sfnt != u32::from_be_bytes(*b"true") {
        return Err(TtfError::InvalidHeader(
            "expected TrueType sfnt version 0x00010000 or 'true'",
        ));
    }
    let num_tables = read_u16_be(bytes, 4, "num_tables")?;
    if num_tables == 0 || num_tables > MAX_TTF_TABLES {
        return Err(TtfError::SizeLimitExceeded {
            limit: "MAX_TTF_TABLES",
            got: u64::from(num_tables),
            max: u64::from(MAX_TTF_TABLES),
        });
    }

    let mut tables: BTreeMap<[u8; 4], (u64, u64)> = BTreeMap::new();
    for idx in 0..u64::from(num_tables) {
        let rec_off = 12u64
            .checked_add(
                idx.checked_mul(16)
                    .ok_or(TtfError::ArithmeticOverflow("dir"))?,
            )
            .ok_or(TtfError::ArithmeticOverflow("dir"))?;
        let tag_slice = checked_slice(bytes, rec_off, 4, "table_tag")?;
        let tag = [tag_slice[0], tag_slice[1], tag_slice[2], tag_slice[3]];
        let t_off = u64::from(read_u32_be(bytes, rec_off + 8, "table_offset")?);
        let t_len = u64::from(read_u32_be(bytes, rec_off + 12, "table_length")?);
        let t_end = t_off
            .checked_add(t_len)
            .ok_or(TtfError::ArithmeticOverflow("table_span"))?;
        if t_end > total_u64 {
            return Err(TtfError::Truncated {
                context: "table_span",
            });
        }
        tables.insert(tag, (t_off, t_len));
    }

    let get_table = |tag: [u8; 4]| -> Result<(u64, u64), TtfError> {
        tables.get(&tag).copied().ok_or(TtfError::MissingTable(tag))
    };

    // 1. head
    let (head_off, head_len) = get_table(*b"head")?;
    if head_len < 54 {
        return Err(TtfError::Truncated { context: "head" });
    }
    let units_per_em = read_u16_be(bytes, head_off + 18, "head.unitsPerEm")?;
    if !(16..=16_384).contains(&units_per_em) {
        return Err(TtfError::InvalidHeader("unitsPerEm outside 16..=16384"));
    }
    let index_to_loc_format = read_i16_be(bytes, head_off + 50, "head.indexToLocFormat")?;
    if index_to_loc_format != 0 && index_to_loc_format != 1 {
        return Err(TtfError::InvalidHeader("indexToLocFormat must be 0 or 1"));
    }

    // 2. maxp
    let (maxp_off, maxp_len) = get_table(*b"maxp")?;
    if maxp_len < 6 {
        return Err(TtfError::Truncated { context: "maxp" });
    }
    let num_glyphs = read_u16_be(bytes, maxp_off + 4, "maxp.numGlyphs")?;
    if num_glyphs == 0 || u32::from(num_glyphs) > MAX_TTF_GLYPHS {
        return Err(TtfError::SizeLimitExceeded {
            limit: "MAX_TTF_GLYPHS",
            got: u64::from(num_glyphs),
            max: u64::from(MAX_TTF_GLYPHS),
        });
    }

    // 3. hhea
    let (hhea_off, hhea_len) = get_table(*b"hhea")?;
    if hhea_len < 36 {
        return Err(TtfError::Truncated { context: "hhea" });
    }
    let ascender = read_i16_be(bytes, hhea_off + 4, "hhea.ascender")?;
    let descender = read_i16_be(bytes, hhea_off + 6, "hhea.descender")?;
    let line_gap = read_i16_be(bytes, hhea_off + 8, "hhea.lineGap")?;
    let num_hmetrics = read_u16_be(bytes, hhea_off + 34, "hhea.numberOfHMetrics")?;
    if num_hmetrics == 0 || num_hmetrics > num_glyphs {
        return Err(TtfError::InvalidHeader("invalid numberOfHMetrics"));
    }

    // 4. hmtx
    let (hmtx_off, hmtx_len) = get_table(*b"hmtx")?;
    let mut hmtx = Vec::with_capacity(usize::from(num_glyphs));
    let mut last_adv = 0u16;
    for gid in 0..u64::from(num_hmetrics) {
        let entry_off = hmtx_off
            .checked_add(gid * 4)
            .ok_or(TtfError::ArithmeticOverflow("hmtx"))?;
        if entry_off + 4 > hmtx_off + hmtx_len {
            return Err(TtfError::Truncated { context: "hmtx" });
        }
        let adv = read_u16_be(bytes, entry_off, "hmtx.adv")?;
        let lsb = read_i16_be(bytes, entry_off + 2, "hmtx.lsb")?;
        last_adv = adv;
        hmtx.push((adv, lsb));
    }
    let tail_base = hmtx_off + u64::from(num_hmetrics) * 4;
    for idx in 0..u64::from(num_glyphs.saturating_sub(num_hmetrics)) {
        let off = tail_base + idx * 2;
        if off + 2 > hmtx_off + hmtx_len {
            return Err(TtfError::Truncated {
                context: "hmtx_tail",
            });
        }
        let lsb = read_i16_be(bytes, off, "hmtx.tail_lsb")?;
        hmtx.push((last_adv, lsb));
    }

    // 5. glyf & loca
    let (glyf_off, glyf_len) = get_table(*b"glyf")?;
    let (loca_off, loca_len) = get_table(*b"loca")?;
    let loca_entries = u64::from(num_glyphs) + 1;
    let mut loca = Vec::with_capacity(usize::from(num_glyphs) + 1);
    let mut prev_loc = 0u32;
    for i in 0..loca_entries {
        let glyph_off = if index_to_loc_format == 0 {
            let off = loca_off + i * 2;
            if off + 2 > loca_off + loca_len {
                return Err(TtfError::Truncated { context: "loca16" });
            }
            u32::from(read_u16_be(bytes, off, "loca16")?) * 2
        } else {
            let off = loca_off + i * 4;
            if off + 4 > loca_off + loca_len {
                return Err(TtfError::Truncated { context: "loca32" });
            }
            read_u32_be(bytes, off, "loca32")?
        };
        if u64::from(glyph_off) > glyf_len || (i > 0 && glyph_off < prev_loc) {
            return Err(TtfError::InvalidGlyph(
                "non-monotonic or out-of-range loca offset",
            ));
        }
        prev_loc = glyph_off;
        loca.push(glyph_off);
    }

    // 6. cmap (Format 4 BMP or Format 12 full Unicode)
    let (cmap_off, cmap_len) = get_table(*b"cmap")?;
    let cmap = parse_cmap(bytes, cmap_off, cmap_len, num_glyphs)?;

    // 7. Optional `kern` table (TrueType v0 / Apple v1 Format 0 horizontal kerning pairs)
    let kern_pairs = if let Some(&(kern_off, kern_len)) = tables.get(b"kern") {
        parse_kern(bytes, kern_off, kern_len, num_glyphs)?
    } else {
        BTreeMap::new()
    };

    let glyf_start = usize::try_from(glyf_off).map_err(|_| TtfError::ArithmeticOverflow("glyf"))?;
    let glyf_end = usize::try_from(
        glyf_off
            .checked_add(glyf_len)
            .ok_or(TtfError::ArithmeticOverflow("glyf_end"))?,
    )
    .map_err(|_| TtfError::ArithmeticOverflow("glyf_end"))?;

    Ok(TtfFont2d {
        data: bytes.to_vec(),
        units_per_em,
        ascender,
        descender,
        line_gap,
        num_glyphs,
        hmtx,
        loca,
        glyf_span: (glyf_start, glyf_end),
        cmap,
        kern_pairs,
    })
}

fn parse_kern(
    bytes: &[u8],
    kern_off: u64,
    kern_len: u64,
    num_glyphs: u16,
) -> Result<BTreeMap<(u16, u16), i16>, TtfError> {
    let mut pairs: BTreeMap<(u16, u16), i16> = BTreeMap::new();
    if kern_len < 4 {
        return Err(TtfError::Truncated { context: "kern" });
    }
    let kern_end = kern_off
        .checked_add(kern_len)
        .ok_or(TtfError::ArithmeticOverflow("kern_end"))?;
    let version16 = read_u16_be(bytes, kern_off, "kern.version")?;
    let (mut cursor, n_tables, is_apple_v1) = if version16 == 0 {
        let n = u32::from(read_u16_be(bytes, kern_off + 2, "kern.nTables")?);
        (kern_off + 4, n, false)
    } else if kern_len >= 8 && read_u32_be(bytes, kern_off, "kern.version32")? == 0x0001_0000 {
        let n = read_u32_be(bytes, kern_off + 4, "kern.v1.nTables")?;
        (kern_off + 8, n, true)
    } else {
        // Unsupported kern header version: ignore gracefully without failing font load.
        return Ok(pairs);
    };

    let sub_limit = n_tables.min(64);
    let mut total_pairs_loaded: u32 = 0;

    for _ in 0..sub_limit {
        let header_size = if is_apple_v1 { 8u64 } else { 6u64 };
        let header_end = cursor
            .checked_add(header_size)
            .ok_or(TtfError::ArithmeticOverflow("kern.subHeader"))?;
        if header_end > kern_end {
            return Err(TtfError::Truncated {
                context: "kern.subHeader",
            });
        }
        let (sub_len, is_horizontal_fmt0) = if is_apple_v1 {
            let len = u64::from(read_u32_be(bytes, cursor, "kern.v1.length")?);
            let cov = read_u16_be(bytes, cursor + 4, "kern.v1.coverage")?;
            let fmt = cov & 0x00FF;
            let vertical = (cov & 0x8000) != 0;
            let cross_stream = (cov & 0x4000) != 0;
            (len, fmt == 0 && !vertical && !cross_stream)
        } else {
            let len = u64::from(read_u16_be(bytes, cursor + 2, "kern.v0.length")?);
            let cov = read_u16_be(bytes, cursor + 4, "kern.v0.coverage")?;
            let fmt = cov >> 8;
            let horizontal = (cov & 0x0001) != 0;
            let cross_stream = (cov & 0x0004) != 0;
            let minimum = (cov & 0x0002) != 0;
            (len, fmt == 0 && horizontal && !cross_stream && !minimum)
        };

        if sub_len < header_size {
            return Err(TtfError::Truncated {
                context: "kern.subLength",
            });
        }
        let sub_end = cursor
            .checked_add(sub_len)
            .ok_or(TtfError::ArithmeticOverflow("kern.subEnd"))?;
        if sub_end > kern_end {
            return Err(TtfError::Truncated {
                context: "kern.subSpan",
            });
        }

        if is_horizontal_fmt0 {
            let fmt0_hdr_end = header_end
                .checked_add(8)
                .ok_or(TtfError::ArithmeticOverflow("kern.fmt0Header"))?;
            if fmt0_hdr_end > sub_end {
                return Err(TtfError::Truncated {
                    context: "kern.fmt0Header",
                });
            }
            let n_pairs = u32::from(read_u16_be(bytes, header_end, "kern.fmt0.nPairs")?);
            total_pairs_loaded = total_pairs_loaded
                .checked_add(n_pairs)
                .ok_or(TtfError::ArithmeticOverflow("kern.totalPairs"))?;
            if total_pairs_loaded > MAX_TTF_KERN_PAIRS {
                return Err(TtfError::SizeLimitExceeded {
                    limit: "MAX_TTF_KERN_PAIRS",
                    got: u64::from(total_pairs_loaded),
                    max: u64::from(MAX_TTF_KERN_PAIRS),
                });
            }
            let pairs_bytes = u64::from(n_pairs)
                .checked_mul(6)
                .ok_or(TtfError::ArithmeticOverflow("kern.pairsBytes"))?;
            let pairs_end = fmt0_hdr_end
                .checked_add(pairs_bytes)
                .ok_or(TtfError::ArithmeticOverflow("kern.pairsEnd"))?;
            if pairs_end > sub_end {
                return Err(TtfError::Truncated {
                    context: "kern.fmt0.pairs",
                });
            }
            for i in 0..u64::from(n_pairs) {
                let off = fmt0_hdr_end + i * 6;
                let left = read_u16_be(bytes, off, "kern.pair.left")?;
                let right = read_u16_be(bytes, off + 2, "kern.pair.right")?;
                let val = read_i16_be(bytes, off + 4, "kern.pair.value")?;
                if left < num_glyphs && right < num_glyphs {
                    pairs.insert((left, right), val);
                }
            }
        }
        cursor = sub_end;
    }

    Ok(pairs)
}

fn parse_cmap(
    bytes: &[u8],
    cmap_off: u64,
    cmap_len: u64,
    num_glyphs: u16,
) -> Result<BTreeMap<u32, u16>, TtfError> {
    if cmap_len < 4 {
        return Err(TtfError::Truncated { context: "cmap" });
    }
    let num_sub = read_u16_be(bytes, cmap_off + 2, "cmap.numTables")?;
    let mut best_fmt12: Option<u64> = None;
    let mut best_fmt4: Option<u64> = None;

    for i in 0..u64::from(num_sub) {
        let rec = cmap_off + 4 + i * 8;
        if rec + 8 > cmap_off + cmap_len {
            return Err(TtfError::Truncated {
                context: "cmap_records",
            });
        }
        let sub_rel = u64::from(read_u32_be(bytes, rec + 4, "cmap.subOffset")?);
        if sub_rel + 2 > cmap_len {
            continue;
        }
        let sub_off = cmap_off + sub_rel;
        let fmt = read_u16_be(bytes, sub_off, "cmap.format")?;
        if fmt == 12 && best_fmt12.is_none() {
            best_fmt12 = Some(sub_off);
        } else if fmt == 4 && best_fmt4.is_none() {
            best_fmt4 = Some(sub_off);
        }
    }

    let cmap_end = cmap_off + cmap_len;
    let mut map = BTreeMap::new();
    if let Some(sub) = best_fmt12 {
        if sub + 16 > cmap_end {
            return Err(TtfError::Truncated { context: "cmap12" });
        }
        let n_groups = read_u32_be(bytes, sub + 12, "cmap12.numGroups")?;
        let capped = n_groups.min(65_536);
        for g in 0..u64::from(capped) {
            let goff = sub + 16 + g * 12;
            if goff + 12 > cmap_end {
                return Err(TtfError::Truncated {
                    context: "cmap12.group",
                });
            }
            let start_c = read_u32_be(bytes, goff, "cmap12.start")?;
            let end_c = read_u32_be(bytes, goff + 4, "cmap12.end")?;
            let start_g = read_u32_be(bytes, goff + 8, "cmap12.startGlyph")?;
            if end_c < start_c {
                continue;
            }
            let span = (end_c - start_c).min(65_535);
            for delta in 0..=span {
                let cp = start_c.saturating_add(delta);
                let gid_u32 = start_g.saturating_add(delta);
                if let Ok(gid) = u16::try_from(gid_u32)
                    && gid < num_glyphs
                {
                    if !map.contains_key(&cp)
                        && u64::try_from(map.len()).unwrap_or(u64::MAX)
                            >= u64::from(MAX_TTF_CMAP_ENTRIES)
                    {
                        return Err(TtfError::SizeLimitExceeded {
                            limit: "MAX_TTF_CMAP_ENTRIES",
                            got: u64::from(MAX_TTF_CMAP_ENTRIES) + 1,
                            max: u64::from(MAX_TTF_CMAP_ENTRIES),
                        });
                    }
                    map.insert(cp, gid);
                }
            }
        }
        return Ok(map);
    }

    let sub = best_fmt4.ok_or(TtfError::UnsupportedFormat(
        "no cmap format 4 or format 12 subtable found",
    ))?;
    if sub + 14 > cmap_end {
        return Err(TtfError::Truncated { context: "cmap4" });
    }
    let seg_count_x2 = u64::from(read_u16_be(bytes, sub + 6, "cmap4.segCountX2")?);
    if seg_count_x2 < 2 || !seg_count_x2.is_multiple_of(2) {
        return Err(TtfError::InvalidHeader("cmap4 invalid segCountX2"));
    }
    let seg_count = seg_count_x2 / 2;
    let end_base = sub + 14;
    let start_base = end_base + seg_count_x2 + 2;
    let delta_base = start_base + seg_count_x2;
    let range_base = delta_base + seg_count_x2;
    if range_base + seg_count_x2 > cmap_end {
        return Err(TtfError::Truncated {
            context: "cmap4.arrays",
        });
    }

    for seg in 0..seg_count {
        let end_code = read_u16_be(bytes, end_base + seg * 2, "cmap4.end")?;
        let start_code = read_u16_be(bytes, start_base + seg * 2, "cmap4.start")?;
        let id_delta = read_i16_be(bytes, delta_base + seg * 2, "cmap4.delta")?;
        let range_pos = range_base + seg * 2;
        let id_range_offset = read_u16_be(bytes, range_pos, "cmap4.rangeOff")?;
        if start_code == 0xFFFF && end_code == 0xFFFF {
            break;
        }
        if end_code < start_code {
            continue;
        }
        for cp in start_code..=end_code {
            let gid = if id_range_offset == 0 {
                cp.wrapping_add(u16::from_be_bytes(id_delta.to_be_bytes()))
            } else {
                let g_off = range_pos + u64::from(id_range_offset) + u64::from(cp - start_code) * 2;
                if g_off + 2 > cmap_end {
                    return Err(TtfError::Truncated {
                        context: "cmap4.glyphIdArray",
                    });
                }
                let raw = read_u16_be(bytes, g_off, "cmap4.glyphId")?;
                if raw == 0 {
                    0
                } else {
                    raw.wrapping_add(u16::from_be_bytes(id_delta.to_be_bytes()))
                }
            };
            if gid < num_glyphs {
                let cp_u32 = u32::from(cp);
                if !map.contains_key(&cp_u32)
                    && u64::try_from(map.len()).unwrap_or(u64::MAX)
                        >= u64::from(MAX_TTF_CMAP_ENTRIES)
                {
                    return Err(TtfError::SizeLimitExceeded {
                        limit: "MAX_TTF_CMAP_ENTRIES",
                        got: u64::from(MAX_TTF_CMAP_ENTRIES) + 1,
                        max: u64::from(MAX_TTF_CMAP_ENTRIES),
                    });
                }
                map.insert(cp_u32, gid);
            }
        }
    }
    Ok(map)
}

impl TtfFont2d {
    /// Looks up the glyph index for `ch` (`0` = `.notdef` if unmapped).
    #[must_use]
    pub fn glyph_id(&self, ch: char) -> u16 {
        self.cmap.get(&u32::from(ch)).copied().unwrap_or(0)
    }

    /// Returns `(advance_width, left_side_bearing)` in font design units for `glyph_id`.
    #[must_use]
    pub fn horizontal_metrics(&self, glyph_id: u16) -> (u16, i16) {
        self.hmtx
            .get(usize::from(glyph_id))
            .copied()
            .unwrap_or((self.units_per_em / 2, 0))
    }

    /// Returns horizontal kerning adjustment in font design units for `(left_gid, right_gid)`.
    #[must_use]
    pub fn kerning_units(&self, left_gid: u16, right_gid: u16) -> i16 {
        self.kern_pairs
            .get(&(left_gid, right_gid))
            .copied()
            .unwrap_or(0)
    }

    /// Returns horizontal kerning adjustment in font design units for character pair `(left, right)`.
    #[must_use]
    pub fn kerning_chars_units(&self, left: char, right: char) -> i16 {
        let l = self.glyph_id(left);
        let r = self.glyph_id(right);
        if l == 0 || r == 0 {
            0
        } else {
            self.kerning_units(l, r)
        }
    }

    /// Total number of parsed horizontal kerning pairs in the `kern` table.
    #[must_use]
    pub fn kern_pair_count(&self) -> u32 {
        u32::try_from(self.kern_pairs.len()).unwrap_or(u32::MAX)
    }

    /// Extracts the vector outline (line segments + quadratic Bézier curves) for `glyph_id`.
    pub fn glyph_outline(&self, glyph_id: u16) -> Result<TtfGlyphOutline2d, TtfError> {
        let mut contours = Vec::new();
        let mut visited_components = 0u32;
        let mut cumulative_points = 0u32;
        self.extract_glyph_contours(
            glyph_id,
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            0,
            &mut visited_components,
            &mut cumulative_points,
            &mut contours,
        )?;
        let (advance_width, left_side_bearing) = self.horizontal_metrics(glyph_id);
        let bbox = compute_contours_bbox(&contours);
        Ok(TtfGlyphOutline2d {
            glyph_id,
            advance_width,
            left_side_bearing,
            bbox,
            contours,
        })
    }

    fn extract_glyph_contours(
        &self,
        glyph_id: u16,
        xform: [f32; 6], // [m00, m01, m10, m11, tx, ty]
        depth: u32,
        visited_components: &mut u32,
        cumulative_points: &mut u32,
        out: &mut Vec<TtfContour2d>,
    ) -> Result<(), TtfError> {
        if depth > MAX_TTF_COMPOSITE_DEPTH {
            return Err(TtfError::CompositeDepthExceeded);
        }
        let gid_u = usize::from(glyph_id);
        let start = *self
            .loca
            .get(gid_u)
            .ok_or(TtfError::InvalidGlyph("glyph_id out of range"))?;
        let end = *self
            .loca
            .get(gid_u + 1)
            .ok_or(TtfError::InvalidGlyph("loca end out of range"))?;
        if start == end {
            return Ok(());
        }
        let glyf = &self.data[self.glyf_span.0..self.glyf_span.1];
        let gs = usize::try_from(start).map_err(|_| TtfError::ArithmeticOverflow("glyf_s"))?;
        let ge = usize::try_from(end).map_err(|_| TtfError::ArithmeticOverflow("glyf_e"))?;
        let gdata = glyf.get(gs..ge).ok_or(TtfError::Truncated {
            context: "glyf_slice",
        })?;
        if gdata.len() < 10 {
            return Err(TtfError::Truncated {
                context: "glyf_header",
            });
        }
        let num_contours = read_i16_be(gdata, 0, "glyf.numContours")?;
        if num_contours >= 0 {
            let n_cont = u32::try_from(num_contours).unwrap_or(0);
            if n_cont == 0 {
                return Ok(());
            }
            if n_cont > MAX_TTF_CONTOURS {
                return Err(TtfError::SizeLimitExceeded {
                    limit: "MAX_TTF_CONTOURS",
                    got: u64::from(n_cont),
                    max: u64::from(MAX_TTF_CONTOURS),
                });
            }
            let mut pos = 10u64;
            let mut end_pts = Vec::with_capacity(usize::try_from(n_cont).unwrap_or(0));
            for i in 0..n_cont {
                let ep = read_u16_be(gdata, pos, "glyf.endPts")?;
                pos += 2;
                if i > 0 && ep <= end_pts[end_pts.len() - 1] {
                    return Err(TtfError::InvalidGlyph("non-increasing endPtsOfContours"));
                }
                end_pts.push(ep);
            }
            let total_pts = u32::from(*end_pts.last().unwrap_or(&0)) + 1;
            *cumulative_points = cumulative_points.saturating_add(total_pts);
            if total_pts > MAX_TTF_POINTS || *cumulative_points > MAX_TTF_POINTS {
                return Err(TtfError::SizeLimitExceeded {
                    limit: "MAX_TTF_POINTS",
                    got: u64::from((*cumulative_points).max(total_pts)),
                    max: u64::from(MAX_TTF_POINTS),
                });
            }
            let instr_len = u64::from(read_u16_be(gdata, pos, "glyf.instrLen")?);
            pos = pos
                .checked_add(2)
                .and_then(|v| v.checked_add(instr_len))
                .ok_or(TtfError::ArithmeticOverflow("glyf.instr"))?;

            let total_pts_usize = usize::try_from(total_pts).unwrap_or(0);
            let mut flags = Vec::with_capacity(total_pts_usize);
            while flags.len() < total_pts_usize {
                let f = *checked_slice(gdata, pos, 1, "glyf.flags")?.first().ok_or(
                    TtfError::Truncated {
                        context: "glyf.flags",
                    },
                )?;
                pos += 1;
                flags.push(f);
                if (f & 0x08) != 0 {
                    let rep = usize::from(
                        *checked_slice(gdata, pos, 1, "glyf.flag_repeat")?
                            .first()
                            .ok_or(TtfError::Truncated {
                                context: "glyf.flag_repeat",
                            })?,
                    );
                    pos += 1;
                    if flags.len().saturating_add(rep) > total_pts_usize {
                        return Err(TtfError::InvalidGlyph("flag repeat exceeds point count"));
                    }
                    for _ in 0..rep {
                        flags.push(f);
                    }
                }
            }

            let mut xs = Vec::with_capacity(total_pts_usize);
            let mut cur_x: i32 = 0;
            for &f in &flags {
                let dx: i32 = if (f & 0x02) != 0 {
                    let b = i32::from(checked_slice(gdata, pos, 1, "glyf.x8")?[0]);
                    pos += 1;
                    if (f & 0x10) != 0 { b } else { -b }
                } else if (f & 0x10) != 0 {
                    0
                } else {
                    let v = i32::from(read_i16_be(gdata, pos, "glyf.x16")?);
                    pos += 2;
                    v
                };
                cur_x = cur_x.saturating_add(dx);
                xs.push(cur_x);
            }

            let mut ys = Vec::with_capacity(total_pts_usize);
            let mut cur_y: i32 = 0;
            for &f in &flags {
                let dy: i32 = if (f & 0x04) != 0 {
                    let b = i32::from(checked_slice(gdata, pos, 1, "glyf.y8")?[0]);
                    pos += 1;
                    if (f & 0x20) != 0 { b } else { -b }
                } else if (f & 0x20) != 0 {
                    0
                } else {
                    let v = i32::from(read_i16_be(gdata, pos, "glyf.y16")?);
                    pos += 2;
                    v
                };
                cur_y = cur_y.saturating_add(dy);
                ys.push(cur_y);
            }

            let apply = |x: i32, y: i32| -> [f32; 2] {
                #[allow(clippy::cast_precision_loss)]
                let fx = x as f32;
                #[allow(clippy::cast_precision_loss)]
                let fy = y as f32;
                [
                    xform[0] * fx + xform[1] * fy + xform[4],
                    xform[2] * fx + xform[3] * fy + xform[5],
                ]
            };

            let mut start_pt = 0usize;
            for ep in end_pts {
                let end_pt = usize::from(ep);
                if end_pt < start_pt || end_pt >= total_pts_usize {
                    return Err(TtfError::InvalidGlyph("contour index out of bounds"));
                }
                let mut raw_pts: Vec<([f32; 2], bool)> = Vec::with_capacity(end_pt - start_pt + 1);
                for idx in start_pt..=end_pt {
                    raw_pts.push((apply(xs[idx], ys[idx]), (flags[idx] & 0x01) != 0));
                }
                if let Some(contour) = build_ttf_contour(&raw_pts) {
                    let next_contours = u64::try_from(out.len())
                        .unwrap_or(u64::MAX)
                        .saturating_add(1);
                    if next_contours > u64::from(MAX_TTF_CONTOURS) {
                        return Err(TtfError::SizeLimitExceeded {
                            limit: "MAX_TTF_CONTOURS",
                            got: next_contours,
                            max: u64::from(MAX_TTF_CONTOURS),
                        });
                    }
                    out.push(contour);
                }
                start_pt = end_pt + 1;
            }
            Ok(())
        } else {
            // Composite glyph
            let mut pos = 10u64;
            loop {
                *visited_components = visited_components.saturating_add(1);
                if *visited_components > MAX_TTF_COMPOSITE_COMPONENTS {
                    return Err(TtfError::SizeLimitExceeded {
                        limit: "MAX_TTF_COMPOSITE_COMPONENTS",
                        got: u64::from(*visited_components),
                        max: u64::from(MAX_TTF_COMPOSITE_COMPONENTS),
                    });
                }
                let cflags = read_u16_be(gdata, pos, "comp.flags")?;
                let comp_gid = read_u16_be(gdata, pos + 2, "comp.gid")?;
                pos += 4;

                let (arg1, arg2): (i32, i32) = if (cflags & 0x0001) != 0 {
                    let a1 = i32::from(read_i16_be(gdata, pos, "comp.arg1_16")?);
                    let a2 = i32::from(read_i16_be(gdata, pos + 2, "comp.arg2_16")?);
                    pos += 4;
                    (a1, a2)
                } else {
                    let s = checked_slice(gdata, pos, 2, "comp.args8")?;
                    pos += 2;
                    (i32::from(s[0].cast_signed()), i32::from(s[1].cast_signed()))
                };

                let (dx, dy) = if (cflags & 0x0002) != 0 {
                    #[allow(clippy::cast_precision_loss)]
                    (arg1 as f32, arg2 as f32)
                } else {
                    (0.0, 0.0)
                };

                let mut cmat = [1.0f32, 0.0, 0.0, 1.0];
                if (cflags & 0x0008) != 0 {
                    let s = f32::from(read_i16_be(gdata, pos, "comp.scale")?) / 16_384.0;
                    pos += 2;
                    cmat = [s, 0.0, 0.0, s];
                } else if (cflags & 0x0040) != 0 {
                    let sx = f32::from(read_i16_be(gdata, pos, "comp.sx")?) / 16_384.0;
                    let sy = f32::from(read_i16_be(gdata, pos + 2, "comp.sy")?) / 16_384.0;
                    pos += 4;
                    cmat = [sx, 0.0, 0.0, sy];
                } else if (cflags & 0x0080) != 0 {
                    let m00 = f32::from(read_i16_be(gdata, pos, "comp.m00")?) / 16_384.0;
                    let m10 = f32::from(read_i16_be(gdata, pos + 2, "comp.m10")?) / 16_384.0;
                    let m01 = f32::from(read_i16_be(gdata, pos + 4, "comp.m01")?) / 16_384.0;
                    let m11 = f32::from(read_i16_be(gdata, pos + 6, "comp.m11")?) / 16_384.0;
                    pos += 8;
                    cmat = [m00, m01, m10, m11];
                }

                let combined = [
                    xform[0] * cmat[0] + xform[1] * cmat[2],
                    xform[0] * cmat[1] + xform[1] * cmat[3],
                    xform[2] * cmat[0] + xform[3] * cmat[2],
                    xform[2] * cmat[1] + xform[3] * cmat[3],
                    xform[0] * dx + xform[1] * dy + xform[4],
                    xform[2] * dx + xform[3] * dy + xform[5],
                ];
                self.extract_glyph_contours(
                    comp_gid,
                    combined,
                    depth + 1,
                    visited_components,
                    cumulative_points,
                    out,
                )?;

                if (cflags & 0x0020) == 0 {
                    break;
                }
            }
            Ok(())
        }
    }
}

fn build_ttf_contour(pts: &[([f32; 2], bool)]) -> Option<TtfContour2d> {
    if pts.len() < 2 {
        return None;
    }
    let mid = |a: [f32; 2], b: [f32; 2]| [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
    let n = pts.len();
    let first_on = pts.iter().position(|p| p.1);

    // Start from an explicit on-curve point, or synthesize an implicit midpoint if all off-curve.
    let (start_pos, start_idx, count) = if let Some(idx) = first_on {
        (pts[idx].0, (idx + 1) % n, n)
    } else {
        (mid(pts[n - 1].0, pts[0].0), 0, n)
    };

    let mut edges = Vec::with_capacity(n);
    let mut cur = start_pos;
    let mut i = 0usize;
    let mut pending_off: Option<[f32; 2]> = None;

    while i < count {
        let (pt, on_curve) = pts[(start_idx + i) % n];
        i += 1;
        if on_curve {
            if let Some(ctrl) = pending_off.take() {
                if dist2(cur, pt) > 1e-6 || dist2(cur, ctrl) > 1e-6 {
                    edges.push(TtfEdge2d::Quad {
                        p0: cur,
                        p1: ctrl,
                        p2: pt,
                    });
                }
            } else if dist2(cur, pt) > 1e-6 {
                edges.push(TtfEdge2d::Line { p0: cur, p1: pt });
            }
            cur = pt;
        } else if let Some(prev_ctrl) = pending_off {
            let m = mid(prev_ctrl, pt);
            edges.push(TtfEdge2d::Quad {
                p0: cur,
                p1: prev_ctrl,
                p2: m,
            });
            cur = m;
            pending_off = Some(pt);
        } else {
            pending_off = Some(pt);
        }
    }
    if let Some(ctrl) = pending_off {
        edges.push(TtfEdge2d::Quad {
            p0: cur,
            p1: ctrl,
            p2: start_pos,
        });
    } else if dist2(cur, start_pos) > 1e-6 {
        edges.push(TtfEdge2d::Line {
            p0: cur,
            p1: start_pos,
        });
    }

    if edges.is_empty() {
        None
    } else {
        Some(TtfContour2d { edges })
    }
}

fn compute_contours_bbox(contours: &[TtfContour2d]) -> [f32; 4] {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut expand = |p: [f32; 2]| {
        min_x = min_x.min(p[0]);
        min_y = min_y.min(p[1]);
        max_x = max_x.max(p[0]);
        max_y = max_y.max(p[1]);
    };
    for c in contours {
        for e in &c.edges {
            match *e {
                TtfEdge2d::Line { p0, p1 } => {
                    expand(p0);
                    expand(p1);
                }
                TtfEdge2d::Quad { p0, p1, p2 } => {
                    expand(p0);
                    expand(p1);
                    expand(p2);
                }
            }
        }
    }
    if min_x.is_finite() {
        [min_x, min_y, max_x, max_y]
    } else {
        [0.0, 0.0, 0.0, 0.0]
    }
}

/// Glyph authoring input for [`encode_minimal_ttf`] (TrueType Y-up coordinates, CW = outer, CCW = hole).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TtfGlyphInput2d {
    /// Unicode BMP character (`U+0020..=U+FFFE`).
    pub ch: char,
    /// Horizontal advance width in font design units.
    pub advance_width: u16,
    /// Left side bearing in font design units.
    pub left_side_bearing: i16,
    /// Contours, each a list of `(x, y, on_curve)` points.
    pub contours: Vec<Vec<(i16, i16, bool)>>,
}

/// Horizontal pair kerning entry for [`encode_minimal_ttf_with_kerning`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TtfKernPairInput2d {
    /// Left character of the kerning pair (e.g. `'A'` or `'L'`).
    pub left: char,
    /// Right character of the kerning pair (e.g. `'V'` or `'O'`).
    pub right: char,
    /// Horizontal adjustment in font design units (negative tightens spacing, positive widens).
    pub value_units: i16,
}

/// Encodes a spec-compliant minimal TrueType `.ttf` binary containing `cmap` (Format 4), `glyf`,
/// `head`, `hhea`, `hmtx`, `loca` (32-bit), and `maxp` tables for deterministic testing and asset generation.
#[must_use]
pub fn encode_minimal_ttf(
    units_per_em: u16,
    ascender: i16,
    descender: i16,
    glyphs: &[TtfGlyphInput2d],
) -> Vec<u8> {
    encode_minimal_ttf_with_kerning(units_per_em, ascender, descender, glyphs, &[])
}

/// Encodes a spec-compliant minimal TrueType `.ttf` binary with an optional `kern` Format 0 table.
#[must_use]
pub fn encode_minimal_ttf_with_kerning(
    units_per_em: u16,
    ascender: i16,
    descender: i16,
    glyphs: &[TtfGlyphInput2d],
    kern_pairs: &[TtfKernPairInput2d],
) -> Vec<u8> {
    let upem = units_per_em.clamp(64, 16_384);
    // Glyph 0 is `.notdef` (simple empty/box), followed by sorted unique BMP chars.
    let mut sorted: Vec<TtfGlyphInput2d> = glyphs.to_vec();
    sorted.sort_by_key(|g| g.ch);
    sorted.dedup_by_key(|g| g.ch);
    sorted.truncate(65_534);

    let num_glyphs = u16::try_from(sorted.len() + 1).unwrap_or(u16::MAX);
    let mut glyf_buf: Vec<u8> = Vec::new();
    let mut loca_offsets: Vec<u32> = Vec::with_capacity(usize::from(num_glyphs) + 1);
    let mut hmtx_buf: Vec<u8> = Vec::with_capacity(usize::from(num_glyphs) * 4);

    // Glyph 0 (.notdef): empty outline
    loca_offsets.push(0);
    hmtx_buf.extend_from_slice(&(upem / 2).to_be_bytes());
    hmtx_buf.extend_from_slice(&0i16.to_be_bytes());

    let mut global_min_x = 0i16;
    let mut global_min_y = descender;
    let mut global_max_x = i16::try_from(upem).unwrap_or(1000);
    let mut global_max_y = ascender;

    for g in &sorted {
        let g_start = u32::try_from(glyf_buf.len()).unwrap_or(u32::MAX);
        loca_offsets.push(g_start);
        hmtx_buf.extend_from_slice(&g.advance_width.to_be_bytes());
        hmtx_buf.extend_from_slice(&g.left_side_bearing.to_be_bytes());

        let non_empty: Vec<&Vec<(i16, i16, bool)>> =
            g.contours.iter().filter(|c| c.len() >= 2).collect();
        if non_empty.is_empty() {
            continue;
        }
        let mut x_min = i16::MAX;
        let mut y_min = i16::MAX;
        let mut x_max = i16::MIN;
        let mut y_max = i16::MIN;
        for c in &non_empty {
            for &(x, y, _) in *c {
                x_min = x_min.min(x);
                y_min = y_min.min(y);
                x_max = x_max.max(x);
                y_max = y_max.max(y);
            }
        }
        global_min_x = global_min_x.min(x_min);
        global_min_y = global_min_y.min(y_min);
        global_max_x = global_max_x.max(x_max);
        global_max_y = global_max_y.max(y_max);

        let n_cont = i16::try_from(non_empty.len()).unwrap_or(0);
        glyf_buf.extend_from_slice(&n_cont.to_be_bytes());
        glyf_buf.extend_from_slice(&x_min.to_be_bytes());
        glyf_buf.extend_from_slice(&y_min.to_be_bytes());
        glyf_buf.extend_from_slice(&x_max.to_be_bytes());
        glyf_buf.extend_from_slice(&y_max.to_be_bytes());

        let mut pt_cursor = 0usize;
        for c in &non_empty {
            pt_cursor += c.len();
            let ep = u16::try_from(pt_cursor - 1).unwrap_or(0);
            glyf_buf.extend_from_slice(&ep.to_be_bytes());
        }
        // instructionLength = 0
        glyf_buf.extend_from_slice(&0u16.to_be_bytes());
        // flags (16-bit signed deltas for clean simplicity: bit 0 = on-curve only)
        for c in &non_empty {
            for &(_, _, on_curve) in *c {
                glyf_buf.push(u8::from(on_curve));
            }
        }
        let mut prev_x = 0i16;
        for c in &non_empty {
            for &(x, _, _) in *c {
                let dx = x.wrapping_sub(prev_x);
                prev_x = x;
                glyf_buf.extend_from_slice(&dx.to_be_bytes());
            }
        }
        let mut prev_y = 0i16;
        for c in &non_empty {
            for &(_, y, _) in *c {
                let dy = y.wrapping_sub(prev_y);
                prev_y = y;
                glyf_buf.extend_from_slice(&dy.to_be_bytes());
            }
        }
        while !glyf_buf.len().is_multiple_of(4) {
            glyf_buf.push(0);
        }
    }
    loca_offsets.push(u32::try_from(glyf_buf.len()).unwrap_or(u32::MAX));

    let mut loca_buf = Vec::with_capacity(loca_offsets.len() * 4);
    for off in loca_offsets {
        loca_buf.extend_from_slice(&off.to_be_bytes());
    }

    // cmap Format 4 (coalesced contiguous BMP ranges + 0xFFFF terminator, capped at 8,188 ranges
    // so `16 + (8_188 + 1) * 8 = 65_528 <= u16::MAX` never overflows `sub_len: u16`).
    const MAX_CMAP_FMT4_RANGES: usize = 8_188;
    let mut segments: Vec<(u16, u16, i16)> = Vec::new();
    for (i, g) in sorted.iter().enumerate() {
        if let Ok(cp) = u16::try_from(u32::from(g.ch))
            && cp < 0xFFFF
        {
            let gid = u16::try_from(i + 1).unwrap_or(0);
            let delta = i16::from_be_bytes(gid.wrapping_sub(cp).to_be_bytes());
            if let Some(last) = segments.last_mut()
                && last.1.checked_add(1) == Some(cp)
                && last.2 == delta
            {
                last.1 = cp;
            } else if segments.len() < MAX_CMAP_FMT4_RANGES {
                segments.push((cp, cp, delta));
            }
        }
    }
    segments.push((0xFFFF, 0xFFFF, 1));
    let seg_count = u16::try_from(segments.len()).unwrap_or(1);
    let seg_count_x2 = seg_count * 2;
    let sub_len = 16 + seg_count * 8;
    let mut cmap_buf = Vec::new();
    cmap_buf.extend_from_slice(&0u16.to_be_bytes()); // version
    cmap_buf.extend_from_slice(&1u16.to_be_bytes()); // numTables
    cmap_buf.extend_from_slice(&3u16.to_be_bytes()); // platformID Windows
    cmap_buf.extend_from_slice(&1u16.to_be_bytes()); // encodingID Unicode BMP
    cmap_buf.extend_from_slice(&12u32.to_be_bytes()); // subtable offset
    cmap_buf.extend_from_slice(&4u16.to_be_bytes()); // format 4
    cmap_buf.extend_from_slice(&sub_len.to_be_bytes());
    cmap_buf.extend_from_slice(&0u16.to_be_bytes()); // language
    cmap_buf.extend_from_slice(&seg_count_x2.to_be_bytes());
    cmap_buf.extend_from_slice(&2u16.to_be_bytes()); // searchRange
    cmap_buf.extend_from_slice(&0u16.to_be_bytes()); // entrySelector
    cmap_buf.extend_from_slice(&0u16.to_be_bytes()); // rangeShift
    for &(_, end_c, _) in &segments {
        cmap_buf.extend_from_slice(&end_c.to_be_bytes());
    }
    cmap_buf.extend_from_slice(&0u16.to_be_bytes()); // reservedPad
    for &(start_c, _, _) in &segments {
        cmap_buf.extend_from_slice(&start_c.to_be_bytes());
    }
    for &(_, _, delta) in &segments {
        cmap_buf.extend_from_slice(&delta.to_be_bytes());
    }
    for _ in &segments {
        cmap_buf.extend_from_slice(&0u16.to_be_bytes()); // idRangeOffset = 0
    }

    // head (54 bytes)
    let mut head_buf = vec![0u8; 54];
    head_buf[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    head_buf[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes()); // magicNumber
    head_buf[18..20].copy_from_slice(&upem.to_be_bytes());
    head_buf[36..38].copy_from_slice(&global_min_x.to_be_bytes());
    head_buf[38..40].copy_from_slice(&global_min_y.to_be_bytes());
    head_buf[40..42].copy_from_slice(&global_max_x.to_be_bytes());
    head_buf[42..44].copy_from_slice(&global_max_y.to_be_bytes());
    head_buf[50..52].copy_from_slice(&1i16.to_be_bytes()); // indexToLocFormat = 1 (32-bit)

    // hhea (36 bytes)
    let mut hhea_buf = vec![0u8; 36];
    hhea_buf[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    hhea_buf[4..6].copy_from_slice(&ascender.to_be_bytes());
    hhea_buf[6..8].copy_from_slice(&descender.to_be_bytes());
    hhea_buf[34..36].copy_from_slice(&num_glyphs.to_be_bytes());

    // maxp (6 bytes v0.5 / 32 bytes v1.0)
    let mut maxp_buf = vec![0u8; 32];
    maxp_buf[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    maxp_buf[4..6].copy_from_slice(&num_glyphs.to_be_bytes());

    // Assemble sorted sfnt directory + padded tables (including optional `kern` Format 0 table)
    let mut raw_tables: Vec<([u8; 4], Vec<u8>)> = vec![
        (*b"cmap", cmap_buf),
        (*b"glyf", glyf_buf),
        (*b"head", head_buf),
        (*b"hhea", hhea_buf),
        (*b"hmtx", hmtx_buf),
        (*b"loca", loca_buf),
        (*b"maxp", maxp_buf),
    ];

    if !kern_pairs.is_empty() {
        let mut char_to_gid: BTreeMap<char, u16> = BTreeMap::new();
        for (i, g) in sorted.iter().enumerate() {
            if let Ok(gid) = u16::try_from(i + 1) {
                char_to_gid.insert(g.ch, gid);
            }
        }
        let mut resolved_pairs: Vec<(u16, u16, i16)> = Vec::new();
        for kp in kern_pairs {
            if let (Some(&l), Some(&r)) = (char_to_gid.get(&kp.left), char_to_gid.get(&kp.right)) {
                resolved_pairs.push((l, r, kp.value_units));
            }
        }
        resolved_pairs.sort_by_key(|&(l, r, _)| (l, r));
        resolved_pairs.dedup_by_key(|p| (p.0, p.1));
        if !resolved_pairs.is_empty() {
            let n_pairs = u16::try_from(resolved_pairs.len()).unwrap_or(u16::MAX);
            let sub_len =
                u16::try_from(6usize + 8usize + usize::from(n_pairs) * 6).unwrap_or(u16::MAX);
            let mut kern_buf = Vec::with_capacity(4 + usize::from(sub_len));
            kern_buf.extend_from_slice(&0u16.to_be_bytes()); // version 0
            kern_buf.extend_from_slice(&1u16.to_be_bytes()); // nTables = 1
            kern_buf.extend_from_slice(&0u16.to_be_bytes()); // subtable version 0
            kern_buf.extend_from_slice(&sub_len.to_be_bytes());
            kern_buf.extend_from_slice(&0x0001u16.to_be_bytes()); // format 0 + horizontal bit
            kern_buf.extend_from_slice(&n_pairs.to_be_bytes());
            let mut pow2 = 1u16;
            let mut entry_sel = 0u16;
            while pow2.saturating_mul(2) <= n_pairs {
                pow2 *= 2;
                entry_sel += 1;
            }
            let search_range = pow2.saturating_mul(6);
            let range_shift = n_pairs.saturating_mul(6).saturating_sub(search_range);
            kern_buf.extend_from_slice(&search_range.to_be_bytes());
            kern_buf.extend_from_slice(&entry_sel.to_be_bytes());
            kern_buf.extend_from_slice(&range_shift.to_be_bytes());
            for &(l, r, val) in resolved_pairs.iter().take(usize::from(n_pairs)) {
                kern_buf.extend_from_slice(&l.to_be_bytes());
                kern_buf.extend_from_slice(&r.to_be_bytes());
                kern_buf.extend_from_slice(&val.to_be_bytes());
            }
            raw_tables.push((*b"kern", kern_buf));
            raw_tables.sort_by_key(|(tag, _)| *tag);
        }
    }

    let n_tables = u16::try_from(raw_tables.len()).unwrap_or(7);
    let mut out = Vec::new();
    out.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    out.extend_from_slice(&n_tables.to_be_bytes());
    let mut entry_pow = 1u16;
    let mut entry_sel = 0u16;
    while entry_pow.saturating_mul(2) <= n_tables {
        entry_pow *= 2;
        entry_sel += 1;
    }
    let sr = entry_pow.saturating_mul(16);
    let rs = n_tables.saturating_mul(16).saturating_sub(sr);
    out.extend_from_slice(&sr.to_be_bytes());
    out.extend_from_slice(&entry_sel.to_be_bytes());
    out.extend_from_slice(&rs.to_be_bytes());

    let mut cur_offset = 12u32 + u32::from(n_tables) * 16;
    for (tag, data) in &raw_tables {
        let len = u32::try_from(data.len()).unwrap_or(0);
        out.extend_from_slice(tag);
        out.extend_from_slice(&0u32.to_be_bytes()); // checksum
        out.extend_from_slice(&cur_offset.to_be_bytes());
        out.extend_from_slice(&len.to_be_bytes());
        let padded = (len + 3) & !3;
        cur_offset = cur_offset.saturating_add(padded);
    }
    for (_, data) in &raw_tables {
        out.extend_from_slice(data);
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
    }
    out
}

// ================================================================================================
// Chlumsky Sharp-Corner Multi-Channel Signed Distance Field (MSDF) Baker
// ================================================================================================

const CHAN_R: u8 = 1;
const CHAN_G: u8 = 2;
const CHAN_B: u8 = 4;
const COLOR_YELLOW: u8 = CHAN_R | CHAN_G;
const COLOR_CYAN: u8 = CHAN_G | CHAN_B;
const COLOR_MAGENTA: u8 = CHAN_R | CHAN_B;
const COLOR_WHITE: u8 = CHAN_R | CHAN_G | CHAN_B;

#[inline]
fn dist2(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    dx * dx + dy * dy
}

#[inline]
fn cross2(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[1] - a[1] * b[0]
}

#[inline]
fn dot2(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

#[inline]
fn norm2(v: [f32; 2]) -> [f32; 2] {
    let len = v[0].hypot(v[1]);
    if len > 1e-7 {
        [v[0] / len, v[1] / len]
    } else {
        [1.0, 0.0]
    }
}

fn edge_dir_start(e: TtfEdge2d) -> [f32; 2] {
    match e {
        TtfEdge2d::Line { p0, p1 } => norm2([p1[0] - p0[0], p1[1] - p0[1]]),
        TtfEdge2d::Quad { p0, p1, p2 } => {
            let d = [p1[0] - p0[0], p1[1] - p0[1]];
            if d[0] * d[0] + d[1] * d[1] > 1e-8 {
                norm2(d)
            } else {
                norm2([p2[0] - p0[0], p2[1] - p0[1]])
            }
        }
    }
}

fn edge_dir_end(e: TtfEdge2d) -> [f32; 2] {
    match e {
        TtfEdge2d::Line { p0, p1 } => norm2([p1[0] - p0[0], p1[1] - p0[1]]),
        TtfEdge2d::Quad { p0, p1, p2 } => {
            let d = [p2[0] - p1[0], p2[1] - p1[1]];
            if d[0] * d[0] + d[1] * d[1] > 1e-8 {
                norm2(d)
            } else {
                norm2([p2[0] - p0[0], p2[1] - p0[1]])
            }
        }
    }
}

fn eval_quad(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], t: f32) -> [f32; 2] {
    let u = 1.0 - t;
    [
        u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0],
        u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1],
    ]
}

fn eval_quad_deriv(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], t: f32) -> [f32; 2] {
    let u = 1.0 - t;
    [
        2.0 * u * (p1[0] - p0[0]) + 2.0 * t * (p2[0] - p1[0]),
        2.0 * u * (p1[1] - p0[1]) + 2.0 * t * (p2[1] - p1[1]),
    ]
}

fn split_edge_thirds(e: TtfEdge2d) -> [TtfEdge2d; 3] {
    match e {
        TtfEdge2d::Line { p0, p1 } => {
            let lerp = |t: f32| [p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t];
            let a = lerp(1.0 / 3.0);
            let b = lerp(2.0 / 3.0);
            [
                TtfEdge2d::Line { p0, p1: a },
                TtfEdge2d::Line { p0: a, p1: b },
                TtfEdge2d::Line { p0: b, p1 },
            ]
        }
        TtfEdge2d::Quad { p0, p1, p2 } => {
            let a = eval_quad(p0, p1, p2, 1.0 / 3.0);
            let b = eval_quad(p0, p1, p2, 2.0 / 3.0);
            let c0 = [p0[0] + (p1[0] - p0[0]) / 3.0, p0[1] + (p1[1] - p0[1]) / 3.0];
            let c2 = [p2[0] + (p1[0] - p2[0]) / 3.0, p2[1] + (p1[1] - p2[1]) / 3.0];
            let m01 = [
                p0[0] + (p1[0] - p0[0]) * (2.0 / 3.0),
                p0[1] + (p1[1] - p0[1]) * (2.0 / 3.0),
            ];
            let m12 = [p1[0] + (p2[0] - p1[0]) / 3.0, p1[1] + (p2[1] - p1[1]) / 3.0];
            let c1 = [(m01[0] + m12[0]) * 0.5, (m01[1] + m12[1]) * 0.5];
            [
                TtfEdge2d::Quad { p0, p1: c0, p2: a },
                TtfEdge2d::Quad {
                    p0: a,
                    p1: c1,
                    p2: b,
                },
                TtfEdge2d::Quad { p0: b, p1: c2, p2 },
            ]
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ColoredEdge {
    edge: TtfEdge2d,
    color: u8,
}

fn color_contour_edges(contour: &TtfContour2d, sin_angle_thresh: f32) -> Vec<ColoredEdge> {
    let n = contour.edges.len();
    if n == 0 {
        return Vec::new();
    }
    let is_corner = |a: TtfEdge2d, b: TtfEdge2d| -> bool {
        let da = edge_dir_end(a);
        let db = edge_dir_start(b);
        dot2(da, db) <= 0.0 || cross2(da, db).abs() > sin_angle_thresh
    };

    let mut corners = Vec::new();
    for i in 0..n {
        let prev = contour.edges[(i + n - 1) % n];
        let curr = contour.edges[i];
        if is_corner(prev, curr) {
            corners.push(i);
        }
    }

    if corners.is_empty() {
        // Smooth closed loop (e.g. 'O'): all white keeps true Euclidean SDF across all 3 channels.
        return contour
            .edges
            .iter()
            .map(|&edge| ColoredEdge {
                edge,
                color: COLOR_WHITE,
            })
            .collect();
    }

    if corners.len() == 1 {
        let c = corners[0];
        let mut out = Vec::with_capacity(n + 2);
        if n == 1 {
            let parts = split_edge_thirds(contour.edges[0]);
            out.push(ColoredEdge {
                edge: parts[0],
                color: COLOR_MAGENTA,
            });
            out.push(ColoredEdge {
                edge: parts[1],
                color: COLOR_WHITE,
            });
            out.push(ColoredEdge {
                edge: parts[2],
                color: COLOR_CYAN,
            });
        } else {
            let colors = [COLOR_MAGENTA, COLOR_WHITE, COLOR_CYAN];
            for step in 0..n {
                let idx = (c + step) % n;
                let color = if step == 0 {
                    colors[0]
                } else if step + 1 == n {
                    colors[2]
                } else {
                    colors[1]
                };
                out.push(ColoredEdge {
                    edge: contour.edges[idx],
                    color,
                });
            }
        }
        return out;
    }

    // >= 2 sharp corners: cycle Yellow (RG) -> Cyan (GB) -> Magenta (RB) ensuring adjacent
    // corner segments (including wrap-around) never share the same 2-channel pair.
    let palette = [COLOR_YELLOW, COLOR_CYAN, COLOR_MAGENTA];
    let seg_count = corners.len();
    let mut seg_colors = Vec::with_capacity(seg_count);
    for s in 0..seg_count {
        let mut col = palette[s % 3];
        if s + 1 == seg_count && col == seg_colors[0] {
            col = palette[(s + 1) % 3];
        }
        seg_colors.push(col);
    }

    let mut out = Vec::with_capacity(n);
    for s in 0..seg_count {
        let start = corners[s];
        let end = corners[(s + 1) % seg_count];
        let color = seg_colors[s];
        let mut i = start;
        loop {
            out.push(ColoredEdge {
                edge: contour.edges[i],
                color,
            });
            i = (i + 1) % n;
            if i == end {
                break;
            }
        }
    }
    out
}

/// Real roots of `a*t^3 + b*t^2 + c*t + d = 0` inside `(0, 1)`.
fn solve_cubic_unit_interval(a: f64, b: f64, c: f64, d: f64) -> ([f64; 3], usize) {
    let mut roots = [0.0f64; 3];
    let mut count = 0usize;
    let mut push = |t: f64| {
        if t > 1e-6 && t < 1.0 - 1e-6 && count < 3 {
            roots[count] = t;
            count += 1;
        }
    };

    if a.abs() < 1e-10 {
        if b.abs() < 1e-10 {
            if c.abs() > 1e-10 {
                push(-d / c);
            }
        } else {
            let disc = c * c - 4.0 * b * d;
            if disc >= 0.0 {
                let s = disc.sqrt();
                push((-c - s) / (2.0 * b));
                push((-c + s) / (2.0 * b));
            }
        }
        return (roots, count);
    }

    let bn = b / a;
    let cn = c / a;
    let dn = d / a;
    let q = (bn * bn - 3.0 * cn) / 9.0;
    let r = (2.0 * bn * bn * bn - 9.0 * bn * cn + 27.0 * dn) / 54.0;
    let r2 = r * r;
    let q3 = q * q * q;
    let shift = bn / 3.0;
    if r2 < q3 && q > 0.0 {
        let sq = q.sqrt();
        let cos_arg = (r / (q * sq)).clamp(-1.0, 1.0);
        let theta = cos_arg.acos();
        let two_sq = -2.0 * sq;
        push(two_sq * (theta / 3.0).cos() - shift);
        push(two_sq * ((theta + std::f64::consts::TAU) / 3.0).cos() - shift);
        push(two_sq * ((theta - std::f64::consts::TAU) / 3.0).cos() - shift);
    } else {
        let sgn = if r < 0.0 { -1.0 } else { 1.0 };
        let aa = -sgn * (r.abs() + (r2 - q3).max(0.0).sqrt()).cbrt();
        let bb = if aa.abs() > 1e-12 { q / aa } else { 0.0 };
        push((aa + bb) - shift);
    }
    (roots, count)
}

#[derive(Debug, Clone, Copy)]
struct SignedEdgeSample {
    /// True signed Euclidean distance (`< 0` inside, `> 0` outside).
    signed_dist: f32,
    /// Orthogonality tie-breaker `|cross(unit_tangent, unit_dir)|` in `[0, 1]`.
    orthogonality: f32,
    /// Closest parameter `t` on `[0, 1]`.
    t: f32,
    /// Closest point on the edge.
    q: [f32; 2],
    /// Unit tangent at `t`.
    tangent: [f32; 2],
}

impl SignedEdgeSample {
    const FAR: Self = Self {
        signed_dist: f32::INFINITY,
        orthogonality: 0.0,
        t: 0.5,
        q: [0.0, 0.0],
        tangent: [1.0, 0.0],
    };

    #[inline]
    fn is_closer_than(&self, other: &Self) -> bool {
        let da = self.signed_dist.abs();
        let db = other.signed_dist.abs();
        if (da - db).abs() > 1e-5 {
            da < db
        } else {
            self.orthogonality > other.orthogonality
        }
    }

    /// Computes Chlumsky endpoint pseudo-distance when `p` projects beyond `t == 0` or `t == 1`.
    #[inline]
    fn pseudo_signed_distance(&self, p: [f32; 2]) -> f32 {
        if !self.signed_dist.is_finite() {
            return self.signed_dist;
        }
        let rel = [p[0] - self.q[0], p[1] - self.q[1]];
        if self.t <= 0.0 {
            let proj = dot2(rel, self.tangent);
            if proj < 0.0 {
                return cross2(self.tangent, rel);
            }
        } else if self.t >= 1.0 {
            let proj = dot2(rel, self.tangent);
            if proj > 0.0 {
                return cross2(self.tangent, rel);
            }
        }
        self.signed_dist
    }
}

fn signed_distance_edge(edge: TtfEdge2d, p: [f32; 2]) -> SignedEdgeSample {
    match edge {
        TtfEdge2d::Line { p0, p1 } => {
            let ab = [p1[0] - p0[0], p1[1] - p0[1]];
            let len2 = dot2(ab, ab);
            if len2 <= 1e-10 {
                return SignedEdgeSample::FAR;
            }
            let ap = [p[0] - p0[0], p[1] - p0[1]];
            let t_unclamped = dot2(ap, ab) / len2;
            let t = t_unclamped.clamp(0.0, 1.0);
            let q = [p0[0] + ab[0] * t, p0[1] + ab[1] * t];
            let rel = [p[0] - q[0], p[1] - q[1]];
            let dist = rel[0].hypot(rel[1]);
            let tangent = norm2(ab);
            let sign = if cross2(ab, ap) >= 0.0 { 1.0 } else { -1.0 };
            let ortho = if dist > 1e-7 {
                cross2(tangent, [rel[0] / dist, rel[1] / dist]).abs()
            } else {
                1.0
            };
            SignedEdgeSample {
                signed_dist: sign * dist,
                orthogonality: ortho,
                t: if t_unclamped <= 0.0 {
                    0.0
                } else if t_unclamped >= 1.0 {
                    1.0
                } else {
                    t
                },
                q,
                tangent,
            }
        }
        TtfEdge2d::Quad { p0, p1, p2 } => {
            // B(t) - p = a*t^2 + 2*b*t + c
            let qa = [
                f64::from(p2[0]) - 2.0 * f64::from(p1[0]) + f64::from(p0[0]),
                f64::from(p2[1]) - 2.0 * f64::from(p1[1]) + f64::from(p0[1]),
            ];
            let qb = [
                f64::from(p1[0]) - f64::from(p0[0]),
                f64::from(p1[1]) - f64::from(p0[1]),
            ];
            let qc = [
                f64::from(p0[0]) - f64::from(p[0]),
                f64::from(p0[1]) - f64::from(p[1]),
            ];
            let ca = qa[0] * qa[0] + qa[1] * qa[1];
            let cb = 3.0 * (qa[0] * qb[0] + qa[1] * qb[1]);
            let cc = 2.0 * (qb[0] * qb[0] + qb[1] * qb[1]) + (qa[0] * qc[0] + qa[1] * qc[1]);
            let cd = qb[0] * qc[0] + qb[1] * qc[1];

            let (roots, rcount) = solve_cubic_unit_interval(ca, cb, cc, cd);
            let mut candidates = [0.0f32, 1.0, 0.0, 0.0, 0.0];
            let mut n_cand = 2usize;
            for &r in &roots[..rcount] {
                #[allow(clippy::cast_possible_truncation)]
                {
                    candidates[n_cand] = r as f32;
                }
                n_cand += 1;
            }

            let mut best = SignedEdgeSample::FAR;
            for &tc in &candidates[..n_cand] {
                let q = eval_quad(p0, p1, p2, tc);
                let deriv = eval_quad_deriv(p0, p1, p2, tc);
                let tangent = if deriv[0] * deriv[0] + deriv[1] * deriv[1] > 1e-8 {
                    norm2(deriv)
                } else if tc < 0.5 {
                    edge_dir_start(edge)
                } else {
                    edge_dir_end(edge)
                };
                let rel = [p[0] - q[0], p[1] - q[1]];
                let dist = rel[0].hypot(rel[1]);
                let sign = if cross2(tangent, rel) >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                let ortho = if dist > 1e-7 {
                    cross2(tangent, [rel[0] / dist, rel[1] / dist]).abs()
                } else {
                    1.0
                };
                let sample = SignedEdgeSample {
                    signed_dist: sign * dist,
                    orthogonality: ortho,
                    t: tc,
                    q,
                    tangent,
                };
                if sample.is_closer_than(&best) {
                    best = sample;
                }
            }
            best
        }
    }
}

#[inline]
fn quantize_msdf_byte(signed_dist: f32, spread: f32) -> u8 {
    let norm = (0.5 - signed_dist / (2.0 * spread.max(1e-4))).clamp(0.0, 1.0);
    let scaled = (norm * 255.0 + 0.5).floor();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        scaled.clamp(0.0, 255.0) as u8
    }
}

/// Configuration for baking a TrueType `.ttf` into an MSDF font atlas ([`MsdfFont2d`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MsdfBakeConfig2d {
    /// Square texel dimension of each glyph cell in the atlas (`16..=64`, default `32`).
    pub cell_dim: u32,
    /// Distance field spread range in cell texels (`2.0..=8.0`, default `4.0`).
    pub px_range: f32,
    /// Padding margin inside each cell in texels (default `4.0`).
    pub padding_px: f32,
    /// Sharp corner threshold angle in radians (edges bending sharper than this switch RGB channels).
    pub corner_angle_rad: f32,
}

impl Default for MsdfBakeConfig2d {
    fn default() -> Self {
        Self {
            cell_dim: 32,
            px_range: 4.0,
            padding_px: 4.0,
            corner_angle_rad: 0.25,
        }
    }
}

/// Per-glyph proportional metrics and atlas UVs inside an [`MsdfFont2d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MsdfGlyphMetric2d {
    /// Horizontal advance in em units (`advance_width / units_per_em`).
    pub advance_em: f32,
    /// Quad left offset from pen X in em units.
    pub plane_left_em: f32,
    /// Quad top offset from baseline in em units (Y-down: negative = above baseline).
    pub plane_top_em: f32,
    /// Quad width in em units (`0.0` for whitespace).
    pub plane_width_em: f32,
    /// Quad height in em units (`0.0` for whitespace).
    pub plane_height_em: f32,
    /// Normalized atlas UV rectangle `[u0, v0, u1, v1]`.
    pub uv_rect: [f32; 4],
}

/// Baked TrueType sharp-corner Multi-Channel Signed Distance Field (MSDF) font ready for GPU upload.
#[derive(Debug, Clone)]
pub struct MsdfFont2d {
    /// Atlas width in texels.
    pub atlas_width: u32,
    /// Atlas height in texels.
    pub atlas_height: u32,
    /// `Rgba8Unorm` MSDF pixel data (`R, G, B` = corner-preserving distance channels, `A = 255`).
    pub atlas_rgba8: Vec<u8>,
    /// Ascender in em units (`> 0`).
    pub ascender_em: f32,
    /// Descender in em units (`<= 0`).
    pub descender_em: f32,
    /// Recommended line height in em units.
    pub line_height_em: f32,
    /// Per-character proportional metrics and atlas UVs.
    pub glyphs: BTreeMap<char, MsdfGlyphMetric2d>,
    /// Baked horizontal pair-kerning adjustments in `em` units (`kern_units / units_per_em`).
    pub kerning_em: BTreeMap<(char, char), f32>,
}

/// Styled inline run for multi-color / multi-scale RPG dialogue and Studio UI layout via
/// [`MsdfFont2d::emit_rich_text_wrapped`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RichTextSpan2d {
    /// Text run contents (may include spaces and explicit `\n` newlines).
    pub text: String,
    /// Linear RGBA interior fill color for this span.
    pub fill_rgba: [f32; 4],
    /// Optional per-span outline override (`None` inherits `base_style.outline_rgba`).
    pub outline_rgba: Option<[f32; 4]>,
    /// Relative scale multiplier on top of `base_style.font_size_px` (`1.0` = base size).
    pub scale: f32,
}

impl RichTextSpan2d {
    /// Creates a plain rich-text span at `scale = 1.0` with custom `fill_rgba`.
    #[must_use]
    pub fn new(text: impl Into<String>, fill_rgba: [f32; 4]) -> Self {
        Self {
            text: text.into(),
            fill_rgba,
            outline_rgba: None,
            scale: 1.0,
        }
    }

    /// Sets a relative scale factor (e.g. `1.25` for emphasis numbers or headings).
    #[must_use]
    pub const fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    /// Overrides the outline RGBA color for this span.
    #[must_use]
    pub const fn with_outline(mut self, outline_rgba: [f32; 4]) -> Self {
        self.outline_rgba = Some(outline_rgba);
        self
    }
}

/// Bakes a set of characters from a parsed [`TtfFont2d`] into a sharp-corner MSDF atlas ([`MsdfFont2d`]).
pub fn bake_ttf_msdf_atlas(
    font: &TtfFont2d,
    chars: &[char],
    config: &MsdfBakeConfig2d,
) -> Result<MsdfFont2d, TtfError> {
    let cell = config.cell_dim.clamp(16, 64);
    let mut unique: Vec<char> = chars.to_vec();
    unique.sort_unstable();
    unique.dedup();
    if unique.is_empty() {
        unique.push(' ');
    }

    let count = u32::try_from(unique.len()).map_err(|_| TtfError::ArithmeticOverflow("chars"))?;
    let mut cols = 1u32;
    while cols * cols < count {
        cols += 1;
    }
    let rows = count.div_ceil(cols);
    let atlas_w = cols
        .checked_mul(cell)
        .ok_or(TtfError::ArithmeticOverflow("atlas_w"))?;
    let atlas_h = rows
        .checked_mul(cell)
        .ok_or(TtfError::ArithmeticOverflow("atlas_h"))?;
    if atlas_w > MAX_TTF_ATLAS_DIM || atlas_h > MAX_TTF_ATLAS_DIM {
        return Err(TtfError::SizeLimitExceeded {
            limit: "MAX_TTF_ATLAS_DIM",
            got: u64::from(atlas_w.max(atlas_h)),
            max: u64::from(MAX_TTF_ATLAS_DIM),
        });
    }

    let total_bytes = usize::try_from(u64::from(atlas_w) * u64::from(atlas_h) * 4)
        .map_err(|_| TtfError::ArithmeticOverflow("atlas_bytes"))?;
    let mut rgba = vec![0u8; total_bytes];
    for px in rgba.as_chunks_mut::<4>().0 {
        px[3] = 255;
    }

    let upem_f = f32::from(font.units_per_em);
    let cell_f = f32::from(u16::try_from(cell).unwrap_or(32));
    let raw_pad = if config.padding_px.is_finite() {
        config.padding_px
    } else {
        3.0
    };
    let pad = raw_pad.clamp(2.0, cell_f * 0.25);
    let inner_px = (cell_f - 2.0 * pad).max(4.0);
    let raw_corner = if config.corner_angle_rad.is_finite() {
        config.corner_angle_rad
    } else {
        0.5
    };
    let sin_thresh = raw_corner.clamp(0.05, 1.5).sin();
    let clean_px_range = if config.px_range.is_finite() {
        config.px_range.clamp(1.5, 10.0)
    } else {
        4.0
    };
    let atlas_wf = f32::from(u16::try_from(atlas_w).unwrap_or(1));
    let atlas_hf = f32::from(u16::try_from(atlas_h).unwrap_or(1));

    let mut glyphs = BTreeMap::new();

    for (idx, &ch) in unique.iter().enumerate() {
        let gid = font.glyph_id(ch);
        let outline = font.glyph_outline(gid)?;
        let advance_em = f32::from(outline.advance_width) / upem_f;

        if outline.contours.is_empty() {
            glyphs.insert(
                ch,
                MsdfGlyphMetric2d {
                    advance_em,
                    plane_left_em: 0.0,
                    plane_top_em: 0.0,
                    plane_width_em: 0.0,
                    plane_height_em: 0.0,
                    uv_rect: [0.0, 0.0, 0.0, 0.0],
                },
            );
            continue;
        }

        let [bx0, by0, bx1, by1] = outline.bbox;
        let bw = (bx1 - bx0).max(1.0);
        let bh = (by1 - by0).max(1.0);
        let scale = inner_px / bw.max(bh); // texels per font unit
        let spread_fu = clean_px_range / scale;

        // Center glyph bbox inside cell [0..cell]x[0..cell] in font units
        let cx_fu = (bx0 + bx1) * 0.5;
        let cy_fu = (by0 + by1) * 0.5;
        let half_cell_fu = (cell_f * 0.5) / scale;

        let mut colored_edges = Vec::new();
        for c in &outline.contours {
            colored_edges.extend(color_contour_edges(c, sin_thresh));
        }

        let idx_u32 = u32::try_from(idx).unwrap_or(0);
        let col = idx_u32 % cols;
        let row = idx_u32 / cols;
        let ox = col * cell;
        let oy = row * cell;

        for ty in 0..cell {
            // Atlas Y=0 is TOP (+Y font units = ascender), atlas Y=cell is BOTTOM (-Y font units)
            let ty_f = f32::from(u16::try_from(ty).unwrap_or(0)) + 0.5;
            let py_fu = cy_fu + (cell_f * 0.5 - ty_f) / scale;
            for tx in 0..cell {
                let tx_f = f32::from(u16::try_from(tx).unwrap_or(0)) + 0.5;
                let px_fu = cx_fu + (tx_f - cell_f * 0.5) / scale;
                let p = [px_fu, py_fu];

                let mut best_r = SignedEdgeSample::FAR;
                let mut best_g = SignedEdgeSample::FAR;
                let mut best_b = SignedEdgeSample::FAR;

                for ce in &colored_edges {
                    let s = signed_distance_edge(ce.edge, p);
                    if (ce.color & CHAN_R) != 0 && s.is_closer_than(&best_r) {
                        best_r = s;
                    }
                    if (ce.color & CHAN_G) != 0 && s.is_closer_than(&best_g) {
                        best_g = s;
                    }
                    if (ce.color & CHAN_B) != 0 && s.is_closer_than(&best_b) {
                        best_b = s;
                    }
                }

                let dr = best_r.pseudo_signed_distance(p);
                let dg = best_g.pseudo_signed_distance(p);
                let db = best_b.pseudo_signed_distance(p);

                let px_i = usize::try_from((oy + ty) * atlas_w + (ox + tx)).unwrap_or(0) * 4;
                rgba[px_i] = quantize_msdf_byte(dr, spread_fu);
                rgba[px_i + 1] = quantize_msdf_byte(dg, spread_fu);
                rgba[px_i + 2] = quantize_msdf_byte(db, spread_fu);
                rgba[px_i + 3] = 255;
            }
        }

        let u0 = f32::from(u16::try_from(ox).unwrap_or(0)) / atlas_wf;
        let v0 = f32::from(u16::try_from(oy).unwrap_or(0)) / atlas_hf;
        let u1 = f32::from(u16::try_from(ox + cell).unwrap_or(0)) / atlas_wf;
        let v1 = f32::from(u16::try_from(oy + cell).unwrap_or(0)) / atlas_hf;

        // Plane bounds of the entire cell in em units (baseline = 0, Y-down in screen space!)
        let cell_em = (half_cell_fu * 2.0) / upem_f;
        let plane_left_em = (cx_fu - half_cell_fu) / upem_f;
        let plane_top_em = -(cy_fu + half_cell_fu) / upem_f;

        glyphs.insert(
            ch,
            MsdfGlyphMetric2d {
                advance_em,
                plane_left_em,
                plane_top_em,
                plane_width_em: cell_em,
                plane_height_em: cell_em,
                uv_rect: [u0, v0, u1, v1],
            },
        );
    }

    let ascender_em = f32::from(font.ascender) / upem_f;
    let descender_em = f32::from(font.descender) / upem_f;
    let line_height_em =
        (f32::from(font.ascender) - f32::from(font.descender) + f32::from(font.line_gap)) / upem_f;

    let mut kerning_em = BTreeMap::new();
    if font.kern_pair_count() > 0 {
        for &left in &unique {
            let l_gid = font.glyph_id(left);
            if l_gid == 0 {
                continue;
            }
            for &right in &unique {
                let r_gid = font.glyph_id(right);
                if r_gid == 0 {
                    continue;
                }
                let k = font.kerning_units(l_gid, r_gid);
                if k != 0 {
                    kerning_em.insert((left, right), f32::from(k) / upem_f);
                }
            }
        }
    }

    Ok(MsdfFont2d {
        atlas_width: atlas_w,
        atlas_height: atlas_h,
        atlas_rgba8: rgba,
        ascender_em,
        descender_em,
        line_height_em: line_height_em.max(1.0),
        glyphs,
        kerning_em,
    })
}

#[inline]
fn clean_sdf_f32(v: f32, lo: f32, hi: f32, def: f32) -> f32 {
    if v.is_finite() { v.clamp(lo, hi) } else { def }
}

#[inline]
fn clean_sdf_rgba(rgba: [f32; 4], def_rgb: f32, def_a: f32) -> [f32; 4] {
    [
        clean_sdf_f32(rgba[0], 0.0, 16.0, def_rgb),
        clean_sdf_f32(rgba[1], 0.0, 16.0, def_rgb),
        clean_sdf_f32(rgba[2], 0.0, 16.0, def_rgb),
        clean_sdf_f32(rgba[3], 0.0, 16.0, def_a),
    ]
}

#[inline]
fn clamp_f64_to_f32(v: f64) -> f32 {
    #[allow(clippy::cast_possible_truncation)]
    {
        v.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
    }
}

impl MsdfFont2d {
    /// Uploads this baked MSDF atlas into [`Renderer2d`] and returns its [`SdfFontHandle2d`].
    pub fn upload(
        &self,
        renderer: &mut Renderer2d,
        gpu: &mut GpuDevice,
        label: &str,
    ) -> Result<SdfFontHandle2d, GpuError> {
        renderer.register_sdf_font_atlas(
            gpu,
            label,
            self.atlas_width,
            self.atlas_height,
            &self.atlas_rgba8,
        )
    }

    /// Looks up the horizontal kerning offset in `em` units between `left` and `right` (`0.0` if none).
    #[must_use]
    pub fn kerning_em(&self, left: char, right: char) -> f32 {
        self.kerning_em.get(&(left, right)).copied().unwrap_or(0.0)
    }

    /// Measures exact kerning-aware `[max_line_width_px, total_height_px]` of single- or multi-line `text`.
    #[must_use]
    pub fn measure_text(
        &self,
        text: &str,
        font_size_px: f32,
        extra_line_spacing_px: f32,
    ) -> [f32; 2] {
        let size = clean_sdf_f32(font_size_px, 4.0, 4096.0, 20.0);
        let size_d = f64::from(size);
        let extra_spacing_d = if extra_line_spacing_px.is_finite() {
            f64::from(extra_line_spacing_px)
        } else {
            0.0
        };
        let line_h_d =
            (f64::from(self.line_height_em) * size_d + extra_spacing_d).clamp(0.0, 1.0e9);
        let mut max_w_d = 0.0_f64;
        let mut line_count = 0_u64;
        for line in text.split('\n') {
            line_count = line_count.saturating_add(1);
            let mut w_d = 0.0_f64;
            let mut prev: Option<char> = None;
            for ch in line.chars() {
                if let Some(p) = prev {
                    w_d += f64::from(self.kerning_em(p, ch)) * size_d;
                }
                w_d += self
                    .glyphs
                    .get(&ch)
                    .map_or(0.5 * size_d, |m| f64::from(m.advance_em) * size_d);
                prev = Some(ch);
            }
            max_w_d = max_w_d.max(w_d);
        }
        #[allow(clippy::cast_precision_loss)]
        let total_h_d = (line_count as f64) * line_h_d;
        [
            clamp_f64_to_f32(max_w_d).max(0.0),
            clamp_f64_to_f32(total_h_d).max(0.0),
        ]
    }

    /// Emits proportionally laid-out, pair-kerned GPU [`SdfGlyphQuad2d`] instances for `text`
    /// rendered via [`Renderer2d::render_scene_2d`], preserving razor-sharp TrueType corners at any scale.
    pub fn emit_text(
        &self,
        handle: SdfFontHandle2d,
        text: &str,
        origin_px: [f32; 2],
        style: &SdfTextStyle2d,
        stable_id_base: u64,
        out: &mut Vec<SdfGlyphQuad2d>,
    ) -> u32 {
        if !origin_px[0].is_finite() || !origin_px[1].is_finite() {
            return 0;
        }
        let origin_x_d = f64::from(origin_px[0]);
        let origin_y_d = f64::from(origin_px[1]);
        let size = clean_sdf_f32(style.font_size_px, 4.0, 4096.0, 20.0);
        let size_d = f64::from(size);
        let extra_spacing_d = if style.extra_line_spacing_px.is_finite() {
            f64::from(style.extra_line_spacing_px)
        } else {
            0.0
        };
        let line_h_d =
            (f64::from(self.line_height_em) * size_d + extra_spacing_d).clamp(0.0, 1.0e9);
        let ascender_px_d = f64::from(self.ascender_em) * size_d;
        let fill_rgba = clean_sdf_rgba(style.fill_rgba, 1.0, 1.0);
        let outline_rgba = clean_sdf_rgba(style.outline_rgba, 0.0, 0.0);
        let shadow_rgba = clean_sdf_rgba(style.shadow_rgba, 0.0, 0.0);
        let outline_width_sdf = clean_sdf_f32(style.outline_width_sdf, 0.0, 0.5, 0.0);
        let softness = clean_sdf_f32(style.softness, 0.0, 0.5, 0.06);
        let shadow_ox = clean_sdf_f32(style.shadow_offset_px[0], -1.0e6, 1.0e6, 0.0);
        let shadow_oy = clean_sdf_f32(style.shadow_offset_px[1], -1.0e6, 1.0e6, 0.0);
        let sort_y = clean_sdf_f32(style.sort_y, -f32::MAX, f32::MAX, 0.0);
        let mut emitted = 0u32;

        for (line_idx, line) in text.split('\n').enumerate() {
            let mut line_w_d = 0.0_f64;
            let mut prev_m: Option<char> = None;
            for c in line.chars() {
                if let Some(p) = prev_m {
                    line_w_d += f64::from(self.kerning_em(p, c)) * size_d;
                }
                line_w_d += self
                    .glyphs
                    .get(&c)
                    .map_or(0.5 * size_d, |m| f64::from(m.advance_em) * size_d);
                prev_m = Some(c);
            }
            let local_start_x = match style.align {
                TextAlign2d::Left => 0.0,
                TextAlign2d::Center => -line_w_d * 0.5,
                TextAlign2d::Right => -line_w_d,
            };
            #[allow(clippy::cast_precision_loss)]
            let local_baseline_y = ascender_px_d + (line_idx as f64) * line_h_d;
            let mut local_pen_x = local_start_x;
            let mut prev_ch: Option<char> = None;

            for ch in line.chars() {
                if let Some(p) = prev_ch {
                    local_pen_x += f64::from(self.kerning_em(p, ch)) * size_d;
                }
                prev_ch = Some(ch);
                let Some(m) = self.glyphs.get(&ch) else {
                    local_pen_x += 0.5 * size_d;
                    continue;
                };
                if m.plane_width_em > 0.0 && m.plane_height_em > 0.0 {
                    let qw = m.plane_width_em * size;
                    let qh = m.plane_height_em * size;
                    let qx = clamp_f64_to_f32(
                        origin_x_d + local_pen_x + f64::from(m.plane_left_em) * size_d,
                    );
                    let qy = clamp_f64_to_f32(
                        origin_y_d + local_baseline_y + f64::from(m.plane_top_em) * size_d,
                    );
                    let uv_w = m.uv_rect[2] - m.uv_rect[0];
                    let uv_h = m.uv_rect[3] - m.uv_rect[1];
                    let sh_u = (shadow_ox / qw.max(1.0)) * uv_w;
                    let sh_v = (shadow_oy / qh.max(1.0)) * uv_h;
                    out.push(SdfGlyphQuad2d {
                        font: handle,
                        pos_px: [qx, qy],
                        size_px: [qw, qh],
                        uv_rect: m.uv_rect,
                        fill_rgba,
                        outline_rgba,
                        shadow_rgba,
                        outline_width_sdf,
                        shadow_offset_uv: [sh_u, sh_v],
                        softness,
                        layer: style.layer,
                        sort_y,
                        clip_rect_px: None,
                        stable_id: stable_id_base.saturating_add(u64::from(emitted)),
                    });
                    emitted = emitted.saturating_add(1);
                }
                local_pen_x += f64::from(m.advance_em) * size_d;
            }
        }
        emitted
    }

    /// Word-wraps `text` cleanly inside `max_width_px` with TrueType pair kerning, alignment, and
    /// optional hardware scissor `clip_rect_px`, returning `(emitted_glyphs, [max_line_w, total_h])`.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_text_wrapped(
        &self,
        handle: SdfFontHandle2d,
        text: &str,
        origin_px: [f32; 2],
        max_width_px: f32,
        style: &SdfTextStyle2d,
        clip_rect_px: Option<[u32; 4]>,
        stable_id_base: u64,
        out: &mut Vec<SdfGlyphQuad2d>,
    ) -> (u32, [f32; 2]) {
        let single = [RichTextSpan2d::new(text, style.fill_rgba)];
        self.emit_rich_text_wrapped(
            handle,
            &single,
            origin_px,
            max_width_px,
            style,
            clip_rect_px,
            stable_id_base,
            out,
        )
    }

    /// Word-wraps and lays out multi-color, multi-scale [`RichTextSpan2d`] runs inside
    /// `max_width_px` with pair kerning across span boundaries, baseline alignment, `Left`/`Center`/
    /// `Right` alignment, and optional hardware scissor `clip_rect_px`.
    ///
    /// Returns `(emitted_glyphs, [max_line_width_px, total_height_px])`.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_rich_text_wrapped(
        &self,
        handle: SdfFontHandle2d,
        spans: &[RichTextSpan2d],
        origin_px: [f32; 2],
        max_width_px: f32,
        base_style: &SdfTextStyle2d,
        clip_rect_px: Option<[u32; 4]>,
        stable_id_base: u64,
        out: &mut Vec<SdfGlyphQuad2d>,
    ) -> (u32, [f32; 2]) {
        #[derive(Clone, Copy)]
        struct StyledChar {
            ch: char,
            fill_rgba: [f32; 4],
            outline_rgba: [f32; 4],
            size_px: f32,
        }

        if !origin_px[0].is_finite() || !origin_px[1].is_finite() {
            return (0, [0.0, 0.0]);
        }
        let base_size = if base_style.font_size_px.is_finite() {
            base_style.font_size_px.clamp(4.0, 4096.0)
        } else {
            20.0
        };
        let wrap_w = if max_width_px.is_finite() && max_width_px > 0.0 {
            max_width_px
        } else {
            f32::INFINITY
        };

        // Tokenize into newline breaks, space runs, and indivisible word runs while preserving per-char styling.
        enum Token {
            Newline,
            Space(StyledChar),
            Word(Vec<StyledChar>),
        }
        let mut tokens: Vec<Token> = Vec::new();
        let mut cur_word: Vec<StyledChar> = Vec::new();

        for span in spans {
            let scale = if span.scale.is_finite() {
                span.scale.clamp(0.25, 4.0)
            } else {
                1.0
            };
            let sc_size = (base_size * scale).clamp(4.0, 16_384.0);
            let span_fill = clean_sdf_rgba(span.fill_rgba, 1.0, 1.0);
            let outline = clean_sdf_rgba(
                span.outline_rgba.unwrap_or(base_style.outline_rgba),
                0.0,
                0.0,
            );
            for ch in span.text.chars() {
                if ch == '\n' {
                    if !cur_word.is_empty() {
                        tokens.push(Token::Word(std::mem::take(&mut cur_word)));
                    }
                    tokens.push(Token::Newline);
                } else if ch == ' ' {
                    if !cur_word.is_empty() {
                        tokens.push(Token::Word(std::mem::take(&mut cur_word)));
                    }
                    tokens.push(Token::Space(StyledChar {
                        ch: ' ',
                        fill_rgba: span_fill,
                        outline_rgba: outline,
                        size_px: sc_size,
                    }));
                } else {
                    cur_word.push(StyledChar {
                        ch,
                        fill_rgba: span_fill,
                        outline_rgba: outline,
                        size_px: sc_size,
                    });
                }
            }
        }
        if !cur_word.is_empty() {
            tokens.push(Token::Word(cur_word));
        }

        let char_adv = |prev: Option<char>, sc: StyledChar| -> f32 {
            let k = prev.map_or(0.0, |p| self.kerning_em(p, sc.ch) * sc.size_px);
            let adv = self
                .glyphs
                .get(&sc.ch)
                .map_or(0.5 * sc.size_px, |m| m.advance_em * sc.size_px);
            k + adv
        };

        // Greedy word wrap into visual lines, preserving leading indentation and multi-space runs
        // whenever a subsequent word fits on the line.
        let mut lines: Vec<Vec<StyledChar>> = vec![Vec::new()];
        let mut cur_line_w = 0.0_f32;
        let mut pending_spaces: Vec<StyledChar> = Vec::new();

        for tok in tokens {
            match tok {
                Token::Newline => {
                    pending_spaces.clear();
                    lines.push(Vec::new());
                    cur_line_w = 0.0;
                }
                Token::Space(sp) => {
                    pending_spaces.push(sp);
                }
                Token::Word(word) => {
                    let prev_line_ch = lines.last().and_then(|l| l.last()).map(|c| c.ch);
                    let mut space_w = 0.0_f32;
                    let mut sp_prev = prev_line_ch;
                    for &sp in &pending_spaces {
                        space_w += char_adv(sp_prev, sp);
                        sp_prev = Some(sp.ch);
                    }
                    let mut word_w = 0.0_f32;
                    let mut w_prev = sp_prev;
                    for &sc in &word {
                        word_w += char_adv(w_prev, sc);
                        w_prev = Some(sc.ch);
                    }

                    let line_non_empty = !lines.last().is_none_or(Vec::is_empty);
                    if line_non_empty && cur_line_w + space_w + word_w > wrap_w {
                        lines.push(Vec::new());
                        cur_line_w = 0.0;
                        pending_spaces.clear();
                    } else if !pending_spaces.is_empty() {
                        if !line_non_empty && space_w + word_w > wrap_w {
                            pending_spaces.clear();
                        } else {
                            for sp in pending_spaces.drain(..) {
                                let p = lines.last().and_then(|l| l.last()).map(|c| c.ch);
                                cur_line_w += char_adv(p, sp);
                                if let Some(line) = lines.last_mut() {
                                    line.push(sp);
                                }
                            }
                        }
                    }

                    // Push word characters, splitting mid-word only if a single word itself exceeds wrap_w.
                    for sc in word {
                        let p = lines.last().and_then(|l| l.last()).map(|c| c.ch);
                        let step = char_adv(p, sc);
                        if !lines.last().is_none_or(Vec::is_empty) && cur_line_w + step > wrap_w {
                            lines.push(Vec::new());
                            cur_line_w = 0.0;
                            let fresh_step = char_adv(None, sc);
                            cur_line_w += fresh_step;
                        } else {
                            cur_line_w += step;
                        }
                        if let Some(line) = lines.last_mut() {
                            line.push(sc);
                        }
                    }
                }
            }
        }

        // Emit quads line-by-line with alignment, cross-span kerning, and baseline alignment.
        let origin_x_d = f64::from(origin_px[0]);
        let origin_y_d = f64::from(origin_px[1]);
        let shadow_rgba = clean_sdf_rgba(base_style.shadow_rgba, 0.0, 0.0);
        let outline_width_sdf = clean_sdf_f32(base_style.outline_width_sdf, 0.0, 0.5, 0.0);
        let softness = clean_sdf_f32(base_style.softness, 0.0, 0.5, 0.06);
        let shadow_ox = clean_sdf_f32(base_style.shadow_offset_px[0], -1.0e6, 1.0e6, 0.0);
        let shadow_oy = clean_sdf_f32(base_style.shadow_offset_px[1], -1.0e6, 1.0e6, 0.0);
        let sort_y = clean_sdf_f32(base_style.sort_y, -f32::MAX, f32::MAX, 0.0);

        let mut emitted = 0u32;
        let mut max_measured_w_d = 0.0_f64;
        let mut local_cursor_y_d = 0.0_f64;

        let extra_spacing_d = if base_style.extra_line_spacing_px.is_finite() {
            f64::from(base_style.extra_line_spacing_px)
        } else {
            0.0
        };
        for line in &lines {
            let max_size_in_line = line.iter().map(|c| c.size_px).fold(base_size, f32::max);
            let line_h_d = (f64::from(self.line_height_em) * f64::from(max_size_in_line)
                + extra_spacing_d)
                .clamp(0.0, 1.0e9);
            let local_baseline_y_d =
                local_cursor_y_d + f64::from(self.ascender_em) * f64::from(max_size_in_line);

            let mut line_w_d = 0.0_f64;
            let mut prev_m: Option<char> = None;
            for &sc in line {
                line_w_d += f64::from(char_adv(prev_m, sc));
                prev_m = Some(sc.ch);
            }
            max_measured_w_d = max_measured_w_d.max(line_w_d);

            let local_start_x_d = match base_style.align {
                TextAlign2d::Left => 0.0,
                TextAlign2d::Center => -line_w_d * 0.5,
                TextAlign2d::Right => -line_w_d,
            };

            let mut local_pen_x_d = local_start_x_d;
            let mut prev_ch: Option<char> = None;
            for &sc in line {
                let sc_size_d = f64::from(sc.size_px);
                if let Some(p) = prev_ch {
                    local_pen_x_d += f64::from(self.kerning_em(p, sc.ch)) * sc_size_d;
                }
                prev_ch = Some(sc.ch);
                let Some(m) = self.glyphs.get(&sc.ch) else {
                    local_pen_x_d += 0.5 * sc_size_d;
                    continue;
                };
                if m.plane_width_em > 0.0 && m.plane_height_em > 0.0 {
                    let qw = m.plane_width_em * sc.size_px;
                    let qh = m.plane_height_em * sc.size_px;
                    let qx = clamp_f64_to_f32(
                        origin_x_d + local_pen_x_d + f64::from(m.plane_left_em) * sc_size_d,
                    );
                    let qy = clamp_f64_to_f32(
                        origin_y_d + local_baseline_y_d + f64::from(m.plane_top_em) * sc_size_d,
                    );
                    let uv_w = m.uv_rect[2] - m.uv_rect[0];
                    let uv_h = m.uv_rect[3] - m.uv_rect[1];
                    let sh_u = (shadow_ox / qw.max(1.0)) * uv_w;
                    let sh_v = (shadow_oy / qh.max(1.0)) * uv_h;
                    out.push(SdfGlyphQuad2d {
                        font: handle,
                        pos_px: [qx, qy],
                        size_px: [qw, qh],
                        uv_rect: m.uv_rect,
                        fill_rgba: sc.fill_rgba,
                        outline_rgba: sc.outline_rgba,
                        shadow_rgba,
                        outline_width_sdf,
                        shadow_offset_uv: [sh_u, sh_v],
                        softness,
                        layer: base_style.layer,
                        sort_y,
                        clip_rect_px,
                        stable_id: stable_id_base.saturating_add(u64::from(emitted)),
                    });
                    emitted = emitted.saturating_add(1);
                }
                local_pen_x_d += f64::from(m.advance_em) * sc_size_d;
            }
            local_cursor_y_d += line_h_d;
        }

        (
            emitted,
            [
                clamp_f64_to_f32(max_measured_w_d).max(0.0),
                clamp_f64_to_f32(local_cursor_y_d).max(0.0),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_ttf_glyphs() -> Vec<TtfGlyphInput2d> {
        // 1000 UPM sharp-corner 'L' (CW outer polygon) + curved quadratic Bezier 'O' (CW outer + CCW hole)
        vec![
            TtfGlyphInput2d {
                ch: ' ',
                advance_width: 400,
                left_side_bearing: 0,
                contours: Vec::new(),
            },
            TtfGlyphInput2d {
                ch: 'L',
                advance_width: 720,
                left_side_bearing: 60,
                contours: vec![vec![
                    (80, 0, true),
                    (80, 760, true),
                    (260, 760, true),
                    (260, 180, true),
                    (660, 180, true),
                    (660, 0, true),
                ]],
            },
            TtfGlyphInput2d {
                ch: 'O',
                advance_width: 820,
                left_side_bearing: 60,
                contours: vec![
                    // CW outer rounded diamond/circle using 4 quadratic off-curve corners
                    vec![
                        (410, 760, true),
                        (760, 760, false),
                        (760, 380, true),
                        (760, 0, false),
                        (410, 0, true),
                        (60, 0, false),
                        (60, 380, true),
                        (60, 760, false),
                    ],
                    // CCW inner hole
                    vec![
                        (410, 580, true),
                        (220, 580, false),
                        (220, 380, true),
                        (220, 180, false),
                        (410, 180, true),
                        (600, 180, false),
                        (600, 380, true),
                        (600, 580, false),
                    ],
                ],
            },
        ]
    }

    #[test]
    fn ttf_roundtrip_parses_sharp_lines_quadratic_beziers_holes_and_bakes_msdf() {
        let ttf_bytes = encode_minimal_ttf(1000, 800, -200, &sample_ttf_glyphs());
        let font = parse_ttf(&ttf_bytes).expect("minimal TTF must parse cleanly");
        assert_eq!(font.units_per_em, 1000);
        assert_eq!(font.ascender, 800);
        assert_eq!(font.descender, -200);

        let l_gid = font.glyph_id('L');
        assert_ne!(l_gid, 0);
        let l_outline = font.glyph_outline(l_gid).unwrap();
        assert_eq!(l_outline.contours.len(), 1);
        assert_eq!(l_outline.contours[0].edges.len(), 6);

        let o_gid = font.glyph_id('O');
        assert_ne!(o_gid, 0);
        let o_outline = font.glyph_outline(o_gid).unwrap();
        assert_eq!(
            o_outline.contours.len(),
            2,
            "O must have outer + inner hole"
        );
        assert!(
            o_outline.contours[0]
                .edges
                .iter()
                .all(|e| matches!(e, TtfEdge2d::Quad { .. })),
            "O outer contour must decode quadratic Bezier curves"
        );

        let msdf = bake_ttf_msdf_atlas(&font, &[' ', 'L', 'O'], &MsdfBakeConfig2d::default())
            .expect("MSDF bake must succeed");
        assert!(msdf.glyphs.contains_key(&'L'));
        assert!(msdf.glyphs.contains_key(&'O'));

        // Verify 'L' actually has multi-channel divergence near its sharp corners (R != G or G != B)!
        let m_l = msdf.glyphs[&'L'];
        let aw_f = f32::from(u16::try_from(msdf.atlas_width).unwrap());
        let ah_f = f32::from(u16::try_from(msdf.atlas_height).unwrap());
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let (x0, y0) = (
            (m_l.uv_rect[0] * aw_f).round() as u32,
            (m_l.uv_rect[1] * ah_f).round() as u32,
        );
        let mut multi_channel_texels = 0u32;
        let mut inside_texels = 0u32;
        for dy in 0..32u32 {
            for dx in 0..32u32 {
                let i = usize::try_from(((y0 + dy) * msdf.atlas_width + (x0 + dx)) * 4).unwrap();
                let r = msdf.atlas_rgba8[i];
                let g = msdf.atlas_rgba8[i + 1];
                let b = msdf.atlas_rgba8[i + 2];
                let med = r.min(g).max(r.max(g).min(b));
                if med > 128 {
                    inside_texels += 1;
                }
                if r != g || g != b {
                    multi_channel_texels += 1;
                }
            }
        }
        assert!(
            inside_texels > 100,
            "MSDF 'L' must have solid interior texels, got {inside_texels}"
        );
        assert!(
            multi_channel_texels > 40,
            "MSDF 'L' must encode multi-channel sharp corner distances, got {multi_channel_texels}"
        );

        // Verify 'O' has an empty center hole (median < 128 at exact center of its 32x32 cell)!
        let m_o = msdf.glyphs[&'O'];
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let (ox, oy) = (
            (m_o.uv_rect[0] * aw_f).round() as u32 + 16,
            (m_o.uv_rect[1] * ah_f).round() as u32 + 16,
        );
        let oi = usize::try_from((oy * msdf.atlas_width + ox) * 4).unwrap();
        let o_med = msdf.atlas_rgba8[oi].min(msdf.atlas_rgba8[oi + 1]).max(
            msdf.atlas_rgba8[oi]
                .max(msdf.atlas_rgba8[oi + 1])
                .min(msdf.atlas_rgba8[oi + 2]),
        );
        assert!(
            o_med < 120,
            "MSDF 'O' center hole must be strictly outside (< 120), got {o_med}"
        );
    }

    #[test]
    fn malformed_and_truncated_ttf_inputs_fail_safely_without_panicking() {
        assert!(parse_ttf(&[]).is_err());
        assert!(parse_ttf(b"NOT_A_TTF_FILE_AT_ALL").is_err());
        let valid = encode_minimal_ttf(1000, 800, -200, &sample_ttf_glyphs());
        // Truncate at multiple boundaries -> must cleanly return Err without panic
        for cut in [4usize, 12, 24, 60, valid.len() / 2, valid.len() - 5] {
            assert!(
                parse_ttf(&valid[..cut]).is_err(),
                "truncated TTF at {cut} bytes must return Err"
            );
        }
        // Excessive table count (> MAX_TTF_TABLES) must return SizeLimitExceeded
        let mut bad_tables = valid.clone();
        bad_tables[4..6].copy_from_slice(&500u16.to_be_bytes());
        assert!(matches!(
            parse_ttf(&bad_tables),
            Err(TtfError::SizeLimitExceeded {
                limit: "MAX_TTF_TABLES",
                ..
            })
        ));
    }

    #[test]
    fn ttf_kern_format0_roundtrip_word_wrap_and_rich_text_spans_work_deterministically() {
        let glyphs = sample_ttf_glyphs();
        let kern_pairs = [
            TtfKernPairInput2d {
                left: 'L',
                right: 'O',
                value_units: -220,
            },
            TtfKernPairInput2d {
                left: 'O',
                right: 'L',
                value_units: 80,
            },
        ];
        let ttf_no_kern = encode_minimal_ttf(1000, 800, -200, &glyphs);
        let ttf_kern = encode_minimal_ttf_with_kerning(1000, 800, -200, &glyphs, &kern_pairs);

        let font_plain = parse_ttf(&ttf_no_kern).expect("parse plain ttf");
        let font_kern = parse_ttf(&ttf_kern).expect("parse kerned ttf");
        assert_eq!(font_plain.kern_pair_count(), 0);
        assert_eq!(font_kern.kern_pair_count(), 2);
        assert_eq!(font_kern.kerning_chars_units('L', 'O'), -220);
        assert_eq!(font_kern.kerning_chars_units('O', 'L'), 80);
        assert_eq!(font_kern.kerning_chars_units('L', 'L'), 0);

        let cfg = MsdfBakeConfig2d {
            cell_dim: 24,
            ..MsdfBakeConfig2d::default()
        };
        let msdf_plain = bake_ttf_msdf_atlas(&font_plain, &[' ', 'L', 'O'], &cfg).unwrap();
        let msdf_kern = bake_ttf_msdf_atlas(&font_kern, &[' ', 'L', 'O'], &cfg).unwrap();
        assert!((msdf_kern.kerning_em('L', 'O') - (-0.22)).abs() < 1e-5);
        assert!((msdf_kern.kerning_em('O', 'L') - 0.08).abs() < 1e-5);

        let [w_plain, _] = msdf_plain.measure_text("LO", 20.0, 0.0);
        let [w_kern, _] = msdf_kern.measure_text("LO", 20.0, 0.0);
        assert!(
            ((w_plain - w_kern) - 4.4).abs() < 0.05,
            "negative -220 UPM kern at 20px must tighten 'LO' by 4.4 px: plain={w_plain} kern={w_kern}"
        );

        // Word-wrapping splits "LO LO LO" into multiple lines when max_width_px is narrow,
        // and RichTextSpan2d preserves per-span colors, scales, cross-span kerning, and clip_rect_px!
        let dummy_handle = SdfFontHandle2d(0);
        let style = SdfTextStyle2d {
            font_size_px: 16.0,
            ..SdfTextStyle2d::default()
        };
        let spans = [
            RichTextSpan2d::new("L", [1.0, 1.0, 1.0, 1.0]),
            RichTextSpan2d::new("O ", [1.0, 0.85, 0.15, 1.0]).with_scale(1.25),
            RichTextSpan2d::new("LO", [0.2, 0.9, 1.0, 1.0]),
        ];
        let mut quads = Vec::new();
        let clip = Some([4u32, 4, 80, 60]);
        let (count, dims) = msdf_kern.emit_rich_text_wrapped(
            dummy_handle,
            &spans,
            [10.0, 10.0],
            34.0,
            &style,
            clip,
            0,
            &mut quads,
        );
        assert_eq!(count, 4);
        assert!(
            dims[1] > msdf_kern.line_height_em * 16.0 * 1.5,
            "must wrap onto 2 lines: {dims:?}"
        );
        assert!(quads.iter().all(|q| q.clip_rect_px == clip));
        assert!(
            quads[2].pos_px[1] > quads[0].pos_px[1] + 10.0,
            "second word must drop to line 2"
        );
        assert_eq!(quads[0].fill_rgba, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(quads[1].fill_rgba, [1.0, 0.85, 0.15, 1.0]);
        assert_eq!(quads[2].fill_rgba, [0.2, 0.9, 1.0, 1.0]);
    }
}
