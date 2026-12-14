//! Captures: PNG in and out, a content hash, and a per-pixel diff of two captures.

use std::fs::File;
use std::io::BufWriter;

use serde::Serialize;

/// FNV-1a 64 of `bytes`, as 16 hex digits.
#[must_use]
pub fn fnv1a64(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// Writes `rgba8` (`width * height * 4` bytes) as an RGBA PNG.
pub fn write_png(path: &str, width: u32, height: u32, rgba8: &[u8]) -> Result<(), String> {
    let file = File::create(path).map_err(|e| format!("cannot create {path}: {e}"))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|e| format!("cannot write {path}: {e}"))?;
    writer
        .write_image_data(rgba8)
        .map_err(|e| format!("cannot write {path}: {e}"))
}

/// Reads an 8-bit RGBA PNG: `(width, height, rgba8)`.
pub fn read_png(path: &str) -> Result<(u32, u32, Vec<u8>), String> {
    let file = File::open(path).map_err(|e| format!("cannot open {path}: {e}"))?;
    let mut reader = png::Decoder::new(std::io::BufReader::new(file))
        .read_info()
        .map_err(|e| format!("cannot read {path}: {e}"))?;
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| format!("{path}: image too large"))?;
    let mut buf = vec![0; size];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("cannot read {path}: {e}"))?;
    if info.color_type != png::ColorType::Rgba || info.bit_depth != png::BitDepth::Eight {
        return Err(format!(
            "{path}: expected 8-bit RGBA, got {:?} {:?}",
            info.color_type, info.bit_depth
        ));
    }
    buf.truncate(info.buffer_size());
    Ok((info.width, info.height, buf))
}

/// How two same-size captures differ.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Diff {
    /// Width.
    pub width: u32,
    /// Height.
    pub height: u32,
    /// Pixels where any channel differs.
    pub differing_pixels: u64,
    /// Largest difference of one channel.
    pub max_channel_diff: u8,
    /// Mean absolute difference per channel, over every channel.
    pub mean_abs_diff: f64,
    /// PSNR in dB over every channel; `None` when identical.
    pub psnr_db: Option<f64>,
    /// The first differing pixel `(x, y, a, b)`, if any.
    pub first: Option<(u32, u32, [u8; 4], [u8; 4])>,
}

/// Diffs `a` and `b`, both `width * height * 4` bytes; also returns a diff image (red where
/// they differ, scaled by the difference; the darkened first image elsewhere).
pub fn diff(width: u32, height: u32, a: &[u8], b: &[u8]) -> Result<(Diff, Vec<u8>), String> {
    let expected = u64::from(width) * u64::from(height) * 4;
    if u64::try_from(a.len()).ok() != Some(expected)
        || u64::try_from(b.len()).ok() != Some(expected)
    {
        return Err(format!(
            "captures must be {expected} bytes; got {} and {}",
            a.len(),
            b.len()
        ));
    }
    let mut differing = 0u64;
    let mut max = 0u8;
    let mut total = 0u64;
    let mut squares = 0u64;
    let mut first = None;
    let mut image = Vec::with_capacity(a.len());
    for (i, (pa, pb)) in a
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        .enumerate()
    {
        let mut worst = 0u8;
        for c in 0..4 {
            let d = pa[c].abs_diff(pb[c]);
            worst = worst.max(d);
            total += u64::from(d);
            squares += u64::from(d) * u64::from(d);
        }
        if worst > 0 {
            differing += 1;
            if first.is_none() {
                let i = u32::try_from(i).map_err(|_| "image too large")?;
                first = Some((
                    i % width,
                    i / width,
                    [pa[0], pa[1], pa[2], pa[3]],
                    [pb[0], pb[1], pb[2], pb[3]],
                ));
            }
            image.extend_from_slice(&[255, 255 - worst, 255 - worst, 255]);
        } else {
            image.extend_from_slice(&[pa[0] / 3, pa[1] / 3, pa[2] / 3, 255]);
        }
        max = max.max(worst);
    }
    // Exact up to 2^53 channels, far beyond any capture here.
    #[allow(clippy::cast_precision_loss)]
    let channels = expected as f64;
    #[allow(clippy::cast_precision_loss)]
    let (mean, mse) = (total as f64 / channels, squares as f64 / channels);
    let psnr = (mse > 0.0).then(|| 10.0 * (255.0f64 * 255.0 / mse).log10());
    Ok((
        Diff {
            width,
            height,
            differing_pixels: differing,
            max_channel_diff: max,
            mean_abs_diff: mean,
            psnr_db: psnr,
            first,
        },
        image,
    ))
}
