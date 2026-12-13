//! Unified canonical `RGBA8` image container, zero-dependency lossless PNG & FIPS 180-4 SHA-256
//! encoders, and non-blocking multi-slot `MAP_READ` [`CaptureRing`] (`ADR-0011` §3.4 `S1`–`S2`,
//! `AGENTS.md` Hard Rule #4 Read Parity; `#![forbid(unsafe_code)]`, pointer-width clean).

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use serde::{Deserialize, Serialize};

use crate::device::{FrameEncoder, GpuDevice};
use crate::error::GpuError;
use crate::handle::TextureHandle;
use crate::types::{TextureFormat, TextureUsage, checked_readback_layout, mip_extent_2d};

/// Hardened policy cap on capture image width or height (`16,384` texels).
pub const MAX_CAPTURE_IMAGE_DIM: u32 = 16_384;

/// Hardened policy cap on uncompressed `RGBA8` capture buffer size (`512 MiB`).
pub const MAX_CAPTURE_IMAGE_BYTES: u64 = 512 * 1024 * 1024;

/// Default number of rolling `MAP_READ` staging slots in [`CaptureRing`] (`ADR-0011` §3.4 `S2`).
pub const DEFAULT_CAPTURE_RING_SLOTS: u32 = 3;

const MAP_STATE_PENDING: u8 = 0;
const MAP_STATE_READY: u8 = 1;
const MAP_STATE_FAILED: u8 = 2;

/// Computes a deterministic FIPS 180-4 SHA-256 lowercase 64-character hex digest over `data`.
///
/// Available unconditionally across native and `wasm32` builds with zero external dependencies.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = u64::try_from(data.len()).unwrap_or(0).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len().saturating_add(72));
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0_u32; 64];
        for (word, word_bytes) in w.iter_mut().take(16).zip(chunk.as_chunks::<4>().0) {
            *word = u32::from_be_bytes(*word_bytes);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for word in h {
        for byte in word.to_be_bytes() {
            out.push(char::from(HEX[usize::from(byte >> 4)]));
            out.push(char::from(HEX[usize::from(byte & 0x0f)]));
        }
    }
    out
}

#[inline]
pub(crate) const fn is_canonical_rgba8_readback_format(format: TextureFormat) -> Option<bool> {
    match format {
        TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb => Some(false),
        TextureFormat::Bgra8Unorm | TextureFormat::Bgra8UnormSrgb => Some(true),
        _ => None,
    }
}

#[inline]
pub(crate) fn swizzle_bgra8_in_place(bytes: &mut [u8]) {
    for px in bytes.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }
}

fn validate_rgba8_dimensions_and_len(
    width: u32,
    height: u32,
    actual_len: usize,
) -> Result<usize, GpuError> {
    if width == 0 || height == 0 {
        return Err(GpuError::InvalidDescriptor {
            field: "CapturedImageRgba8.dimensions",
            detail: format!("capture dimensions {width}x{height} must both be > 0"),
        });
    }
    if width > MAX_CAPTURE_IMAGE_DIM || height > MAX_CAPTURE_IMAGE_DIM {
        return Err(GpuError::SizeOutOfBounds {
            label: "CapturedImageRgba8.dimensions".to_owned(),
            requested: u64::from(width.max(height)),
            limit: u64::from(MAX_CAPTURE_IMAGE_DIM),
        });
    }
    let expected_u64 = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(4))
        .ok_or(GpuError::ArithmeticOverflow {
            context: "CapturedImageRgba8::byte_len",
        })?;
    if expected_u64 > MAX_CAPTURE_IMAGE_BYTES {
        return Err(GpuError::SizeOutOfBounds {
            label: "CapturedImageRgba8.bytes".to_owned(),
            requested: expected_u64,
            limit: MAX_CAPTURE_IMAGE_BYTES,
        });
    }
    let expected_usize =
        usize::try_from(expected_u64).map_err(|_| GpuError::ArithmeticOverflow {
            context: "CapturedImageRgba8::expected_usize",
        })?;
    if actual_len != expected_usize {
        return Err(GpuError::InvalidDescriptor {
            field: "CapturedImageRgba8.rgba8",
            detail: format!(
                "CapturedImageRgba8 ({width}x{height}) expected {expected_usize} bytes, got {actual_len}"
            ),
        });
    }
    Ok(expected_usize)
}

fn crc32_png_chunk(chunk_type: &[u8; 4], payload: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &b in chunk_type.iter().chain(payload.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn write_png_chunk(
    out: &mut Vec<u8>,
    chunk_type: &[u8; 4],
    payload: &[u8],
) -> Result<(), GpuError> {
    let len_u32 = u32::try_from(payload.len()).map_err(|_| GpuError::SizeOutOfBounds {
        label: "png_chunk_length".to_owned(),
        requested: u64::try_from(payload.len()).unwrap_or(u64::MAX),
        limit: u64::from(u32::MAX),
    })?;
    out.extend_from_slice(&len_u32.to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(payload);
    out.extend_from_slice(&crc32_png_chunk(chunk_type, payload).to_be_bytes());
    Ok(())
}

fn adler32_bytes(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for chunk in data.chunks(5_552) {
        for &b in chunk {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
    }
    (s2 << 16) | s1
}

/// Canonical top-left-origin tightly-packed 8-bit `RGBA` image (`width * height * 4` bytes).
///
/// Any platform `Bgra8Unorm` / `Bgra8UnormSrgb` surface or render-target layout is automatically
/// normalized to `[R, G, B, A]` byte order when read back through
/// [`GpuDevice::readback_rgba8_canonical`], [`GpuDevice::readback_rgba8_canonical_region`], or
/// [`CaptureRing`], ensuring cross-platform byte and digest parity across Vulkan, OpenGL, DX12,
/// Metal, WebGPU, and WebGL2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapturedImageRgba8 {
    /// Image width in pixels (`> 0`).
    pub width: u32,
    /// Image height in pixels (`> 0`).
    pub height: u32,
    /// Row-major top-to-bottom `[R, G, B, A]` pixel bytes (`width * height * 4`).
    pub rgba8: Vec<u8>,
}

impl CapturedImageRgba8 {
    /// Constructs a validated [`CapturedImageRgba8`], verifying non-zero bounded dimensions and
    /// exact `width * height * 4` byte length.
    pub fn new(width: u32, height: u32, rgba8: Vec<u8>) -> Result<Self, GpuError> {
        let _ = validate_rgba8_dimensions_and_len(width, height, rgba8.len())?;
        Ok(Self {
            width,
            height,
            rgba8,
        })
    }

    /// Reads the `[R, G, B, A]` texel at `(x, y)` (`(0, 0)` = top-left), returning `None` when out of bounds.
    #[must_use]
    pub fn pixel_rgba8(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let idx_u64 = (u64::from(y) * u64::from(self.width) + u64::from(x)) * 4;
        let idx = usize::try_from(idx_u64).ok()?;
        let s = self.rgba8.get(idx..idx.checked_add(4)?)?;
        Some([s[0], s[1], s[2], s[3]])
    }

    /// Extracts a `crop_width × crop_height` sub-rectangle starting at `(crop_x, crop_y)`.
    pub fn crop(
        &self,
        crop_x: u32,
        crop_y: u32,
        crop_width: u32,
        crop_height: u32,
    ) -> Result<Self, GpuError> {
        let _ = validate_rgba8_dimensions_and_len(self.width, self.height, self.rgba8.len())?;
        if crop_width == 0 || crop_height == 0 {
            return Err(GpuError::InvalidDescriptor {
                field: "crop.size",
                detail: format!("crop size {crop_width}x{crop_height} must be non-zero"),
            });
        }
        let end_x = crop_x
            .checked_add(crop_width)
            .ok_or(GpuError::ArithmeticOverflow {
                context: "CapturedImageRgba8::crop_end_x",
            })?;
        let end_y = crop_y
            .checked_add(crop_height)
            .ok_or(GpuError::ArithmeticOverflow {
                context: "CapturedImageRgba8::crop_end_y",
            })?;
        if end_x > self.width || end_y > self.height {
            return Err(GpuError::InvalidDescriptor {
                field: "crop.bounds",
                detail: format!(
                    "crop rect ({crop_x},{crop_y}..{end_x},{end_y}) exceeds image {}x{}",
                    self.width, self.height
                ),
            });
        }
        let src_row_bytes = usize::try_from(u64::from(self.width) * 4).map_err(|_| {
            GpuError::ArithmeticOverflow {
                context: "CapturedImageRgba8::src_row_bytes",
            }
        })?;
        let dst_row_bytes = usize::try_from(u64::from(crop_width) * 4).map_err(|_| {
            GpuError::ArithmeticOverflow {
                context: "CapturedImageRgba8::dst_row_bytes",
            }
        })?;
        let x_byte_off =
            usize::try_from(u64::from(crop_x) * 4).map_err(|_| GpuError::ArithmeticOverflow {
                context: "CapturedImageRgba8::x_byte_off",
            })?;
        let crop_h_usize =
            usize::try_from(crop_height).map_err(|_| GpuError::ArithmeticOverflow {
                context: "CapturedImageRgba8::crop_h_usize",
            })?;
        let crop_y_usize = usize::try_from(crop_y).map_err(|_| GpuError::ArithmeticOverflow {
            context: "CapturedImageRgba8::crop_y_usize",
        })?;
        let out_len =
            dst_row_bytes
                .checked_mul(crop_h_usize)
                .ok_or(GpuError::ArithmeticOverflow {
                    context: "CapturedImageRgba8::crop_out_len",
                })?;
        let mut out = Vec::with_capacity(out_len);
        for row in 0..crop_h_usize {
            let row_start = (crop_y_usize + row) * src_row_bytes + x_byte_off;
            out.extend_from_slice(&self.rgba8[row_start..row_start + dst_row_bytes]);
        }
        Self::new(crop_width, crop_height, out)
    }

    /// Computes a pointer-width-clean SHA-256 hex digest over
    /// `width_u32.to_le_bytes() || height_u32.to_le_bytes() || rgba8` (identical on 64-bit native and `wasm32`).
    #[must_use]
    pub fn sha256_hex(&self) -> String {
        let mut buf = Vec::with_capacity(self.rgba8.len().saturating_add(8));
        buf.extend_from_slice(&self.width.to_le_bytes());
        buf.extend_from_slice(&self.height.to_le_bytes());
        buf.extend_from_slice(&self.rgba8);
        sha256_hex(&buf)
    }

    /// Encodes `self` into a standards-compliant lossless 8-bit `RGBA` PNG binary (RFC 2083 +
    /// RFC 1950 zlib + RFC 1951 stored DEFLATE blocks + Adler-32 + IEEE 802.3 CRC-32) with zero
    /// external crate dependencies (`#![forbid(unsafe_code)]`, native and `wasm32`).
    pub fn encode_png_rgba8(&self) -> Result<Vec<u8>, GpuError> {
        let _ = validate_rgba8_dimensions_and_len(self.width, self.height, self.rgba8.len())?;
        let row_bytes = usize::try_from(u64::from(self.width) * 4).map_err(|_| {
            GpuError::ArithmeticOverflow {
                context: "encode_png_rgba8::row_bytes",
            }
        })?;
        let h_usize = usize::try_from(self.height).map_err(|_| GpuError::ArithmeticOverflow {
            context: "encode_png_rgba8::height_usize",
        })?;
        let filtered_len = row_bytes
            .checked_add(1)
            .and_then(|stride| stride.checked_mul(h_usize))
            .ok_or(GpuError::ArithmeticOverflow {
                context: "encode_png_rgba8::filtered_len",
            })?;

        let mut filtered = Vec::with_capacity(filtered_len);
        for y in 0..h_usize {
            filtered.push(0_u8); // Filter type 0 (None)
            let start = y * row_bytes;
            filtered.extend_from_slice(&self.rgba8[start..start + row_bytes]);
        }

        // Zlib stream: 2-byte header (0x78, 0x01) + stored DEFLATE blocks (max 65,535 B each) + Adler-32.
        let num_blocks = filtered.len().div_ceil(65_535).max(1);
        let zlib_cap = filtered
            .len()
            .saturating_add(num_blocks.saturating_mul(5))
            .saturating_add(6);
        let mut zlib = Vec::with_capacity(zlib_cap);
        zlib.extend_from_slice(&[0x78, 0x01]);
        if filtered.is_empty() {
            zlib.extend_from_slice(&[0x01, 0x00, 0x00, 0xff, 0xff]);
        } else {
            let chunks: Vec<&[u8]> = filtered.chunks(65_535).collect();
            let last_idx = chunks.len() - 1;
            for (idx, block) in chunks.into_iter().enumerate() {
                let bfinal = u8::from(idx == last_idx);
                let len_u16 = u16::try_from(block.len()).unwrap_or(u16::MAX);
                let nlen_u16 = !len_u16;
                zlib.push(bfinal);
                zlib.extend_from_slice(&len_u16.to_le_bytes());
                zlib.extend_from_slice(&nlen_u16.to_le_bytes());
                zlib.extend_from_slice(block);
            }
        }
        zlib.extend_from_slice(&adler32_bytes(&filtered).to_be_bytes());

        let mut png = Vec::with_capacity(zlib.len().saturating_add(64));
        png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

        let mut ihdr = [0_u8; 13];
        ihdr[0..4].copy_from_slice(&self.width.to_be_bytes());
        ihdr[4..8].copy_from_slice(&self.height.to_be_bytes());
        ihdr[8] = 8; // 8 bits per channel
        ihdr[9] = 6; // Color type 6: Truecolor with alpha (RGBA)
        ihdr[10] = 0; // Deflate compression
        ihdr[11] = 0; // Adaptive filtering
        ihdr[12] = 0; // No interlace
        write_png_chunk(&mut png, b"IHDR", &ihdr)?;
        write_png_chunk(&mut png, b"IDAT", &zlib)?;
        write_png_chunk(&mut png, b"IEND", &[])?;
        Ok(png)
    }
}

/// Frame and sub-rectangle metadata tagged onto an in-flight [`CaptureRing`] slot (`ADR-0011` §3.4 `S2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaptureFrameTag {
    /// Monotonic rendered frame counter.
    pub frame_index: u64,
    /// Fixed-tick simulation step counter associated with this frame.
    pub sim_tick: u64,
    /// Top-left source texel `[x, y]` within the captured mip level.
    pub origin: [u32; 2],
    /// Captured rectangle `[width, height]` in texels.
    pub size: [u32; 2],
}

/// Completed non-blocking capture drained from [`CaptureRing::poll_ready`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletedCapture {
    /// Frame metadata recorded when [`CaptureRing::enqueue_capture`] encoded the copy.
    pub tag: CaptureFrameTag,
    /// Canonical `RGBA8` image (`Bgra8*` swizzled and 256-byte row padding stripped).
    pub image: CapturedImageRgba8,
}

#[derive(Debug)]
enum CaptureSlotPhase {
    Free,
    Submitted {
        tag: CaptureFrameTag,
        unpadded_row: u32,
        padded_row: u32,
        required_bytes: u64,
        swizzle_bgra: bool,
    },
    Mapping {
        tag: CaptureFrameTag,
        unpadded_row: u32,
        padded_row: u32,
        required_bytes: u64,
        swizzle_bgra: bool,
        state: Arc<AtomicU8>,
    },
}

#[derive(Debug)]
struct CaptureSlot {
    buffer: Option<wgpu::Buffer>,
    capacity_bytes: u64,
    device_epoch: u32,
    phase: CaptureSlotPhase,
}

impl CaptureSlot {
    const fn empty() -> Self {
        Self {
            buffer: None,
            capacity_bytes: 0,
            device_epoch: 0,
            phase: CaptureSlotPhase::Free,
        }
    }

    fn reset_buffer(&mut self) {
        if let Some(buf) = self.buffer.take() {
            buf.destroy();
        }
        self.capacity_bytes = 0;
        self.phase = CaptureSlotPhase::Free;
    }
}

/// Non-blocking multi-slot `MAP_READ | COPY_DST` rolling screenshot ring (`ADR-0011` §3.4 `S2`).
///
/// - **Zero cost when unused:** `CaptureRing::new` allocates **zero** GPU buffers until the first
///   [`Self::enqueue_capture`] call.
/// - **`DebugPause` freeze gate:** When [`Self::set_frozen`] is `true`, [`Self::enqueue_capture`]
///   is a no-op returning `Ok(false)` so the ring preserves the last pre-pause frames.
/// - **Non-blocking drain:** [`Self::poll_ready`] drives `PollType::Poll` without stalling the
///   render thread and returns completed captures sorted in deterministic `frame_index` FIFO order.
#[derive(Debug)]
pub struct CaptureRing {
    slot_count: u32,
    next_cursor: usize,
    frozen: bool,
    slots: Vec<CaptureSlot>,
}

impl Default for CaptureRing {
    fn default() -> Self {
        Self::new(DEFAULT_CAPTURE_RING_SLOTS)
    }
}

impl CaptureRing {
    /// Creates an unallocated [`CaptureRing`] with `slot_count` rolling slots (clamped to `2..=8`).
    #[must_use]
    pub fn new(slot_count: u32) -> Self {
        let clamped = slot_count.clamp(2, 8);
        let cap = usize::try_from(clamped).unwrap_or(3);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(CaptureSlot::empty());
        }
        Self {
            slot_count: clamped,
            next_cursor: 0,
            frozen: false,
            slots,
        }
    }

    /// Configured number of rolling `MAP_READ` slots (`2..=8`).
    #[must_use]
    pub const fn slot_count(&self) -> u32 {
        self.slot_count
    }

    /// Number of slots that currently own a lazy GPU staging buffer (`0` until first capture).
    #[must_use]
    pub fn allocated_buffer_count(&self) -> u32 {
        u32::try_from(self.slots.iter().filter(|s| s.buffer.is_some()).count()).unwrap_or(0)
    }

    /// Sets the `ADR-0011` `DebugPause` freeze gate (`true` rejects new [`Self::enqueue_capture`]
    /// calls cleanly while allowing in-flight slots to finish draining).
    pub fn set_frozen(&mut self, frozen: bool) {
        self.frozen = frozen;
    }

    /// Whether the ring is currently frozen (`ADR-0011` `DebugPause`).
    #[must_use]
    pub const fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// Encodes a sub-rectangle texture-to-staging-buffer copy onto `encoder` into the next free
    /// ring slot.
    ///
    /// Returns `Ok(false)` without stalling when [`Self::is_frozen`] is `true` or when all slots
    /// are currently in flight.
    pub fn enqueue_capture(
        &mut self,
        gpu: &mut GpuDevice,
        encoder: &mut FrameEncoder,
        src: TextureHandle,
        mip_level: u32,
        tag: CaptureFrameTag,
    ) -> Result<bool, GpuError> {
        if self.frozen {
            return Ok(false);
        }
        if gpu.is_device_lost() {
            return Err(GpuError::DeviceLost {
                detail: "cannot enqueue capture while GPU device is lost; call recreate_device()"
                    .to_owned(),
            });
        }

        let tex_desc = gpu.texture_desc_checked(src)?;
        if tex_desc.sample_count.max(1) != 1 {
            return Err(GpuError::InvalidDescriptor {
                field: "TextureDesc.sample_count",
                detail: format!(
                    "CaptureRing requires sample_count == 1; resolve multisampled texture `{}` first",
                    tex_desc.label
                ),
            });
        }
        if !tex_desc.usage.contains(TextureUsage::COPY_SRC) {
            return Err(GpuError::InvalidDescriptor {
                field: "TextureDesc.usage",
                detail: format!(
                    "texture `{}` lacks TextureUsage::COPY_SRC required for CaptureRing",
                    tex_desc.label
                ),
            });
        }
        let swizzle_bgra =
            is_canonical_rgba8_readback_format(tex_desc.format).ok_or_else(|| {
                GpuError::InvalidDescriptor {
                    field: "TextureDesc.format",
                    detail: format!(
                        "CaptureRing requires an 8-bit RGBA/BGRA color format, got {:?}",
                        tex_desc.format
                    ),
                }
            })?;
        let mip_count = tex_desc.mip_levels.max(1);
        if mip_level >= mip_count {
            return Err(GpuError::InvalidDescriptor {
                field: "mip_level",
                detail: format!(
                    "texture `{}` mip_level {mip_level} >= mip_levels {mip_count}",
                    tex_desc.label
                ),
            });
        }
        let (mip_w, mip_h) = mip_extent_2d(tex_desc.width, tex_desc.height, mip_level);
        if tag.size[0] == 0 || tag.size[1] == 0 {
            return Err(GpuError::InvalidDescriptor {
                field: "CaptureFrameTag.size",
                detail: format!(
                    "capture size {}x{} must be non-zero",
                    tag.size[0], tag.size[1]
                ),
            });
        }
        if tag.size[0] > MAX_CAPTURE_IMAGE_DIM || tag.size[1] > MAX_CAPTURE_IMAGE_DIM {
            return Err(GpuError::SizeOutOfBounds {
                label: "CaptureFrameTag.size".to_owned(),
                requested: u64::from(tag.size[0].max(tag.size[1])),
                limit: u64::from(MAX_CAPTURE_IMAGE_DIM),
            });
        }
        let end_x = tag.origin[0]
            .checked_add(tag.size[0])
            .ok_or(GpuError::ArithmeticOverflow {
                context: "CaptureRing::origin_end_x",
            })?;
        let end_y = tag.origin[1]
            .checked_add(tag.size[1])
            .ok_or(GpuError::ArithmeticOverflow {
                context: "CaptureRing::origin_end_y",
            })?;
        if end_x > mip_w || end_y > mip_h {
            return Err(GpuError::InvalidDescriptor {
                field: "CaptureFrameTag.origin",
                detail: format!(
                    "capture region ({},{})..({end_x},{end_y}) exceeds `{}` mip {mip_level} ({mip_w}x{mip_h})",
                    tag.origin[0], tag.origin[1], tex_desc.label
                ),
            });
        }

        let (unpadded_row, padded_row, required_bytes) =
            checked_readback_layout(tag.size[0], tag.size[1], 4)?;
        if required_bytes > MAX_CAPTURE_IMAGE_BYTES
            || required_bytes > gpu.capabilities().max_buffer_size_bytes
        {
            return Err(GpuError::SizeOutOfBounds {
                label: format!("{}.capture_ring_staging", tex_desc.label),
                requested: required_bytes,
                limit: MAX_CAPTURE_IMAGE_BYTES.min(gpu.capabilities().max_buffer_size_bytes),
            });
        }

        let cur_epoch = gpu.recovery_epoch();
        for slot in &mut self.slots {
            if slot.buffer.is_some() && slot.device_epoch != cur_epoch {
                slot.reset_buffer();
            }
        }

        let n = self.slots.len();
        let mut chosen: Option<usize> = None;
        for offset in 0..n {
            let idx = (self.next_cursor + offset) % n;
            if matches!(self.slots[idx].phase, CaptureSlotPhase::Free) {
                chosen = Some(idx);
                self.next_cursor = (idx + 1) % n;
                break;
            }
        }
        let Some(slot_idx) = chosen else {
            return Ok(false);
        };

        let slot = &mut self.slots[slot_idx];
        if slot.buffer.is_none() || slot.capacity_bytes < required_bytes {
            if let Some(old) = slot.buffer.take() {
                old.destroy();
            }
            let raw_buf = gpu.raw_device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("engine_gpu_capture_ring_slot"),
                size: required_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            slot.buffer = Some(raw_buf);
            slot.capacity_bytes = required_bytes;
            slot.device_epoch = cur_epoch;
        }
        let raw_buf = slot.buffer.as_ref().expect("staging buffer ensured");
        encoder.encode_raw_texture_region_to_staging_buffer(
            gpu, src, mip_level, tag.origin, tag.size, raw_buf, padded_row,
        )?;
        slot.phase = CaptureSlotPhase::Submitted {
            tag,
            unpadded_row,
            padded_row,
            required_bytes,
            swizzle_bgra,
        };
        Ok(true)
    }

    fn drain_with_poll_mode(
        &mut self,
        gpu: &GpuDevice,
        blocking_wait: bool,
    ) -> Result<Vec<CompletedCapture>, GpuError> {
        if gpu.is_device_lost() {
            for slot in &mut self.slots {
                slot.reset_buffer();
            }
            return Err(GpuError::DeviceLost {
                detail: "cannot poll CaptureRing while GPU device is lost; call recreate_device()"
                    .to_owned(),
            });
        }
        let cur_epoch = gpu.recovery_epoch();
        for slot in &mut self.slots {
            if slot.buffer.is_some() && slot.device_epoch != cur_epoch {
                slot.reset_buffer();
                continue;
            }
            if let CaptureSlotPhase::Submitted {
                tag,
                unpadded_row,
                padded_row,
                required_bytes,
                swizzle_bgra,
            } = slot.phase
            {
                let Some(buf) = slot.buffer.as_ref() else {
                    slot.phase = CaptureSlotPhase::Free;
                    continue;
                };
                let state = Arc::new(AtomicU8::new(MAP_STATE_PENDING));
                let state_cb = Arc::clone(&state);
                buf.slice(..required_bytes)
                    .map_async(wgpu::MapMode::Read, move |res| {
                        let code = if res.is_ok() {
                            MAP_STATE_READY
                        } else {
                            MAP_STATE_FAILED
                        };
                        state_cb.store(code, Ordering::Release);
                    });
                slot.phase = CaptureSlotPhase::Mapping {
                    tag,
                    unpadded_row,
                    padded_row,
                    required_bytes,
                    swizzle_bgra,
                    state,
                };
            }
        }

        let poll_ty = if blocking_wait {
            wgpu::PollType::wait_indefinitely()
        } else {
            wgpu::PollType::Poll
        };
        gpu.raw_device()
            .poll(poll_ty)
            .map_err(|e| GpuError::ReadbackFailed {
                detail: format!("CaptureRing device poll failed: {e}"),
            })?;

        let mut completed = Vec::new();
        for slot in &mut self.slots {
            let (tag, unpadded_row, padded_row, required_bytes, swizzle_bgra, code) =
                match &slot.phase {
                    CaptureSlotPhase::Mapping {
                        tag,
                        unpadded_row,
                        padded_row,
                        required_bytes,
                        swizzle_bgra,
                        state,
                    } => (
                        *tag,
                        *unpadded_row,
                        *padded_row,
                        *required_bytes,
                        *swizzle_bgra,
                        state.load(Ordering::Acquire),
                    ),
                    _ => continue,
                };
            if code == MAP_STATE_PENDING {
                continue;
            }
            if code == MAP_STATE_FAILED {
                slot.phase = CaptureSlotPhase::Free;
                return Err(GpuError::ReadbackFailed {
                    detail: format!(
                        "CaptureRing staging map_async failed for frame {}",
                        tag.frame_index
                    ),
                });
            }

            let unpadded_usize =
                usize::try_from(unpadded_row).map_err(|_| GpuError::ArithmeticOverflow {
                    context: "CaptureRing::unpadded_usize",
                })?;
            let padded_usize =
                usize::try_from(padded_row).map_err(|_| GpuError::ArithmeticOverflow {
                    context: "CaptureRing::padded_usize",
                })?;
            let height_usize =
                usize::try_from(tag.size[1]).map_err(|_| GpuError::ArithmeticOverflow {
                    context: "CaptureRing::height_usize",
                })?;
            let out_len =
                unpadded_usize
                    .checked_mul(height_usize)
                    .ok_or(GpuError::ArithmeticOverflow {
                        context: "CaptureRing::out_len",
                    })?;

            let mut out = Vec::with_capacity(out_len);
            if let Some(buf) = slot.buffer.as_ref() {
                {
                    let mapped = buf
                        .slice(..required_bytes)
                        .get_mapped_range()
                        .map_err(|e| GpuError::ReadbackFailed {
                            detail: format!("CaptureRing mapped range unavailable: {e:?}"),
                        })?;
                    for row in mapped.chunks(padded_usize).take(height_usize) {
                        out.extend_from_slice(&row[..unpadded_usize]);
                    }
                }
                buf.unmap();
            }
            slot.phase = CaptureSlotPhase::Free;
            if swizzle_bgra {
                swizzle_bgra8_in_place(&mut out);
            }
            let image = CapturedImageRgba8::new(tag.size[0], tag.size[1], out)?;
            completed.push(CompletedCapture { tag, image });
        }

        completed.sort_by_key(|c| c.tag.frame_index);
        Ok(completed)
    }

    /// Issues `map_async` on any newly submitted ring slots, polls the GPU non-blockingly
    /// (`PollType::Poll`), and returns all completed captures in deterministic `frame_index` FIFO order.
    pub fn poll_ready(&mut self, gpu: &GpuDevice) -> Result<Vec<CompletedCapture>, GpuError> {
        self.drain_with_poll_mode(gpu, false)
    }

    /// Issues `map_async` on any newly submitted ring slots, waits for all in-flight GPU work to
    /// finish (native only), and drains all completed captures in deterministic `frame_index` FIFO order.
    #[cfg(not(target_family = "wasm"))]
    pub fn flush_ready_blocking(
        &mut self,
        gpu: &GpuDevice,
    ) -> Result<Vec<CompletedCapture>, GpuError> {
        self.drain_with_poll_mode(gpu, true)
    }

    /// Destroys all lazy GPU staging buffers owned by this ring, clears any frozen state, and
    /// resets every slot to `Free`.
    pub fn destroy(&mut self, _gpu: &mut GpuDevice) {
        for slot in &mut self.slots {
            slot.reset_buffer();
        }
        self.next_cursor = 0;
        self.frozen = false;
    }
}

/// Allow-listed file names permitted inside an `ADR-0011` deterministic `.zip` capture bundle
/// (`origin/main:engine_debug::debug_pins::zip_export` parity).
pub const ALLOWED_CAPTURE_BUNDLE_FILENAMES: &[&str] = &[
    "comment.json",
    "frame_clean.png",
    "frame_annotated.png",
    "frame_diff.png",
    "session_journal.jsonl",
    "starting_save_redacted.json",
    "clip_30s.mp4",
];

/// Fixed-width `u64` maximum uncompressed payload cap (`128 MiB`) for [`encode_capture_bundle_zip`].
pub const MAX_CAPTURE_BUNDLE_BYTES: u64 = 128 * 1024 * 1024;

/// Fixed-width pointer-width-clean visual regression metrics comparing two [`CapturedImageRgba8`] frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageDiffReport {
    /// Compared frame width in texels (`>= 1`).
    pub width: u32,
    /// Compared frame height in texels (`>= 1`).
    pub height: u32,
    /// Total pixel count `width * height` (`u64`, never `usize`).
    pub total_pixels: u64,
    /// Per-channel byte tolerance `0..=255` used for `exceeding_tolerance_pixels` and `dirty_rect_px`.
    pub tolerance_rgba8: u8,
    /// Count of pixels where any channel differs (`max_c |got[c] - baseline[c]| > 0`).
    pub exact_diff_pixels: u64,
    /// Count of pixels where `max_c |got[c] - baseline[c]| > tolerance_rgba8`.
    pub exceeding_tolerance_pixels: u64,
    /// Fraction of pixels exceeding `tolerance_rgba8` (`0.0..=1.0`).
    pub exceeding_fraction: f64,
    /// Global `L_inf` channel delta across the entire frame (`0..=255`).
    pub max_channel_abs_diff: u8,
    /// Per-channel `[R, G, B, A]` maximum absolute byte delta (`0..=255`).
    pub per_channel_max_abs_diff: [u8; 4],
    /// Normalized mean absolute error across `4 * total_pixels` channels (`0.0..=1.0`).
    pub mean_abs_error_norm: f64,
    /// Normalized root-mean-square error across `4 * total_pixels` channels (`0.0..=1.0`).
    pub rmse_norm: f64,
    /// Peak Signal-to-Noise Ratio in dB (`f64::INFINITY` on exact 0-bit match).
    pub psnr_db: f64,
    /// First row-major `[x, y]` coordinate achieving `max_channel_abs_diff` (`None` when `max_channel_abs_diff == 0`).
    pub worst_pixel_xy: Option<[u32; 2]>,
    /// `[R, G, B, A]` of `self` (`got`) at `worst_pixel_xy` (`[0; 4]` when `worst_pixel_xy.is_none()`).
    pub worst_got_rgba8: [u8; 4],
    /// `[R, G, B, A]` of `baseline` at `worst_pixel_xy` (`[0; 4]` when `worst_pixel_xy.is_none()`).
    pub worst_baseline_rgba8: [u8; 4],
    /// Tight `[x, y, width, height]` bounding rectangle enclosing all pixels exceeding `tolerance_rgba8`.
    pub dirty_rect_px: Option<[u32; 4]>,
}

impl ImageDiffReport {
    /// Returns `true` when `exceeding_tolerance_pixels == 0` or `exceeding_fraction <= max_exceeding_fraction`
    /// (treating non-finite or negative `max_exceeding_fraction` as `0.0`).
    #[must_use]
    pub fn passed(&self, max_exceeding_fraction: f64) -> bool {
        let cap = if max_exceeding_fraction.is_finite() {
            max_exceeding_fraction.max(0.0)
        } else {
            0.0
        };
        self.exceeding_tolerance_pixels == 0 || self.exceeding_fraction <= cap
    }
}

/// Visual pin marker shape drawn onto `frame_annotated.png` by [`CapturedImageRgba8::annotate_pin`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PinMarkerKind {
    /// 4-arm crosshair centered on `anchor_px` with an untouched 3-px center inspection gap.
    #[default]
    Point,
    /// Rectangular region selection box using `region_box_px`.
    RegionBox,
}

/// Pure-Rust `ADR-0011` `S1` frame annotation descriptor transforming `frame_clean` into `frame_annotated`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptureAnnotationSpec {
    /// Primary pin marker style (`Point` crosshair or `RegionBox` rectangle).
    pub kind: PinMarkerKind,
    /// Anchor viewport pixel `[x, y]` (`f64`; non-finite coordinates safely skip the crosshair).
    pub anchor_px: [f64; 2],
    /// Optional `[[min_x, min_y], [max_x, max_y]]` region rectangle for [`PinMarkerKind::RegionBox`].
    pub region_box_px: Option<[[f64; 2]; 2]>,
    /// Optional `[min_x, min_y, max_x, max_y]` projected screen AABB of the hit sprite/mesh (`2 px` emerald + `1 px` dark halo).
    pub hit_aabb_px: Option<[f64; 4]>,
    /// Optional `[x, y]` projected 2D/2.5D foot-contact marker (`FOOT_GOLD`).
    pub foot_contact_px: Option<[f64; 2]>,
    /// Compact ASCII badge pill label (rendered with built-in `5×7` bitmap font, clamped inside viewport margins).
    pub badge_text: String,
}

/// Borrowed file entry passed to [`encode_capture_bundle_zip`].
#[derive(Debug, Clone, Copy)]
pub struct CaptureBundleEntry<'a> {
    /// Allow-listed file name (must match an entry in [`ALLOWED_CAPTURE_BUNDLE_FILENAMES`]).
    pub filename: &'a str,
    /// Raw file bytes.
    pub bytes: &'a [u8],
}

/// Verified deterministic PKZIP bundle produced by [`encode_capture_bundle_zip`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureZipBundle {
    /// Included file names in canonical [`ALLOWED_CAPTURE_BUNDLE_FILENAMES`] archive order.
    pub included_files: Vec<String>,
    /// Standards-compliant PKZIP (`STORED` method 0) archive bytes (identical on 64-bit native and `wasm32`).
    pub zip_bytes: Vec<u8>,
    /// Fixed-width `u64` byte length of `zip_bytes`.
    pub total_bytes: u64,
    /// Lowercase SHA-256 hex digest of `zip_bytes`.
    pub sha256: String,
}

fn crc32_ieee_bytes(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '0' => [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
        '1' => [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
        '2' => [0x0e, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1f],
        '3' => [0x1f, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0e],
        '4' => [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02],
        '5' => [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e],
        '6' => [0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e],
        '7' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e],
        '9' => [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c],
        'A' => [0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'B' => [0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e],
        'C' => [0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e],
        'D' => [0x1c, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1c],
        'E' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f],
        'F' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10],
        'G' => [0x0e, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0f],
        'H' => [0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'I' => [0x0e, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0c],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f],
        'M' => [0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'P' => [0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10],
        'Q' => [0x0e, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0d],
        'R' => [0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11],
        'S' => [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e],
        'T' => [0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1b, 0x11],
        'X' => [0x11, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0a, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1f],
        '-' => [0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1f],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '[' => [0x0e, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0e],
        ']' => [0x0e, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0e],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '+' => [0x00, 0x04, 0x04, 0x1f, 0x04, 0x04, 0x00],
        '#' => [0x0a, 0x1f, 0x0a, 0x0a, 0x1f, 0x0a, 0x00],
        '=' => [0x00, 0x00, 0x1f, 0x00, 0x1f, 0x00, 0x00],
        _ => [0x0e, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04],
    }
}

fn blend_rgba8_pixel(
    buf: &mut [u8],
    width: u32,
    height: u32,
    x: i64,
    y: i64,
    src: [u8; 4],
    protected_gap: Option<(i64, i64, i64)>,
) {
    if x < 0 || y < 0 || x >= i64::from(width) || y >= i64::from(height) {
        return;
    }
    if let Some((gx, gy, r)) = protected_gap
        && (x - gx).abs() <= r
        && (y - gy).abs() <= r
    {
        return;
    }
    let Ok(xu) = u64::try_from(x) else {
        return;
    };
    let Ok(yu) = u64::try_from(y) else {
        return;
    };
    let idx_u64 = (yu * u64::from(width) + xu) * 4;
    let Ok(idx) = usize::try_from(idx_u64) else {
        return;
    };
    let Some(dst) = buf.get_mut(idx..idx.saturating_add(4)) else {
        return;
    };
    let a = u32::from(src[3]);
    if a == 0 {
        return;
    }
    if a == 255 {
        dst.copy_from_slice(&src);
        return;
    }
    let inv_a = 255 - a;
    for c in 0..3 {
        let blended = (u32::from(src[c]) * a + u32::from(dst[c]) * inv_a + 127) / 255;
        dst[c] = u8::try_from(blended.min(255)).unwrap_or(255);
    }
    let out_a = a + (u32::from(dst[3]) * inv_a + 127) / 255;
    dst[3] = u8::try_from(out_a.min(255)).unwrap_or(255);
}

#[allow(clippy::too_many_arguments)]
fn draw_rect_outline_rgba8(
    buf: &mut [u8],
    width: u32,
    height: u32,
    x0: i64,
    y0: i64,
    x1: i64,
    y1: i64,
    thickness: i64,
    color: [u8; 4],
    protected_gap: Option<(i64, i64, i64)>,
) {
    if x1 < x0 || y1 < y0 || thickness <= 0 {
        return;
    }
    let lo_x = x0.max(-thickness);
    let hi_x = x1.min(i64::from(width) + thickness);
    let lo_y = y0.max(-thickness);
    let hi_y = y1.min(i64::from(height) + thickness);
    for t in 0..thickness {
        let yt = y0 + t;
        let yb = y1 - t;
        for x in lo_x..=hi_x {
            blend_rgba8_pixel(buf, width, height, x, yt, color, protected_gap);
            if yb != yt {
                blend_rgba8_pixel(buf, width, height, x, yb, color, protected_gap);
            }
        }
        let xl = x0 + t;
        let xr = x1 - t;
        for y in (lo_y + t + 1)..=(hi_y - t - 1) {
            blend_rgba8_pixel(buf, width, height, xl, y, color, protected_gap);
            if xr != xl {
                blend_rgba8_pixel(buf, width, height, xr, y, color, protected_gap);
            }
        }
    }
}

impl CapturedImageRgba8 {
    /// Compares `self` (`got`) against `baseline` with per-channel tolerance `tolerance_rgba8`
    /// (`0..=255`), returning fixed-width pointer-width-clean [`ImageDiffReport`] metrics.
    pub fn diff_against(
        &self,
        baseline: &Self,
        tolerance_rgba8: u8,
    ) -> Result<ImageDiffReport, GpuError> {
        let _ = validate_rgba8_dimensions_and_len(self.width, self.height, self.rgba8.len())?;
        let _ = validate_rgba8_dimensions_and_len(
            baseline.width,
            baseline.height,
            baseline.rgba8.len(),
        )?;
        if self.width != baseline.width || self.height != baseline.height {
            return Err(GpuError::InvalidDescriptor {
                field: "CapturedImageRgba8.dimensions",
                detail: format!(
                    "diff_against dimension mismatch: got {}x{}, baseline {}x{}",
                    self.width, self.height, baseline.width, baseline.height
                ),
            });
        }

        let total_pixels = u64::from(self.width) * u64::from(self.height);
        let mut exact_diff_pixels = 0_u64;
        let mut exceeding_tolerance_pixels = 0_u64;
        let mut max_channel_abs_diff = 0_u8;
        let mut per_channel_max_abs_diff = [0_u8; 4];
        let mut abs_sum_u64 = 0_u64;
        let mut sq_sum_u64 = 0_u64;
        let mut worst_pixel_xy: Option<[u32; 2]> = None;
        let mut worst_got_rgba8 = [0_u8; 4];
        let mut worst_baseline_rgba8 = [0_u8; 4];
        let mut dirty_bounds: Option<[u32; 4]> = None;

        let got_chunks = self.rgba8.as_chunks::<4>().0;
        let base_chunks = baseline.rgba8.as_chunks::<4>().0;
        let w_u64 = u64::from(self.width);

        for (idx, (&g, &b)) in got_chunks.iter().zip(base_chunks.iter()).enumerate() {
            let d0 = g[0].abs_diff(b[0]);
            let d1 = g[1].abs_diff(b[1]);
            let d2 = g[2].abs_diff(b[2]);
            let d3 = g[3].abs_diff(b[3]);
            per_channel_max_abs_diff[0] = per_channel_max_abs_diff[0].max(d0);
            per_channel_max_abs_diff[1] = per_channel_max_abs_diff[1].max(d1);
            per_channel_max_abs_diff[2] = per_channel_max_abs_diff[2].max(d2);
            per_channel_max_abs_diff[3] = per_channel_max_abs_diff[3].max(d3);

            let u0 = u64::from(d0);
            let u1 = u64::from(d1);
            let u2 = u64::from(d2);
            let u3 = u64::from(d3);
            abs_sum_u64 += u0 + u1 + u2 + u3;
            sq_sum_u64 += u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3;

            let px_max = d0.max(d1).max(d2).max(d3);
            if px_max > 0 {
                exact_diff_pixels += 1;
                let idx_u64 = u64::try_from(idx).unwrap_or(0);
                let px_x = u32::try_from(idx_u64 % w_u64).unwrap_or(0);
                let px_y = u32::try_from(idx_u64 / w_u64).unwrap_or(0);
                if px_max > max_channel_abs_diff {
                    max_channel_abs_diff = px_max;
                    worst_pixel_xy = Some([px_x, px_y]);
                    worst_got_rgba8 = g;
                    worst_baseline_rgba8 = b;
                }
                if px_max > tolerance_rgba8 {
                    exceeding_tolerance_pixels += 1;
                    dirty_bounds = Some(match dirty_bounds {
                        None => [px_x, px_y, px_x, px_y],
                        Some([min_x, min_y, max_x, max_y]) => [
                            min_x.min(px_x),
                            min_y.min(px_y),
                            max_x.max(px_x),
                            max_y.max(px_y),
                        ],
                    });
                }
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let total_px_f64 = total_pixels as f64;
        let channels_f64 = total_px_f64 * 4.0;
        #[allow(clippy::cast_precision_loss)]
        let exceeding_fraction = (exceeding_tolerance_pixels as f64) / total_px_f64;
        #[allow(clippy::cast_precision_loss)]
        let mean_abs_error_norm = (abs_sum_u64 as f64) / (channels_f64 * 255.0);
        #[allow(clippy::cast_precision_loss)]
        let rmse_norm = ((sq_sum_u64 as f64) / channels_f64).sqrt() / 255.0;
        let psnr_db = if sq_sum_u64 == 0 {
            f64::INFINITY
        } else {
            -20.0 * rmse_norm.log10()
        };
        let dirty_rect_px = dirty_bounds.map(|[min_x, min_y, max_x, max_y]| {
            [min_x, min_y, max_x - min_x + 1, max_y - min_y + 1]
        });

        Ok(ImageDiffReport {
            width: self.width,
            height: self.height,
            total_pixels,
            tolerance_rgba8,
            exact_diff_pixels,
            exceeding_tolerance_pixels,
            exceeding_fraction,
            max_channel_abs_diff,
            per_channel_max_abs_diff,
            mean_abs_error_norm,
            rmse_norm,
            psnr_db,
            worst_pixel_xy,
            worst_got_rgba8,
            worst_baseline_rgba8,
            dirty_rect_px,
        })
    }

    /// Generates a false-color diagnostic diff heatmap comparing `self` against `baseline`:
    /// - Exact 0-delta pixels: dimmed `35%` Rec.709 grayscale context (`alpha = 255`)
    /// - Sub-tolerance pixels (`1..=tolerance_rgba8`): warm amber `[255, 196, 64, 255]`
    /// - Failing pixels (`> tolerance_rgba8`): intensity-ramped coral-magenta `[255, 32..96, 128, 255]`
    pub fn diff_heatmap(&self, baseline: &Self, tolerance_rgba8: u8) -> Result<Self, GpuError> {
        let _ = validate_rgba8_dimensions_and_len(self.width, self.height, self.rgba8.len())?;
        let _ = validate_rgba8_dimensions_and_len(
            baseline.width,
            baseline.height,
            baseline.rgba8.len(),
        )?;
        if self.width != baseline.width || self.height != baseline.height {
            return Err(GpuError::InvalidDescriptor {
                field: "CapturedImageRgba8.dimensions",
                detail: format!(
                    "diff_heatmap dimension mismatch: got {}x{}, baseline {}x{}",
                    self.width, self.height, baseline.width, baseline.height
                ),
            });
        }

        let mut out = Vec::with_capacity(self.rgba8.len());
        let got_chunks = self.rgba8.as_chunks::<4>().0;
        let base_chunks = baseline.rgba8.as_chunks::<4>().0;
        for (&g, &b) in got_chunks.iter().zip(base_chunks.iter()) {
            let px_max = g[0]
                .abs_diff(b[0])
                .max(g[1].abs_diff(b[1]))
                .max(g[2].abs_diff(b[2]))
                .max(g[3].abs_diff(b[3]));
            if px_max == 0 {
                let lum_u32 = (77 * u32::from(b[0]) + 150 * u32::from(b[1]) + 29 * u32::from(b[2]))
                    * 35
                    / 25_600;
                let lum = u8::try_from(lum_u32.min(255)).unwrap_or(255);
                out.extend_from_slice(&[lum, lum, lum, 255]);
            } else if px_max <= tolerance_rgba8 {
                out.extend_from_slice(&[255, 196, 64, 255]);
            } else {
                let g_ramp = 32 + u8::try_from(u32::from(px_max) * 64 / 255).unwrap_or(64);
                out.extend_from_slice(&[255, g_ramp, 128, 255]);
            }
        }
        Self::new(self.width, self.height, out)
    }

    /// Renders an `ADR-0011` `S1` visual pin annotation overlay onto a cloned copy of `self`
    /// (`frame_clean` -> `frame_annotated`) without mutating `self`.
    ///
    /// When `spec.kind == PinMarkerKind::Point`, preserves an untouched `3 px` radius inspection
    /// gap around the pinned pixel `(cx, cy)` so the underlying clean texel remains directly readable.
    #[must_use]
    pub fn annotate_pin(&self, spec: &CaptureAnnotationSpec) -> Self {
        let mut out = self.clone();
        if out.width == 0 || out.height == 0 || out.rgba8.len() < 4 {
            return out;
        }
        let clamp_coord = |v: f64| -> Option<i64> {
            if !v.is_finite() {
                return None;
            }
            let c = v.floor().clamp(-1.0e9, 1.0e9);
            #[allow(clippy::cast_possible_truncation)]
            Some(c as i64)
        };

        let anchor_ipx = match (
            clamp_coord(spec.anchor_px[0]),
            clamp_coord(spec.anchor_px[1]),
        ) {
            (Some(cx), Some(cy)) => Some((cx, cy)),
            _ => None,
        };
        let point_gap = match (spec.kind, anchor_ipx) {
            (PinMarkerKind::Point, Some((cx, cy))) => Some((cx, cy, 3_i64)),
            _ => None,
        };

        // 1. Optional hit entity/mesh projected screen AABB (`2 px` emerald + `1 px` dark halo).
        if let Some([ax0, ay0, ax1, ay1]) = spec.hit_aabb_px
            && let (Some(rx0), Some(ry0), Some(rx1), Some(ry1)) = (
                clamp_coord(ax0),
                clamp_coord(ay0),
                clamp_coord(ax1),
                clamp_coord(ay1),
            )
            && rx1 >= rx0
            && ry1 >= ry0
        {
            draw_rect_outline_rgba8(
                &mut out.rgba8,
                out.width,
                out.height,
                rx0 - 1,
                ry0 - 1,
                rx1 + 1,
                ry1 + 1,
                1,
                [12, 16, 22, 210],
                point_gap,
            );
            draw_rect_outline_rgba8(
                &mut out.rgba8,
                out.width,
                out.height,
                rx0,
                ry0,
                rx1,
                ry1,
                2,
                [48, 228, 136, 255],
                point_gap,
            );
        }

        // 2. Optional 2D/2.5D foot-contact diamond marker (`FOOT_GOLD`).
        if let Some([fx, fy]) = spec.foot_contact_px
            && let (Some(fcx), Some(fcy)) = (clamp_coord(fx), clamp_coord(fy))
        {
            for dy in -4_i64..=4 {
                for dx in -4_i64..=4 {
                    let manhattan = dx.abs() + dy.abs();
                    if manhattan == 4 {
                        blend_rgba8_pixel(
                            &mut out.rgba8,
                            out.width,
                            out.height,
                            fcx + dx,
                            fcy + dy,
                            [16, 16, 20, 220],
                            point_gap,
                        );
                    } else if manhattan <= 3 {
                        blend_rgba8_pixel(
                            &mut out.rgba8,
                            out.width,
                            out.height,
                            fcx + dx,
                            fcy + dy,
                            [255, 212, 96, 255],
                            point_gap,
                        );
                    }
                }
            }
        }

        // 3. Primary pin marker (`RegionBox` or `Point` crosshair with untouched 3-px center gap).
        match spec.kind {
            PinMarkerKind::RegionBox => {
                if let Some([[bx0, by0], [bx1, by1]]) = spec.region_box_px
                    && let (Some(x0), Some(y0), Some(x1), Some(y1)) = (
                        clamp_coord(bx0),
                        clamp_coord(by0),
                        clamp_coord(bx1),
                        clamp_coord(by1),
                    )
                {
                    let (lx0, lx1) = (x0.min(x1), x0.max(x1));
                    let (ly0, ly1) = (y0.min(y1), y0.max(y1));
                    draw_rect_outline_rgba8(
                        &mut out.rgba8,
                        out.width,
                        out.height,
                        lx0 - 1,
                        ly0 - 1,
                        lx1 + 1,
                        ly1 + 1,
                        1,
                        [12, 14, 20, 225],
                        None,
                    );
                    draw_rect_outline_rgba8(
                        &mut out.rgba8,
                        out.width,
                        out.height,
                        lx0,
                        ly0,
                        lx1,
                        ly1,
                        2,
                        [255, 92, 64, 255],
                        None,
                    );
                }
            }
            PinMarkerKind::Point => {
                if let Some((cx, cy)) = anchor_ipx {
                    let halo = [12, 14, 20, 225];
                    let core = [255, 92, 64, 255];
                    for d in 4_i64..=12 {
                        for &(dx, dy) in &[(-d, 0), (d, 0), (0, -d), (0, d)] {
                            for oy in -1_i64..=1 {
                                for ox in -1_i64..=1 {
                                    if ox != 0 || oy != 0 {
                                        blend_rgba8_pixel(
                                            &mut out.rgba8,
                                            out.width,
                                            out.height,
                                            cx + dx + ox,
                                            cy + dy + oy,
                                            halo,
                                            point_gap,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    for d in 4_i64..=11 {
                        for &(dx, dy) in &[(-d, 0), (d, 0), (0, -d), (0, d)] {
                            blend_rgba8_pixel(
                                &mut out.rgba8,
                                out.width,
                                out.height,
                                cx + dx,
                                cy + dy,
                                core,
                                point_gap,
                            );
                        }
                    }
                }
            }
        }

        // 4. Built-in 5x7 ASCII badge pill clamped inside viewport margins (`1x` < 600 px, `2x` >= 600 px).
        let trimmed = spec.badge_text.trim();
        if !trimmed.is_empty() && out.width >= 12 && out.height >= 12 {
            let chars: Vec<char> = trimmed.chars().take(64).collect();
            let n_chars = i64::try_from(chars.len()).unwrap_or(0);
            if n_chars > 0 {
                let s: i64 = if out.height >= 600 { 2 } else { 1 };
                let pad_x = 4 * s;
                let pad_y = 3 * s;
                let pill_w = pad_x * 2 + n_chars * (6 * s) - s;
                let pill_h = pad_y * 2 + 7 * s;
                let w_i64 = i64::from(out.width);
                let h_i64 = i64::from(out.height);
                let margin = 4_i64.min(w_i64 / 4).min(h_i64 / 4);

                let (raw_px, raw_py) = if let Some((cx, cy)) = anchor_ipx {
                    let above_y = cy - pill_h - 8 * s;
                    let py = if above_y >= margin {
                        above_y
                    } else {
                        cy + 8 * s
                    };
                    (cx + 8 * s, py)
                } else {
                    (margin, margin)
                };
                let max_px = (w_i64 - margin - pill_w).max(margin);
                let max_py = (h_i64 - margin - pill_h).max(margin);
                let pill_x = raw_px.clamp(margin, max_px);
                let mut pill_y = raw_py.clamp(margin, max_py);
                if let Some((cx, cy, r)) = point_gap
                    && cx >= pill_x - r
                    && cx < pill_x + pill_w + r
                    && cy >= pill_y - r
                    && cy < pill_y + pill_h + r
                {
                    let alt_below = (cy + r + 3).min(max_py);
                    let alt_above = (cy - r - pill_h - 2).max(margin);
                    pill_y = if cy < h_i64 / 2 { alt_below } else { alt_above };
                }

                let clip_w = pill_w.min(w_i64 - pill_x);
                let clip_h = pill_h.min(h_i64 - pill_y);
                if clip_w > 2 && clip_h > 2 {
                    for yy in pill_y..(pill_y + clip_h) {
                        for xx in pill_x..(pill_x + clip_w) {
                            blend_rgba8_pixel(
                                &mut out.rgba8,
                                out.width,
                                out.height,
                                xx,
                                yy,
                                [14, 18, 26, 218],
                                point_gap,
                            );
                        }
                    }
                    draw_rect_outline_rgba8(
                        &mut out.rgba8,
                        out.width,
                        out.height,
                        pill_x,
                        pill_y,
                        pill_x + clip_w - 1,
                        pill_y + clip_h - 1,
                        1,
                        [255, 196, 96, 235],
                        point_gap,
                    );
                    for (ci, &ch) in chars.iter().enumerate() {
                        let ci_i64 = i64::try_from(ci).unwrap_or(0);
                        let gx0 = pill_x + pad_x + ci_i64 * (6 * s);
                        let gy0 = pill_y + pad_y;
                        if gx0 + 5 * s > pill_x + clip_w {
                            break;
                        }
                        let rows = glyph_5x7(ch);
                        for (ry, &mask) in rows.iter().enumerate() {
                            let ry_i64 = i64::try_from(ry).unwrap_or(0);
                            for rx in 0..5_i64 {
                                if (mask & (1_u8 << (4 - rx))) != 0 {
                                    for sy in 0..s {
                                        for sx in 0..s {
                                            blend_rgba8_pixel(
                                                &mut out.rgba8,
                                                out.width,
                                                out.height,
                                                gx0 + rx * s + sx,
                                                gy0 + ry_i64 * s + sy,
                                                [248, 250, 252, 255],
                                                point_gap,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        out
    }
}

/// Packages allow-listed `ADR-0011` capture artifacts into a deterministic PKZIP (`STORED` method 0,
/// IEEE 802.3 CRC-32, fixed canonical DOS timestamp `1980-01-01 00:00:00`, sorted in canonical
/// [`ALLOWED_CAPTURE_BUNDLE_FILENAMES`] order) so identical inputs produce bit-identical `.zip`
/// bytes and SHA-256 digests across 64-bit native and 32-bit `wasm32`.
pub fn encode_capture_bundle_zip(
    entries: &[CaptureBundleEntry<'_>],
) -> Result<CaptureZipBundle, GpuError> {
    if entries.is_empty() {
        return Err(GpuError::InvalidDescriptor {
            field: "CaptureBundleEntry",
            detail: "capture zip bundle requires at least one allow-listed entry".to_owned(),
        });
    }

    let mut ordered: Vec<(usize, CaptureBundleEntry<'_>)> = Vec::with_capacity(entries.len());
    let mut total_payload_u64 = 0_u64;

    for &entry in entries {
        if entry.filename.contains('/')
            || entry.filename.contains('\\')
            || entry.filename.contains("..")
        {
            return Err(GpuError::InvalidDescriptor {
                field: "CaptureBundleEntry.filename",
                detail: format!(
                    "capture zip bundle rejected path-traversal or nested filename `{}`",
                    entry.filename
                ),
            });
        }
        let Some(allow_idx) = ALLOWED_CAPTURE_BUNDLE_FILENAMES
            .iter()
            .position(|&allowed| allowed == entry.filename)
        else {
            return Err(GpuError::InvalidDescriptor {
                field: "CaptureBundleEntry.filename",
                detail: format!(
                    "filename `{}` is not in ALLOWED_CAPTURE_BUNDLE_FILENAMES",
                    entry.filename
                ),
            });
        };
        if ordered.iter().any(|&(idx, _)| idx == allow_idx) {
            return Err(GpuError::InvalidDescriptor {
                field: "CaptureBundleEntry.filename",
                detail: format!("duplicate capture bundle entry `{}`", entry.filename),
            });
        }
        let entry_len_u64 =
            u64::try_from(entry.bytes.len()).map_err(|_| GpuError::ArithmeticOverflow {
                context: "encode_capture_bundle_zip::entry_len",
            })?;
        total_payload_u64 =
            total_payload_u64
                .checked_add(entry_len_u64)
                .ok_or(GpuError::ArithmeticOverflow {
                    context: "encode_capture_bundle_zip::total_payload",
                })?;
        if total_payload_u64 > MAX_CAPTURE_BUNDLE_BYTES {
            return Err(GpuError::SizeOutOfBounds {
                label: "CaptureZipBundle.payload".to_owned(),
                requested: total_payload_u64,
                limit: MAX_CAPTURE_BUNDLE_BYTES,
            });
        }
        ordered.push((allow_idx, entry));
    }

    ordered.sort_by_key(|&(allow_idx, _)| allow_idx);

    // Canonical DOS date/time: 1980-01-01 00:00:00 (time = 0x0000, date = (0 << 9) | (1 << 5) | 1 = 0x0021).
    const DOS_TIME: u16 = 0x0000;
    const DOS_DATE: u16 = 0x0021;

    let approx_cap = usize::try_from(
        total_payload_u64.saturating_add(u64::try_from(ordered.len()).unwrap_or(8) * 128 + 64),
    )
    .unwrap_or(1024);
    let mut zip_bytes = Vec::with_capacity(approx_cap);
    let mut central_dir = Vec::with_capacity(ordered.len() * 96);
    let mut included_files = Vec::with_capacity(ordered.len());

    for (_, entry) in &ordered {
        let name_bytes = entry.filename.as_bytes();
        let name_len_u16 =
            u16::try_from(name_bytes.len()).map_err(|_| GpuError::InvalidDescriptor {
                field: "CaptureBundleEntry.filename",
                detail: "filename exceeds u16 PKZIP limit".to_owned(),
            })?;
        let data_len_u32 =
            u32::try_from(entry.bytes.len()).map_err(|_| GpuError::SizeOutOfBounds {
                label: format!("CaptureBundleEntry({})", entry.filename),
                requested: u64::try_from(entry.bytes.len()).unwrap_or(u64::MAX),
                limit: u64::from(u32::MAX),
            })?;
        let local_offset_u32 =
            u32::try_from(zip_bytes.len()).map_err(|_| GpuError::SizeOutOfBounds {
                label: "CaptureZipBundle.local_header_offset".to_owned(),
                requested: u64::try_from(zip_bytes.len()).unwrap_or(u64::MAX),
                limit: u64::from(u32::MAX),
            })?;
        let crc32 = crc32_ieee_bytes(entry.bytes);

        // Local file header (30 bytes + filename + uncompressed STORED data)
        zip_bytes.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
        zip_bytes.extend_from_slice(&20_u16.to_le_bytes()); // version needed (2.0)
        zip_bytes.extend_from_slice(&0_u16.to_le_bytes()); // general purpose flags
        zip_bytes.extend_from_slice(&0_u16.to_le_bytes()); // compression method 0 = STORED
        zip_bytes.extend_from_slice(&DOS_TIME.to_le_bytes());
        zip_bytes.extend_from_slice(&DOS_DATE.to_le_bytes());
        zip_bytes.extend_from_slice(&crc32.to_le_bytes());
        zip_bytes.extend_from_slice(&data_len_u32.to_le_bytes());
        zip_bytes.extend_from_slice(&data_len_u32.to_le_bytes());
        zip_bytes.extend_from_slice(&name_len_u16.to_le_bytes());
        zip_bytes.extend_from_slice(&0_u16.to_le_bytes()); // extra field length
        zip_bytes.extend_from_slice(name_bytes);
        zip_bytes.extend_from_slice(entry.bytes);

        // Central directory file header (46 bytes + filename)
        central_dir.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
        central_dir.extend_from_slice(&20_u16.to_le_bytes()); // version made by
        central_dir.extend_from_slice(&20_u16.to_le_bytes()); // version needed
        central_dir.extend_from_slice(&0_u16.to_le_bytes()); // flags
        central_dir.extend_from_slice(&0_u16.to_le_bytes()); // method 0 = STORED
        central_dir.extend_from_slice(&DOS_TIME.to_le_bytes());
        central_dir.extend_from_slice(&DOS_DATE.to_le_bytes());
        central_dir.extend_from_slice(&crc32.to_le_bytes());
        central_dir.extend_from_slice(&data_len_u32.to_le_bytes());
        central_dir.extend_from_slice(&data_len_u32.to_le_bytes());
        central_dir.extend_from_slice(&name_len_u16.to_le_bytes());
        central_dir.extend_from_slice(&0_u16.to_le_bytes()); // extra length
        central_dir.extend_from_slice(&0_u16.to_le_bytes()); // file comment length
        central_dir.extend_from_slice(&0_u16.to_le_bytes()); // disk number start
        central_dir.extend_from_slice(&0_u16.to_le_bytes()); // internal attrs
        central_dir.extend_from_slice(&0_u32.to_le_bytes()); // external attrs
        central_dir.extend_from_slice(&local_offset_u32.to_le_bytes());
        central_dir.extend_from_slice(name_bytes);

        included_files.push(entry.filename.to_owned());
    }

    let cd_offset_u32 = u32::try_from(zip_bytes.len()).map_err(|_| GpuError::SizeOutOfBounds {
        label: "CaptureZipBundle.central_dir_offset".to_owned(),
        requested: u64::try_from(zip_bytes.len()).unwrap_or(u64::MAX),
        limit: u64::from(u32::MAX),
    })?;
    let cd_size_u32 = u32::try_from(central_dir.len()).map_err(|_| GpuError::SizeOutOfBounds {
        label: "CaptureZipBundle.central_dir_size".to_owned(),
        requested: u64::try_from(central_dir.len()).unwrap_or(u64::MAX),
        limit: u64::from(u32::MAX),
    })?;
    let entry_count_u16 =
        u16::try_from(ordered.len()).map_err(|_| GpuError::ArithmeticOverflow {
            context: "encode_capture_bundle_zip::entry_count_u16",
        })?;

    zip_bytes.extend_from_slice(&central_dir);

    // End of central directory record (22 bytes)
    zip_bytes.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
    zip_bytes.extend_from_slice(&0_u16.to_le_bytes()); // disk number
    zip_bytes.extend_from_slice(&0_u16.to_le_bytes()); // central dir disk
    zip_bytes.extend_from_slice(&entry_count_u16.to_le_bytes());
    zip_bytes.extend_from_slice(&entry_count_u16.to_le_bytes());
    zip_bytes.extend_from_slice(&cd_size_u32.to_le_bytes());
    zip_bytes.extend_from_slice(&cd_offset_u32.to_le_bytes());
    zip_bytes.extend_from_slice(&0_u16.to_le_bytes()); // archive comment length

    let total_bytes = u64::try_from(zip_bytes.len()).map_err(|_| GpuError::ArithmeticOverflow {
        context: "encode_capture_bundle_zip::total_bytes",
    })?;
    let sha256 = sha256_hex(&zip_bytes);

    Ok(CaptureZipBundle {
        included_files,
        zip_bytes,
        total_bytes,
        sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_hex_matches_fips_180_4_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn captured_image_crop_digest_and_png_chunks_roundtrip_cleanly() {
        let pixels = vec![
            255, 10, 20, 255, 30, 240, 40, 200, // row 0
            50, 60, 250, 128, 255, 255, 0, 255, // row 1
        ];
        let img = CapturedImageRgba8::new(2, 2, pixels).unwrap();
        assert_eq!(img.pixel_rgba8(1, 0), Some([30, 240, 40, 200]));
        assert_eq!(img.pixel_rgba8(2, 0), None);

        let sub = img.crop(1, 1, 1, 1).unwrap();
        assert_eq!(sub.width, 1);
        assert_eq!(sub.height, 1);
        assert_eq!(sub.pixel_rgba8(0, 0), Some([255, 255, 0, 255]));
        assert!(img.crop(1, 1, 2, 1).is_err());

        let png_bytes = img.encode_png_rgba8().unwrap();
        assert_eq!(&png_bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&png_bytes[12..16], b"IHDR");
        assert_eq!(
            &png_bytes[png_bytes.len() - 8..png_bytes.len() - 4],
            b"IEND"
        );
        assert_eq!(img.sha256_hex().len(), 64);
    }

    #[test]
    fn diff_against_heatmap_annotate_pin_and_deterministic_zip_bundle_work() {
        let base = CapturedImageRgba8::new(64, 48, vec![60_u8; 64 * 48 * 4]).unwrap();
        let exact = base.diff_against(&base, 0).unwrap();
        assert_eq!(exact.exact_diff_pixels, 0);
        assert_eq!(exact.exceeding_tolerance_pixels, 0);
        assert!(exact.psnr_db.is_infinite());
        assert_eq!(exact.dirty_rect_px, None);
        assert!(exact.passed(0.0));

        let mut modified = base.clone();
        // Sub-tolerance drift at (5, 5): delta = 2 <= tol 4
        let sub_off = (5 * 64 + 5) * 4;
        modified.rgba8[sub_off] = 62;
        // Failing drift at (12, 9) and (15, 11): delta = 80 > tol 4
        for &(x, y, val) in &[(12_usize, 9_usize, 140_u8), (15_usize, 11_usize, 130_u8)] {
            let off = (y * 64 + x) * 4;
            modified.rgba8[off] = val;
        }
        let rep = modified.diff_against(&base, 4).unwrap();
        assert_eq!(rep.exact_diff_pixels, 3);
        assert_eq!(rep.exceeding_tolerance_pixels, 2);
        assert_eq!(rep.max_channel_abs_diff, 80);
        assert_eq!(rep.worst_pixel_xy, Some([12, 9]));
        assert_eq!(rep.dirty_rect_px, Some([12, 9, 4, 3]));
        assert!(!rep.passed(0.0));
        assert!(rep.passed(0.01));

        let heat = modified.diff_heatmap(&base, 4).unwrap();
        assert_eq!(heat.pixel_rgba8(5, 5), Some([255, 196, 64, 255]));
        assert_eq!(heat.pixel_rgba8(12, 9).unwrap()[0], 255);
        assert!(heat.encode_png_rgba8().is_ok());

        // `annotate_pin` leaves the 3-px center gap around (32, 24) 100% untouched!
        let spec = CaptureAnnotationSpec {
            kind: PinMarkerKind::Point,
            anchor_px: [32.4, 24.7],
            region_box_px: None,
            hit_aabb_px: Some([20.0, 14.0, 44.0, 36.0]),
            foot_contact_px: Some([32.0, 36.0]),
            badge_text: "DBG-20261213 | (32, 24)".to_owned(),
        };
        let annotated = base.annotate_pin(&spec);
        for dy in -3_i32..=3 {
            for dx in -3_i32..=3 {
                let ux = u32::try_from(32 + dx).unwrap();
                let uy = u32::try_from(24 + dy).unwrap();
                assert_eq!(
                    annotated.pixel_rgba8(ux, uy),
                    base.pixel_rgba8(ux, uy),
                    "annotate_pin overwrote protected 3px inspection gap at ({ux}, {uy})"
                );
            }
        }
        // Crosshair arm at (32 + 6, 24) IS drawn:
        assert_eq!(annotated.pixel_rgba8(38, 24), Some([255, 92, 64, 255]));

        // Deterministic PKZIP bundle: invariant under input slice permutation and rejects unallowed paths!
        let clean_png = base.encode_png_rgba8().unwrap();
        let ann_png = annotated.encode_png_rgba8().unwrap();
        let comment = br#"{"id":"DBG-20261213-TEST"}"#;
        let z1 = encode_capture_bundle_zip(&[
            CaptureBundleEntry {
                filename: "frame_annotated.png",
                bytes: &ann_png,
            },
            CaptureBundleEntry {
                filename: "comment.json",
                bytes: comment,
            },
            CaptureBundleEntry {
                filename: "frame_clean.png",
                bytes: &clean_png,
            },
        ])
        .unwrap();
        let z2 = encode_capture_bundle_zip(&[
            CaptureBundleEntry {
                filename: "comment.json",
                bytes: comment,
            },
            CaptureBundleEntry {
                filename: "frame_clean.png",
                bytes: &clean_png,
            },
            CaptureBundleEntry {
                filename: "frame_annotated.png",
                bytes: &ann_png,
            },
        ])
        .unwrap();
        assert_eq!(z1.zip_bytes, z2.zip_bytes);
        assert_eq!(z1.sha256, z2.sha256);
        assert_eq!(
            z1.included_files,
            vec!["comment.json", "frame_clean.png", "frame_annotated.png"]
        );
        assert_eq!(&z1.zip_bytes[0..4], b"PK\x03\x04");
        assert_eq!(
            &z1.zip_bytes[z1.zip_bytes.len() - 22..z1.zip_bytes.len() - 18],
            b"PK\x05\x06"
        );
        assert!(
            encode_capture_bundle_zip(&[CaptureBundleEntry {
                filename: ".env",
                bytes: b"SECRET=1",
            }])
            .is_err()
        );
        assert!(
            encode_capture_bundle_zip(&[CaptureBundleEntry {
                filename: "../comment.json",
                bytes: comment,
            }])
            .is_err()
        );
    }
}
