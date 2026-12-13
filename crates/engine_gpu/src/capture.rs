//! Unified canonical `RGBA8` image container, zero-dependency lossless PNG & FIPS 180-4 SHA-256
//! encoders, and non-blocking multi-slot `MAP_READ` [`CaptureRing`] (`ADR-0011` §3.4 `S1`–`S2`,
//! `AGENTS.md` Hard Rule #4 Read Parity; `#![forbid(unsafe_code)]`, pointer-width clean).

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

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

    /// Destroys all lazy GPU staging buffers owned by this ring and resets every slot to `Free`.
    pub fn destroy(&mut self, _gpu: &mut GpuDevice) {
        for slot in &mut self.slots {
            slot.reset_buffer();
        }
        self.next_cursor = 0;
    }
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
}
