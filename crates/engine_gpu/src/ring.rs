//! Aligned multi-frame dynamic staging ring buffer (`u64` pointer-width clean).
//!
//! Eliminates per-frame GPU buffer creation churn for uniforms, per-frame instance data,
//! and transient vertices/indices while strictly honoring `min_uniform_buffer_offset_alignment`
//! and `min_storage_buffer_offset_alignment`.

use bytemuck::Pod;
use serde::{Deserialize, Serialize};

use crate::device::GpuDevice;
use crate::error::GpuError;
use crate::handle::BufferHandle;
use crate::types::{BufferDesc, BufferUsage};

/// Descriptor for creating a [`DynamicBufferRing`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferRingDesc {
    /// Debug label attached to the underlying GPU buffer.
    pub label: String,
    /// Bytes reserved **per frame-in-flight** (`u64`). Total GPU buffer size is
    /// `bytes_per_frame * frames_in_flight`.
    pub bytes_per_frame: u64,
    /// Number of frame partitions cycled by [`DynamicBufferRing::begin_frame`] (default `2`).
    pub frames_in_flight: u32,
    /// Buffer usage flags (`COPY_DST` is always added automatically).
    pub usage: BufferUsage,
}

impl Default for BufferRingDesc {
    fn default() -> Self {
        Self {
            label: "engine_gpu_ring".to_owned(),
            bytes_per_frame: 64 * 1024,
            frames_in_flight: 2,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        }
    }
}

/// One aligned allocation carved out of a [`DynamicBufferRing`] for the current frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RingSlice {
    /// Underlying ring GPU buffer handle.
    pub buffer: BufferHandle,
    /// Aligned byte offset inside `buffer` (`u64`).
    pub offset: u64,
    /// Allocated payload size in bytes (`u64`, padded to 4-byte copy alignment).
    pub size_bytes: u64,
}

/// Fixed-width (`u32`/`u64`, zero `usize`) utilization snapshot for a [`DynamicBufferRing`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BufferRingStats {
    /// Debug label of the ring buffer.
    pub label: String,
    /// Aligned capacity reserved per frame-in-flight (`u64` bytes).
    pub bytes_per_frame: u64,
    /// Number of frame partitions cycled by [`DynamicBufferRing::begin_frame`].
    pub frames_in_flight: u32,
    /// Bytes allocated so far in the current frame partition.
    pub used_in_frame: u64,
    /// High-water mark of bytes allocated in any single frame partition since creation or [`DynamicBufferRing::reset_peak`].
    pub peak_used_in_frame: u64,
    /// Current-frame utilization in permille (`0..=1000`, ceiling-rounded).
    pub utilization_permille: u32,
    /// High-water utilization in permille (`0..=1000`, ceiling-rounded).
    pub peak_utilization_permille: u32,
}

#[inline]
fn permille_ceil_u64(used: u64, cap: u64) -> u32 {
    if cap == 0 || used == 0 {
        return 0;
    }
    if used >= cap {
        return 1_000;
    }
    let num = u128::from(used) * 1_000;
    let den = u128::from(cap);
    let q = num.div_ceil(den).min(1_000);
    u32::try_from(q).unwrap_or(1_000)
}

/// Pure fixed-width `u64` multi-frame ring-offset allocator (GPU-free, testable at `> 4 GiB`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RingAllocator {
    bytes_per_frame: u64,
    frames_in_flight: u32,
    alignment: u64,
    frame_slot: u32,
    cursor_in_frame: u64,
    peak_used_in_frame: u64,
}

impl RingAllocator {
    /// Creates a new ring allocator after validating non-zero partition size, frame count,
    /// power-of-two alignment, and total `u64` byte size without overflow.
    pub fn new(
        bytes_per_frame: u64,
        frames_in_flight: u32,
        alignment: u64,
    ) -> Result<Self, GpuError> {
        if bytes_per_frame == 0 {
            return Err(GpuError::InvalidDescriptor {
                field: "BufferRingDesc.bytes_per_frame",
                detail: "bytes_per_frame must be > 0".to_owned(),
            });
        }
        if frames_in_flight == 0 {
            return Err(GpuError::InvalidDescriptor {
                field: "BufferRingDesc.frames_in_flight",
                detail: "frames_in_flight must be >= 1".to_owned(),
            });
        }
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(GpuError::InvalidDescriptor {
                field: "alignment",
                detail: format!("ring alignment must be a power of two, got {alignment}"),
            });
        }
        let eff_alignment = alignment.max(wgpu::COPY_BUFFER_ALIGNMENT);
        let aligned_per_frame = align_up_u64(bytes_per_frame, eff_alignment)?;
        let _total = aligned_per_frame
            .checked_mul(u64::from(frames_in_flight))
            .ok_or(GpuError::ArithmeticOverflow {
                context: "RingAllocator::total_bytes",
            })?;
        Ok(Self {
            bytes_per_frame: aligned_per_frame,
            frames_in_flight,
            alignment: eff_alignment,
            frame_slot: 0,
            cursor_in_frame: 0,
            peak_used_in_frame: 0,
        })
    }

    /// Number of frame partitions in flight.
    #[must_use]
    pub const fn frames_in_flight(&self) -> u32 {
        self.frames_in_flight
    }

    /// High-water mark of bytes consumed in any single frame partition.
    #[must_use]
    pub const fn peak_used_in_frame(&self) -> u64 {
        self.peak_used_in_frame
    }

    /// Resets [`Self::peak_used_in_frame`] back to [`Self::used_in_frame`].
    pub const fn reset_peak(&mut self) {
        self.peak_used_in_frame = self.cursor_in_frame;
    }

    /// Total byte capacity across all in-flight frame partitions (`u64`).
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.bytes_per_frame * (self.frames_in_flight as u64)
    }

    /// Partition size per frame in bytes (`u64`).
    #[must_use]
    pub const fn bytes_per_frame(&self) -> u64 {
        self.bytes_per_frame
    }

    /// Bytes consumed so far in the current frame partition.
    #[must_use]
    pub const fn used_in_frame(&self) -> u64 {
        self.cursor_in_frame
    }

    /// Active frame partition index (`0..frames_in_flight`).
    #[must_use]
    pub const fn active_frame_slot(&self) -> u32 {
        self.frame_slot
    }

    /// Advances to the next frame partition and resets the per-frame bump cursor to `0`.
    pub fn begin_frame(&mut self) {
        self.frame_slot = (self.frame_slot + 1) % self.frames_in_flight;
        self.cursor_in_frame = 0;
    }

    /// Allocates an aligned range `(global_offset, padded_len)` inside the current frame partition.
    pub fn allocate(&mut self, label: &str, len_bytes: u64) -> Result<(u64, u64), GpuError> {
        if len_bytes == 0 {
            return Err(GpuError::InvalidDescriptor {
                field: "len_bytes",
                detail: format!("ring allocation in `{label}` must be > 0 bytes"),
            });
        }
        let copy_len = align_up_u64(len_bytes, wgpu::COPY_BUFFER_ALIGNMENT)?;
        let aligned_cursor = align_up_u64(self.cursor_in_frame, self.alignment)?;
        let next_cursor =
            aligned_cursor
                .checked_add(copy_len)
                .ok_or(GpuError::ArithmeticOverflow {
                    context: "RingAllocator::allocate::next_cursor",
                })?;
        if next_cursor > self.bytes_per_frame {
            return Err(GpuError::SizeOutOfBounds {
                label: label.to_owned(),
                requested: next_cursor,
                limit: self.bytes_per_frame,
            });
        }
        let frame_base = u64::from(self.frame_slot)
            .checked_mul(self.bytes_per_frame)
            .ok_or(GpuError::ArithmeticOverflow {
                context: "RingAllocator::allocate::frame_base",
            })?;
        let global_offset =
            frame_base
                .checked_add(aligned_cursor)
                .ok_or(GpuError::ArithmeticOverflow {
                    context: "RingAllocator::allocate::global_offset",
                })?;
        self.cursor_in_frame = next_cursor;
        if next_cursor > self.peak_used_in_frame {
            self.peak_used_in_frame = next_cursor;
        }
        Ok((global_offset, copy_len))
    }

    const fn rollback_cursor(&mut self, prev_cursor: u64, prev_peak: u64) {
        self.cursor_in_frame = prev_cursor;
        self.peak_used_in_frame = prev_peak;
    }
}

/// GPU-backed multi-frame dynamic bump ring built entirely on [`GpuDevice`] handles.
#[derive(Debug)]
pub struct DynamicBufferRing {
    label: String,
    buffer: BufferHandle,
    allocator: RingAllocator,
}

impl DynamicBufferRing {
    /// Creates a multi-frame dynamic ring sized and aligned against `gpu.capabilities()`.
    pub fn new(gpu: &mut GpuDevice, desc: &BufferRingDesc) -> Result<Self, GpuError> {
        let caps = gpu.capabilities();
        let mut align = wgpu::COPY_BUFFER_ALIGNMENT;
        if desc.usage.contains(BufferUsage::UNIFORM) {
            align = align.max(u64::from(caps.min_uniform_buffer_offset_alignment));
        }
        if desc.usage.contains(BufferUsage::STORAGE) {
            align = align.max(u64::from(caps.min_storage_buffer_offset_alignment));
        }

        let allocator = RingAllocator::new(desc.bytes_per_frame, desc.frames_in_flight, align)?;
        let buffer = gpu.create_buffer(&BufferDesc {
            label: desc.label.clone(),
            size_bytes: allocator.total_bytes(),
            usage: desc.usage | BufferUsage::COPY_DST,
        })?;
        Ok(Self {
            label: desc.label.clone(),
            buffer,
            allocator,
        })
    }

    /// Underlying GPU buffer handle.
    #[must_use]
    pub const fn buffer(&self) -> BufferHandle {
        self.buffer
    }

    /// Bytes consumed so far in the current frame partition.
    #[must_use]
    pub const fn used_in_frame(&self) -> u64 {
        self.allocator.used_in_frame()
    }

    /// Capacity of one frame partition in bytes (`u64`).
    #[must_use]
    pub const fn bytes_per_frame(&self) -> u64 {
        self.allocator.bytes_per_frame()
    }

    /// High-water mark of bytes consumed in any single frame partition.
    #[must_use]
    pub const fn peak_used_in_frame(&self) -> u64 {
        self.allocator.peak_used_in_frame()
    }

    /// Resets the single-frame byte high-water mark to [`Self::used_in_frame`].
    pub const fn reset_peak(&mut self) {
        self.allocator.reset_peak();
    }

    /// Captures a fixed-width [`BufferRingStats`] telemetry snapshot.
    #[must_use]
    pub fn stats(&self) -> BufferRingStats {
        let cap = self.allocator.bytes_per_frame();
        let used = self.allocator.used_in_frame();
        let peak = self.allocator.peak_used_in_frame();
        BufferRingStats {
            label: self.label.clone(),
            bytes_per_frame: cap,
            frames_in_flight: self.allocator.frames_in_flight(),
            used_in_frame: used,
            peak_used_in_frame: peak,
            utilization_permille: permille_ceil_u64(used, cap),
            peak_utilization_permille: permille_ceil_u64(peak, cap),
        }
    }

    /// Advances to the next in-flight frame partition.
    pub fn begin_frame(&mut self) {
        self.allocator.begin_frame();
    }

    /// Uploads raw bytes into an aligned slice of the current frame partition (zero-padding
    /// up to 4-byte copy alignment if needed).
    pub fn write_bytes(
        &mut self,
        gpu: &mut GpuDevice,
        bytes: &[u8],
    ) -> Result<RingSlice, GpuError> {
        let len_u64 = u64::try_from(bytes.len()).map_err(|_| GpuError::ArithmeticOverflow {
            context: "DynamicBufferRing::write_bytes::len_u64",
        })?;
        let prev_cursor = self.allocator.used_in_frame();
        let prev_peak = self.allocator.peak_used_in_frame();
        let (offset, padded_len) = self.allocator.allocate(&self.label, len_u64)?;
        let write_res = if padded_len == len_u64 {
            gpu.write_buffer_transient(self.buffer, offset, bytes)
        } else {
            match usize::try_from(padded_len) {
                Ok(padded_usize) => {
                    let mut tmp = vec![0u8; padded_usize];
                    tmp[..bytes.len()].copy_from_slice(bytes);
                    gpu.write_buffer_transient(self.buffer, offset, &tmp)
                }
                Err(_) => Err(GpuError::ArithmeticOverflow {
                    context: "DynamicBufferRing::write_bytes::padded_usize",
                }),
            }
        };
        if let Err(err) = write_res {
            self.allocator.rollback_cursor(prev_cursor, prev_peak);
            return Err(err);
        }
        Ok(RingSlice {
            buffer: self.buffer,
            offset,
            size_bytes: padded_len,
        })
    }

    /// Uploads a single `Pod` value into an aligned slice of the current frame partition.
    pub fn write_pod<T: Pod>(
        &mut self,
        gpu: &mut GpuDevice,
        value: &T,
    ) -> Result<RingSlice, GpuError> {
        self.write_bytes(gpu, bytemuck::bytes_of(value))
    }

    /// Uploads a slice of `Pod` elements into an aligned slice of the current frame partition.
    pub fn write_slice<T: Pod>(
        &mut self,
        gpu: &mut GpuDevice,
        values: &[T],
    ) -> Result<RingSlice, GpuError> {
        self.write_bytes(gpu, bytemuck::cast_slice(values))
    }

    /// Destroys the underlying GPU buffer.
    pub fn destroy(self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        gpu.destroy_buffer(self.buffer)
    }
}

fn align_up_u64(value: u64, align: u64) -> Result<u64, GpuError> {
    let rem = value % align;
    if rem == 0 {
        Ok(value)
    } else {
        value
            .checked_add(align - rem)
            .ok_or(GpuError::ArithmeticOverflow {
                context: "align_up_u64",
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_allocator_respects_uniform_alignment_and_cycles_frame_partitions() {
        let mut ring = RingAllocator::new(1024, 2, 256).unwrap();
        assert_eq!(ring.total_bytes(), 2048);

        let (off0, len0) = ring.allocate("ubo", 16).unwrap();
        assert_eq!((off0, len0), (0, 16));
        let (off1, len1) = ring.allocate("ubo", 32).unwrap();
        assert_eq!((off1, len1), (256, 32));
        let (off2, len2) = ring.allocate("ubo", 200).unwrap();
        assert_eq!((off2, len2), (512, 200));

        // Frame 0 only has 256 bytes left (768..1024); requesting 300 must fail cleanly!
        let err = ring.allocate("ubo", 300).unwrap_err();
        assert!(matches!(err, GpuError::SizeOutOfBounds { .. }));

        // Advancing to frame 1 starts cleanly at offset 1024.
        ring.begin_frame();
        assert_eq!(ring.active_frame_slot(), 1);
        let (f1_off, _) = ring.allocate("ubo", 64).unwrap();
        assert_eq!(f1_off, 1024);

        // Advancing again wraps back to partition 0.
        ring.begin_frame();
        assert_eq!(ring.active_frame_slot(), 0);
        let (f2_off, _) = ring.allocate("ubo", 64).unwrap();
        assert_eq!(f2_off, 0);
    }

    #[test]
    fn ring_allocator_handles_synthetic_offsets_beyond_4gib_in_u64() {
        let three_gib = 3u64 * 1024 * 1024 * 1024;
        let mut ring = RingAllocator::new(three_gib, 2, 256).unwrap();
        assert_eq!(ring.total_bytes(), 6u64 * 1024 * 1024 * 1024);

        ring.begin_frame();
        let (off, len) = ring.allocate("large_frame1", 1024).unwrap();
        assert_eq!(off, three_gib);
        assert_eq!(len, 1024);
        assert!(off > u64::from(u32::MAX) - three_gib);

        // Overflowing total_bytes is rejected cleanly.
        let overflow = RingAllocator::new(u64::MAX / 2, 4, 256).unwrap_err();
        assert!(matches!(overflow, GpuError::ArithmeticOverflow { .. }));
    }
}
