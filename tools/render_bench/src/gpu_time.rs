//! GPU time from timestamp markers the harness owns, independent of the renderer.
//!
//! The renderer is not changed: before each frame the harness submits an empty compute pass
//! that writes a begin timestamp, and after it one that writes an end timestamp. The span
//! between them is read once, after the last frame, so reading never stalls a frame. What the
//! span means is in [`crate::report::GpuTimeReport`].

/// Most frames one run can time: two queries a frame, and wgpu's 4,096-query limit per set.
pub const MAX_TIMED_FRAMES: u32 = 2048;

/// The query set, its resolve buffer and its readback buffer, for `frames` frames.
pub struct Markers {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    frames: u32,
}

impl Markers {
    /// Markers for `frames` frames, or why there can be none on `device`.
    ///
    /// # Errors
    /// The reason, worded for the report: the device lacks `TIMESTAMP_QUERY`, or too many
    /// frames were asked for.
    pub fn new(device: &wgpu::Device, frames: u32) -> Result<Self, String> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return Err(
                "the device has no timestamp queries (TIMESTAMP_QUERY not granted on this backend or adapter)"
                    .to_owned(),
            );
        }
        if frames == 0 || frames > MAX_TIMED_FRAMES {
            return Err(format!(
                "GPU time covers 1 to {MAX_TIMED_FRAMES} frames; asked for {frames}"
            ));
        }
        let count = frames * 2;
        let bytes = u64::from(count) * 8;
        let buffer = |label, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        Ok(Self {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("render_bench frame markers"),
                ty: wgpu::QueryType::Timestamp,
                count,
            }),
            resolve: buffer(
                "render_bench timestamp resolve",
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            ),
            read: buffer(
                "render_bench timestamp readback",
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            ),
            frames,
        })
    }

    fn mark(&self, device: &wgpu::Device, queue: &wgpu::Queue, index: u32, begin: bool) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("render_bench marker"),
        });
        {
            let _pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("render_bench marker"),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: &self.queries,
                    beginning_of_pass_write_index: begin.then_some(index),
                    end_of_pass_write_index: (!begin).then_some(index),
                }),
            });
        }
        queue.submit([encoder.finish()]);
    }

    /// Submits frame `frame`'s begin marker. Call just before the frame.
    pub fn begin(&self, device: &wgpu::Device, queue: &wgpu::Queue, frame: u32) {
        self.mark(device, queue, frame * 2, true);
    }

    /// Submits frame `frame`'s end marker. Call just after the frame.
    pub fn end(&self, device: &wgpu::Device, queue: &wgpu::Queue, frame: u32) {
        self.mark(device, queue, frame * 2 + 1, false);
    }

    /// Reads every frame's span back, in nanoseconds, after all frames were submitted. A frame
    /// whose end came before its begin is `None`.
    ///
    /// # Errors
    /// When the readback cannot be mapped.
    pub fn read(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<Option<u64>>, String> {
        let count = self.frames * 2;
        let bytes = u64::from(count) * 8;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("render_bench timestamp resolve"),
        });
        encoder.resolve_query_set(&self.queries, 0..count, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.read, 0, bytes);
        queue.submit([encoder.finish()]);
        let (sender, receiver) = std::sync::mpsc::channel();
        self.read.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = sender.send(r);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("timestamp readback poll: {e}"))?;
        receiver
            .recv()
            .map_err(|e| format!("timestamp readback: {e}"))?
            .map_err(|e| format!("timestamp readback map: {e}"))?;
        let period = f64::from(queue.get_timestamp_period());
        let spans = {
            let data = self
                .read
                .get_mapped_range(..)
                .map_err(|e| format!("timestamp readback range: {e}"))?;
            data.as_chunks::<16>()
                .0
                .iter()
                .map(|pair| {
                    let (begin, end) = pair.split_at(8);
                    let word = |half: &[u8]| {
                        let mut b = [0u8; 8];
                        b.copy_from_slice(half);
                        u64::from_le_bytes(b)
                    };
                    word(end)
                        .checked_sub(word(begin))
                        .map(|ticks| ticks_to_ns(ticks, period))
                })
                .collect()
        };
        self.read.unmap();
        Ok(spans)
    }
}

/// `ticks` of `period` nanoseconds each, rounded to whole nanoseconds and saturated to `u64`.
#[must_use]
pub fn ticks_to_ns(ticks: u64, period: f64) -> u64 {
    // A GPU frame is far below 2^53 ticks, where f64 holds every integer exactly.
    #[allow(clippy::cast_precision_loss)]
    let ns = (ticks as f64 * period).round();
    if ns.is_nan() || ns <= 0.0 {
        0
    } else if ns >= 18_446_744_073_709_551_615.0 {
        u64::MAX
    } else {
        // In range and whole: exact.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let whole = ns as u64;
        whole
    }
}

#[cfg(test)]
mod tests {
    use super::ticks_to_ns;

    #[test]
    fn tick_spans_convert_past_32_bits_and_saturate() {
        assert_eq!(ticks_to_ns(0, 1.0), 0);
        // Past 2^32 ticks and nanoseconds: exact, never wrapped.
        assert_eq!(ticks_to_ns(5_000_000_000, 1.0), 5_000_000_000);
        assert_eq!(ticks_to_ns(1 << 40, 0.5), 1 << 39);
        // A period like 1/1.024 GHz rounds to whole nanoseconds.
        assert_eq!(ticks_to_ns(1024, 0.976_562_5), 1000);
        assert_eq!(ticks_to_ns(u64::MAX, 2.0), u64::MAX);
        assert_eq!(ticks_to_ns(10, f64::NAN), 0);
    }
}
