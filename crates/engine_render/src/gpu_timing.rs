//! Optional asynchronous GPU frame timer. One pending readback bounds memory and never stalls a frame.
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};
const BYTES: u64 = 16;
const WINDOW: usize = 60;

/// A World2d GPU measurement, paired with the app clock when available.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuFrameSample {
    /// Timestamp interval in the main command encoder.
    pub duration_ns: u64,
    /// App frame (`Time::frame_count`) at submission, including ticks without a surface.
    pub submitted_frame: Option<u64>,
    /// App frames until a later poll first saw the readback. This is observation
    /// delay, independent of the measured GPU duration.
    pub readback_gap_frames: Option<u64>,
}

/// The last 60 completed GPU durations. A reset also drops the readback that is still in flight,
/// so a capture that skips warm-up frames never sees a sample encoded before the reset.
#[derive(Default)]
struct SampleWindow {
    samples: std::collections::VecDeque<GpuFrameSample>,
    discard_in_flight: bool,
}
impl SampleWindow {
    fn push(&mut self, ns: u64, submitted_frame: Option<u64>, observed_frame: Option<u64>) {
        if std::mem::take(&mut self.discard_in_flight) {
            return;
        }
        if self.samples.len() == WINDOW {
            self.samples.pop_front();
        }
        self.samples.push_back(GpuFrameSample {
            duration_ns: ns,
            submitted_frame,
            readback_gap_frames: observed_frame
                .zip(submitted_frame)
                .and_then(|(end, start)| end.checked_sub(start)),
        });
    }
    fn reset(&mut self, in_flight: bool) {
        self.samples.clear();
        self.discard_in_flight = in_flight;
    }
    fn latest(&self) -> Option<u64> {
        self.samples.back().map(|sample| sample.duration_ns)
    }
    fn p95(&self) -> Option<(usize, u64)> {
        let mut samples: Vec<u64> = self
            .samples
            .iter()
            .map(|sample| sample.duration_ns)
            .collect();
        samples.sort_unstable();
        let rank = (samples.len() * 95).div_ceil(100).checked_sub(1)?;
        Some((samples.len(), samples[rank]))
    }
}

pub(crate) struct FrameTimer {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    completion: Arc<AtomicU8>,
    pending: bool,
    submitted_frame: Option<u64>,
    samples: SampleWindow,
}
impl FrameTimer {
    pub(crate) fn new(device: &wgpu::Device) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("World2d frame timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        let buffer = |label, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: BYTES,
                usage,
                mapped_at_creation: false,
            })
        };
        Some(Self {
            queries,
            resolve: buffer(
                "timestamp resolve",
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            ),
            read: buffer(
                "timestamp readback",
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            ),
            completion: Default::default(),
            pending: false,
            submitted_frame: None,
            samples: Default::default(),
        })
    }
    pub(crate) fn latest_ns(&self) -> Option<u64> {
        self.samples.latest()
    }
    pub(crate) fn p95_ns(&self) -> Option<(usize, u64)> {
        self.samples.p95()
    }
    pub(crate) fn completed(&self) -> impl Iterator<Item = &GpuFrameSample> {
        self.samples.samples.iter()
    }
    /// Start a new measurement window with the next submission.
    pub(crate) fn reset_window(&mut self) {
        self.samples.reset(self.pending);
    }
    pub(crate) fn begin(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        app_frame: Option<u64>,
    ) -> bool {
        if self.pending {
            #[cfg(not(target_family = "wasm"))]
            let _ = device.poll(wgpu::PollType::Poll);
            #[cfg(target_family = "wasm")]
            let _ = device;
            match self.completion.swap(0, Ordering::AcqRel) {
                0 => return false,
                1 => {
                    if let Ok(bytes) = self.read.get_mapped_range(..) {
                        let start = u64::from_ne_bytes(bytes[0..8].try_into().unwrap());
                        let end = u64::from_ne_bytes(bytes[8..16].try_into().unwrap());
                        if let Some(delta) = end.checked_sub(start) {
                            let ns = (delta as f64 * f64::from(queue.get_timestamp_period()))
                                .round() as u64;
                            self.samples.push(ns, self.submitted_frame, app_frame);
                        }
                    }
                    self.read.unmap();
                }
                _ => {
                    self.samples.reset(false);
                }
            }
            self.pending = false;
        }
        self.mark(encoder, 0);
        true
    }
    fn mark(&self, encoder: &mut wgpu::CommandEncoder, index: u32) {
        // Pass timestamp writes are the portable WebGPU API. The markers surround all work
        // encoded into the main World2d command buffer, including composition and UI.
        let _marker = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("World2d timestamp marker"),
            timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                query_set: &self.queries,
                beginning_of_pass_write_index: Some(index),
                end_of_pass_write_index: None,
            }),
        });
    }
    pub(crate) fn end(&self, encoder: &mut wgpu::CommandEncoder) {
        self.mark(encoder, 1);
        encoder.resolve_query_set(&self.queries, 0..2, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.read, 0, BYTES);
    }
    pub(crate) fn submitted(&mut self, app_frame: Option<u64>) {
        self.pending = true;
        self.submitted_frame = app_frame;
        let flag = self.completion.clone();
        self.read.map_async(wgpu::MapMode::Read, .., move |r| {
            flag.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::SampleWindow;

    #[test]
    fn window_keeps_the_last_sixty_samples() {
        let mut window = SampleWindow::default();
        for ns in 1..=70 {
            window.push(ns, Some(ns * 3), Some(ns * 3 + 2));
        }
        assert_eq!(window.latest(), Some(70));
        assert_eq!(window.p95(), Some((60, 67)));
        assert_eq!(window.samples.front().unwrap().submitted_frame, Some(33));
        assert_eq!(window.samples.back().unwrap().submitted_frame, Some(210));
    }

    #[test]
    fn percentile_does_not_reorder_completed_frames() {
        let mut window = SampleWindow::default();
        let first = u64::from(u32::MAX);
        window.push(100, Some(first), Some(first + 3));
        for n in 1..19 {
            window.push(n, Some(first + n + 2), Some(first + n + 3));
        }
        assert_eq!(window.p95(), Some((19, 100)));
        window.push(20, None, None);
        assert_eq!(window.p95(), Some((20, 20)));
        assert_eq!(window.samples[0].duration_ns, 100);
        assert_eq!(window.samples[0].readback_gap_frames, Some(3));
        assert_eq!(window.samples[1].submitted_frame, Some(first + 3));
        assert_eq!(window.samples[1].readback_gap_frames, Some(1));
        assert_eq!(window.samples[19].readback_gap_frames, None);
        assert_eq!(window.latest(), Some(20));
    }

    #[test]
    fn reset_drops_warm_up_and_the_in_flight_sample() {
        let mut window = SampleWindow::default();
        window.push(90_000_000, Some(61), Some(64));
        window.reset(true);
        window.push(80_000_000, Some(64), Some(67)); // encoded before the reset
        assert_eq!(window.p95(), None);
        window.push(10_000_000, Some(67), Some(71));
        assert_eq!(window.p95(), Some((1, 10_000_000)));
        assert_eq!(window.samples[0].submitted_frame, Some(67));
        assert_eq!(window.samples[0].readback_gap_frames, Some(4));
    }

    #[test]
    fn reset_without_a_pending_readback_keeps_the_next_sample() {
        let mut window = SampleWindow::default();
        window.push(5, None, None);
        window.reset(false);
        window.push(7, None, None);
        assert_eq!(window.latest(), Some(7));
    }
}
