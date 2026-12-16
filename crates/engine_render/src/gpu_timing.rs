//! Optional asynchronous GPU frame timer. One pending readback bounds memory and never stalls a frame.
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};

use crate::RenderPhase;

/// Phases in a measured frame, in [`RenderPhase::ORDERED`] order.
pub const GPU_PHASES: usize = RenderPhase::ORDERED.len();
/// One timestamp before each phase and one after the last.
const MARKS: u32 = 13;
const BYTES: u64 = 8 * MARKS as u64;
const WINDOW: usize = 60;
const _: () = assert!(MARKS as usize == GPU_PHASES + 1);

/// A World2d GPU measurement, paired with the app clock when available.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuFrameSample {
    /// Timestamp interval in the main command encoder.
    pub duration_ns: u64,
    /// The same interval split at a timestamp written before each phase. Index `i` is
    /// [`RenderPhase::ORDERED`]`[i]`, and the entries sum to `duration_ns`. Each entry is the
    /// time between two markers, not the phase's own GPU work: a GPU that overlaps passes
    /// can count one phase's work in a neighbour. `None` when the timestamps were not in order.
    pub phase_ns: Option<[u64; GPU_PHASES]>,
    /// App frame (`Time::frame_count`) at submission, including ticks without a surface.
    pub submitted_frame: Option<u64>,
    /// App frames until a later poll first saw the readback. This is observation
    /// delay, independent of the measured GPU duration.
    pub readback_gap_frames: Option<u64>,
}

type Measurement = (u64, Option<[u64; GPU_PHASES]>);

#[derive(Clone, Copy, Debug)]
enum ReadbackLoss {
    Mapping,
    Range,
    Reversed,
    Conversion,
}

/// Failed GPU readbacks observed since the last explicit timing reset.
/// These counts survive eviction of old successful samples from the 60-frame window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuReadbackLosses {
    /// The asynchronous map request failed.
    pub mapping_failed: u64,
    /// The mapped range was unavailable or did not contain exactly one set of markers.
    pub range_unavailable: u64,
    /// The final timestamp preceded the first.
    pub reversed_timestamps: u64,
    /// The timestamp period or converted duration was unusable.
    pub invalid_conversion: u64,
}

impl GpuReadbackLosses {
    fn record(&mut self, loss: ReadbackLoss) {
        let count = match loss {
            ReadbackLoss::Mapping => &mut self.mapping_failed,
            ReadbackLoss::Range => &mut self.range_unavailable,
            ReadbackLoss::Reversed => &mut self.reversed_timestamps,
            ReadbackLoss::Conversion => &mut self.invalid_conversion,
        };
        *count = count.saturating_add(1);
    }
}

/// The last 60 completed GPU durations. A reset also drops the readback that is still in flight,
/// so a capture that skips warm-up frames never sees a sample encoded before the reset.
#[derive(Default)]
struct SampleWindow {
    samples: std::collections::VecDeque<GpuFrameSample>,
    losses: GpuReadbackLosses,
    discard_in_flight: bool,
}
impl SampleWindow {
    fn finish(
        &mut self,
        result: Result<Measurement, ReadbackLoss>,
        submitted_frame: Option<u64>,
        observed_frame: Option<u64>,
    ) {
        // A reset excludes the pending measurement. Every terminal outcome retires it,
        // including errors, which we count at observation time even across a reset.
        let discard = std::mem::take(&mut self.discard_in_flight);
        let (ns, phase_ns) = match result {
            Err(loss) => {
                self.losses.record(loss);
                return;
            }
            Ok(_) if discard => return,
            Ok(measurement) => measurement,
        };
        if self.samples.len() == WINDOW {
            self.samples.pop_front();
        }
        self.samples.push_back(GpuFrameSample {
            duration_ns: ns,
            phase_ns,
            submitted_frame,
            readback_gap_frames: observed_frame
                .zip(submitted_frame)
                .and_then(|(end, start)| end.checked_sub(start)),
        });
    }
    #[cfg(test)]
    fn push(
        &mut self,
        ns: u64,
        phase_ns: Option<[u64; GPU_PHASES]>,
        submitted_frame: Option<u64>,
        observed_frame: Option<u64>,
    ) {
        self.finish(Ok((ns, phase_ns)), submitted_frame, observed_frame);
    }
    fn reset(&mut self, in_flight: bool) {
        self.samples.clear();
        self.losses = GpuReadbackLosses::default();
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
            count: MARKS,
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
    pub(crate) fn losses(&self) -> GpuReadbackLosses {
        self.samples.losses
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
            let result = match self.completion.swap(0, Ordering::AcqRel) {
                0 => return false,
                1 => {
                    let result = self
                        .read
                        .get_mapped_range(..)
                        .map_err(|_| ReadbackLoss::Range)
                        .and_then(|bytes| decode(&bytes, queue.get_timestamp_period()));
                    self.read.unmap();
                    result
                }
                _ => Err(ReadbackLoss::Mapping),
            };
            self.samples.finish(result, self.submitted_frame, app_frame);
            self.pending = false;
        }
        self.mark(encoder, 0);
        true
    }
    /// Writes the timestamp that starts `phase`. The first phase starts at [`Self::begin`].
    pub(crate) fn phase(&self, encoder: &mut wgpu::CommandEncoder, phase: RenderPhase) {
        let index = RenderPhase::ORDERED
            .iter()
            .position(|p| *p == phase)
            .expect("every phase is in ORDERED");
        if index > 0 {
            // ORDERED has 12 entries, so the index fits u32.
            self.mark(encoder, u32::try_from(index).expect("phase index fits u32"));
        }
    }
    fn mark(&self, encoder: &mut wgpu::CommandEncoder, index: u32) {
        // Pass timestamp writes are the portable WebGPU API. The markers surround all work
        // encoded into the main World2d command buffer, including composition and UI, and
        // split it at each phase. Markers are recorded only in measured profiling frames.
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
        self.mark(encoder, MARKS - 1);
        encoder.resolve_query_set(&self.queries, 0..MARKS, &self.resolve, 0);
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

fn decode(bytes: &[u8], period_ns: f32) -> Result<Measurement, ReadbackLoss> {
    if u64::try_from(bytes.len()) != Ok(BYTES) {
        return Err(ReadbackLoss::Range);
    }
    let mut ticks = [0u64; MARKS as usize];
    for (tick, raw) in ticks.iter_mut().zip(bytes.as_chunks::<8>().0) {
        *tick = u64::from_ne_bytes(*raw);
    }
    durations(&ticks, period_ns).ok_or(if ticks[GPU_PHASES] < ticks[0] {
        ReadbackLoss::Reversed
    } else {
        ReadbackLoss::Conversion
    })
}

/// Scale offsets from the first marker so the rounded phases sum to the rounded frame.
/// A reversed interior marker spoils only the split. Invalid endpoints or scale lose the frame.
fn durations(ticks: &[u64; MARKS as usize], period_ns: f32) -> Option<Measurement> {
    // Reject implausible clock units even for a zero delta. Below 2^-64 ns an entire
    // u64 clock span cannot cover 1 ns. A tick above a second cannot time frames.
    const MIN_NS: f32 = f32::from_bits((127 - 64) << 23);
    const MAX_NS: f32 = 1_000_000_000.0;
    if !(MIN_NS..=MAX_NS).contains(&period_ns) {
        return None;
    }

    // A positive normal f32 is a 24-bit significand times 2^(exponent - 127 - 23).
    // Keep the product exact even above 2^53 ticks, then round half up once.
    let bits = period_ns.to_bits();
    let exponent = bits >> 23;
    let significand = u128::from((bits & 0x007f_ffff) | 0x0080_0000);
    let to_ns = |delta: u64| {
        let product = u128::from(delta) * significand;
        // The period bounds give exponents 63..=156. The product is below 2^88,
        // so both the rounding addition and a left shift of at most 6 fit u128.
        let rounded = if exponent < 150 {
            let shift = 150 - exponent;
            (product + (1 << (shift - 1))) >> shift
        } else {
            product << (exponent - 150)
        };
        u64::try_from(rounded).ok()
    };
    let start = ticks[0];
    let total = to_ns(ticks[GPU_PHASES].checked_sub(start)?)?;
    // Check the whole split before scaling any interior offset. An outlier beyond
    // the end could otherwise overflow conversion and lose a valid frame duration.
    if !ticks.is_sorted() {
        return Some((total, None));
    }
    let mut phases = [0u64; GPU_PHASES];
    let mut previous = 0;
    for (phase, &tick) in phases.iter_mut().zip(&ticks[1..]) {
        let at = to_ns(tick.checked_sub(start)?)?;
        *phase = at.checked_sub(previous)?;
        previous = at;
    }
    Some((total, Some(phases)))
}

#[cfg(test)]
mod tests {
    use super::{GPU_PHASES, MARKS, SampleWindow, durations};
    use super::{ReadbackLoss, decode};

    #[test]
    fn reset_consumes_a_reversed_readback_before_the_next_good_frame() {
        let mut window = SampleWindow::default();
        window.reset(true);
        let mut ticks = [12u64; MARKS as usize];
        ticks[GPU_PHASES] = 11;
        let result = decode(bytemuck::cast_slice(&ticks), 1.0);
        assert!(matches!(result, Err(ReadbackLoss::Reversed)));
        window.finish(result, Some(65), Some(67));
        window.finish(Ok((7, None)), Some(67), Some(69));
        assert_eq!(window.p95(), Some((1, 7)));
        assert_eq!(window.losses.reversed_timestamps, 1);
    }

    #[test]
    fn failed_mapping_keeps_earlier_samples() {
        let mut window = SampleWindow::default();
        window.push(9, None, None, None);
        window.finish(Err(ReadbackLoss::Mapping), None, None);
        assert_eq!(window.latest(), Some(9));
        assert_eq!(window.losses.mapping_failed, 1);
    }

    #[test]
    fn every_failed_completion_consumes_exactly_one_pending_reset() {
        for loss in [
            ReadbackLoss::Mapping,
            ReadbackLoss::Range,
            ReadbackLoss::Reversed,
            ReadbackLoss::Conversion,
        ] {
            let mut window = SampleWindow::default();
            window.reset(true);
            window.reset(true);
            window.finish(Err(loss), Some(65), Some(67));
            window.push(17, None, Some(67), Some(70));
            assert_eq!(window.p95(), Some((1, 17)));
            assert_eq!(window.samples[0].readback_gap_frames, Some(3));
        }
    }

    #[test]
    fn losses_follow_the_reset_not_the_sixty_sample_eviction() {
        let mut window = SampleWindow::default();
        let bytes = [0; 8 * MARKS as usize];
        window.finish(Err(ReadbackLoss::Mapping), None, None);
        for _ in 0..2 {
            window.finish(decode(&[], 1.0), None, None);
        }
        for _ in 0..3 {
            window.finish(decode(&bytes, f32::NAN), None, None);
        }
        for n in 1..=75 {
            window.push(n, None, None, None);
        }
        assert_eq!(window.p95(), Some((60, 72)));
        assert_eq!(
            window.losses,
            super::GpuReadbackLosses {
                mapping_failed: 1,
                range_unavailable: 2,
                reversed_timestamps: 0,
                invalid_conversion: 3,
            }
        );
        window.reset(false);
        assert_eq!(window.losses, Default::default());
    }

    #[test]
    fn malformed_timestamp_ranges_are_rejected() {
        assert!(matches!(decode(&[0; 7], 1.0), Err(ReadbackLoss::Range)));
        assert!(matches!(
            decode(&[0; 8 * MARKS as usize + 1], 1.0),
            Err(ReadbackLoss::Range)
        ));
    }

    #[test]
    fn invalid_periods_and_overflow_are_unusable() {
        let mut ticks = [0u64; MARKS as usize];
        for period in [
            0.0,
            -1.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN_POSITIVE,
            1_000_000_000.0f32.next_up(),
        ] {
            assert_eq!(durations(&ticks, period), None);
        }
        ticks[GPU_PHASES] = u64::MAX;
        assert_eq!(durations(&ticks, 2.0), None);
        assert_eq!(durations(&ticks, 1.0f32.next_up()), None);
    }

    #[test]
    fn large_offsets_round_once_without_losing_ticks_or_saturating() {
        let mut ticks = [0; MARKS as usize];
        for (delta, period, ns) in [
            ((1 << 53) + 1, 1.0, (1 << 53) + 1),
            (u64::MAX, 1.0, u64::MAX),
            (u64::MAX, 0.5, 1 << 63),
            (u64::MAX, f32::from_bits(63 << 23), 1),
            (3, 1_000_000_000.0, 3_000_000_000),
        ] {
            ticks[GPU_PHASES] = delta;
            let (total, phases) = durations(&ticks, period).unwrap();
            assert_eq!(total, ns);
            assert_eq!(phases.unwrap().iter().sum::<u64>(), ns);
        }
        let mut near_wrap = [u64::MAX - 3; MARKS as usize];
        near_wrap[GPU_PHASES] = u64::MAX;
        assert_eq!(durations(&near_wrap, 0.5).unwrap().0, 2);
    }

    #[test]
    fn rounding_does_not_hide_a_reversed_interior_marker() {
        let mut ticks = [100; MARKS as usize];
        ticks[1] = 102;
        ticks[GPU_PHASES] = 103;
        assert_eq!(durations(&ticks, 0.125), Some((0, None)));
        ticks[1] = u64::MAX;
        assert_eq!(durations(&ticks, 2.0), Some((6, None)));
    }

    #[test]
    fn phases_split_the_frame_and_sum_to_it() {
        let mut ticks = [0u64; MARKS as usize];
        for (i, tick) in ticks.iter_mut().enumerate() {
            *tick = u64::from(u32::MAX) + 7 * u64::try_from(i * i).unwrap();
        }
        let (total, phases) = durations(&ticks, 1.5).unwrap();
        let phases = phases.unwrap();
        assert_eq!(total, (7.0f64 * 144.0 * 1.5).round() as u64);
        assert_eq!(phases.iter().sum::<u64>(), total);
        assert_eq!(phases[0], 11); // 7 * 1.5 = 10.5, rounded
        assert_eq!(
            phases[GPU_PHASES - 1],
            total - (7.0f64 * 121.0 * 1.5).round() as u64
        );
    }

    #[test]
    fn out_of_order_markers_keep_the_frame_and_drop_the_split() {
        let mut ticks = [100u64; MARKS as usize];
        ticks[GPU_PHASES] = 160;
        ticks[3] = 150;
        assert_eq!(durations(&ticks, 1.0), Some((60, None)));
        ticks[3] = 99;
        assert_eq!(durations(&ticks, 1.0), Some((60, None)));
        ticks[GPU_PHASES] = 99;
        assert_eq!(durations(&ticks, 1.0), None);
        let flat = [5u64; MARKS as usize];
        assert_eq!(durations(&flat, 1.0), Some((0, Some([0; GPU_PHASES]))));
    }

    #[test]
    fn window_keeps_the_last_sixty_samples() {
        let mut window = SampleWindow::default();
        for ns in 1..=70 {
            window.push(ns, None, Some(ns * 3), Some(ns * 3 + 2));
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
        window.push(100, None, Some(first), Some(first + 3));
        for n in 1..19 {
            window.push(n, None, Some(first + n + 2), Some(first + n + 3));
        }
        assert_eq!(window.p95(), Some((19, 100)));
        window.push(20, None, None, None);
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
        window.push(90_000_000, None, Some(61), Some(64));
        window.reset(true);
        window.push(80_000_000, None, Some(64), Some(67)); // encoded before the reset
        assert_eq!(window.p95(), None);
        window.push(10_000_000, None, Some(67), Some(71));
        assert_eq!(window.p95(), Some((1, 10_000_000)));
        assert_eq!(window.samples[0].submitted_frame, Some(67));
        assert_eq!(window.samples[0].readback_gap_frames, Some(4));
    }

    #[test]
    fn reset_without_a_pending_readback_keeps_the_next_sample() {
        let mut window = SampleWindow::default();
        window.push(5, None, None, None);
        window.reset(false);
        window.push(7, None, None, None);
        assert_eq!(window.latest(), Some(7));
    }
}
