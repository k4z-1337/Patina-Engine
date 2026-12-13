//! Honest GPU timestamp query profiler, 60-frame rolling percentile accumulator, fixed-width
//! resource/budget diagnostics snapshot, and software/GPU HUD panel rasterizer
//! (`#!(forbid(unsafe_code))`, pointer-width clean).
//!
//! - GPU pass timestamps are reported as [`TimingSource::GpuTimestamp`] ONLY when
//!   `capabilities.has_timestamps` is granted; otherwise timings are explicitly labelled
//!   [`TimingSource::CpuOnly`].
//! - All diagnostic snapshots, budget reports, and digests use explicit fixed-width integer types
//!   (`u32`/`u64`, zero `usize`) so serialized telemetry and `state_digest_u64()` are bit-identical
//!   across 64-bit desktop and 32-bit `wasm32`.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::capabilities::{BackendKind, GpuTier, ResourceTableMode};
use crate::capture::CapturedImageRgba8;
use crate::device::{GpuDevice, ResourceMemoryStats, ResourceStats};
use crate::resource_table::TextureTableStats;
use crate::ring::BufferRingStats;

/// Default rolling frame window length (`60` frames = 1 second at 60 Hz; `engine_render::gpu_timing::FrameTimer` parity).
pub const DEFAULT_PROFILER_WINDOW_FRAMES: u32 = 60;

/// Hard cap on rolling frame window length (`600` frames = 10 seconds at 60 Hz).
pub const MAX_PROFILER_WINDOW_FRAMES: u32 = 600;

/// Base unscaled logical width of the diagnostics HUD panel in pixels.
pub const DIAGNOSTICS_HUD_BASE_WIDTH_PX: u32 = 196;

/// Base unscaled logical height of the diagnostics HUD panel in pixels.
pub const DIAGNOSTICS_HUD_BASE_HEIGHT_PX: u32 = 68;

/// Whether pass timings came from real hardware/driver GPU timestamp queries or CPU fallback.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TimingSource {
    /// Real GPU pass begin/end timestamps resolved from `wgpu::QuerySet`.
    GpuTimestamp,
    /// Adapter lacked `TIMESTAMP_QUERY` (or profiling was not requested); timings are CPU-only.
    CpuOnly,
}

impl TimingSource {
    const fn tag_u8(self) -> u8 {
        match self {
            Self::GpuTimestamp => 1,
            Self::CpuOnly => 2,
        }
    }
}

/// Timing entry for one declared pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassTiming {
    /// Pass name label.
    pub pass_name: String,
    /// GPU execution duration in nanoseconds when [`TimingSource::GpuTimestamp`] is active.
    pub gpu_ns: Option<u64>,
    /// Source of this timing measurement.
    pub source: TimingSource,
}

/// Resolved per-frame pass timing report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameTimings {
    /// Whether this frame used real GPU timestamp queries or CPU-only fallback.
    pub source: TimingSource,
    /// Timestamp tick period in nanoseconds reported by the GPU queue (`0.0` when CPU-only).
    pub timestamp_period_ns: f32,
    /// Recorded pass timings in submission order.
    pub passes: Vec<PassTiming>,
}

impl FrameTimings {
    /// Sums all resolved `gpu_ns` pass durations in this frame (`None` when [`TimingSource::CpuOnly`]).
    #[must_use]
    pub fn total_gpu_ns(&self) -> Option<u64> {
        if self.source != TimingSource::GpuTimestamp {
            return None;
        }
        let mut sum = 0_u64;
        for p in &self.passes {
            if let Some(ns) = p.gpu_ns {
                sum = sum.saturating_add(ns);
            }
        }
        Some(sum)
    }
}

/// Converts raw `(begin_tick, end_tick)` GPU timestamp ticks and `period_ns` into nanoseconds
/// using exact 128-bit IEEE-754 mantissa arithmetic (preserves full 64-bit precision above `2^53`
/// without `f64` significand loss, handling wraparound/inverted ticks safely without panicking).
#[must_use]
pub fn ticks_to_nanos(begin_tick: u64, end_tick: u64, period_ns: f32) -> u64 {
    if !period_ns.is_finite() || period_ns <= 0.0 || end_tick <= begin_tick {
        return 0;
    }
    let delta = end_tick - begin_tick;
    let bits = period_ns.to_bits();
    let raw_exp = i32::try_from((bits >> 23) & 0xff).unwrap_or(0);
    let raw_mant = bits & 0x007f_ffff;
    let (mant, exp2): (u128, i32) = if raw_exp == 0 {
        (u128::from(raw_mant), -149)
    } else {
        (u128::from(raw_mant | 0x0080_0000), raw_exp - 150)
    };
    let prod = u128::from(delta) * mant;
    if prod == 0 {
        return 0;
    }
    if exp2 >= 0 {
        let Ok(shift) = u32::try_from(exp2) else {
            return u64::MAX;
        };
        if shift >= 64 || prod > (u128::from(u64::MAX) >> shift) {
            return u64::MAX;
        }
        u64::try_from(prod << shift).unwrap_or(u64::MAX)
    } else {
        let shift = u32::try_from(-exp2).unwrap_or(150);
        if shift > 128 {
            return 0;
        }
        if shift == 128 {
            return u64::from(prod >= (1_u128 << 127));
        }
        let half = 1_u128 << (shift - 1);
        let rounded = prod.saturating_add(half) >> shift;
        u64::try_from(rounded).unwrap_or(u64::MAX)
    }
}

/// Exact integer ceiling-rank quantile (`rank = ceil(n * pct / 100) - 1`) over a non-empty sorted
/// `&[u64]` slice (`engine_render::gpu_timing` parity, pointer-width clean).
#[must_use]
pub fn percentile_ceil_rank_ns(sorted_ns: &[u64], pct: u32) -> u64 {
    if sorted_ns.is_empty() {
        return 0;
    }
    let clamped_pct = u64::from(pct.clamp(1, 100));
    let n = u64::try_from(sorted_ns.len()).unwrap_or(1).max(1);
    let rank_u64 = n
        .saturating_mul(clamped_pct)
        .div_ceil(100)
        .saturating_sub(1)
        .min(n - 1);
    let idx = usize::try_from(rank_u64).unwrap_or(0);
    sorted_ns[idx]
}

/// Rolling frame duration percentile summary (`u32`/`u64`, zero `usize`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameTimingPercentiles {
    /// Number of retained samples in the rolling window (`1..=window_capacity`).
    pub sample_count: u32,
    /// Most recently recorded frame duration in nanoseconds.
    pub latest_ns: u64,
    /// Minimum frame duration in the rolling window (`ns`).
    pub min_ns: u64,
    /// 50th-percentile (median) frame duration (`ns`).
    pub p50_ns: u64,
    /// 95th-percentile frame duration (`ns`).
    pub p95_ns: u64,
    /// 99th-percentile frame duration (`ns`).
    pub p99_ns: u64,
    /// Maximum frame duration in the rolling window (`ns`).
    pub max_ns: u64,
    /// Integer arithmetic mean frame duration across the rolling window (`ns`).
    pub mean_ns: u64,
    /// Measurement source (`GpuTimestamp` vs `CpuOnly`).
    pub source: TimingSource,
}

/// Rolling percentile summary for one named GPU/render pass (`u32`/`u64`, zero `usize`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassTimingSummary {
    /// Declared/recorded pass name.
    pub pass_name: String,
    /// Number of samples retained for this pass (`1..=window_capacity`).
    pub sample_count: u32,
    /// Most recent duration (`ns`).
    pub latest_ns: u64,
    /// 50th-percentile duration (`ns`).
    pub p50_ns: u64,
    /// 95th-percentile duration (`ns`).
    pub p95_ns: u64,
    /// 99th-percentile duration (`ns`).
    pub p99_ns: u64,
    /// Maximum duration in the window (`ns`).
    pub max_ns: u64,
    /// Measurement source.
    pub source: TimingSource,
}

/// Rolling frame-time and per-pass GPU/CPU profiler with warmup-safe in-flight readback discard
/// (`engine_render::gpu_timing::FrameTimer` superset).
#[derive(Debug, Clone)]
pub struct RollingFrameProfiler {
    window_capacity: u32,
    discard_remaining: u32,
    source: TimingSource,
    frame_samples_ns: VecDeque<u64>,
    pass_samples_ns: BTreeMap<String, (TimingSource, VecDeque<u64>)>,
}

impl Default for RollingFrameProfiler {
    fn default() -> Self {
        Self::new(DEFAULT_PROFILER_WINDOW_FRAMES)
    }
}

impl RollingFrameProfiler {
    /// Creates a rolling profiler retaining up to `window_capacity` frames (`1..=600`, clamped).
    #[must_use]
    pub fn new(window_capacity: u32) -> Self {
        let cap = window_capacity.clamp(1, MAX_PROFILER_WINDOW_FRAMES);
        let cap_usize = usize::try_from(cap).unwrap_or(60);
        Self {
            window_capacity: cap,
            discard_remaining: 0,
            source: TimingSource::CpuOnly,
            frame_samples_ns: VecDeque::with_capacity(cap_usize),
            pass_samples_ns: BTreeMap::new(),
        }
    }

    /// Configured rolling window capacity in frames (`1..=600`).
    #[must_use]
    pub const fn window_capacity(&self) -> u32 {
        self.window_capacity
    }

    /// Number of upcoming arriving samples still scheduled to be discarded after [`Self::reset_window`].
    #[must_use]
    pub const fn discard_remaining(&self) -> u32 {
        self.discard_remaining
    }

    /// Clears all retained frame and per-pass samples and discards the next
    /// `discard_in_flight_count` arriving samples so pre-reset warmup readbacks never pollute
    /// post-reset benchmarks.
    pub fn reset_window(&mut self, discard_in_flight_count: u32) {
        self.frame_samples_ns.clear();
        self.pass_samples_ns.clear();
        self.discard_remaining = discard_in_flight_count;
    }

    /// Records one total frame duration sample (`ns`) from `source`.
    pub fn record_frame_ns(&mut self, total_ns: u64, source: TimingSource) {
        if self.discard_remaining > 0 {
            self.discard_remaining -= 1;
            return;
        }
        self.source = source;
        let cap_usize = usize::try_from(self.window_capacity).unwrap_or(60);
        if self.frame_samples_ns.len() >= cap_usize {
            let _ = self.frame_samples_ns.pop_front();
        }
        self.frame_samples_ns.push_back(total_ns);
    }

    /// Records a resolved [`FrameTimings`] report (plus an optional `cpu_fallback_total_ns` used
    /// when `timings.source == TimingSource::CpuOnly`).
    pub fn record_frame_timings(
        &mut self,
        timings: &FrameTimings,
        cpu_fallback_total_ns: Option<u64>,
    ) {
        if self.discard_remaining > 0 {
            self.discard_remaining -= 1;
            return;
        }
        let cap_usize = usize::try_from(self.window_capacity).unwrap_or(60);
        if let Some(total_gpu) = timings.total_gpu_ns() {
            self.source = TimingSource::GpuTimestamp;
            if self.frame_samples_ns.len() >= cap_usize {
                let _ = self.frame_samples_ns.pop_front();
            }
            self.frame_samples_ns.push_back(total_gpu);
        } else if let Some(cpu_ns) = cpu_fallback_total_ns {
            self.source = TimingSource::CpuOnly;
            if self.frame_samples_ns.len() >= cap_usize {
                let _ = self.frame_samples_ns.pop_front();
            }
            self.frame_samples_ns.push_back(cpu_ns);
        }

        for pass in &timings.passes {
            if let Some(ns) = pass.gpu_ns {
                let entry = self
                    .pass_samples_ns
                    .entry(pass.pass_name.clone())
                    .or_insert_with(|| (pass.source, VecDeque::with_capacity(cap_usize)));
                entry.0 = pass.source;
                if entry.1.len() >= cap_usize {
                    let _ = entry.1.pop_front();
                }
                entry.1.push_back(ns);
            }
        }
    }

    /// Chronological frame durations (`oldest..=newest`, in `ns`) currently in the window.
    #[must_use]
    pub fn history_ns(&self) -> Vec<u64> {
        self.frame_samples_ns.iter().copied().collect()
    }

    /// Computes exact rolling percentiles over retained frame durations (`None` when empty).
    #[must_use]
    pub fn frame_percentiles(&self) -> Option<FrameTimingPercentiles> {
        if self.frame_samples_ns.is_empty() {
            return None;
        }
        let latest_ns = *self.frame_samples_ns.back()?;
        let mut sorted: Vec<u64> = self.frame_samples_ns.iter().copied().collect();
        sorted.sort_unstable();
        let n_u32 = u32::try_from(sorted.len()).unwrap_or(u32::MAX);
        let sum: u128 = sorted.iter().map(|&v| u128::from(v)).sum();
        let mean_u128 = sum / u128::from(n_u32.max(1));
        let mean_ns = u64::try_from(mean_u128).unwrap_or(u64::MAX);
        Some(FrameTimingPercentiles {
            sample_count: n_u32,
            latest_ns,
            min_ns: sorted[0],
            p50_ns: percentile_ceil_rank_ns(&sorted, 50),
            p95_ns: percentile_ceil_rank_ns(&sorted, 95),
            p99_ns: percentile_ceil_rank_ns(&sorted, 99),
            max_ns: *sorted.last().unwrap_or(&latest_ns),
            mean_ns,
            source: self.source,
        })
    }

    /// Computes deterministic sorted per-pass rolling percentile summaries.
    #[must_use]
    pub fn pass_summaries(&self) -> Vec<PassTimingSummary> {
        let mut out = Vec::with_capacity(self.pass_samples_ns.len());
        for (name, (src, q)) in &self.pass_samples_ns {
            let Some(&latest_ns) = q.back() else {
                continue;
            };
            let mut sorted: Vec<u64> = q.iter().copied().collect();
            sorted.sort_unstable();
            let count = u32::try_from(sorted.len()).unwrap_or(u32::MAX);
            out.push(PassTimingSummary {
                pass_name: name.clone(),
                sample_count: count,
                latest_ns,
                p50_ns: percentile_ceil_rank_ns(&sorted, 50),
                p95_ns: percentile_ceil_rank_ns(&sorted, 95),
                p99_ns: percentile_ceil_rank_ns(&sorted, 99),
                max_ns: *sorted.last().unwrap_or(&latest_ns),
                source: *src,
            });
        }
        out
    }

    /// Captures a complete pointer-width-clean [`GpuDiagnosticsSnapshot`] combining device
    /// capabilities, live/peak resource counts & VRAM bytes, rolling frame/pass timings, buffer
    /// ring high-water stats, texture table occupancy, and last-frame draw call count.
    #[must_use]
    pub fn snapshot_diagnostics(
        &self,
        gpu: &GpuDevice,
        rings: Vec<BufferRingStats>,
        texture_tables: Vec<TextureTableStats>,
        draw_calls_last_frame: u32,
    ) -> GpuDiagnosticsSnapshot {
        let caps = gpu.capabilities();
        GpuDiagnosticsSnapshot {
            tier: caps.tier,
            backend: caps.backend,
            resource_table_mode: caps.resource_table_mode,
            resources: gpu.resource_stats(),
            memory: gpu.memory_stats(),
            frame_timings: self.frame_percentiles(),
            pass_summaries: self.pass_summaries(),
            rings,
            texture_tables,
            draw_calls_last_frame,
        }
    }
}

/// Complete pointer-width-clean (`u32`/`u64`, zero `usize`) GPU diagnostics snapshot readable
/// identically by Studio, headless CLI/MCP tools, and automated performance regression tests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuDiagnosticsSnapshot {
    /// Negotiated capability tier (`Tier0WebGl2Compat` .. `Tier3NativeModern`).
    pub tier: GpuTier,
    /// Active graphics API backend.
    pub backend: BackendKind,
    /// Active texture table lowering mode.
    pub resource_table_mode: ResourceTableMode,
    /// Live resource handle counts.
    pub resources: ResourceStats,
    /// Live and high-water GPU/CPU byte totals.
    pub memory: ResourceMemoryStats,
    /// Rolling frame duration percentiles (`None` before first sample).
    pub frame_timings: Option<FrameTimingPercentiles>,
    /// Per-pass rolling duration summaries in deterministic lexicographic pass order.
    pub pass_summaries: Vec<PassTimingSummary>,
    /// Dynamic staging ring buffer utilization snapshots.
    pub rings: Vec<BufferRingStats>,
    /// Logical texture table occupancy snapshots.
    pub texture_tables: Vec<TextureTableStats>,
    /// Total GPU draw calls issued during the most recent frame.
    pub draw_calls_last_frame: u32,
}

#[inline]
const fn fnv1a64_step(mut hash: u64, bytes: &[u8]) -> u64 {
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    hash
}

#[inline]
fn fnv1a64_str(mut hash: u64, s: &str) -> u64 {
    let len_u64 = u64::try_from(s.len()).unwrap_or(u64::MAX);
    hash = fnv1a64_step(hash, &len_u64.to_le_bytes());
    fnv1a64_step(hash, s.as_bytes())
}

const fn tier_tag_u8(tier: GpuTier) -> u8 {
    match tier {
        GpuTier::Tier0WebGl2Compat => 0,
        GpuTier::Tier1WebGpuCore => 1,
        GpuTier::Tier2WebGpuEnhanced => 2,
        GpuTier::Tier3NativeModern => 3,
    }
}

const fn backend_tag_u8(backend: BackendKind) -> u8 {
    match backend {
        BackendKind::Vulkan => 1,
        BackendKind::Metal => 2,
        BackendKind::Dx12 => 3,
        BackendKind::BrowserWebGpu => 4,
        BackendKind::Gl => 5,
        BackendKind::Unknown => 6,
    }
}

const fn table_mode_tag_u8(mode: ResourceTableMode) -> u8 {
    match mode {
        ResourceTableMode::CompatBatched => 0,
        ResourceTableMode::WebGpuBounded => 1,
        ResourceTableMode::NativeBindingArray => 2,
    }
}

impl GpuDiagnosticsSnapshot {
    /// Deterministic 64-bit FNV-1a digest over all fixed-width fields (identical on 64-bit native
    /// and 32-bit `wasm32`; zero `usize` hashing).
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        h = fnv1a64_step(
            h,
            &[
                tier_tag_u8(self.tier),
                backend_tag_u8(self.backend),
                table_mode_tag_u8(self.resource_table_mode),
            ],
        );
        for v in [
            self.resources.buffers,
            self.resources.textures,
            self.resources.samplers,
            self.resources.shaders,
            self.resources.bind_group_layouts,
            self.resources.bind_groups,
            self.resources.render_pipelines,
            self.resources.compute_pipelines,
            self.memory.recovery_epoch,
            self.draw_calls_last_frame,
        ] {
            h = fnv1a64_step(h, &v.to_le_bytes());
        }
        for v64 in [
            self.memory.live_buffer_bytes,
            self.memory.peak_buffer_bytes,
            self.memory.live_texture_bytes,
            self.memory.peak_texture_bytes,
            self.memory.retained_cpu_bytes,
        ] {
            h = fnv1a64_step(h, &v64.to_le_bytes());
        }
        match &self.frame_timings {
            None => h = fnv1a64_step(h, &[0]),
            Some(ft) => {
                h = fnv1a64_step(h, &[1, ft.source.tag_u8()]);
                h = fnv1a64_step(h, &ft.sample_count.to_le_bytes());
                for v in [
                    ft.latest_ns,
                    ft.min_ns,
                    ft.p50_ns,
                    ft.p95_ns,
                    ft.p99_ns,
                    ft.max_ns,
                    ft.mean_ns,
                ] {
                    h = fnv1a64_step(h, &v.to_le_bytes());
                }
            }
        }
        let pass_count = u64::try_from(self.pass_summaries.len()).unwrap_or(0);
        h = fnv1a64_step(h, &pass_count.to_le_bytes());
        for ps in &self.pass_summaries {
            h = fnv1a64_str(h, &ps.pass_name);
            h = fnv1a64_step(h, &[ps.source.tag_u8()]);
            h = fnv1a64_step(h, &ps.sample_count.to_le_bytes());
            for v in [ps.latest_ns, ps.p50_ns, ps.p95_ns, ps.p99_ns, ps.max_ns] {
                h = fnv1a64_step(h, &v.to_le_bytes());
            }
        }
        let ring_count = u64::try_from(self.rings.len()).unwrap_or(0);
        h = fnv1a64_step(h, &ring_count.to_le_bytes());
        for r in &self.rings {
            h = fnv1a64_str(h, &r.label);
            for v64 in [r.bytes_per_frame, r.used_in_frame, r.peak_used_in_frame] {
                h = fnv1a64_step(h, &v64.to_le_bytes());
            }
            for v32 in [
                r.frames_in_flight,
                r.utilization_permille,
                r.peak_utilization_permille,
            ] {
                h = fnv1a64_step(h, &v32.to_le_bytes());
            }
        }
        let tbl_count = u64::try_from(self.texture_tables.len()).unwrap_or(0);
        h = fnv1a64_step(h, &tbl_count.to_le_bytes());
        for t in &self.texture_tables {
            h = fnv1a64_str(h, &t.label);
            h = fnv1a64_step(h, &[table_mode_tag_u8(t.mode)]);
            for v32 in [
                t.max_slots,
                t.live_slots,
                t.pending_retirements,
                t.free_slots,
            ] {
                h = fnv1a64_step(h, &v32.to_le_bytes());
            }
        }
        h
    }
}

/// Target frame-time, draw-call, ring-utilization, and VRAM budget policy (`u32`/`u64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameBudgetPolicy {
    /// Maximum allowed rolling `p95` frame time in nanoseconds (`0` = unchecked).
    pub max_p95_frame_ns: u64,
    /// Maximum allowed rolling `p99` frame time in nanoseconds (`0` = unchecked).
    pub max_p99_frame_ns: u64,
    /// Maximum allowed GPU draw calls per frame (`0` = unchecked).
    pub max_draw_calls: u32,
    /// Maximum allowed ring-buffer utilization in permille (`0..=1000`, `0` = unchecked).
    pub max_ring_utilization_permille: u32,
    /// Maximum allowed combined live buffer + texture VRAM bytes (`0` = unchecked).
    pub max_vram_bytes: u64,
}

impl Default for FrameBudgetPolicy {
    fn default() -> Self {
        Self::desktop_60hz()
    }
}

impl FrameBudgetPolicy {
    /// Desktop 60 Hz budget (`p95 <= 16.67 ms`, `p99 <= 22.0 ms`, `<= 1,000` draws, `<= 85%` ring, `<= 512 MiB` VRAM).
    #[must_use]
    pub const fn desktop_60hz() -> Self {
        Self {
            max_p95_frame_ns: 16_666_667,
            max_p99_frame_ns: 22_000_000,
            max_draw_calls: 1_000,
            max_ring_utilization_permille: 850,
            max_vram_bytes: 512 * 1024 * 1024,
        }
    }

    /// Primary browser WebGPU 60 Hz budget (`p95 <= 16.67 ms`, `p99 <= 24.0 ms`, `<= 500` draws, `<= 85%` ring, `<= 256 MiB` VRAM).
    #[must_use]
    pub const fn webgpu_60hz() -> Self {
        Self {
            max_p95_frame_ns: 16_666_667,
            max_p99_frame_ns: 24_000_000,
            max_draw_calls: 500,
            max_ring_utilization_permille: 850,
            max_vram_bytes: 256 * 1024 * 1024,
        }
    }

    /// Degraded browser WebGL2 fallback budget (`p95 <= 16.67 ms`, `p99 <= 28.0 ms`, `<= 250` draws, `<= 85%` ring, `<= 128 MiB` VRAM).
    #[must_use]
    pub const fn webgl2_fallback_60hz() -> Self {
        Self {
            max_p95_frame_ns: 16_666_667,
            max_p99_frame_ns: 28_000_000,
            max_draw_calls: 250,
            max_ring_utilization_permille: 850,
            max_vram_bytes: 128 * 1024 * 1024,
        }
    }
}

/// Stable machine-readable budget breach code (`AGENTS.md` Hard Rule #9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetBreachKind {
    /// Rolling `p95` frame time exceeded `policy.max_p95_frame_ns`.
    FrameTimeP95Exceeded,
    /// Rolling `p99` frame time exceeded `policy.max_p99_frame_ns`.
    FrameTimeP99Exceeded,
    /// Last-frame GPU draw call count exceeded `policy.max_draw_calls`.
    DrawCallsExceeded,
    /// A `DynamicBufferRing` exceeded `policy.max_ring_utilization_permille`.
    RingUtilizationExceeded,
    /// Combined live buffer + texture VRAM exceeded `policy.max_vram_bytes`.
    VramBytesExceeded,
}

impl BudgetBreachKind {
    const fn tag_u8(self) -> u8 {
        match self {
            Self::FrameTimeP95Exceeded => 1,
            Self::FrameTimeP99Exceeded => 2,
            Self::DrawCallsExceeded => 3,
            Self::RingUtilizationExceeded => 4,
            Self::VramBytesExceeded => 5,
        }
    }
}

/// Actionable structured budget breach diagnostic (`AGENTS.md` Hard Rule #9).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BudgetBreach {
    /// Stable breach code.
    pub code: BudgetBreachKind,
    /// Resource or metric path that breached its budget (e.g. `"frame_timings.p95_ns"`).
    pub target: String,
    /// Measured value (`u64`).
    pub measured: u64,
    /// Configured budget limit (`u64`).
    pub limit: u64,
    /// Actionable remediation hint for agents and creators.
    pub fix_hint: String,
}

/// Result of evaluating a [`GpuDiagnosticsSnapshot`] against a [`FrameBudgetPolicy`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameBudgetReport {
    /// `true` iff `breaches.is_empty()`.
    pub within_budget: bool,
    /// Ordered list of structured budget breaches.
    pub breaches: Vec<BudgetBreach>,
}

impl FrameBudgetReport {
    /// Deterministic 64-bit FNV-1a digest over all breaches (pointer-width clean).
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        h = fnv1a64_step(h, &[u8::from(self.within_budget)]);
        let n = u64::try_from(self.breaches.len()).unwrap_or(0);
        h = fnv1a64_step(h, &n.to_le_bytes());
        for b in &self.breaches {
            h = fnv1a64_step(h, &[b.code.tag_u8()]);
            h = fnv1a64_str(h, &b.target);
            h = fnv1a64_step(h, &b.measured.to_le_bytes());
            h = fnv1a64_step(h, &b.limit.to_le_bytes());
            h = fnv1a64_str(h, &b.fix_hint);
        }
        h
    }
}

/// Evaluates `snapshot` against `policy`, returning structured actionable breaches (`AGENTS.md` Rule #9).
#[must_use]
pub fn evaluate_frame_budget(
    snapshot: &GpuDiagnosticsSnapshot,
    policy: &FrameBudgetPolicy,
) -> FrameBudgetReport {
    let mut breaches = Vec::new();
    if let Some(ft) = &snapshot.frame_timings {
        if policy.max_p95_frame_ns > 0 && ft.p95_ns > policy.max_p95_frame_ns {
            breaches.push(BudgetBreach {
                code: BudgetBreachKind::FrameTimeP95Exceeded,
                target: "frame_timings.p95_ns".to_owned(),
                measured: ft.p95_ns,
                limit: policy.max_p95_frame_ns,
                fix_hint: "inspect `pass_summaries` for the highest `p95_ns` pass and reduce active lights, shadow cascades, or particle/debris tier budget".to_owned(),
            });
        }
        if policy.max_p99_frame_ns > 0 && ft.p99_ns > policy.max_p99_frame_ns {
            breaches.push(BudgetBreach {
                code: BudgetBreachKind::FrameTimeP99Exceeded,
                target: "frame_timings.p99_ns".to_owned(),
                measured: ft.p99_ns,
                limit: policy.max_p99_frame_ns,
                fix_hint: "eliminate single-frame pipeline/texture creation spikes or call `RollingFrameProfiler::reset_window` after warmup".to_owned(),
            });
        }
    }
    if policy.max_draw_calls > 0 && snapshot.draw_calls_last_frame > policy.max_draw_calls {
        breaches.push(BudgetBreach {
            code: BudgetBreachKind::DrawCallsExceeded,
            target: "draw_calls_last_frame".to_owned(),
            measured: u64::from(snapshot.draw_calls_last_frame),
            limit: u64::from(policy.max_draw_calls),
            fix_hint: "batch sprites by texture/atlas or use `InstancedBatch3d` / `DebrisBatchPool3d` hardware instancing".to_owned(),
        });
    }
    if policy.max_ring_utilization_permille > 0 {
        for ring in &snapshot.rings {
            let measured = ring
                .utilization_permille
                .max(ring.peak_utilization_permille);
            if measured > policy.max_ring_utilization_permille {
                breaches.push(BudgetBreach {
                    code: BudgetBreachKind::RingUtilizationExceeded,
                    target: format!("rings.{}.peak_utilization_permille", ring.label),
                    measured: u64::from(measured),
                    limit: u64::from(policy.max_ring_utilization_permille),
                    fix_hint: format!(
                        "increase `BufferRingDesc.bytes_per_frame` on `{}` (currently {} B) or shed per-frame dynamic vertices/instances",
                        ring.label, ring.bytes_per_frame
                    ),
                });
            }
        }
    }
    let live_vram = snapshot.memory.total_live_vram_bytes();
    if policy.max_vram_bytes > 0 && live_vram > policy.max_vram_bytes {
        breaches.push(BudgetBreach {
            code: BudgetBreachKind::VramBytesExceeded,
            target: "memory.total_live_vram_bytes".to_owned(),
            measured: live_vram,
            limit: policy.max_vram_bytes,
            fix_hint: "evict unused offscreen targets/textures or call `drop_retained_texture_copy` on static assets".to_owned(),
        });
    }
    FrameBudgetReport {
        within_budget: breaches.is_empty(),
        breaches,
    }
}

/// Visual placement and scaling configuration for [`diagnostics_hud_panel_rgba8`],
/// [`render_diagnostics_hud_rgba8`], and `engine_gpu_2d::DiagnosticsHudOverlay2d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HudOverlaySpec {
    /// Top-left anchor `[x, y]` in target pixels (default `[8, 8]`).
    pub anchor_px: [u32; 2],
    /// Integer pixel-art scale factor (`1..=4`, default `1`).
    pub scale: u32,
    /// When `true`, displays the `ADR-0011` §2.1 `REC | F9` active capture-ring indicator pill.
    pub show_recording_pill: bool,
}

impl Default for HudOverlaySpec {
    fn default() -> Self {
        Self {
            anchor_px: [8, 8],
            scale: 1,
            show_recording_pill: false,
        }
    }
}

impl HudOverlaySpec {
    /// Effective clamped integer scale (`1..=4`).
    #[must_use]
    pub fn effective_scale(&self) -> u32 {
        self.scale.clamp(1, 4)
    }

    /// Physical `[width, height]` of the rendered HUD panel in target pixels.
    #[must_use]
    pub fn panel_size_px(&self) -> [u32; 2] {
        let s = self.effective_scale();
        [
            DIAGNOSTICS_HUD_BASE_WIDTH_PX.saturating_mul(s),
            DIAGNOSTICS_HUD_BASE_HEIGHT_PX.saturating_mul(s),
        ]
    }
}

/// 5×7 uppercase ASCII bitmap glyph table (each byte is one row of 5 MSB-aligned bits `0b10000..0b00001`).
const fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
        '1' => [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
        '2' => [0x0e, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1f],
        '3' => [0x1f, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0e],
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
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f],
        'M' => [0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'P' => [0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10],
        'R' => [0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11],
        'S' => [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e],
        'T' => [0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1b, 0x11],
        'X' => [0x11, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0a, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1f],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c],
        ':' => [0x00, 0x0c, 0x0c, 0x00, 0x0c, 0x0c, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '-' => [0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1f, 0x04, 0x04, 0x00],
        _ => [0x00; 7],
    }
}

/// Rasterizes the standalone `panel_w × panel_h` straight-alpha `RGBA8` diagnostics HUD panel
/// (`#!(forbid(unsafe_code))`), shared by CPU [`render_diagnostics_hud_rgba8`] and GPU
/// `engine_gpu_2d::DiagnosticsHudOverlay2d` (`OverlayPass2d` Phase 12).
#[must_use]
pub fn diagnostics_hud_panel_rgba8(
    snapshot: &GpuDiagnosticsSnapshot,
    history_ns: &[u64],
    budget: &FrameBudgetPolicy,
    spec: &HudOverlaySpec,
) -> CapturedImageRgba8 {
    let bw = DIAGNOSTICS_HUD_BASE_WIDTH_PX;
    let bh = DIAGNOSTICS_HUD_BASE_HEIGHT_PX;
    let bw_u = usize::try_from(bw).unwrap_or(196);
    let bh_u = usize::try_from(bh).unwrap_or(68);
    let mut base = vec![0_u8; bw_u * bh_u * 4];

    let put_base = |buf: &mut [u8], x: u32, y: u32, rgba: [u8; 4]| {
        if x < bw && y < bh {
            let idx =
                (usize::try_from(y).unwrap_or(0) * bw_u + usize::try_from(x).unwrap_or(0)) * 4;
            buf[idx..idx + 4].copy_from_slice(&rgba);
        }
    };
    let fill_rect = |buf: &mut [u8], x0: u32, y0: u32, w: u32, h: u32, rgba: [u8; 4]| {
        for dy in 0..h {
            for dx in 0..w {
                put_base(buf, x0.saturating_add(dx), y0.saturating_add(dy), rgba);
            }
        }
    };

    // 1. Dark slate backdrop + crisp 1 px border:
    let report = evaluate_frame_budget(snapshot, budget);
    fill_rect(&mut base, 0, 0, bw, bh, [14, 18, 26, 220]);
    let border_col = if report.within_budget {
        [62, 188, 128, 240]
    } else {
        [236, 72, 72, 245]
    };
    fill_rect(&mut base, 0, 0, bw, 1, border_col);
    fill_rect(&mut base, 0, bh - 1, bw, 1, border_col);
    fill_rect(&mut base, 0, 0, 1, bh, border_col);
    fill_rect(&mut base, bw - 1, 0, 1, bh, border_col);

    let draw_text = |buf: &mut [u8], x0: u32, y0: u32, text: &str, col: [u8; 4]| {
        let mut cx = x0;
        for ch in text.chars() {
            let rows = glyph_5x7(ch);
            for (ry, &bits) in rows.iter().enumerate() {
                let ry_u32 = u32::try_from(ry).unwrap_or(0);
                for rx in 0..5_u32 {
                    if (bits & (1_u8 << (4 - rx))) != 0 {
                        put_base(buf, cx.saturating_add(rx), y0.saturating_add(ry_u32), col);
                    }
                }
            }
            cx = cx.saturating_add(6);
            if cx >= bw.saturating_sub(5) {
                break;
            }
        }
    };

    // 2. Row 1 (`y = 4`): Tier badge + TimingSource + optional `REC | F9` pill:
    let tier_str = match snapshot.tier {
        GpuTier::Tier0WebGl2Compat => "T0 WEBGL2",
        GpuTier::Tier1WebGpuCore => "T1 WEBGPU",
        GpuTier::Tier2WebGpuEnhanced => "T2 WEBGPU+",
        GpuTier::Tier3NativeModern => "T3 MODERN",
    };
    let src_tag = match snapshot.frame_timings.map(|f| f.source) {
        Some(TimingSource::GpuTimestamp) => "GPU",
        _ => "CPU",
    };
    let header = format!("{tier_str} {src_tag}");
    draw_text(&mut base, 4, 4, &header, [226, 236, 248, 255]);
    if spec.show_recording_pill {
        fill_rect(&mut base, bw - 56, 3, 52, 9, [188, 32, 42, 245]);
        draw_text(&mut base, bw - 53, 4, "REC|F9", [255, 248, 248, 255]);
    }

    // 3. Row 2 (`y = 14`): Rolling P50 / P95 / P99 ms:
    let fmt_ms_tenths = |ns: u64| -> String {
        let tenths = ns.saturating_add(50_000) / 100_000;
        format!("{}.{}", tenths / 10, tenths % 10)
    };
    let timing_line = if let Some(ft) = snapshot.frame_timings {
        format!(
            "P95:{} P99:{}MS",
            fmt_ms_tenths(ft.p95_ns),
            fmt_ms_tenths(ft.p99_ns)
        )
    } else {
        "P95:--.- P99:--.-MS".to_owned()
    };
    let timing_col = if report.within_budget {
        [148, 242, 184, 255]
    } else {
        [255, 132, 132, 255]
    };
    draw_text(&mut base, 4, 14, &timing_line, timing_col);

    // 4. Row 3 (`y = 24`): Draw calls + live VRAM MiB:
    let vram_tenths_mib = snapshot
        .memory
        .total_live_vram_bytes()
        .saturating_mul(10)
        .div_ceil(1024 * 1024);
    let draw_line = format!(
        "DRW:{} MEM:{}.{}M",
        snapshot.draw_calls_last_frame,
        vram_tenths_mib / 10,
        vram_tenths_mib % 10
    );
    draw_text(&mut base, 4, 24, &draw_line, [196, 210, 228, 255]);

    // 5. Sparkline box (`x = 4..184` -> 60 bars × 3 px, `y = 34..56`, height = 22 px):
    let chart_x0: u32 = 4;
    let chart_y0: u32 = 34;
    let chart_w: u32 = 180;
    let chart_h: u32 = 22;
    fill_rect(
        &mut base,
        chart_x0,
        chart_y0,
        chart_w,
        chart_h,
        [8, 11, 16, 235],
    );
    let target_ns = if budget.max_p95_frame_ns > 0 {
        budget.max_p95_frame_ns
    } else {
        16_666_667
    };
    let scale_ceil_ns = target_ns.saturating_mul(3) / 2; // 1.5x budget full-scale height
    // 1 px horizontal budget line at `2/3` height from bottom (`y = chart_y0 + 7`):
    let budget_line_y = chart_y0 + (chart_h / 3);
    for dx in (0..chart_w).step_by(2) {
        put_base(&mut base, chart_x0 + dx, budget_line_y, [96, 118, 148, 210]);
    }
    let tail_start = history_ns.len().saturating_sub(60);
    let recent = &history_ns[tail_start..];
    for (bi, &sample_ns) in recent.iter().enumerate() {
        let col_x = chart_x0 + u32::try_from(bi).unwrap_or(0).saturating_mul(3);
        let bar_h = if scale_ceil_ns == 0 || sample_ns == 0 {
            1_u32
        } else {
            let scaled = u128::from(sample_ns)
                .saturating_mul(u128::from(chart_h))
                .div_ceil(u128::from(scale_ceil_ns))
                .clamp(1, u128::from(chart_h));
            u32::try_from(scaled).unwrap_or(chart_h)
        };
        let bar_col = if sample_ns > target_ns {
            [238, 68, 68, 255] // crimson breach
        } else if sample_ns.saturating_mul(4) > target_ns.saturating_mul(3) {
            [244, 188, 62, 255] // amber > 75%
        } else {
            [56, 212, 132, 255] // emerald <= 75%
        };
        fill_rect(
            &mut base,
            col_x,
            chart_y0 + chart_h - bar_h,
            2,
            bar_h,
            bar_col,
        );
    }

    // 6. Bottom ring/VRAM utilization bar (`y = 59..64`):
    let max_ring_pm = snapshot
        .rings
        .iter()
        .map(|r| r.utilization_permille.max(r.peak_utilization_permille))
        .max()
        .unwrap_or(0)
        .min(1_000);
    let bar_x0: u32 = 4;
    let bar_y0: u32 = 59;
    let bar_w: u32 = 180;
    fill_rect(&mut base, bar_x0, bar_y0, bar_w, 5, [24, 30, 42, 235]);
    let fill_w = bar_w.saturating_mul(max_ring_pm).div_ceil(1_000).min(bar_w);
    if fill_w > 0 {
        let ring_col = if budget.max_ring_utilization_permille > 0
            && max_ring_pm > budget.max_ring_utilization_permille
        {
            [238, 68, 68, 255]
        } else {
            [74, 168, 248, 255]
        };
        fill_rect(&mut base, bar_x0, bar_y0, fill_w, 5, ring_col);
    }

    // 7. Nearest-neighbor integer upscale if `spec.effective_scale() > 1`:
    let s = spec.effective_scale();
    if s == 1 {
        return CapturedImageRgba8 {
            width: bw,
            height: bh,
            rgba8: base,
        };
    }
    let [ow, oh] = spec.panel_size_px();
    let ow_u = usize::try_from(ow).unwrap_or(bw_u);
    let oh_u = usize::try_from(oh).unwrap_or(bh_u);
    let s_u = usize::try_from(s).unwrap_or(1);
    let mut scaled = vec![0_u8; ow_u * oh_u * 4];
    for py in 0..oh_u {
        let sy = (py / s_u).min(bh_u - 1);
        for px in 0..ow_u {
            let sx = (px / s_u).min(bw_u - 1);
            let src_i = (sy * bw_u + sx) * 4;
            let dst_i = (py * ow_u + px) * 4;
            scaled[dst_i..dst_i + 4].copy_from_slice(&base[src_i..src_i + 4]);
        }
    }
    CapturedImageRgba8 {
        width: ow,
        height: oh,
        rgba8: scaled,
    }
}

/// Alpha-composites the crisp 5×7 diagnostics HUD + rolling 60-frame sparkline onto any 2D or 3D
/// [`CapturedImageRgba8`] at `spec.anchor_px` (`BlendMode::AlphaBlend` parity).
pub fn render_diagnostics_hud_rgba8(
    image: &mut CapturedImageRgba8,
    snapshot: &GpuDiagnosticsSnapshot,
    history_ns: &[u64],
    budget: &FrameBudgetPolicy,
    spec: &HudOverlaySpec,
) {
    if image.width == 0 || image.height == 0 {
        return;
    }
    let panel = diagnostics_hud_panel_rgba8(snapshot, history_ns, budget, spec);
    let dst_w = usize::try_from(image.width).unwrap_or(0);
    let src_w = usize::try_from(panel.width).unwrap_or(0);
    if image.rgba8.len() < dst_w.saturating_mul(usize::try_from(image.height).unwrap_or(0)) * 4 {
        return;
    }
    for py in 0..panel.height {
        let Some(dy) = spec.anchor_px[1].checked_add(py) else {
            break;
        };
        if dy >= image.height {
            break;
        }
        let py_u = usize::try_from(py).unwrap_or(0);
        let dy_u = usize::try_from(dy).unwrap_or(0);
        for px in 0..panel.width {
            let Some(dx) = spec.anchor_px[0].checked_add(px) else {
                break;
            };
            if dx >= image.width {
                break;
            }
            let si = (py_u * src_w + usize::try_from(px).unwrap_or(0)) * 4;
            let di = (dy_u * dst_w + usize::try_from(dx).unwrap_or(0)) * 4;
            let sa = u32::from(panel.rgba8[si + 3]);
            if sa == 0 {
                continue;
            }
            let inv = 255 - sa;
            for c in 0..3_usize {
                let s_ch = u32::from(panel.rgba8[si + c]);
                let d_ch = u32::from(image.rgba8[di + c]);
                let out_ch = (s_ch * sa + d_ch * inv + 127) / 255;
                image.rgba8[di + c] = u8::try_from(out_ch.min(255)).unwrap_or(255);
            }
            let d_a = u32::from(image.rgba8[di + 3]);
            let out_a = sa + (d_a * inv + 127) / 255;
            image.rgba8[di + 3] = u8::try_from(out_a.min(255)).unwrap_or(255);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_to_nanos_handles_valid_zero_inverted_and_non_finite_periods() {
        assert_eq!(ticks_to_nanos(100, 350, 1.0), 250);
        assert_eq!(ticks_to_nanos(100, 200, 12.5), 1250);
        assert_eq!(ticks_to_nanos(300, 100, 1.0), 0);
        assert_eq!(ticks_to_nanos(10, 20, f32::NAN), 0);
        assert_eq!(ticks_to_nanos(10, 20, -1.0), 0);
    }

    #[test]
    fn rolling_profiler_exact_percentiles_warmup_discard_budget_breaches_and_hud_work() {
        let mut prof = RollingFrameProfiler::new(60);
        for ms in 1..=70_u64 {
            prof.record_frame_ns(ms * 1_000_000, TimingSource::GpuTimestamp);
        }
        // Retained window is 11..=70 ms (60 samples):
        let pct = prof.frame_percentiles().unwrap();
        assert_eq!(pct.sample_count, 60);
        assert_eq!(pct.min_ns, 11_000_000);
        assert_eq!(pct.latest_ns, 70_000_000);
        assert_eq!(pct.p50_ns, 40_000_000);
        assert_eq!(pct.p95_ns, 67_000_000);
        assert_eq!(pct.p99_ns, 70_000_000);
        assert_eq!(pct.max_ns, 70_000_000);

        // `reset_window(1)` must discard the 1st arriving stale pre-reset 80 ms spike:
        prof.reset_window(1);
        assert!(prof.frame_percentiles().is_none());
        prof.record_frame_ns(80_000_000, TimingSource::GpuTimestamp); // discarded!
        assert!(prof.frame_percentiles().is_none());
        prof.record_frame_ns(10_000_000, TimingSource::GpuTimestamp);
        let post = prof.frame_percentiles().unwrap();
        assert_eq!(post.sample_count, 1);
        assert_eq!(post.p95_ns, 10_000_000);

        let snap = GpuDiagnosticsSnapshot {
            tier: GpuTier::Tier2WebGpuEnhanced,
            backend: BackendKind::Vulkan,
            resource_table_mode: ResourceTableMode::WebGpuBounded,
            resources: ResourceStats {
                buffers: 4,
                textures: 6,
                samplers: 2,
                shaders: 3,
                bind_group_layouts: 3,
                bind_groups: 5,
                render_pipelines: 3,
                compute_pipelines: 1,
            },
            memory: ResourceMemoryStats {
                live_buffer_bytes: 128 * 1024,
                peak_buffer_bytes: 256 * 1024,
                live_texture_bytes: 4 * 1024 * 1024,
                peak_texture_bytes: 8 * 1024 * 1024,
                retained_cpu_bytes: 64 * 1024,
                recovery_epoch: 0,
            },
            frame_timings: Some(pct),
            pass_summaries: vec![PassTimingSummary {
                pass_name: "forward_plus_3d".to_owned(),
                sample_count: 60,
                latest_ns: 70_000_000,
                p50_ns: 40_000_000,
                p95_ns: 67_000_000,
                p99_ns: 70_000_000,
                max_ns: 70_000_000,
                source: TimingSource::GpuTimestamp,
            }],
            rings: vec![BufferRingStats {
                label: "instance_ring".to_owned(),
                bytes_per_frame: 65_536,
                frames_in_flight: 2,
                used_in_frame: 60_000,
                peak_used_in_frame: 62_000,
                utilization_permille: 916,
                peak_utilization_permille: 947,
            }],
            texture_tables: vec![TextureTableStats {
                label: "scene_textures".to_owned(),
                mode: ResourceTableMode::WebGpuBounded,
                max_slots: 64,
                live_slots: 12,
                pending_retirements: 1,
                free_slots: 50,
            }],
            draw_calls_last_frame: 1_250,
        };
        let digest1 = snap.state_digest_u64();
        let roundtrip: GpuDiagnosticsSnapshot =
            serde_json::from_str(&serde_json::to_string(&snap).unwrap()).unwrap();
        assert_eq!(roundtrip.state_digest_u64(), digest1);

        let budget = FrameBudgetPolicy::desktop_60hz();
        let rep = evaluate_frame_budget(&snap, &budget);
        assert!(!rep.within_budget);
        assert!(
            rep.breaches
                .iter()
                .any(|b| b.code == BudgetBreachKind::FrameTimeP95Exceeded)
        );
        assert!(
            rep.breaches
                .iter()
                .any(|b| b.code == BudgetBreachKind::DrawCallsExceeded)
        );
        assert!(
            rep.breaches
                .iter()
                .any(|b| b.code == BudgetBreachKind::RingUtilizationExceeded)
        );

        let mut canvas = CapturedImageRgba8 {
            width: 240,
            height: 120,
            rgba8: [32_u8, 40, 56, 255].repeat(240 * 120),
        };
        let history: Vec<u64> = (11..=70_u64).map(|m| m * 1_000_000).collect();
        render_diagnostics_hud_rgba8(
            &mut canvas,
            &snap,
            &history,
            &budget,
            &HudOverlaySpec {
                anchor_px: [8, 8],
                scale: 1,
                show_recording_pill: true,
            },
        );
        // Untouched exterior pixel at `(220, 110)` stays `[32, 40, 56, 255]`, while HUD border at `(8, 8)` changed!
        let ext_i = (110 * 240 + 220) * 4;
        assert_eq!(&canvas.rgba8[ext_i..ext_i + 4], &[32, 40, 56, 255]);
        let hud_i = (8 * 240 + 8) * 4;
        assert_ne!(&canvas.rgba8[hud_i..hud_i + 3], &[32, 40, 56]);
    }
}
