//! The JSON report each run writes. Every number is fixed-width (`u32`/`u64`), never `usize`.

use serde::Serialize;

use crate::scene::SceneSummary;

/// Bumped when the report's shape or a measurement's meaning changes.
pub const HARNESS_VERSION: u32 = 1;

/// One run of one renderer on one scene.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct Report {
    /// [`HARNESS_VERSION`].
    pub harness_version: u32,
    /// `"current"` or `"lean"`.
    pub renderer: String,
    /// Lean's texture-table mode asked for (`native` or `bounded`); `native` for the current
    /// renderer, which has one mode.
    pub table_mode: String,
    /// Whether the sprites were handed over in the current renderer's draw order.
    pub presorted: bool,
    /// The scene.
    pub scene: SceneSummary,
    /// Where it ran.
    pub environment: Environment,
    /// Startup.
    pub startup: StartupReport,
    /// The measured frames.
    pub frames: FrameReport,
    /// Memory after the measured frames.
    pub memory: MemoryReport,
    /// FNV-1a 64 of the last frame's RGBA8 bytes.
    pub capture_fnv1a64: String,
}

/// Machine, backend, driver and build.
#[derive(Debug, Clone, Serialize, PartialEq, Eq, Default)]
pub struct Environment {
    /// `wgpu` backend (`Vulkan`, `Gl`, ...).
    pub backend: String,
    /// Adapter name.
    pub adapter: String,
    /// Adapter type (`Cpu` means a software rasterizer).
    pub device_type: String,
    /// Driver name.
    pub driver: String,
    /// Driver version text.
    pub driver_info: String,
    /// The renderer's own tier or table mode, where it has one.
    pub renderer_mode: String,
    /// CPU model, from `/proc/cpuinfo`.
    pub cpu: String,
    /// `release` or `debug` (from `debug_assertions`).
    pub build: String,
    /// `true` when the adapter is a software rasterizer: then no time here is a real-hardware
    /// GPU time.
    pub software_rasterizer: bool,
}

impl Environment {
    /// Fills the fields `wgpu` knows from `info`.
    #[must_use]
    pub fn from_adapter(info: &wgpu::AdapterInfo, renderer_mode: String) -> Self {
        let software = info.device_type == wgpu::DeviceType::Cpu
            || ["llvmpipe", "lavapipe", "swiftshader", "softpipe"]
                .iter()
                .any(|s| info.name.to_lowercase().contains(s));
        Self {
            backend: format!("{:?}", info.backend),
            adapter: info.name.clone(),
            device_type: format!("{:?}", info.device_type),
            driver: info.driver.clone(),
            driver_info: info.driver_info.clone(),
            renderer_mode,
            cpu: cpu_model(),
            build: if cfg!(debug_assertions) {
                "debug".to_owned()
            } else {
                "release".to_owned()
            },
            software_rasterizer: software,
        }
    }
}

fn cpu_model() -> String {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|text| {
            text.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split_once(':'))
                .map(|(_, v)| v.trim().to_owned())
        })
        .unwrap_or_default()
}

/// Startup, in nanoseconds.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct StartupReport {
    /// Instance, adapter and device.
    pub device_ns: u64,
    /// The renderer's creation (`Bench::new`). Lean uploads the scene's images here; the
    /// current renderer uploads them lazily inside its first frame. The split between this
    /// and `first_frame_ns` is therefore not comparable across renderers: compare
    /// `main_to_first_frame_ns`.
    pub renderer_and_upload_ns: u64,
    /// The first frame, to an idle device.
    pub first_frame_ns: u64,
    /// From the top of `main` to the first frame done.
    pub main_to_first_frame_ns: u64,
}

/// The measured frames.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct FrameReport {
    /// Frames before measuring (the first included).
    pub warmup: u32,
    /// Frames measured.
    pub measured: u32,
    /// Recording and submitting a frame, on the CPU: the renderer's call returns.
    pub cpu_submit_ns: Stats,
    /// From the frame's start until the device is idle again. On a software rasterizer this is
    /// CPU work too.
    pub wall_to_idle_ns: Stats,
    /// Heap allocations through Rust's allocator while recording and submitting.
    pub heap_allocations: Stats,
    /// Bytes those allocations asked for.
    pub heap_bytes: Stats,
    /// Draw calls of the last frame, as the renderer counts them.
    pub draw_calls: u32,
    /// Sprites the last frame drew.
    pub sprites_drawn: u64,
}

/// Memory after the measured frames.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct MemoryReport {
    /// Resident set size (`VmRSS`).
    pub rss_bytes: u64,
    /// Peak resident set size (`VmHWM`).
    pub peak_rss_bytes: u64,
    /// Bytes allocated by `wgpu`'s GPU allocator (Vulkan only; `None` where the driver
    /// allocates, as on GL).
    pub gpu_allocated_bytes: Option<u64>,
    /// Bytes reserved in its memory blocks.
    pub gpu_reserved_bytes: Option<u64>,
    /// The renderer's own estimate of its live GPU bytes, where it keeps one (lean).
    pub renderer_estimate_bytes: Option<u64>,
}

/// Order statistics of a sample, nearest-rank.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq, Default)]
pub struct Stats {
    /// Smallest.
    pub min: u64,
    /// Median.
    pub p50: u64,
    /// 95th percentile.
    pub p95: u64,
    /// 99th percentile.
    pub p99: u64,
    /// Largest.
    pub max: u64,
    /// Mean, rounded down.
    pub mean: u64,
}

impl Stats {
    /// Nearest-rank percentiles of `sample` (all zero when empty).
    #[must_use]
    pub fn of(sample: &[u64]) -> Self {
        if sample.is_empty() {
            return Self::default();
        }
        let mut sorted = sample.to_vec();
        sorted.sort_unstable();
        let n = sorted.len();
        let rank = |p: usize| sorted[(p * n).div_ceil(100).clamp(1, n) - 1];
        let total: u128 = sorted.iter().map(|&v| u128::from(v)).sum();
        let count = u128::try_from(n).unwrap_or(u128::MAX);
        Self {
            min: sorted[0],
            p50: rank(50),
            p95: rank(95),
            p99: rank(99),
            max: sorted[n - 1],
            mean: u64::try_from(total / count).unwrap_or(u64::MAX),
        }
    }
}

/// `(VmRSS, VmHWM)` in bytes, from `/proc/self/status` (zero where unavailable).
#[must_use]
pub fn rss_bytes() -> (u64, u64) {
    let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
        return (0, 0);
    };
    let field = |name: &str| {
        text.lines()
            .find(|l| l.starts_with(name))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|kib| kib.parse::<u64>().ok())
            .map_or(0, |kib| kib.saturating_mul(1024))
    };
    (field("VmRSS:"), field("VmHWM:"))
}
