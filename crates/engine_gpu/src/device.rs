//! Safe `GpuDevice`, generational resource pools, surface management, command encoding,
//! and texture readback.
//!
//! This module is the **only** boundary that talks to `wgpu` directly. No `wgpu::*` types
//! appear in the default public API (an opt-in `raw-wgpu` Cargo feature provides an
//! explicitly unstable escape hatch for editor viewport integration such as `egui-wgpu`).

use std::num::NonZeroU32;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
#[cfg(not(target_family = "wasm"))]
use std::sync::mpsc;

use serde::{Deserialize, Serialize};

use crate::capabilities::{
    AdapterProbe, DiagnosticReport, GpuCapabilities, NegotiationPolicy, freeze_capabilities,
    plan_device_request,
};
use crate::error::GpuError;
use crate::handle::{
    BindGroupHandle, BindGroupLayoutHandle, BufferHandle, ComputePipelineHandle,
    RenderPipelineHandle, SamplerHandle, ShaderHandle, SlotMap, TextureHandle,
};
use crate::profiler::{FrameTimings, PassTiming, TimingSource, ticks_to_nanos};
#[cfg(feature = "hot-reload")]
use crate::shader_contract::ShaderStage;
#[cfg(feature = "naga-validate")]
use crate::shader_contract::{ShaderContract, ValidatedShader, validate_contract};
#[cfg(not(target_family = "wasm"))]
use crate::types::checked_readback_layout;
use crate::types::{
    BindGroupDesc, BindGroupLayoutDesc, BindingKind, BindingResource, BlendMode, BufferDesc,
    BufferUsage, ColorTarget, CompareOp, ComputePipelineDesc, IndexFormat, LoadOp, RenderPassDesc,
    RenderPipelineDesc, RenderPipelineExt, SamplerDesc, ShaderDesc, StencilOps, StoreOp,
    SurfaceConfig, TextureDesc, TextureFormat, TextureUsage, checked_buffer_range,
    checked_texture_byte_size, mip_extent_2d, mip_level_count_2d,
};

#[derive(Debug)]
struct BufferEntry {
    raw: wgpu::Buffer,
    desc: BufferDesc,
    retained_bytes: Option<Vec<u8>>,
}

#[derive(Debug)]
struct TextureEntry {
    raw: wgpu::Texture,
    view: wgpu::TextureView,
    desc: TextureDesc,
    retained_mips: Vec<(u32, Vec<u8>)>,
}

#[derive(Debug)]
struct SamplerEntry {
    raw: wgpu::Sampler,
    desc: SamplerDesc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EntryPointMeta {
    stage: wgpu::naga::ShaderStage,
    workgroup_size: [u32; 3],
    workgroup_bytes: u64,
}

#[derive(Debug)]
struct ShaderEntry {
    raw: wgpu::ShaderModule,
    desc: ShaderDesc,
    entry_points: std::collections::BTreeMap<String, EntryPointMeta>,
}

pub(crate) const ENCODER_STATE_OPEN: u8 = 0;
pub(crate) const ENCODER_STATE_SUBMITTED: u8 = 1;
pub(crate) const ENCODER_STATE_ABANDONED: u8 = 2;

fn collect_naga_entry_points(
    module: &wgpu::naga::Module,
    info: &wgpu::naga::valid::ModuleInfo,
) -> std::collections::BTreeMap<String, EntryPointMeta> {
    let mut layouter = wgpu::naga::proc::Layouter::default();
    let _ = layouter.update(module.to_ctx());
    module
        .entry_points
        .iter()
        .enumerate()
        .map(|(ep_idx, ep)| {
            let mut wg_bytes: u64 = 0;
            if ep.stage == wgpu::naga::ShaderStage::Compute {
                let ep_info = info.get_entry_point(ep_idx);
                for (gv_handle, gv) in module.global_variables.iter() {
                    if gv.space == wgpu::naga::AddressSpace::WorkGroup
                        && !ep_info[gv_handle].is_empty()
                    {
                        let ty_layout = layouter[gv.ty];
                        wg_bytes = wg_bytes.saturating_add(u64::from(ty_layout.size));
                    }
                }
            }
            (
                ep.name.clone(),
                EntryPointMeta {
                    stage: ep.stage,
                    workgroup_size: ep.workgroup_size,
                    workgroup_bytes: wg_bytes,
                },
            )
        })
        .collect()
}

fn validate_mrt_bytes_per_sample(
    label: &str,
    formats: impl IntoIterator<Item = wgpu::TextureFormat>,
    max_bytes: u32,
) -> Result<(), GpuError> {
    let mut total_bytes: u64 = 0;
    let mut max_align: u64 = 1;
    for fmt in formats {
        let cost = u64::from(fmt.target_pixel_byte_cost().unwrap_or(16));
        let align = u64::from(fmt.target_component_alignment().unwrap_or(4)).max(1);
        let rem = total_bytes % align;
        if rem != 0 {
            total_bytes = total_bytes.saturating_add(align - rem);
        }
        total_bytes = total_bytes.saturating_add(cost);
        max_align = max_align.max(align);
    }
    let rem = total_bytes % max_align;
    if rem != 0 {
        total_bytes = total_bytes.saturating_add(max_align - rem);
    }
    let limit = u64::from(max_bytes);
    if total_bytes > limit {
        return Err(GpuError::SizeOutOfBounds {
            label: format!("{label}.color_attachment_bytes_per_sample"),
            requested: total_bytes,
            limit,
        });
    }
    Ok(())
}

#[derive(Debug)]
struct BindGroupLayoutEntryGpu {
    raw: wgpu::BindGroupLayout,
    desc: BindGroupLayoutDesc,
}

#[derive(Debug)]
struct BindGroupEntryGpu {
    raw: wgpu::BindGroup,
    desc: BindGroupDesc,
    layout_desc: BindGroupLayoutDesc,
}

#[derive(Debug)]
struct RenderPipelineEntry {
    raw: wgpu::RenderPipeline,
    desc: RenderPipelineDesc,
    ext: RenderPipelineExt,
    shader_desc: ShaderDesc,
    layout_descs: Vec<BindGroupLayoutDesc>,
}

#[derive(Debug)]
struct ComputePipelineEntry {
    raw: wgpu::ComputePipeline,
    desc: ComputePipelineDesc,
    shader_desc: ShaderDesc,
    layout_descs: Vec<BindGroupLayoutDesc>,
}

const MAX_TIMESTAMP_PASSES: u32 = 64;
const TIMESTAMP_QUERY_COUNT: u32 = MAX_TIMESTAMP_PASSES * 2;

#[derive(Debug)]
struct TimestampPool {
    query_set: wgpu::QuerySet,
    resolve_buffer: wgpu::Buffer,
    #[cfg_attr(target_family = "wasm", allow(dead_code))]
    period_ns: f32,
}

impl TimestampPool {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("engine_gpu_timestamp_queries"),
            ty: wgpu::QueryType::Timestamp,
            count: TIMESTAMP_QUERY_COUNT,
        });
        let resolve_size = u64::from(TIMESTAMP_QUERY_COUNT) * u64::from(wgpu::QUERY_SIZE);
        let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine_gpu_timestamp_resolve"),
            size: resolve_size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Self {
            query_set,
            resolve_buffer,
            period_ns: queue.get_timestamp_period(),
        }
    }
}

/// Token returned by [`FrameEncoder::resolve_timestamps`] identifying which passes were
/// recorded in a submission for subsequent timing readback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimestampSubmission {
    source: TimingSource,
    passes: Vec<(String, Option<(u32, u32)>)>,
    query_count: u32,
}

impl TimestampSubmission {
    /// Whether GPU timestamps were actually encoded for this submission.
    #[must_use]
    pub const fn source(&self) -> TimingSource {
        self.source
    }

    /// Number of passes tracked in this submission.
    #[must_use]
    pub fn pass_count(&self) -> u32 {
        u32::try_from(self.passes.len()).unwrap_or(u32::MAX)
    }
}

/// Summary returned after [`GpuDevice::recreate_device`] rebuilds all live GPU objects
/// behind their unchanged generational handles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveryReport {
    /// Monotonic device generation epoch incremented on every successful recovery.
    pub recovery_epoch: u32,
    /// Number of buffers recreated behind their unchanged handles.
    pub recreated_buffers: u32,
    /// Number of buffers whose retained CPU bytes were automatically re-uploaded.
    pub restored_buffer_uploads: u32,
    /// Number of textures recreated behind their unchanged handles.
    pub recreated_textures: u32,
    /// Number of textures whose retained CPU texels were automatically re-uploaded.
    pub restored_texture_uploads: u32,
    /// Number of samplers recreated.
    pub recreated_samplers: u32,
    /// Number of shader modules recreated.
    pub recreated_shaders: u32,
    /// Number of bind group layouts recreated.
    pub recreated_bind_group_layouts: u32,
    /// Number of bind groups recreated.
    pub recreated_bind_groups: u32,
    /// Number of render pipelines recreated.
    pub recreated_render_pipelines: u32,
    /// Number of compute pipelines recreated.
    pub recreated_compute_pipelines: u32,
}

/// Summary returned after a successful atomic [`GpuDevice::reload_shader`] swap.
#[cfg(feature = "hot-reload")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReloadReport {
    /// Stable shader handle whose underlying GPU module was replaced in-place.
    pub shader: ShaderHandle,
    /// Deterministic SHA-256 hex digest of the validated shader contract.
    pub content_hash_hex: String,
    /// Number of dependent render pipelines rebuilt behind their unchanged handles.
    pub rebuilt_render_pipelines: u32,
    /// Number of dependent compute pipelines rebuilt behind their unchanged handles.
    pub rebuilt_compute_pipelines: u32,
}

/// Live counts of GPU objects currently owned by a [`GpuDevice`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceStats {
    /// Live buffer handles.
    pub buffers: u32,
    /// Live texture handles.
    pub textures: u32,
    /// Live sampler handles.
    pub samplers: u32,
    /// Live shader handles.
    pub shaders: u32,
    /// Live bind group layout handles.
    pub bind_group_layouts: u32,
    /// Live bind group handles.
    pub bind_groups: u32,
    /// Live render pipeline handles.
    pub render_pipelines: u32,
    /// Live compute pipeline handles.
    pub compute_pipelines: u32,
}

/// Fixed-width (`u32`/`u64`, zero `usize`) live and high-water GPU/CPU memory telemetry for [`GpuDevice`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceMemoryStats {
    /// Live GPU buffer allocation total (`u64` bytes).
    pub live_buffer_bytes: u64,
    /// High-water mark of [`Self::live_buffer_bytes`] since creation or [`GpuDevice::reset_memory_peaks`].
    pub peak_buffer_bytes: u64,
    /// Live estimated GPU texture VRAM total (`u64` bytes across all mips and MSAA samples).
    pub live_texture_bytes: u64,
    /// High-water mark of [`Self::live_texture_bytes`] since creation or [`GpuDevice::reset_memory_peaks`].
    pub peak_texture_bytes: u64,
    /// Droppable CPU shadow bytes currently retained for device-loss recovery.
    pub retained_cpu_bytes: u64,
    /// Monotonic device recovery epoch (`0` initially, incremented on each [`GpuDevice::recreate_device`]).
    pub recovery_epoch: u32,
}

impl ResourceMemoryStats {
    /// Combined live buffer + texture GPU memory footprint (`u64` bytes, saturating).
    #[must_use]
    pub const fn total_live_vram_bytes(&self) -> u64 {
        self.live_buffer_bytes
            .saturating_add(self.live_texture_bytes)
    }

    /// Combined peak buffer + texture GPU memory footprint (`u64` bytes, saturating).
    #[must_use]
    pub const fn total_peak_vram_bytes(&self) -> u64 {
        self.peak_buffer_bytes
            .saturating_add(self.peak_texture_bytes)
    }
}

fn estimate_texture_vram_bytes(desc: &TextureDesc) -> u64 {
    let bpt = desc.format.estimated_vram_bytes_per_texel();
    let samples = u64::from(desc.sample_count.max(1));
    let mut total = 0_u64;
    for mip in 0..desc.mip_levels.max(1) {
        let (mw, mh) = mip_extent_2d(desc.width, desc.height, mip);
        let mip_bytes = u64::from(mw)
            .saturating_mul(u64::from(mh))
            .saturating_mul(bpt)
            .saturating_mul(samples);
        total = total.saturating_add(mip_bytes);
    }
    total
}

const TS_MAP_PENDING: u8 = 0;
const TS_MAP_READY: u8 = 1;
const TS_MAP_FAILED: u8 = 2;

#[derive(Debug)]
enum AsyncTimestampSlotPhase {
    Free,
    Submitted {
        frame_tag: u64,
        submission: TimestampSubmission,
        byte_len: u64,
        period_ns: f32,
    },
    Mapping {
        frame_tag: u64,
        submission: TimestampSubmission,
        byte_len: u64,
        period_ns: f32,
        state: Arc<AtomicU8>,
    },
}

#[derive(Debug)]
struct AsyncTimestampSlot {
    buffer: Option<wgpu::Buffer>,
    capacity_bytes: u64,
    device_epoch: u32,
    phase: AsyncTimestampSlotPhase,
}

impl AsyncTimestampSlot {
    const fn new() -> Self {
        Self {
            buffer: None,
            capacity_bytes: 0,
            device_epoch: 0,
            phase: AsyncTimestampSlotPhase::Free,
        }
    }

    fn reset(&mut self) {
        if let Some(buf) = self.buffer.take() {
            buf.destroy();
        }
        self.capacity_bytes = 0;
        self.phase = AsyncTimestampSlotPhase::Free;
    }
}

/// Non-blocking multi-slot async GPU timestamp readback ring (native and `wasm32`).
///
/// Modeled on [`crate::CaptureRing`] + `engine_render::gpu_timing::FrameTimer`: never stalls the live game
/// loop on `PollType::wait_indefinitely()`, degrades cleanly to [`TimingSource::CpuOnly`] when
/// the active adapter lacks `TIMESTAMP_QUERY`, and automatically resets across device loss/recovery.
#[derive(Debug)]
pub struct AsyncTimestampRing {
    slots: Vec<AsyncTimestampSlot>,
    immediate_cpu_queue: Vec<(u64, FrameTimings)>,
}

impl Default for AsyncTimestampRing {
    fn default() -> Self {
        Self::new(2)
    }
}

impl AsyncTimestampRing {
    /// Creates a non-blocking timestamp readback ring with `slot_count` (`1..=8`, clamped).
    #[must_use]
    pub fn new(slot_count: u32) -> Self {
        let count = usize::try_from(slot_count.clamp(1, 8)).unwrap_or(2);
        let mut slots = Vec::with_capacity(count);
        for _ in 0..count {
            slots.push(AsyncTimestampSlot::new());
        }
        Self {
            slots,
            immediate_cpu_queue: Vec::new(),
        }
    }

    /// Resolves timestamps on `encoder`, copies the query resolve buffer into the next free
    /// staging slot (if any), and submits `encoder` to `gpu` in a single queue submission.
    ///
    /// Returns `Ok(true)` when a timing readback was queued (either async GPU query readback or
    /// immediate `CpuOnly` fallback) and `Ok(false)` when all GPU staging slots were busy (the
    /// rendering commands in `encoder` are still submitted normally without stalling!).
    pub fn submit_timed_async(
        &mut self,
        gpu: &GpuDevice,
        frame_tag: u64,
        mut encoder: FrameEncoder,
    ) -> Result<bool, GpuError> {
        if gpu.is_device_lost() {
            return Err(GpuError::DeviceLost {
                detail:
                    "cannot submit timed commands while GPU device is lost; call recreate_device()"
                        .to_owned(),
            });
        }
        let submission = encoder.resolve_timestamps(gpu);
        let Some(pool) = gpu.timestamps.as_ref() else {
            let passes = submission
                .passes
                .iter()
                .map(|(name, _)| PassTiming {
                    pass_name: name.clone(),
                    gpu_ns: None,
                    source: TimingSource::CpuOnly,
                })
                .collect();
            self.immediate_cpu_queue.push((
                frame_tag,
                FrameTimings {
                    source: TimingSource::CpuOnly,
                    timestamp_period_ns: 0.0,
                    passes,
                },
            ));
            gpu.try_submit(encoder)?;
            return Ok(true);
        };
        if submission.query_count == 0 {
            self.immediate_cpu_queue.push((
                frame_tag,
                FrameTimings {
                    source: TimingSource::GpuTimestamp,
                    timestamp_period_ns: pool.period_ns,
                    passes: Vec::new(),
                },
            ));
            gpu.try_submit(encoder)?;
            return Ok(true);
        }

        let cur_epoch = gpu.recovery_epoch();
        for s in &mut self.slots {
            if s.buffer.is_some() && s.device_epoch != cur_epoch {
                s.reset();
            }
        }
        let Some(slot) = self
            .slots
            .iter_mut()
            .find(|s| matches!(s.phase, AsyncTimestampSlotPhase::Free))
        else {
            gpu.try_submit(encoder)?;
            return Ok(false);
        };

        let byte_len = u64::from(submission.query_count) * u64::from(wgpu::QUERY_SIZE);
        if slot.buffer.is_none() || slot.capacity_bytes < byte_len {
            if let Some(old) = slot.buffer.take() {
                old.destroy();
            }
            let cap = byte_len.max(64 * u64::from(wgpu::QUERY_SIZE));
            slot.buffer = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("engine_gpu_async_timestamp_staging"),
                size: cap,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            slot.capacity_bytes = cap;
            slot.device_epoch = cur_epoch;
        }
        if let Some(staging) = slot.buffer.as_ref() {
            encoder.raw_encoder_mut().copy_buffer_to_buffer(
                &pool.resolve_buffer,
                0,
                staging,
                0,
                byte_len,
            );
        }
        gpu.try_submit(encoder)?;
        slot.phase = AsyncTimestampSlotPhase::Submitted {
            frame_tag,
            submission,
            byte_len,
            period_ns: pool.period_ns,
        };
        Ok(true)
    }

    fn drain_internal(
        &mut self,
        gpu: &GpuDevice,
        blocking_wait: bool,
    ) -> Result<Vec<(u64, FrameTimings)>, GpuError> {
        if gpu.is_device_lost() {
            for s in &mut self.slots {
                s.reset();
            }
            self.immediate_cpu_queue.clear();
            return Err(GpuError::DeviceLost {
                detail: "cannot poll AsyncTimestampRing while GPU device is lost; call recreate_device()".to_owned(),
            });
        }
        let mut out = std::mem::take(&mut self.immediate_cpu_queue);
        let cur_epoch = gpu.recovery_epoch();
        let mut any_in_flight = false;
        for slot in &mut self.slots {
            if slot.buffer.is_some() && slot.device_epoch != cur_epoch {
                slot.reset();
                continue;
            }
            if matches!(slot.phase, AsyncTimestampSlotPhase::Submitted { .. }) {
                let prev = std::mem::replace(&mut slot.phase, AsyncTimestampSlotPhase::Free);
                if let AsyncTimestampSlotPhase::Submitted {
                    frame_tag,
                    submission,
                    byte_len,
                    period_ns,
                } = prev
                    && let Some(buf) = slot.buffer.as_ref()
                {
                    let state = Arc::new(AtomicU8::new(TS_MAP_PENDING));
                    let state_cb = Arc::clone(&state);
                    buf.slice(..byte_len)
                        .map_async(wgpu::MapMode::Read, move |res| {
                            let code = if res.is_ok() {
                                TS_MAP_READY
                            } else {
                                TS_MAP_FAILED
                            };
                            state_cb.store(code, Ordering::Release);
                        });
                    slot.phase = AsyncTimestampSlotPhase::Mapping {
                        frame_tag,
                        submission,
                        byte_len,
                        period_ns,
                        state,
                    };
                    any_in_flight = true;
                }
            } else if matches!(slot.phase, AsyncTimestampSlotPhase::Mapping { .. }) {
                any_in_flight = true;
            }
        }

        if any_in_flight {
            let poll_ty = if blocking_wait {
                wgpu::PollType::wait_indefinitely()
            } else {
                wgpu::PollType::Poll
            };
            gpu.device
                .poll(poll_ty)
                .map_err(|e| GpuError::ReadbackFailed {
                    detail: format!("AsyncTimestampRing poll failed: {e}"),
                })?;
        }

        for slot in &mut self.slots {
            let code = match &slot.phase {
                AsyncTimestampSlotPhase::Mapping { state, .. } => state.load(Ordering::Acquire),
                _ => continue,
            };
            if code == TS_MAP_PENDING {
                continue;
            }
            let finished = std::mem::replace(&mut slot.phase, AsyncTimestampSlotPhase::Free);
            if code == TS_MAP_READY
                && let AsyncTimestampSlotPhase::Mapping {
                    frame_tag,
                    submission,
                    byte_len,
                    period_ns,
                    ..
                } = finished
                && let Some(buf) = slot.buffer.as_ref()
            {
                let ticks_opt: Option<Vec<u64>> =
                    buf.slice(..byte_len).get_mapped_range().ok().map(|mapped| {
                        mapped
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .map(|c| u64::from_le_bytes(*c))
                            .collect()
                    });
                buf.unmap();
                if let Some(ticks) = ticks_opt {
                    let passes = submission
                        .passes
                        .iter()
                        .map(|(name, pair)| {
                            let gpu_ns = pair.and_then(|(b_idx, e_idx)| {
                                let b = *ticks.get(usize::try_from(b_idx).ok()?)?;
                                let e = *ticks.get(usize::try_from(e_idx).ok()?)?;
                                Some(ticks_to_nanos(b, e, period_ns))
                            });
                            PassTiming {
                                pass_name: name.clone(),
                                gpu_ns,
                                source: if gpu_ns.is_some() {
                                    TimingSource::GpuTimestamp
                                } else {
                                    TimingSource::CpuOnly
                                },
                            }
                        })
                        .collect();
                    out.push((
                        frame_tag,
                        FrameTimings {
                            source: TimingSource::GpuTimestamp,
                            timestamp_period_ns: period_ns,
                            passes,
                        },
                    ));
                }
            }
        }
        out.sort_by_key(|(tag, _)| *tag);
        Ok(out)
    }

    /// Non-blocking poll returning all completed `(frame_tag, FrameTimings)` pairs ready so far
    /// (native and `wasm32`).
    pub fn poll_completed(
        &mut self,
        gpu: &GpuDevice,
    ) -> Result<Vec<(u64, FrameTimings)>, GpuError> {
        self.drain_internal(gpu, false)
    }

    /// Blocking flush waiting for all in-flight timestamp slots to complete (native tests/CLI).
    #[cfg(not(target_family = "wasm"))]
    pub fn flush_blocking(
        &mut self,
        gpu: &GpuDevice,
    ) -> Result<Vec<(u64, FrameTimings)>, GpuError> {
        self.drain_internal(gpu, true)
    }

    /// Destroys all staging buffers owned by this ring.
    pub fn destroy(&mut self) {
        for s in &mut self.slots {
            s.reset();
        }
        self.immediate_cpu_queue.clear();
    }
}

/// Concrete lean GPU device owning `wgpu` objects behind fixed-width generational handles.
#[derive(Debug)]
pub struct GpuDevice {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    policy: NegotiationPolicy,
    device_lost: Arc<AtomicBool>,
    recovery_epoch: u32,
    retained_cpu_bytes: u64,
    live_buffer_bytes: u64,
    peak_buffer_bytes: u64,
    live_texture_bytes: u64,
    peak_texture_bytes: u64,
    capabilities: GpuCapabilities,
    report: DiagnosticReport,
    timestamps: Option<TimestampPool>,
    buffers: SlotMap<BufferEntry>,
    textures: SlotMap<TextureEntry>,
    samplers: SlotMap<SamplerEntry>,
    shaders: SlotMap<ShaderEntry>,
    bind_group_layouts: SlotMap<BindGroupLayoutEntryGpu>,
    bind_groups: SlotMap<BindGroupEntryGpu>,
    render_pipelines: SlotMap<RenderPipelineEntry>,
    compute_pipelines: SlotMap<ComputePipelineEntry>,
}

impl GpuDevice {
    /// Creates a headless GPU device (for offscreen rendering, tools, and GPU tests).
    ///
    /// On web (`target_family = "wasm"`), uses `new_instance_with_webgpu_detection` so
    /// WebGPU is tried first and WebGL2 is used automatically when no WebGPU adapter exists.
    pub async fn new_headless(policy: &NegotiationPolicy) -> Result<Self, GpuError> {
        let instance = create_instance().await;
        let adapter = request_adapter(&instance, None, policy).await?;
        Self::from_instance_and_adapter(instance, adapter, policy).await
    }

    /// Blocking convenience wrapper around [`Self::new_headless`] on non-Wasm platforms.
    #[cfg(not(target_family = "wasm"))]
    pub fn new_headless_blocking(policy: &NegotiationPolicy) -> Result<Self, GpuError> {
        pollster::block_on(Self::new_headless(policy))
    }

    /// Creates a GPU device and presentation surface attached to a browser `<canvas>` element.
    ///
    /// Runs WebGPU adapter detection *before* creating the surface, so a browser without a
    /// usable WebGPU adapter falls back cleanly to WebGL2 without poisoning the canvas context.
    #[cfg(all(target_family = "wasm", target_os = "unknown"))]
    pub async fn new_for_canvas(
        canvas: web_sys::HtmlCanvasElement,
        surface_config: &SurfaceConfig,
        policy: &NegotiationPolicy,
    ) -> Result<(Self, SurfaceContext), GpuError> {
        let instance = create_instance().await;
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| GpuError::SurfaceCreation {
                detail: e.to_string(),
            })?;
        let adapter = request_adapter(&instance, Some(&surface), policy).await?;
        let gpu = Self::from_instance_and_adapter(instance, adapter, policy).await?;
        let surface_ctx = SurfaceContext::new(&gpu, surface, surface_config)?;
        Ok((gpu, surface_ctx))
    }

    async fn from_instance_and_adapter(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        policy: &NegotiationPolicy,
    ) -> Result<Self, GpuError> {
        let probe = AdapterProbe::from_adapter(&adapter);
        #[cfg(not(target_family = "wasm"))]
        validate_expected_backend_env(
            probe.backend,
            &probe.adapter_name,
            std::env::var_os("PATINA_EXPECT_GPU_BACKEND").as_deref(),
        )?;
        let plan = plan_device_request(&probe, policy);

        let ((device, queue), forced_compat, fallback_reason) = match request_device_attempt(
            &adapter,
            &policy.device_label,
            &plan.primary,
        )
        .await
        {
            Ok(pair) => (
                pair,
                plan.primary.forced_compat,
                plan.primary.fallback_reason.clone(),
            ),
            Err(primary_err) => {
                if let Some(retry) = &plan.reduced_retry {
                    log::warn!(
                        "engine_gpu primary device request failed ({primary_err}); retrying reduced Tier0WebGl2Compat profile"
                    );
                    match request_device_attempt(&adapter, &policy.device_label, retry).await {
                        Ok(pair) => (
                            pair,
                            retry.forced_compat,
                            Some(format!(
                                "{} (primary error: {primary_err})",
                                retry
                                    .fallback_reason
                                    .as_deref()
                                    .unwrap_or("reduced profile")
                            )),
                        ),
                        Err(retry_err) => {
                            return Err(GpuError::DeviceRequest {
                                primary: primary_err,
                                fallback: Some(retry_err),
                            });
                        }
                    }
                } else {
                    return Err(GpuError::DeviceRequest {
                        primary: primary_err,
                        fallback: None,
                    });
                }
            }
        };

        let device_lost = Arc::new(AtomicBool::new(false));
        let lost_flag = Arc::clone(&device_lost);
        device.set_device_lost_callback(move |reason, message| {
            lost_flag.store(true, Ordering::SeqCst);
            log::error!("engine_gpu device lost ({reason:?}): {message}");
        });

        if !cfg!(debug_assertions) {
            device.on_uncaptured_error(Arc::new(|err: wgpu::Error| {
                log::error!("engine_gpu uncaptured GPU error: {err}");
            }));
        }

        let granted_features = device.features();
        let granted_limits = device.limits();
        let capabilities = freeze_capabilities(
            &probe,
            policy,
            granted_features,
            &granted_limits,
            forced_compat,
            fallback_reason,
        );
        let report = DiagnosticReport::build(
            capabilities.clone(),
            probe.driver.clone(),
            probe.driver_info.clone(),
        );
        log::info!("{}", report.adapter_summary_line());

        let timestamps = capabilities
            .has_timestamps
            .then(|| TimestampPool::new(&device, &queue));

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            policy: policy.clone(),
            device_lost,
            recovery_epoch: 0,
            retained_cpu_bytes: 0,
            live_buffer_bytes: 0,
            peak_buffer_bytes: 0,
            live_texture_bytes: 0,
            peak_texture_bytes: 0,
            capabilities,
            report,
            timestamps,
            buffers: SlotMap::new(BufferHandle::KIND),
            textures: SlotMap::new(TextureHandle::KIND),
            samplers: SlotMap::new(SamplerHandle::KIND),
            shaders: SlotMap::new(ShaderHandle::KIND),
            bind_group_layouts: SlotMap::new(BindGroupLayoutHandle::KIND),
            bind_groups: SlotMap::new(BindGroupHandle::KIND),
            render_pipelines: SlotMap::new(RenderPipelineHandle::KIND),
            compute_pipelines: SlotMap::new(ComputePipelineHandle::KIND),
        })
    }

    /// Returns `true` if the underlying GPU device has reported loss (or simulated loss).
    #[must_use]
    pub fn is_device_lost(&self) -> bool {
        self.device_lost.load(Ordering::SeqCst)
    }

    /// Current device recovery epoch (`0` initially, incremented on each [`Self::recreate_device`]).
    #[must_use]
    pub const fn recovery_epoch(&self) -> u32 {
        self.recovery_epoch
    }

    #[inline]
    pub(crate) const fn raw_device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Total CPU bytes currently retained for device-loss recovery of uploaded buffers and textures.
    #[must_use]
    pub const fn retained_cpu_bytes(&self) -> u64 {
        self.retained_cpu_bytes
    }

    /// Marks the device as lost for deterministic recovery testing without crashing the driver.
    pub fn simulate_device_loss(&self) {
        self.device_lost.store(true, Ordering::SeqCst);
    }

    /// Drops any retained CPU shadow copy for `texture` to free host/Wasm linear memory.
    ///
    /// After calling this, the GPU texture continues working normally, but if device loss
    /// occurs later the caller must re-upload its texels after [`Self::recreate_device`].
    pub fn drop_retained_texture_copy(&mut self, handle: TextureHandle) -> Result<u64, GpuError> {
        let entry = self.textures.get_mut(handle.index(), handle.generation())?;
        let mut freed = 0u64;
        for (_, bytes) in entry.retained_mips.drain(..) {
            freed = freed.saturating_add(u64::try_from(bytes.len()).unwrap_or(0));
        }
        self.retained_cpu_bytes = self.retained_cpu_bytes.saturating_sub(freed);
        Ok(freed)
    }

    /// Re-negotiates a fresh `wgpu::Device`/`Queue` using the saved [`NegotiationPolicy`] and
    /// recreates every live GPU resource in dependency order behind its **unchanged**
    /// generational handle.
    pub async fn recreate_device(&mut self) -> Result<RecoveryReport, GpuError> {
        let adapter = request_adapter(&self.instance, None, &self.policy).await?;
        let probe = AdapterProbe::from_adapter(&adapter);
        #[cfg(not(target_family = "wasm"))]
        validate_expected_backend_env(
            probe.backend,
            &probe.adapter_name,
            std::env::var_os("PATINA_EXPECT_GPU_BACKEND").as_deref(),
        )?;
        let plan = plan_device_request(&probe, &self.policy);

        let ((device, queue), forced_compat, fallback_reason) = match request_device_attempt(
            &adapter,
            &self.policy.device_label,
            &plan.primary,
        )
        .await
        {
            Ok(pair) => (
                pair,
                plan.primary.forced_compat,
                plan.primary.fallback_reason.clone(),
            ),
            Err(primary_err) => {
                if let Some(retry) = &plan.reduced_retry {
                    match request_device_attempt(&adapter, &self.policy.device_label, retry).await {
                        Ok(pair) => (
                            pair,
                            retry.forced_compat,
                            Some(format!(
                                "{} (primary error: {primary_err})",
                                retry
                                    .fallback_reason
                                    .as_deref()
                                    .unwrap_or("reduced profile")
                            )),
                        ),
                        Err(retry_err) => {
                            return Err(GpuError::DeviceRequest {
                                primary: primary_err,
                                fallback: Some(retry_err),
                            });
                        }
                    }
                } else {
                    return Err(GpuError::DeviceRequest {
                        primary: primary_err,
                        fallback: None,
                    });
                }
            }
        };

        let device_lost = Arc::new(AtomicBool::new(false));
        let lost_flag = Arc::clone(&device_lost);
        device.set_device_lost_callback(move |reason, message| {
            lost_flag.store(true, Ordering::SeqCst);
            log::error!("engine_gpu device lost ({reason:?}): {message}");
        });
        if !cfg!(debug_assertions) {
            device.on_uncaptured_error(Arc::new(|err: wgpu::Error| {
                log::error!("engine_gpu uncaptured GPU error: {err}");
            }));
        }

        let granted_features = device.features();
        let granted_limits = device.limits();
        let capabilities = freeze_capabilities(
            &probe,
            &self.policy,
            granted_features,
            &granted_limits,
            forced_compat,
            fallback_reason,
        );
        let report = DiagnosticReport::build(
            capabilities.clone(),
            probe.driver.clone(),
            probe.driver_info.clone(),
        );

        let timestamps = capabilities
            .has_timestamps
            .then(|| TimestampPool::new(&device, &queue));

        // Pre-validate and stage ALL live GPU resources against the new device/capabilities
        // BEFORE mutating `self`, so a mid-way error never leaves torn cross-device handles.
        let live_buffers: Vec<(u32, u32, BufferDesc, Option<Vec<u8>>)> = self
            .buffers
            .iter_live()
            .map(|(i, g, e)| (i, g, e.desc.clone(), e.retained_bytes.clone()))
            .collect();
        for (_, _, desc, _) in &live_buffers {
            Self::validate_buffer_desc(&capabilities, desc)?;
        }

        struct TextureSnapshot {
            idx: u32,
            generation: u32,
            desc: TextureDesc,
            retained_mips: Vec<(u32, Vec<u8>)>,
        }
        let live_textures: Vec<TextureSnapshot> = self
            .textures
            .iter_live()
            .map(|(idx, generation, entry)| TextureSnapshot {
                idx,
                generation,
                desc: entry.desc.clone(),
                retained_mips: entry.retained_mips.clone(),
            })
            .collect();
        for snap in &live_textures {
            Self::validate_texture_desc(
                &adapter,
                &capabilities,
                self.policy.force_tier0_compat,
                &snap.desc,
            )?;
        }

        let live_samplers: Vec<(u32, u32, SamplerDesc)> = self
            .samplers
            .iter_live()
            .map(|(i, g, e)| (i, g, e.desc.clone()))
            .collect();
        let live_shaders: Vec<(
            u32,
            u32,
            ShaderDesc,
            std::collections::BTreeMap<String, EntryPointMeta>,
        )> = self
            .shaders
            .iter_live()
            .map(|(i, g, e)| (i, g, e.desc.clone(), e.entry_points.clone()))
            .collect();
        let live_bgls: Vec<(u32, u32, BindGroupLayoutDesc)> = self
            .bind_group_layouts
            .iter_live()
            .map(|(i, g, e)| (i, g, e.desc.clone()))
            .collect();
        let live_bgs: Vec<(u32, u32, BindGroupDesc, BindGroupLayoutDesc)> = self
            .bind_groups
            .iter_live()
            .map(|(i, g, e)| (i, g, e.desc.clone(), e.layout_desc.clone()))
            .collect();
        let live_rpipes: Vec<(
            u32,
            u32,
            RenderPipelineDesc,
            RenderPipelineExt,
            ShaderDesc,
            Vec<BindGroupLayoutDesc>,
        )> = self
            .render_pipelines
            .iter_live()
            .map(|(i, g, e)| {
                (
                    i,
                    g,
                    e.desc.clone(),
                    e.ext,
                    e.shader_desc.clone(),
                    e.layout_descs.clone(),
                )
            })
            .collect();
        let live_cpipes: Vec<(
            u32,
            u32,
            ComputePipelineDesc,
            ShaderDesc,
            Vec<BindGroupLayoutDesc>,
        )> = self
            .compute_pipelines
            .iter_live()
            .map(|(i, g, e)| {
                (
                    i,
                    g,
                    e.desc.clone(),
                    e.shader_desc.clone(),
                    e.layout_descs.clone(),
                )
            })
            .collect();

        // 1. Stage buffers and restore 4-byte-aligned retained CPU bytes.
        let mut restored_buffer_uploads = 0u32;
        let mut staged_buffers = Vec::with_capacity(live_buffers.len());
        let align_usize = usize::try_from(wgpu::COPY_BUFFER_ALIGNMENT).unwrap_or(4);
        for (idx, generation, desc, retained) in &live_buffers {
            let raw = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&desc.label),
                size: desc.size_bytes,
                usage: desc.usage.to_wgpu(),
                mapped_at_creation: false,
            });
            if let Some(bytes) = retained
                && desc.usage.contains(BufferUsage::COPY_DST)
            {
                let aligned_len = bytes.len() - (bytes.len() % align_usize);
                if aligned_len > 0 {
                    queue.write_buffer(&raw, 0, &bytes[..aligned_len]);
                    restored_buffer_uploads = restored_buffer_uploads.saturating_add(1);
                }
            }
            staged_buffers.push((
                *idx,
                *generation,
                BufferEntry {
                    raw,
                    desc: desc.clone(),
                    retained_bytes: retained.clone(),
                },
            ));
        }

        // 2. Stage textures and restore retained CPU mip levels.
        let mut restored_texture_uploads = 0u32;
        let mut staged_textures = Vec::with_capacity(live_textures.len());
        for snap in &live_textures {
            let desc = &snap.desc;
            let raw = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&desc.label),
                size: wgpu::Extent3d {
                    width: desc.width,
                    height: desc.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: desc.mip_levels.max(1),
                sample_count: desc.sample_count.max(1),
                dimension: wgpu::TextureDimension::D2,
                format: desc.format.to_wgpu(),
                usage: desc.usage.to_wgpu(),
                view_formats: &[],
            });
            if desc.usage.contains(TextureUsage::COPY_DST)
                && desc.sample_count.max(1) == 1
                && let Some(bpp) = desc.format.bytes_per_texel()
            {
                for (mip_level, bytes) in &snap.retained_mips {
                    let (mw, mh) = mip_extent_2d(desc.width, desc.height, *mip_level);
                    if let Ok((bpr, expected)) = checked_texture_byte_size(&desc.label, mw, mh, bpp)
                        && u64::try_from(bytes.len()).ok() == Some(expected)
                    {
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &raw,
                                mip_level: *mip_level,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            bytes,
                            wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(bpr),
                                rows_per_image: Some(mh),
                            },
                            wgpu::Extent3d {
                                width: mw,
                                height: mh,
                                depth_or_array_layers: 1,
                            },
                        );
                        restored_texture_uploads = restored_texture_uploads.saturating_add(1);
                    }
                }
            }
            let view = raw.create_view(&wgpu::TextureViewDescriptor::default());
            staged_textures.push((
                snap.idx,
                snap.generation,
                TextureEntry {
                    raw,
                    view,
                    desc: desc.clone(),
                    retained_mips: snap.retained_mips.clone(),
                },
            ));
        }

        // 3. Stage samplers.
        let mut staged_samplers = Vec::with_capacity(live_samplers.len());
        for (idx, generation, desc) in &live_samplers {
            let raw = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(&desc.label),
                address_mode_u: desc.address_u.to_wgpu(),
                address_mode_v: desc.address_v.to_wgpu(),
                address_mode_w: desc.address_w.to_wgpu(),
                mag_filter: desc.mag_filter.to_wgpu(),
                min_filter: desc.min_filter.to_wgpu(),
                mipmap_filter: desc.mipmap_filter.to_wgpu_mipmap(),
                compare: desc.compare.map(CompareOp::to_wgpu),
                ..wgpu::SamplerDescriptor::default()
            });
            staged_samplers.push((
                *idx,
                *generation,
                SamplerEntry {
                    raw,
                    desc: desc.clone(),
                },
            ));
        }

        // 4. Stage shaders.
        let mut staged_shaders = Vec::with_capacity(live_shaders.len());
        for (idx, generation, desc, entry_points) in &live_shaders {
            let raw = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&desc.label),
                source: wgpu::ShaderSource::Wgsl(desc.wgsl.as_str().into()),
            });
            staged_shaders.push((
                *idx,
                *generation,
                ShaderEntry {
                    raw,
                    desc: desc.clone(),
                    entry_points: entry_points.clone(),
                },
            ));
        }

        // 5. Stage bind group layouts.
        let mut staged_bgls = Vec::with_capacity(live_bgls.len());
        for (idx, generation, desc) in &live_bgls {
            let raw = Self::build_bind_group_layout_on(&device, &capabilities, desc)?;
            staged_bgls.push((
                *idx,
                *generation,
                BindGroupLayoutEntryGpu {
                    raw,
                    desc: desc.clone(),
                },
            ));
        }

        // 6. Stage bind groups (falling back to retained layout_desc if BGL handle was destroyed,
        //    and pruning retired/superseded bind groups whose underlying buffer/texture/sampler
        //    was already destroyed before device loss).
        let mut staged_bgs = Vec::with_capacity(live_bgs.len());
        let mut orphaned_bgs = Vec::new();
        for (idx, generation, desc, layout_desc) in &live_bgs {
            let live_bgl = staged_bgls
                .iter()
                .find(|(i, g, _)| *i == desc.layout.index() && *g == desc.layout.generation());
            let ephemeral_bgl;
            let (raw_bgl, eff_layout_desc) = if let Some((_, _, entry)) = live_bgl {
                (&entry.raw, &entry.desc)
            } else {
                ephemeral_bgl =
                    Self::build_bind_group_layout_on(&device, &capabilities, layout_desc)?;
                (&ephemeral_bgl, layout_desc)
            };
            let bg_res = Self::build_bind_group_on(
                &device,
                &capabilities,
                raw_bgl,
                eff_layout_desc,
                desc,
                |h| {
                    staged_buffers
                        .iter()
                        .find(|(i, g, _)| *i == h.index() && *g == h.generation())
                        .map(|(_, _, e)| (&e.raw, &e.desc))
                        .ok_or(GpuError::InvalidHandle {
                            kind: "buffer",
                            index: h.index(),
                            generation: h.generation(),
                        })
                },
                |h| {
                    staged_textures
                        .iter()
                        .find(|(i, g, _)| *i == h.index() && *g == h.generation())
                        .map(|(_, _, e)| (&e.view, &e.desc))
                        .ok_or(GpuError::InvalidHandle {
                            kind: "texture",
                            index: h.index(),
                            generation: h.generation(),
                        })
                },
                |h| {
                    staged_samplers
                        .iter()
                        .find(|(i, g, _)| *i == h.index() && *g == h.generation())
                        .map(|(_, _, e)| (&e.raw, &e.desc))
                        .ok_or(GpuError::InvalidHandle {
                            kind: "sampler",
                            index: h.index(),
                            generation: h.generation(),
                        })
                },
            );
            match bg_res {
                Ok(raw) => {
                    staged_bgs.push((
                        *idx,
                        *generation,
                        BindGroupEntryGpu {
                            raw,
                            desc: desc.clone(),
                            layout_desc: eff_layout_desc.clone(),
                        },
                    ));
                }
                Err(GpuError::InvalidHandle {
                    kind: "buffer" | "texture" | "sampler",
                    ..
                }) => {
                    orphaned_bgs.push((*idx, *generation));
                }
                Err(err) => return Err(err),
            }
        }

        // 7. Stage render pipelines (falling back to retained shader_desc/layout_descs if destroyed).
        let mut staged_rpipes = Vec::with_capacity(live_rpipes.len());
        for (idx, generation, desc, ext, shader_desc, layout_descs) in &live_rpipes {
            let live_sh = staged_shaders
                .iter()
                .find(|(i, g, _)| *i == desc.shader.index() && *g == desc.shader.generation());
            let ephemeral_sh;
            let (raw_sh, eff_sh_desc) = if let Some((_, _, entry)) = live_sh {
                (&entry.raw, entry.desc.clone())
            } else {
                ephemeral_sh = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(&shader_desc.label),
                    source: wgpu::ShaderSource::Wgsl(shader_desc.wgsl.as_str().into()),
                });
                (&ephemeral_sh, shader_desc.clone())
            };
            let mut ephemeral_bgls = Vec::new();
            for (bi, &bgl_h) in desc.bind_group_layouts.iter().enumerate() {
                if !staged_bgls
                    .iter()
                    .any(|(i, g, _)| *i == bgl_h.index() && *g == bgl_h.generation())
                {
                    let l_desc = layout_descs.get(bi).ok_or(GpuError::InvalidHandle {
                        kind: "bind_group_layout",
                        index: bgl_h.index(),
                        generation: bgl_h.generation(),
                    })?;
                    ephemeral_bgls.push((
                        bi,
                        Self::build_bind_group_layout_on(&device, &capabilities, l_desc)?,
                    ));
                }
            }
            let mut bgl_refs = Vec::with_capacity(desc.bind_group_layouts.len());
            for (bi, &bgl_h) in desc.bind_group_layouts.iter().enumerate() {
                if let Some((_, _, entry)) = staged_bgls
                    .iter()
                    .find(|(i, g, _)| *i == bgl_h.index() && *g == bgl_h.generation())
                {
                    bgl_refs.push(&entry.raw);
                } else if let Some((_, raw_l)) = ephemeral_bgls.iter().find(|(i, _)| *i == bi) {
                    bgl_refs.push(raw_l);
                }
            }
            let raw = Self::compile_render_pipeline_on(
                &device,
                &capabilities,
                desc,
                ext,
                raw_sh,
                &bgl_refs,
                layout_descs,
            )?;
            staged_rpipes.push((
                *idx,
                *generation,
                RenderPipelineEntry {
                    raw,
                    desc: desc.clone(),
                    ext: *ext,
                    shader_desc: eff_sh_desc,
                    layout_descs: layout_descs.clone(),
                },
            ));
        }

        // 8. Stage compute pipelines (falling back to retained shader_desc/layout_descs if destroyed).
        let mut staged_cpipes = Vec::with_capacity(live_cpipes.len());
        for (idx, generation, desc, shader_desc, layout_descs) in &live_cpipes {
            let live_sh = staged_shaders
                .iter()
                .find(|(i, g, _)| *i == desc.shader.index() && *g == desc.shader.generation());
            let ephemeral_sh;
            let (raw_sh, eff_sh_desc, ep_meta) = if let Some((_, _, entry)) = live_sh {
                let meta = entry
                    .entry_points
                    .get(&desc.entry_point)
                    .copied()
                    .filter(|m| m.stage == wgpu::naga::ShaderStage::Compute)
                    .ok_or_else(|| GpuError::InvalidDescriptor {
                        field: "ComputePipelineDesc.entry_point",
                        detail: format!(
                            "compute pipeline `{}` missing @compute entry point `{}` during recovery",
                            desc.label, desc.entry_point
                        ),
                    })?;
                (&entry.raw, entry.desc.clone(), Some(meta))
            } else {
                ephemeral_sh = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(&shader_desc.label),
                    source: wgpu::ShaderSource::Wgsl(shader_desc.wgsl.as_str().into()),
                });
                (&ephemeral_sh, shader_desc.clone(), None)
            };
            let mut ephemeral_bgls = Vec::new();
            for (bi, &bgl_h) in desc.bind_group_layouts.iter().enumerate() {
                if !staged_bgls
                    .iter()
                    .any(|(i, g, _)| *i == bgl_h.index() && *g == bgl_h.generation())
                {
                    let l_desc = layout_descs.get(bi).ok_or(GpuError::InvalidHandle {
                        kind: "bind_group_layout",
                        index: bgl_h.index(),
                        generation: bgl_h.generation(),
                    })?;
                    ephemeral_bgls.push((
                        bi,
                        Self::build_bind_group_layout_on(&device, &capabilities, l_desc)?,
                    ));
                }
            }
            let mut bgl_refs = Vec::with_capacity(desc.bind_group_layouts.len());
            for (bi, &bgl_h) in desc.bind_group_layouts.iter().enumerate() {
                if let Some((_, _, entry)) = staged_bgls
                    .iter()
                    .find(|(i, g, _)| *i == bgl_h.index() && *g == bgl_h.generation())
                {
                    bgl_refs.push(&entry.raw);
                } else if let Some((_, raw_l)) = ephemeral_bgls.iter().find(|(i, _)| *i == bi) {
                    bgl_refs.push(raw_l);
                }
            }
            let raw = Self::compile_compute_pipeline_on(
                &device,
                &capabilities,
                desc,
                raw_sh,
                ep_meta,
                &bgl_refs,
                layout_descs,
            )?;
            staged_cpipes.push((
                *idx,
                *generation,
                ComputePipelineEntry {
                    raw,
                    desc: desc.clone(),
                    shader_desc: eff_sh_desc,
                    layout_descs: layout_descs.clone(),
                },
            ));
        }

        // 9. Commit all staged resources atomically behind existing stable handles.
        self.adapter = adapter;
        self.device = device;
        self.queue = queue;
        self.device_lost = device_lost;
        self.capabilities = capabilities;
        self.report = report;
        self.timestamps = timestamps;

        let recreated_buffers = u32::try_from(staged_buffers.len()).unwrap_or(u32::MAX);
        let recreated_textures = u32::try_from(staged_textures.len()).unwrap_or(u32::MAX);
        let recreated_samplers = u32::try_from(staged_samplers.len()).unwrap_or(u32::MAX);
        let recreated_shaders = u32::try_from(staged_shaders.len()).unwrap_or(u32::MAX);
        let recreated_bind_group_layouts = u32::try_from(staged_bgls.len()).unwrap_or(u32::MAX);
        let recreated_bind_groups = u32::try_from(staged_bgs.len()).unwrap_or(u32::MAX);
        let recreated_render_pipelines = u32::try_from(staged_rpipes.len()).unwrap_or(u32::MAX);
        let recreated_compute_pipelines = u32::try_from(staged_cpipes.len()).unwrap_or(u32::MAX);

        for (idx, generation, entry) in staged_buffers {
            let _ = self.buffers.replace(idx, generation, entry)?;
        }
        for (idx, generation, entry) in staged_textures {
            let _ = self.textures.replace(idx, generation, entry)?;
        }
        for (idx, generation, entry) in staged_samplers {
            let _ = self.samplers.replace(idx, generation, entry)?;
        }
        for (idx, generation, entry) in staged_shaders {
            let _ = self.shaders.replace(idx, generation, entry)?;
        }
        for (idx, generation, entry) in staged_bgls {
            let _ = self.bind_group_layouts.replace(idx, generation, entry)?;
        }
        for (idx, generation, entry) in staged_bgs {
            let _ = self.bind_groups.replace(idx, generation, entry)?;
        }
        for (idx, generation) in orphaned_bgs {
            let _ = self.bind_groups.remove(idx, generation);
        }
        for (idx, generation, entry) in staged_rpipes {
            let _ = self.render_pipelines.replace(idx, generation, entry)?;
        }
        for (idx, generation, entry) in staged_cpipes {
            let _ = self.compute_pipelines.replace(idx, generation, entry)?;
        }

        self.recovery_epoch = self.recovery_epoch.saturating_add(1);
        Ok(RecoveryReport {
            recovery_epoch: self.recovery_epoch,
            recreated_buffers,
            restored_buffer_uploads,
            recreated_textures,
            restored_texture_uploads,
            recreated_samplers,
            recreated_shaders,
            recreated_bind_group_layouts,
            recreated_bind_groups,
            recreated_render_pipelines,
            recreated_compute_pipelines,
        })
    }

    /// Blocking convenience wrapper around [`Self::recreate_device`] on non-Wasm platforms.
    #[cfg(not(target_family = "wasm"))]
    pub fn recreate_device_blocking(&mut self) -> Result<RecoveryReport, GpuError> {
        pollster::block_on(self.recreate_device())
    }

    /// Frozen startup capability snapshot.
    #[must_use]
    pub fn capabilities(&self) -> &GpuCapabilities {
        &self.capabilities
    }

    /// Structured diagnostic report for logging, Studio diagnostics, and MCP read parity.
    #[must_use]
    pub fn diagnostic_report(&self) -> &DiagnosticReport {
        &self.report
    }

    /// Snapshot of currently live resource handle counts.
    #[must_use]
    pub fn resource_stats(&self) -> ResourceStats {
        ResourceStats {
            buffers: self.buffers.live_count(),
            textures: self.textures.live_count(),
            samplers: self.samplers.live_count(),
            shaders: self.shaders.live_count(),
            bind_group_layouts: self.bind_group_layouts.live_count(),
            bind_groups: self.bind_groups.live_count(),
            render_pipelines: self.render_pipelines.live_count(),
            compute_pipelines: self.compute_pipelines.live_count(),
        }
    }

    /// Fixed-width (`u32`/`u64`, zero `usize`) live and high-water GPU/CPU memory telemetry.
    #[must_use]
    pub fn memory_stats(&self) -> ResourceMemoryStats {
        ResourceMemoryStats {
            live_buffer_bytes: self.live_buffer_bytes,
            peak_buffer_bytes: self.peak_buffer_bytes,
            live_texture_bytes: self.live_texture_bytes,
            peak_texture_bytes: self.peak_texture_bytes,
            retained_cpu_bytes: self.retained_cpu_bytes,
            recovery_epoch: self.recovery_epoch,
        }
    }

    /// Resets [`ResourceMemoryStats::peak_buffer_bytes`] and [`ResourceMemoryStats::peak_texture_bytes`]
    /// back to the currently live byte totals.
    pub const fn reset_memory_peaks(&mut self) {
        self.peak_buffer_bytes = self.live_buffer_bytes;
        self.peak_texture_bytes = self.live_texture_bytes;
    }

    /// Executes `init_fn` transactionally: if `init_fn` returns `Err`, every GPU resource handle
    /// newly allocated during `init_fn` (and still live on `self`) is automatically destroyed in
    /// reverse dependency order (`compute_pipelines`, `render_pipelines`, `bind_groups`,
    /// `bind_group_layouts`, `shaders`, `samplers`, `textures`, `buffers`), leaving pre-existing
    /// handles untouched.
    pub fn run_transactional<T, F>(&mut self, init_fn: F) -> Result<T, GpuError>
    where
        F: FnOnce(&mut Self) -> Result<T, GpuError>,
    {
        use std::collections::BTreeSet;

        let before_cp: BTreeSet<(u32, u32)> = self
            .compute_pipelines
            .iter_live()
            .map(|(i, g, _)| (i, g))
            .collect();
        let before_rp: BTreeSet<(u32, u32)> = self
            .render_pipelines
            .iter_live()
            .map(|(i, g, _)| (i, g))
            .collect();
        let before_bg: BTreeSet<(u32, u32)> = self
            .bind_groups
            .iter_live()
            .map(|(i, g, _)| (i, g))
            .collect();
        let before_bgl: BTreeSet<(u32, u32)> = self
            .bind_group_layouts
            .iter_live()
            .map(|(i, g, _)| (i, g))
            .collect();
        let before_sh: BTreeSet<(u32, u32)> =
            self.shaders.iter_live().map(|(i, g, _)| (i, g)).collect();
        let before_sa: BTreeSet<(u32, u32)> =
            self.samplers.iter_live().map(|(i, g, _)| (i, g)).collect();
        let before_tx: BTreeSet<(u32, u32)> =
            self.textures.iter_live().map(|(i, g, _)| (i, g)).collect();
        let before_bf: BTreeSet<(u32, u32)> =
            self.buffers.iter_live().map(|(i, g, _)| (i, g)).collect();

        let saved_peak_buf = self.peak_buffer_bytes;
        let saved_peak_tex = self.peak_texture_bytes;
        match init_fn(self) {
            Ok(val) => Ok(val),
            Err(err) => {
                let new_cp: Vec<(u32, u32)> = self
                    .compute_pipelines
                    .iter_live()
                    .map(|(i, g, _)| (i, g))
                    .filter(|h| !before_cp.contains(h))
                    .collect();
                for (i, g) in new_cp.into_iter().rev() {
                    let _ =
                        self.destroy_compute_pipeline(ComputePipelineHandle::from_raw_parts(i, g));
                }
                let new_rp: Vec<(u32, u32)> = self
                    .render_pipelines
                    .iter_live()
                    .map(|(i, g, _)| (i, g))
                    .filter(|h| !before_rp.contains(h))
                    .collect();
                for (i, g) in new_rp.into_iter().rev() {
                    let _ =
                        self.destroy_render_pipeline(RenderPipelineHandle::from_raw_parts(i, g));
                }
                let new_bg: Vec<(u32, u32)> = self
                    .bind_groups
                    .iter_live()
                    .map(|(i, g, _)| (i, g))
                    .filter(|h| !before_bg.contains(h))
                    .collect();
                for (i, g) in new_bg.into_iter().rev() {
                    let _ = self.destroy_bind_group(BindGroupHandle::from_raw_parts(i, g));
                }
                let new_bgl: Vec<(u32, u32)> = self
                    .bind_group_layouts
                    .iter_live()
                    .map(|(i, g, _)| (i, g))
                    .filter(|h| !before_bgl.contains(h))
                    .collect();
                for (i, g) in new_bgl.into_iter().rev() {
                    let _ =
                        self.destroy_bind_group_layout(BindGroupLayoutHandle::from_raw_parts(i, g));
                }
                let new_sh: Vec<(u32, u32)> = self
                    .shaders
                    .iter_live()
                    .map(|(i, g, _)| (i, g))
                    .filter(|h| !before_sh.contains(h))
                    .collect();
                for (i, g) in new_sh.into_iter().rev() {
                    let _ = self.destroy_shader(ShaderHandle::from_raw_parts(i, g));
                }
                let new_sa: Vec<(u32, u32)> = self
                    .samplers
                    .iter_live()
                    .map(|(i, g, _)| (i, g))
                    .filter(|h| !before_sa.contains(h))
                    .collect();
                for (i, g) in new_sa.into_iter().rev() {
                    let _ = self.destroy_sampler(SamplerHandle::from_raw_parts(i, g));
                }
                let new_tx: Vec<(u32, u32)> = self
                    .textures
                    .iter_live()
                    .map(|(i, g, _)| (i, g))
                    .filter(|h| !before_tx.contains(h))
                    .collect();
                for (i, g) in new_tx.into_iter().rev() {
                    let _ = self.destroy_texture(TextureHandle::from_raw_parts(i, g));
                }
                let new_bf: Vec<(u32, u32)> = self
                    .buffers
                    .iter_live()
                    .map(|(i, g, _)| (i, g))
                    .filter(|h| !before_bf.contains(h))
                    .collect();
                for (i, g) in new_bf.into_iter().rev() {
                    let _ = self.destroy_buffer(BufferHandle::from_raw_parts(i, g));
                }
                self.peak_buffer_bytes = saved_peak_buf.max(self.live_buffer_bytes);
                self.peak_texture_bytes = saved_peak_tex.max(self.live_texture_bytes);
                Err(err)
            }
        }
    }

    fn validate_buffer_desc(
        capabilities: &GpuCapabilities,
        desc: &BufferDesc,
    ) -> Result<(), GpuError> {
        if desc.usage.is_empty() {
            return Err(GpuError::InvalidDescriptor {
                field: "BufferDesc.usage",
                detail: format!("buffer `{}` must specify at least one usage", desc.label),
            });
        }
        if desc.usage.contains(BufferUsage::MAP_READ)
            && (desc.usage.to_wgpu()
                & !wgpu::BufferUsages::MAP_READ
                & !wgpu::BufferUsages::COPY_DST)
                != wgpu::BufferUsages::empty()
        {
            return Err(GpuError::InvalidDescriptor {
                field: "BufferDesc.usage",
                detail: format!(
                    "buffer `{}` combines MAP_READ with incompatible usages; WebGPU only allows MAP_READ with COPY_DST",
                    desc.label
                ),
            });
        }
        if desc.size_bytes == 0 {
            return Err(GpuError::InvalidDescriptor {
                field: "BufferDesc.size_bytes",
                detail: format!("buffer `{}` size_bytes must be > 0", desc.label),
            });
        }
        if desc.size_bytes > capabilities.max_buffer_size_bytes {
            return Err(GpuError::SizeOutOfBounds {
                label: desc.label.clone(),
                requested: desc.size_bytes,
                limit: capabilities.max_buffer_size_bytes,
            });
        }
        if desc.usage.contains(BufferUsage::STORAGE) && !capabilities.has_storage_buffers {
            return Err(GpuError::UnsupportedCapability {
                capability: "storage_buffers",
                active_tier: capabilities.tier,
                fix_hint: "use uniform buffers, vertex attributes, or data textures on Tier0WebGl2Compat",
            });
        }
        if desc.usage.contains(BufferUsage::INDIRECT) && !capabilities.has_indirect_draw {
            return Err(GpuError::UnsupportedCapability {
                capability: "indirect_draw",
                active_tier: capabilities.tier,
                fix_hint: "submit CPU-driven draw calls on Tier0WebGl2Compat",
            });
        }
        Ok(())
    }

    /// Creates a GPU buffer after validating size (`u64`) and capability requirements.
    pub fn create_buffer(&mut self, desc: &BufferDesc) -> Result<BufferHandle, GpuError> {
        Self::validate_buffer_desc(&self.capabilities, desc)?;

        let raw = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&desc.label),
            size: desc.size_bytes,
            usage: desc.usage.to_wgpu(),
            mapped_at_creation: false,
        });
        let (idx, generation) = self.buffers.insert(BufferEntry {
            raw,
            desc: desc.clone(),
            retained_bytes: None,
        })?;
        self.live_buffer_bytes = self.live_buffer_bytes.saturating_add(desc.size_bytes);
        if self.live_buffer_bytes > self.peak_buffer_bytes {
            self.peak_buffer_bytes = self.live_buffer_bytes;
        }
        Ok(BufferHandle::from_raw_parts(idx, generation))
    }

    /// Creates a GPU buffer and immediately uploads initial bytes (sets `COPY_DST` automatically).
    pub fn create_buffer_init(
        &mut self,
        label: impl Into<String>,
        usage: BufferUsage,
        data: &[u8],
    ) -> Result<BufferHandle, GpuError> {
        let size_bytes = u64::try_from(data.len()).map_err(|_| GpuError::ArithmeticOverflow {
            context: "create_buffer_init::size_bytes",
        })?;
        let desc = BufferDesc {
            label: label.into(),
            size_bytes,
            usage: usage | BufferUsage::COPY_DST,
        };
        let handle = self.create_buffer(&desc)?;
        if let Err(err) = self.write_buffer(handle, 0, data) {
            let _ = self.destroy_buffer(handle);
            return Err(err);
        }
        Ok(handle)
    }

    /// Uploads `data` to `handle` at fixed-width `u64` byte `offset`.
    /// Writes tightly packed bytes to `handle` at `offset` without allocating a new CPU
    /// device-loss recovery shadow copy (used by transient per-frame [`crate::DynamicBufferRing`]
    /// uploads so ephemeral ring buffers never starve persistent texture/buffer recovery budget).
    pub fn write_buffer_transient(
        &mut self,
        handle: BufferHandle,
        offset: u64,
        data: &[u8],
    ) -> Result<(), GpuError> {
        self.write_buffer_inner(handle, offset, data, false)
    }

    /// Uploads CPU bytes to an existing `COPY_DST` buffer at `offset` (both `offset` and
    /// `data.len()` must be multiples of `wgpu::COPY_BUFFER_ALIGNMENT` = 4 bytes).
    ///
    /// When `self.policy.max_retained_recovery_bytes` permits, retains a CPU shadow copy
    /// so [`Self::recreate_device`] can automatically restore the buffer after device loss.
    pub fn write_buffer(
        &mut self,
        handle: BufferHandle,
        offset: u64,
        data: &[u8],
    ) -> Result<(), GpuError> {
        self.write_buffer_inner(handle, offset, data, true)
    }

    fn write_buffer_inner(
        &mut self,
        handle: BufferHandle,
        offset: u64,
        data: &[u8],
        retain_for_recovery: bool,
    ) -> Result<(), GpuError> {
        let entry = self.buffers.get_mut(handle.index(), handle.generation())?;
        if !entry.desc.usage.contains(BufferUsage::COPY_DST) {
            return Err(GpuError::InvalidDescriptor {
                field: "BufferDesc.usage",
                detail: format!(
                    "buffer `{}` lacks COPY_DST usage required for write_buffer",
                    entry.desc.label
                ),
            });
        }
        let len_u64 = u64::try_from(data.len()).map_err(|_| GpuError::ArithmeticOverflow {
            context: "write_buffer::len_u64",
        })?;
        checked_buffer_range(&entry.desc.label, offset, len_u64, entry.desc.size_bytes)?;
        if !offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) {
            return Err(GpuError::InvalidDescriptor {
                field: "offset",
                detail: format!(
                    "write_buffer offset {offset} must be a multiple of {} bytes",
                    wgpu::COPY_BUFFER_ALIGNMENT
                ),
            });
        }
        if !len_u64.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) {
            return Err(GpuError::InvalidDescriptor {
                field: "data.len()",
                detail: format!(
                    "write_buffer length {len_u64} must be a multiple of {} bytes",
                    wgpu::COPY_BUFFER_ALIGNMENT
                ),
            });
        }
        if data.is_empty() {
            return Ok(());
        }
        self.queue.write_buffer(&entry.raw, offset, data);

        // Maintain optional CPU recovery shadow copy within configured byte budget.
        let buf_size = entry.desc.size_bytes;
        if let (Ok(buf_usize), Ok(off_usize)) = (usize::try_from(buf_size), usize::try_from(offset))
        {
            if let Some(existing) = entry.retained_bytes.as_mut() {
                if off_usize + data.len() <= existing.len() {
                    existing[off_usize..off_usize + data.len()].copy_from_slice(data);
                }
            } else if retain_for_recovery
                && self
                    .retained_cpu_bytes
                    .checked_add(buf_size)
                    .is_some_and(|total| total <= self.policy.max_retained_recovery_bytes)
            {
                let mut shadow = vec![0u8; buf_usize];
                shadow[off_usize..off_usize + data.len()].copy_from_slice(data);
                entry.retained_bytes = Some(shadow);
                self.retained_cpu_bytes = self.retained_cpu_bytes.saturating_add(buf_size);
            }
        }
        Ok(())
    }

    /// Destroys a buffer handle and invalidates all copies of that generation.
    pub fn destroy_buffer(&mut self, handle: BufferHandle) -> Result<(), GpuError> {
        let entry = self.buffers.remove(handle.index(), handle.generation())?;
        self.live_buffer_bytes = self.live_buffer_bytes.saturating_sub(entry.desc.size_bytes);
        if let Some(retained) = entry.retained_bytes {
            let freed = u64::try_from(retained.len()).unwrap_or(0);
            self.retained_cpu_bytes = self.retained_cpu_bytes.saturating_sub(freed);
        }
        entry.raw.destroy();
        Ok(())
    }

    fn validate_texture_desc(
        adapter: &wgpu::Adapter,
        capabilities: &GpuCapabilities,
        forced_tier0_compat: bool,
        desc: &TextureDesc,
    ) -> Result<u32, GpuError> {
        if desc.usage.is_empty() {
            return Err(GpuError::InvalidDescriptor {
                field: "TextureDesc.usage",
                detail: format!("texture `{}` must specify at least one usage", desc.label),
            });
        }
        if desc.width == 0 || desc.height == 0 {
            return Err(GpuError::InvalidDescriptor {
                field: "TextureDesc.dimensions",
                detail: format!(
                    "texture `{}` dimensions must be non-zero, got {}x{}",
                    desc.label, desc.width, desc.height
                ),
            });
        }
        let max_dim = u64::from(capabilities.max_texture_dimension_2d);
        if u64::from(desc.width) > max_dim {
            return Err(GpuError::SizeOutOfBounds {
                label: format!("{}.width", desc.label),
                requested: u64::from(desc.width),
                limit: max_dim,
            });
        }
        if u64::from(desc.height) > max_dim {
            return Err(GpuError::SizeOutOfBounds {
                label: format!("{}.height", desc.label),
                requested: u64::from(desc.height),
                limit: max_dim,
            });
        }
        if desc.usage.contains(TextureUsage::STORAGE) {
            if !capabilities.has_storage_buffers {
                return Err(GpuError::UnsupportedCapability {
                    capability: "storage_textures",
                    active_tier: capabilities.tier,
                    fix_hint: "use render attachments or sampled textures on Tier0WebGl2Compat",
                });
            }
            if !desc.format.supports_storage() {
                return Err(GpuError::InvalidDescriptor {
                    field: "TextureDesc.format",
                    detail: format!(
                        "texture `{}` format {:?} does not support TextureUsage::STORAGE (use Rgba8Unorm, Rgba16Float, or Rgba32Float)",
                        desc.label, desc.format
                    ),
                });
            }
        }
        let samples = desc.sample_count.max(1);
        let mip_levels = desc.mip_levels.max(1);
        if samples != 1 {
            if samples != 4 {
                return Err(GpuError::InvalidDescriptor {
                    field: "TextureDesc.sample_count",
                    detail: format!(
                        "texture `{}` sample_count must be 1 or 4, got {samples}",
                        desc.label
                    ),
                });
            }
            if mip_levels > 1 {
                return Err(GpuError::InvalidDescriptor {
                    field: "TextureDesc.mip_levels",
                    detail: format!(
                        "multisampled texture `{}` requires mip_levels == 1, got {mip_levels}",
                        desc.label
                    ),
                });
            }
            if !desc.usage.contains(TextureUsage::RENDER_ATTACHMENT) {
                return Err(GpuError::InvalidDescriptor {
                    field: "TextureDesc.usage",
                    detail: format!(
                        "multisampled texture `{}` requires TextureUsage::RENDER_ATTACHMENT",
                        desc.label
                    ),
                });
            }
            if desc.usage.contains(TextureUsage::STORAGE) {
                return Err(GpuError::InvalidDescriptor {
                    field: "TextureDesc.usage",
                    detail: format!(
                        "multisampled texture `{}` cannot use TextureUsage::STORAGE",
                        desc.label
                    ),
                });
            }
            let webgl2_renderbuffer_msaa = forced_tier0_compat
                || (cfg!(target_family = "wasm")
                    && capabilities.backend == crate::capabilities::BackendKind::Gl);
            if webgl2_renderbuffer_msaa && desc.usage != TextureUsage::RENDER_ATTACHMENT {
                return Err(GpuError::InvalidDescriptor {
                    field: "TextureDesc.usage",
                    detail: format!(
                        "Tier0WebGl2Compat multisampled texture `{}` only supports TextureUsage::RENDER_ATTACHMENT (`renderbufferStorageMultisample`), got {:?}",
                        desc.label, desc.usage
                    ),
                });
            }
            let max_samples = match desc.format {
                TextureFormat::Rgba16Float => capabilities.max_msaa_samples_hdr,
                TextureFormat::Depth24Plus | TextureFormat::Depth32Float => {
                    capabilities.max_msaa_samples_rgba8
                }
                _ => capabilities.max_msaa_samples_rgba8,
            };
            if samples > max_samples {
                return Err(GpuError::UnsupportedCapability {
                    capability: "msaa_4x",
                    active_tier: capabilities.tier,
                    fix_hint: "fall back to sample_count = 1 when max_msaa_samples < 4",
                });
            }
        }
        if desc.format == TextureFormat::Rgba16Float
            && desc.usage.contains(TextureUsage::RENDER_ATTACHMENT)
            && !capabilities.has_hdr_render_targets
        {
            return Err(GpuError::UnsupportedCapability {
                capability: "hdr_render_targets",
                active_tier: capabilities.tier,
                fix_hint: "fall back to TextureFormat::Rgba8Unorm when has_hdr_render_targets is false",
            });
        }

        if desc.format == TextureFormat::Rgba32Float {
            if samples != 1 {
                return Err(GpuError::UnsupportedCapability {
                    capability: "rgba32float_msaa",
                    active_tier: capabilities.tier,
                    fix_hint: "use sample_count = 1 for TextureFormat::Rgba32Float",
                });
            }
            if desc.usage.contains(TextureUsage::RENDER_ATTACHMENT)
                && !adapter
                    .get_texture_format_features(wgpu::TextureFormat::Rgba32Float)
                    .allowed_usages
                    .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
            {
                return Err(GpuError::UnsupportedCapability {
                    capability: "rgba32float_render_target",
                    active_tier: capabilities.tier,
                    fix_hint: "this adapter cannot render to Rgba32Float (WebGL2 needs EXT_color_buffer_float); use Rgba16Float or Rgba8Unorm",
                });
            }
        }

        let max_mips = mip_level_count_2d(desc.width, desc.height);
        if mip_levels > max_mips {
            return Err(GpuError::InvalidDescriptor {
                field: "TextureDesc.mip_levels",
                detail: format!(
                    "texture `{}` mip_levels {mip_levels} exceeds max {max_mips} for {}x{}",
                    desc.label, desc.width, desc.height
                ),
            });
        }
        Ok(mip_levels)
    }

    /// Creates a 2D GPU texture after checking dimensions against queried adapter limits.
    pub fn create_texture(&mut self, desc: &TextureDesc) -> Result<TextureHandle, GpuError> {
        let mip_levels = Self::validate_texture_desc(
            &self.adapter,
            &self.capabilities,
            self.policy.force_tier0_compat,
            desc,
        )?;
        let raw = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&desc.label),
            size: wgpu::Extent3d {
                width: desc.width,
                height: desc.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_levels,
            sample_count: desc.sample_count.max(1),
            dimension: wgpu::TextureDimension::D2,
            format: desc.format.to_wgpu(),
            usage: desc.usage.to_wgpu(),
            view_formats: &[],
        });
        let view = raw.create_view(&wgpu::TextureViewDescriptor::default());
        let mut stored_desc = desc.clone();
        stored_desc.mip_levels = mip_levels;
        stored_desc.sample_count = desc.sample_count.max(1);
        let tex_bytes = estimate_texture_vram_bytes(&stored_desc);
        let (idx, generation) = self.textures.insert(TextureEntry {
            raw,
            view,
            desc: stored_desc,
            retained_mips: Vec::new(),
        })?;
        self.live_texture_bytes = self.live_texture_bytes.saturating_add(tex_bytes);
        if self.live_texture_bytes > self.peak_texture_bytes {
            self.peak_texture_bytes = self.live_texture_bytes;
        }
        Ok(TextureHandle::from_raw_parts(idx, generation))
    }

    /// Returns the stored [`TextureDesc`] for a live [`TextureHandle`].
    pub fn texture_desc(&self, handle: TextureHandle) -> Result<&TextureDesc, GpuError> {
        let entry = self.textures.get(handle.index(), handle.generation())?;
        Ok(&entry.desc)
    }

    #[inline]
    pub(crate) fn texture_desc_checked(
        &self,
        handle: TextureHandle,
    ) -> Result<&TextureDesc, GpuError> {
        self.texture_desc(handle)
    }

    /// Uploads tightly packed pixel data into mip 0 of a 2D texture.
    ///
    /// Retains a droppable CPU shadow copy within `policy.max_retained_recovery_bytes` for
    /// automatic restoration in [`Self::recreate_device`]. Call [`Self::drop_retained_texture_copy`]
    /// to release the CPU copy immediately when tight on memory.
    pub fn write_texture_2d(&mut self, handle: TextureHandle, data: &[u8]) -> Result<(), GpuError> {
        self.write_texture_2d_mip(handle, 0, data)
    }

    /// Uploads tightly packed pixel data into a specific `mip_level` (`0..desc.mip_levels`) of a
    /// 2D texture, retaining a droppable CPU shadow copy for device-loss recovery within budget.
    pub fn write_texture_2d_mip(
        &mut self,
        handle: TextureHandle,
        mip_level: u32,
        data: &[u8],
    ) -> Result<(), GpuError> {
        let entry = self.textures.get_mut(handle.index(), handle.generation())?;
        if entry.desc.sample_count.max(1) != 1 {
            return Err(GpuError::InvalidDescriptor {
                field: "TextureDesc.sample_count",
                detail: format!(
                    "cannot upload CPU bytes directly to multisampled texture `{}`",
                    entry.desc.label
                ),
            });
        }
        if !entry.desc.usage.contains(TextureUsage::COPY_DST) {
            return Err(GpuError::InvalidDescriptor {
                field: "TextureDesc.usage",
                detail: format!(
                    "texture `{}` lacks COPY_DST usage required for write_texture_2d_mip",
                    entry.desc.label
                ),
            });
        }
        let mip_count = entry.desc.mip_levels.max(1);
        if mip_level >= mip_count {
            return Err(GpuError::InvalidDescriptor {
                field: "mip_level",
                detail: format!(
                    "texture `{}` mip_level {mip_level} >= mip_levels {mip_count}",
                    entry.desc.label
                ),
            });
        }
        let bpp =
            entry
                .desc
                .format
                .bytes_per_texel()
                .ok_or_else(|| GpuError::InvalidDescriptor {
                    field: "TextureDesc.format",
                    detail: format!(
                        "cannot upload raw CPU bytes directly to depth format {:?}",
                        entry.desc.format
                    ),
                })?;
        let (mip_w, mip_h) = mip_extent_2d(entry.desc.width, entry.desc.height, mip_level);
        let (bytes_per_row, expected_bytes) =
            checked_texture_byte_size(&entry.desc.label, mip_w, mip_h, bpp)?;
        let actual_bytes = u64::try_from(data.len()).map_err(|_| GpuError::ArithmeticOverflow {
            context: "write_texture_2d_mip::actual_bytes",
        })?;
        if actual_bytes != expected_bytes {
            return Err(GpuError::InvalidDescriptor {
                field: "data.len()",
                detail: format!(
                    "texture `{}` mip {mip_level} expected {expected_bytes} bytes ({mip_w}x{mip_h}x{bpp}), got {actual_bytes}",
                    entry.desc.label
                ),
            });
        }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &entry.raw,
                mip_level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(mip_h),
            },
            wgpu::Extent3d {
                width: mip_w,
                height: mip_h,
                depth_or_array_layers: 1,
            },
        );

        let existing_slot = entry
            .retained_mips
            .iter()
            .position(|(lvl, _)| *lvl == mip_level);
        let prev_len = existing_slot
            .and_then(|pos| u64::try_from(entry.retained_mips[pos].1.len()).ok())
            .unwrap_or(0);
        let projected = self
            .retained_cpu_bytes
            .saturating_sub(prev_len)
            .checked_add(actual_bytes);
        if projected.is_some_and(|total| total <= self.policy.max_retained_recovery_bytes) {
            if let Some(pos) = existing_slot {
                entry.retained_mips[pos].1 = data.to_vec();
            } else {
                entry.retained_mips.push((mip_level, data.to_vec()));
            }
            self.retained_cpu_bytes = projected.unwrap_or(self.retained_cpu_bytes);
        }
        Ok(())
    }

    /// Uploads a `width x height` texel rectangle at `origin` into mip `mip_level`, reading rows
    /// `bytes_per_row` apart from `data` (rows may be padded; `bytes_per_row` must be a multiple
    /// of the texel size and cover `width` texels).
    ///
    /// When a CPU copy of that mip is retained for device-loss recovery, the same rectangle is
    /// patched into it, so recovery restores the updated texels.
    #[allow(clippy::too_many_arguments)]
    pub fn write_texture_region(
        &mut self,
        handle: TextureHandle,
        mip_level: u32,
        origin: [u32; 2],
        size: [u32; 2],
        bytes_per_row: u32,
        data: &[u8],
    ) -> Result<(), GpuError> {
        let entry = self.textures.get_mut(handle.index(), handle.generation())?;
        let label = entry.desc.label.clone();
        if entry.desc.sample_count.max(1) != 1 {
            return Err(GpuError::InvalidDescriptor {
                field: "TextureDesc.sample_count",
                detail: format!(
                    "cannot upload CPU bytes directly to multisampled texture `{label}`"
                ),
            });
        }
        if !entry.desc.usage.contains(TextureUsage::COPY_DST) {
            return Err(GpuError::InvalidDescriptor {
                field: "TextureDesc.usage",
                detail: format!(
                    "texture `{label}` lacks COPY_DST usage required for write_texture_region"
                ),
            });
        }
        let mip_count = entry.desc.mip_levels.max(1);
        if mip_level >= mip_count {
            return Err(GpuError::InvalidDescriptor {
                field: "mip_level",
                detail: format!(
                    "texture `{label}` mip_level {mip_level} >= mip_levels {mip_count}"
                ),
            });
        }
        let bpp =
            entry
                .desc
                .format
                .bytes_per_texel()
                .ok_or_else(|| GpuError::InvalidDescriptor {
                    field: "TextureDesc.format",
                    detail: format!(
                        "cannot upload raw CPU bytes directly to depth format {:?}",
                        entry.desc.format
                    ),
                })?;
        let (mip_w, mip_h) = mip_extent_2d(entry.desc.width, entry.desc.height, mip_level);
        let [x, y] = origin;
        let [w, h] = size;
        let fits = |o: u32, n: u32, max: u32| o.checked_add(n).is_some_and(|end| end <= max);
        if w == 0 || h == 0 || !fits(x, w, mip_w) || !fits(y, h, mip_h) {
            return Err(GpuError::InvalidDescriptor {
                field: "region",
                detail: format!(
                    "texture `{label}` mip {mip_level} is {mip_w}x{mip_h}; region {w}x{h} at ({x}, {y}) is empty or out of bounds"
                ),
            });
        }
        let row_bytes = w.checked_mul(bpp).ok_or(GpuError::ArithmeticOverflow {
            context: "write_texture_region::row_bytes",
        })?;
        if bytes_per_row < row_bytes || !bytes_per_row.is_multiple_of(bpp) {
            return Err(GpuError::InvalidDescriptor {
                field: "bytes_per_row",
                detail: format!(
                    "texture `{label}` region rows need at least {row_bytes} bytes in multiples of {bpp}, got {bytes_per_row}"
                ),
            });
        }
        let needed = u64::from(bytes_per_row)
            .checked_mul(u64::from(h - 1))
            .and_then(|v| v.checked_add(u64::from(row_bytes)))
            .ok_or(GpuError::ArithmeticOverflow {
                context: "write_texture_region::needed",
            })?;
        let actual = u64::try_from(data.len()).map_err(|_| GpuError::ArithmeticOverflow {
            context: "write_texture_region::actual",
        })?;
        if actual < needed {
            return Err(GpuError::InvalidDescriptor {
                field: "data.len()",
                detail: format!(
                    "texture `{label}` region {w}x{h} with {bytes_per_row}-byte rows needs {needed} bytes, got {actual}"
                ),
            });
        }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &entry.raw,
                mip_level,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        if !entry.retained_mips.iter().any(|(l, _)| *l == mip_level) {
            let full_mip_bytes = u64::from(mip_w)
                .checked_mul(u64::from(mip_h))
                .and_then(|px| px.checked_mul(u64::from(bpp)));
            if let Some(full_bytes) = full_mip_bytes
                && let Ok(full_usize) = usize::try_from(full_bytes)
                && let Some(projected) = self.retained_cpu_bytes.checked_add(full_bytes)
                && projected <= self.policy.max_retained_recovery_bytes
            {
                entry.retained_mips.push((mip_level, vec![0u8; full_usize]));
                self.retained_cpu_bytes = projected;
            }
        }
        if let Some((_, retained)) = entry
            .retained_mips
            .iter_mut()
            .find(|(l, _)| *l == mip_level)
        {
            let to_usize = |v: u64| {
                usize::try_from(v).map_err(|_| GpuError::ArithmeticOverflow {
                    context: "write_texture_region::retained_index",
                })
            };
            let dst_row = u64::from(mip_w) * u64::from(bpp);
            for row in 0..u64::from(h) {
                let src = to_usize(row * u64::from(bytes_per_row))?;
                let dst = to_usize((u64::from(y) + row) * dst_row + u64::from(x) * u64::from(bpp))?;
                let n = to_usize(u64::from(row_bytes))?;
                if let (Some(d), Some(s)) = (retained.get_mut(dst..dst + n), data.get(src..src + n))
                {
                    d.copy_from_slice(s);
                }
            }
        }
        Ok(())
    }

    /// Destroys a texture handle and invalidates all copies of that generation.
    pub fn destroy_texture(&mut self, handle: TextureHandle) -> Result<(), GpuError> {
        let entry = self.textures.remove(handle.index(), handle.generation())?;
        let tex_bytes = estimate_texture_vram_bytes(&entry.desc);
        self.live_texture_bytes = self.live_texture_bytes.saturating_sub(tex_bytes);
        for (_, retained) in entry.retained_mips {
            let freed = u64::try_from(retained.len()).unwrap_or(0);
            self.retained_cpu_bytes = self.retained_cpu_bytes.saturating_sub(freed);
        }
        entry.raw.destroy();
        Ok(())
    }

    /// Queries the `(width, height)` pixel dimensions of a live [`TextureHandle`].
    pub fn texture_dimensions(&self, handle: TextureHandle) -> Result<(u32, u32), GpuError> {
        let entry = self.textures.get(handle.index(), handle.generation())?;
        Ok((entry.desc.width, entry.desc.height))
    }

    /// Queries the [`TextureFormat`] of a live [`TextureHandle`].
    pub fn texture_format(&self, handle: TextureHandle) -> Result<TextureFormat, GpuError> {
        let entry = self.textures.get(handle.index(), handle.generation())?;
        Ok(entry.desc.format)
    }

    /// Creates a GPU sampler.
    pub fn create_sampler(&mut self, desc: &SamplerDesc) -> Result<SamplerHandle, GpuError> {
        let raw = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some(&desc.label),
            address_mode_u: desc.address_u.to_wgpu(),
            address_mode_v: desc.address_v.to_wgpu(),
            address_mode_w: desc.address_w.to_wgpu(),
            mag_filter: desc.mag_filter.to_wgpu(),
            min_filter: desc.min_filter.to_wgpu(),
            mipmap_filter: desc.mipmap_filter.to_wgpu_mipmap(),
            compare: desc.compare.map(CompareOp::to_wgpu),
            ..wgpu::SamplerDescriptor::default()
        });
        let (idx, generation) = self.samplers.insert(SamplerEntry {
            raw,
            desc: desc.clone(),
        })?;
        Ok(SamplerHandle::from_raw_parts(idx, generation))
    }

    /// Destroys a sampler handle.
    pub fn destroy_sampler(&mut self, handle: SamplerHandle) -> Result<(), GpuError> {
        let _ = self.samplers.remove(handle.index(), handle.generation())?;
        Ok(())
    }

    /// Compiles a WGSL shader module.
    pub fn create_shader(&mut self, desc: &ShaderDesc) -> Result<ShaderHandle, GpuError> {
        if desc.wgsl.trim().is_empty() {
            return Err(GpuError::ShaderValidation {
                name: desc.label.clone(),
                detail: "WGSL shader source cannot be empty".to_owned(),
            });
        }
        let module = wgpu::naga::front::wgsl::parse_str(&desc.wgsl).map_err(|e| {
            GpuError::ShaderValidation {
                name: desc.label.clone(),
                detail: format!("WGSL parse error:\n{}", e.emit_to_string(&desc.wgsl)),
            }
        })?;
        let mut naga_caps = wgpu::naga::valid::Capabilities::empty();
        if self.capabilities.has_texture_binding_arrays {
            naga_caps |= wgpu::naga::valid::Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY
                | wgpu::naga::valid::Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY_NON_UNIFORM_INDEXING;
        }
        if self.capabilities.has_subgroups {
            naga_caps |= wgpu::naga::valid::Capabilities::SUBGROUP;
        }
        let mod_info =
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), naga_caps)
                .validate(&module)
                .map_err(|e| GpuError::ShaderValidation {
                    name: desc.label.clone(),
                    detail: format!("naga validation error: {e}"),
                })?;
        let entry_points = collect_naga_entry_points(&module, &mod_info);
        let raw = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&desc.label),
                source: wgpu::ShaderSource::Wgsl(desc.wgsl.as_str().into()),
            });
        let (idx, generation) = self.shaders.insert(ShaderEntry {
            raw,
            desc: desc.clone(),
            entry_points,
        })?;
        Ok(ShaderHandle::from_raw_parts(idx, generation))
    }

    /// Validates a [`ShaderContract`] with `wgpu::naga` (including GLSL ES 3.00 checks for
    /// `WebGl2Compat` and fallback enforcement for modern shaders) before compiling it.
    #[cfg(feature = "naga-validate")]
    pub fn create_shader_validated(
        &mut self,
        contract: &ShaderContract,
    ) -> Result<(ShaderHandle, ValidatedShader), GpuError> {
        let validated = validate_contract(contract)?;
        let handle = self.create_shader(&ShaderDesc {
            label: contract.name.clone(),
            wgsl: contract.wgsl.clone(),
        })?;
        Ok((handle, validated))
    }

    /// Atomically hot-reloads a live [`ShaderHandle`] and every dependent pipeline behind
    /// their existing stable handles.
    ///
    /// Validates the incoming [`ShaderContract`], verifies every dependent pipeline's entry
    /// points still exist with matching stages, and compiles every staged GPU object *before*
    /// mutating any live slot. On failure, returns [`GpuError::HotReloadRejected`] and leaves
    /// the last-good shader and pipelines rendering untouched.
    #[cfg(feature = "hot-reload")]
    pub fn reload_shader(
        &mut self,
        handle: ShaderHandle,
        contract: &ShaderContract,
    ) -> Result<ReloadReport, GpuError> {
        // 1. Ensure the target shader handle is currently live.
        let _ = self.shaders.get(handle.index(), handle.generation())?;

        // 2. Validate WGSL + tier contract AND active device capabilities before touching any GPU object.
        let validated = validate_contract(contract).map_err(|err| match err {
            GpuError::ShaderValidation { name, detail } => {
                GpuError::HotReloadRejected { name, detail }
            }
            other => GpuError::HotReloadRejected {
                name: contract.name.clone(),
                detail: other.to_string(),
            },
        })?;
        let reloaded_entry_points = {
            let module = wgpu::naga::front::wgsl::parse_str(&contract.wgsl).map_err(|e| {
                GpuError::HotReloadRejected {
                    name: contract.name.clone(),
                    detail: format!("WGSL parse error:\n{}", e.emit_to_string(&contract.wgsl)),
                }
            })?;
            let mut naga_caps = wgpu::naga::valid::Capabilities::empty();
            if self.capabilities.has_texture_binding_arrays {
                naga_caps |= wgpu::naga::valid::Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY
                    | wgpu::naga::valid::Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY_NON_UNIFORM_INDEXING;
            }
            if self.capabilities.has_subgroups {
                naga_caps |= wgpu::naga::valid::Capabilities::SUBGROUP;
            }
            let mod_info = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                naga_caps,
            )
            .validate(&module)
            .map_err(|e| GpuError::HotReloadRejected {
                name: contract.name.clone(),
                detail: format!(
                    "shader requires capabilities not supported by active {:?} device: {e}",
                    self.capabilities.tier
                ),
            })?;
            collect_naga_entry_points(&module, &mod_info)
        };

        // 3. Collect dependent pipelines and verify all required entry points still exist.
        let dep_render: Vec<(
            u32,
            u32,
            RenderPipelineDesc,
            RenderPipelineExt,
            Vec<BindGroupLayoutDesc>,
        )> = self
            .render_pipelines
            .iter_live()
            .filter(|(_, _, entry)| entry.desc.shader == handle)
            .map(|(idx, generation, entry)| {
                (
                    idx,
                    generation,
                    entry.desc.clone(),
                    entry.ext,
                    entry.layout_descs.clone(),
                )
            })
            .collect();
        for (_, _, desc, _, _) in &dep_render {
            match validated.entry_points.get(&desc.vertex_entry) {
                Some(&ShaderStage::Vertex) => {}
                other => {
                    return Err(GpuError::HotReloadRejected {
                        name: contract.name.clone(),
                        detail: format!(
                            "dependent render pipeline `{}` requires @vertex entry point `{}` (found {:?})",
                            desc.label, desc.vertex_entry, other
                        ),
                    });
                }
            }
            if let Some(frag) = &desc.fragment_entry {
                match validated.entry_points.get(frag) {
                    Some(&ShaderStage::Fragment) => {}
                    other => {
                        return Err(GpuError::HotReloadRejected {
                            name: contract.name.clone(),
                            detail: format!(
                                "dependent render pipeline `{}` requires @fragment entry point `{frag}` (found {other:?})",
                                desc.label
                            ),
                        });
                    }
                }
            }
        }

        let dep_compute: Vec<(u32, u32, ComputePipelineDesc, Vec<BindGroupLayoutDesc>)> = self
            .compute_pipelines
            .iter_live()
            .filter(|(_, _, entry)| entry.desc.shader == handle)
            .map(|(idx, generation, entry)| {
                (
                    idx,
                    generation,
                    entry.desc.clone(),
                    entry.layout_descs.clone(),
                )
            })
            .collect();
        for (_, _, desc, _) in &dep_compute {
            match validated.entry_points.get(&desc.entry_point) {
                Some(&ShaderStage::Compute) => {}
                other => {
                    return Err(GpuError::HotReloadRejected {
                        name: contract.name.clone(),
                        detail: format!(
                            "dependent compute pipeline `{}` requires @compute entry point `{}` (found {:?})",
                            desc.label, desc.entry_point, other
                        ),
                    });
                }
            }
        }

        // 4. Stage new shader module + all dependent pipelines BEFORE swapping any live handle.
        let staged_shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&contract.name),
                source: wgpu::ShaderSource::Wgsl(contract.wgsl.as_str().into()),
            });
        let new_shader_desc = ShaderDesc {
            label: contract.name.clone(),
            wgsl: contract.wgsl.clone(),
        };

        let mut staged_render = Vec::with_capacity(dep_render.len());
        for (idx, generation, desc, ext, layout_descs) in dep_render {
            let (raw, _) = self
                .compile_render_pipeline_raw(&desc, &ext, Some(&staged_shader), Some(&layout_descs))
                .map_err(|e| GpuError::HotReloadRejected {
                    name: contract.name.clone(),
                    detail: format!(
                        "dependent render pipeline `{}` rebuild failed: {e}",
                        desc.label
                    ),
                })?;
            staged_render.push((
                idx,
                generation,
                RenderPipelineEntry {
                    raw,
                    desc,
                    ext,
                    shader_desc: new_shader_desc.clone(),
                    layout_descs,
                },
            ));
        }

        let mut staged_compute = Vec::with_capacity(dep_compute.len());
        for (idx, generation, desc, layout_descs) in dep_compute {
            let ep_meta = reloaded_entry_points.get(&desc.entry_point).copied();
            let (raw, _) = self
                .compile_compute_pipeline_raw(
                    &desc,
                    Some((&staged_shader, ep_meta)),
                    Some(&layout_descs),
                )
                .map_err(|e| GpuError::HotReloadRejected {
                    name: contract.name.clone(),
                    detail: format!(
                        "dependent compute pipeline `{}` rebuild failed: {e}",
                        desc.label
                    ),
                })?;
            staged_compute.push((
                idx,
                generation,
                ComputePipelineEntry {
                    raw,
                    desc,
                    shader_desc: new_shader_desc.clone(),
                    layout_descs,
                },
            ));
        }

        // 5. Commit all replacements atomically behind existing stable handles.
        let _ = self.shaders.replace(
            handle.index(),
            handle.generation(),
            ShaderEntry {
                raw: staged_shader,
                desc: new_shader_desc,
                entry_points: reloaded_entry_points,
            },
        )?;

        let rebuilt_render_pipelines =
            u32::try_from(staged_render.len()).map_err(|_| GpuError::ArithmeticOverflow {
                context: "reload_shader::rebuilt_render_pipelines",
            })?;
        for (idx, generation, entry) in staged_render {
            let _ = self.render_pipelines.replace(idx, generation, entry)?;
        }

        let rebuilt_compute_pipelines =
            u32::try_from(staged_compute.len()).map_err(|_| GpuError::ArithmeticOverflow {
                context: "reload_shader::rebuilt_compute_pipelines",
            })?;
        for (idx, generation, entry) in staged_compute {
            let _ = self.compute_pipelines.replace(idx, generation, entry)?;
        }

        Ok(ReloadReport {
            shader: handle,
            content_hash_hex: validated.content_hash_hex,
            rebuilt_render_pipelines,
            rebuilt_compute_pipelines,
        })
    }

    /// Destroys a shader handle.
    pub fn destroy_shader(&mut self, handle: ShaderHandle) -> Result<(), GpuError> {
        let _ = self.shaders.remove(handle.index(), handle.generation())?;
        Ok(())
    }

    /// Creates a bind group layout, checking storage and binding-array capabilities up front.
    pub fn create_bind_group_layout(
        &mut self,
        desc: &BindGroupLayoutDesc,
    ) -> Result<BindGroupLayoutHandle, GpuError> {
        let raw = self.build_bind_group_layout_raw(desc)?;
        let (idx, generation) = self.bind_group_layouts.insert(BindGroupLayoutEntryGpu {
            raw,
            desc: desc.clone(),
        })?;
        Ok(BindGroupLayoutHandle::from_raw_parts(idx, generation))
    }

    fn build_bind_group_layout_raw(
        &self,
        desc: &BindGroupLayoutDesc,
    ) -> Result<wgpu::BindGroupLayout, GpuError> {
        Self::build_bind_group_layout_on(&self.device, &self.capabilities, desc)
    }

    fn build_bind_group_layout_on(
        device: &wgpu::Device,
        capabilities: &GpuCapabilities,
        desc: &BindGroupLayoutDesc,
    ) -> Result<wgpu::BindGroupLayout, GpuError> {
        let mut entries = Vec::with_capacity(desc.entries.len());
        let mut seen_bindings = std::collections::BTreeSet::new();
        let mut sampled_tex_per_stage = [0_u64; 3]; // [VERTEX, FRAGMENT, COMPUTE] non-array bindings
        let mut array_tex_per_stage = [0_u64; 3]; // [VERTEX, FRAGMENT, COMPUTE] binding_array elements
        let mut storage_buf_per_stage = [0_u64; 3]; // [VERTEX, FRAGMENT, COMPUTE]
        let mut uniform_buf_per_stage = [0_u64; 3]; // [VERTEX, FRAGMENT, COMPUTE]
        let mut sampler_per_stage = [0_u64; 3]; // [VERTEX, FRAGMENT, COMPUTE]
        let max_bindings = device.limits().max_bindings_per_bind_group;
        for entry in &desc.entries {
            if entry.binding >= max_bindings {
                return Err(GpuError::SizeOutOfBounds {
                    label: format!("{}.binding", desc.label),
                    requested: u64::from(entry.binding),
                    limit: u64::from(max_bindings.saturating_sub(1)),
                });
            }
            if !seen_bindings.insert(entry.binding) {
                return Err(GpuError::InvalidDescriptor {
                    field: "BindGroupLayoutEntry.binding",
                    detail: format!(
                        "bind group layout `{}` declares duplicate @binding({})",
                        desc.label, entry.binding
                    ),
                });
            }
            if entry.visibility.to_wgpu().is_empty() {
                return Err(GpuError::InvalidDescriptor {
                    field: "BindGroupLayoutEntry.visibility",
                    detail: format!(
                        "bind group layout `{}` @binding({}) has empty ShaderStages visibility",
                        desc.label, entry.binding
                    ),
                });
            }
            if entry.kind == BindingKind::StorageBufferReadWrite
                && entry
                    .visibility
                    .to_wgpu()
                    .contains(wgpu::ShaderStages::VERTEX)
            {
                return Err(GpuError::InvalidDescriptor {
                    field: "BindGroupLayoutEntry.visibility",
                    detail: format!(
                        "bind group layout `{}` @binding({}): StorageBufferReadWrite cannot be visible to ShaderStages::VERTEX in WebGPU",
                        desc.label, entry.binding
                    ),
                });
            }
            if matches!(
                entry.kind,
                BindingKind::StorageBufferReadOnly | BindingKind::StorageBufferReadWrite
            ) && !capabilities.has_storage_buffers
            {
                return Err(GpuError::UnsupportedCapability {
                    capability: "storage_buffers",
                    active_tier: capabilities.tier,
                    fix_hint: "use uniform buffers or textures on Tier0WebGl2Compat",
                });
            }
            let count = if let Some(array_len) = entry.array_count {
                if !matches!(
                    entry.kind,
                    BindingKind::Texture2d
                        | BindingKind::Texture2dUnfilterable
                        | BindingKind::DepthTexture2d
                ) {
                    return Err(GpuError::InvalidDescriptor {
                        field: "BindGroupLayoutEntry.array_count",
                        detail: format!(
                            "bind group layout `{}` @binding({}): array_count is only supported on 2D texture bindings, got {:?}",
                            desc.label, entry.binding, entry.kind
                        ),
                    });
                }
                if !capabilities.has_texture_binding_arrays {
                    return Err(GpuError::UnsupportedCapability {
                        capability: "texture_binding_arrays",
                        active_tier: capabilities.tier,
                        fix_hint: "use CompatBatched or WebGpuBounded resource table mode",
                    });
                }
                if array_len == 0 || array_len > capabilities.max_binding_array_elements {
                    return Err(GpuError::SizeOutOfBounds {
                        label: format!("{}.binding[{}].array_count", desc.label, entry.binding),
                        requested: u64::from(array_len),
                        limit: u64::from(capabilities.max_binding_array_elements),
                    });
                }
                NonZeroU32::new(array_len)
            } else {
                None
            };
            let ty = match entry.kind {
                BindingKind::UniformBuffer => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                BindingKind::StorageBufferReadOnly => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                BindingKind::StorageBufferReadWrite => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                BindingKind::Texture2d => wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                BindingKind::Texture2dUnfilterable => wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                BindingKind::NonFilteringSampler => {
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering)
                }
                BindingKind::DepthTexture2d => wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                BindingKind::Sampler => {
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)
                }
                BindingKind::ComparisonSampler => {
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)
                }
            };
            let vis = entry.visibility.to_wgpu();
            if matches!(
                entry.kind,
                BindingKind::Texture2d
                    | BindingKind::Texture2dUnfilterable
                    | BindingKind::DepthTexture2d
            ) {
                if let Some(arr_len) = entry.array_count {
                    let elem_count = u64::from(arr_len);
                    let max_arr = u64::from(capabilities.max_binding_array_elements);
                    for (si, stage_flag) in [
                        wgpu::ShaderStages::VERTEX,
                        wgpu::ShaderStages::FRAGMENT,
                        wgpu::ShaderStages::COMPUTE,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        if vis.contains(stage_flag) {
                            array_tex_per_stage[si] =
                                array_tex_per_stage[si].saturating_add(elem_count);
                            if array_tex_per_stage[si] > max_arr {
                                return Err(GpuError::SizeOutOfBounds {
                                    label: format!(
                                        "{}.binding_array_elements_per_stage",
                                        desc.label
                                    ),
                                    requested: array_tex_per_stage[si],
                                    limit: max_arr,
                                });
                            }
                        }
                    }
                } else {
                    let max_tex = u64::from(capabilities.max_sampled_textures_per_stage);
                    for (si, stage_flag) in [
                        wgpu::ShaderStages::VERTEX,
                        wgpu::ShaderStages::FRAGMENT,
                        wgpu::ShaderStages::COMPUTE,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        if vis.contains(stage_flag) {
                            sampled_tex_per_stage[si] = sampled_tex_per_stage[si].saturating_add(1);
                            if sampled_tex_per_stage[si] > max_tex {
                                return Err(GpuError::SizeOutOfBounds {
                                    label: format!("{}.sampled_textures_per_stage", desc.label),
                                    requested: sampled_tex_per_stage[si],
                                    limit: max_tex,
                                });
                            }
                        }
                    }
                }
            }
            if matches!(
                entry.kind,
                BindingKind::StorageBufferReadOnly | BindingKind::StorageBufferReadWrite
            ) {
                let max_sb = u64::from(capabilities.max_storage_buffers_per_stage);
                for (si, stage_flag) in [
                    wgpu::ShaderStages::VERTEX,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::ShaderStages::COMPUTE,
                ]
                .into_iter()
                .enumerate()
                {
                    if vis.contains(stage_flag) {
                        storage_buf_per_stage[si] = storage_buf_per_stage[si].saturating_add(1);
                        if storage_buf_per_stage[si] > max_sb {
                            return Err(GpuError::SizeOutOfBounds {
                                label: format!("{}.storage_buffers_per_stage", desc.label),
                                requested: storage_buf_per_stage[si],
                                limit: max_sb,
                            });
                        }
                    }
                }
            }
            if entry.kind == BindingKind::UniformBuffer {
                let max_ub = u64::from(device.limits().max_uniform_buffers_per_shader_stage);
                for (si, stage_flag) in [
                    wgpu::ShaderStages::VERTEX,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::ShaderStages::COMPUTE,
                ]
                .into_iter()
                .enumerate()
                {
                    if vis.contains(stage_flag) {
                        uniform_buf_per_stage[si] = uniform_buf_per_stage[si].saturating_add(1);
                        if uniform_buf_per_stage[si] > max_ub {
                            return Err(GpuError::SizeOutOfBounds {
                                label: format!("{}.uniform_buffers_per_stage", desc.label),
                                requested: uniform_buf_per_stage[si],
                                limit: max_ub,
                            });
                        }
                    }
                }
            }
            if matches!(
                entry.kind,
                BindingKind::Sampler
                    | BindingKind::NonFilteringSampler
                    | BindingKind::ComparisonSampler
            ) {
                let max_samp = u64::from(device.limits().max_samplers_per_shader_stage);
                for (si, stage_flag) in [
                    wgpu::ShaderStages::VERTEX,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::ShaderStages::COMPUTE,
                ]
                .into_iter()
                .enumerate()
                {
                    if vis.contains(stage_flag) {
                        sampler_per_stage[si] = sampler_per_stage[si].saturating_add(1);
                        if sampler_per_stage[si] > max_samp {
                            return Err(GpuError::SizeOutOfBounds {
                                label: format!("{}.samplers_per_stage", desc.label),
                                requested: sampler_per_stage[si],
                                limit: max_samp,
                            });
                        }
                    }
                }
            }
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: entry.binding,
                visibility: entry.visibility.to_wgpu(),
                ty,
                count,
            });
        }

        Ok(
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(&desc.label),
                entries: &entries,
            }),
        )
    }

    /// Destroys a bind group layout handle.
    pub fn destroy_bind_group_layout(
        &mut self,
        handle: BindGroupLayoutHandle,
    ) -> Result<(), GpuError> {
        let _ = self
            .bind_group_layouts
            .remove(handle.index(), handle.generation())?;
        Ok(())
    }

    /// Creates a bind group from generational handles.
    pub fn create_bind_group(&mut self, desc: &BindGroupDesc) -> Result<BindGroupHandle, GpuError> {
        let (raw, layout_desc) = self.build_bind_group_raw(desc)?;
        let (idx, generation) = self.bind_groups.insert(BindGroupEntryGpu {
            raw,
            desc: desc.clone(),
            layout_desc,
        })?;
        Ok(BindGroupHandle::from_raw_parts(idx, generation))
    }

    fn build_bind_group_raw(
        &self,
        desc: &BindGroupDesc,
    ) -> Result<(wgpu::BindGroup, BindGroupLayoutDesc), GpuError> {
        let layout_entry = self
            .bind_group_layouts
            .get(desc.layout.index(), desc.layout.generation())?;
        let raw = Self::build_bind_group_on(
            &self.device,
            &self.capabilities,
            &layout_entry.raw,
            &layout_entry.desc,
            desc,
            |h| {
                self.buffers
                    .get(h.index(), h.generation())
                    .map(|e| (&e.raw, &e.desc))
            },
            |h| {
                self.textures
                    .get(h.index(), h.generation())
                    .map(|e| (&e.view, &e.desc))
            },
            |h| {
                self.samplers
                    .get(h.index(), h.generation())
                    .map(|e| (&e.raw, &e.desc))
            },
        )?;
        Ok((raw, layout_entry.desc.clone()))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_bind_group_on<'a, FBuf, FTex, FSamp>(
        device: &wgpu::Device,
        capabilities: &GpuCapabilities,
        raw_layout: &wgpu::BindGroupLayout,
        layout_desc: &BindGroupLayoutDesc,
        desc: &BindGroupDesc,
        resolve_buffer: FBuf,
        resolve_texture: FTex,
        resolve_sampler: FSamp,
    ) -> Result<wgpu::BindGroup, GpuError>
    where
        FBuf: Fn(BufferHandle) -> Result<(&'a wgpu::Buffer, &'a BufferDesc), GpuError>,
        FTex: Fn(TextureHandle) -> Result<(&'a wgpu::TextureView, &'a TextureDesc), GpuError>,
        FSamp: Fn(SamplerHandle) -> Result<(&'a wgpu::Sampler, &'a SamplerDesc), GpuError>,
    {
        for (idx, entry) in desc.entries.iter().enumerate() {
            if desc.entries[..idx]
                .iter()
                .any(|prev| prev.binding == entry.binding)
            {
                return Err(GpuError::InvalidDescriptor {
                    field: "BindGroupDesc.entries",
                    detail: format!(
                        "bind group `{}` specifies duplicate binding {}",
                        desc.label, entry.binding
                    ),
                });
            }
            if !layout_desc
                .entries
                .iter()
                .any(|le| le.binding == entry.binding)
            {
                return Err(GpuError::InvalidDescriptor {
                    field: "BindGroupDesc.entries",
                    detail: format!(
                        "bind group `{}` binding {} does not exist in layout `{}`",
                        desc.label, entry.binding, layout_desc.label
                    ),
                });
            }
        }
        for le in &layout_desc.entries {
            if !desc.entries.iter().any(|e| e.binding == le.binding) {
                return Err(GpuError::InvalidDescriptor {
                    field: "BindGroupDesc.entries",
                    detail: format!(
                        "bind group `{}` is missing required layout binding {} ({:?}) from `{}`",
                        desc.label, le.binding, le.kind, layout_desc.label
                    ),
                });
            }
        }

        let validate_sampled_tex = |binding: u32,
                                    kind: BindingKind,
                                    t_desc: &TextureDesc|
         -> Result<(), GpuError> {
            if !t_desc.usage.contains(TextureUsage::SAMPLED) {
                return Err(GpuError::InvalidDescriptor {
                    field: "BindGroupEntry.resource",
                    detail: format!(
                        "texture `{}` lacks TextureUsage::SAMPLED required for binding {binding}",
                        t_desc.label
                    ),
                });
            }
            if t_desc.sample_count.max(1) != 1 {
                return Err(GpuError::InvalidDescriptor {
                    field: "BindGroupEntry.resource",
                    detail: format!(
                        "multisampled texture `{}` (sample_count = {}) cannot bind to non-multisampled binding {binding} ({kind:?})",
                        t_desc.label, t_desc.sample_count
                    ),
                });
            }
            match kind {
                BindingKind::DepthTexture2d => {
                    if !t_desc.format.is_depth() {
                        return Err(GpuError::InvalidDescriptor {
                            field: "BindGroupEntry.resource",
                            detail: format!(
                                "colour texture `{}` ({:?}) cannot bind to BindingKind::DepthTexture2d at binding {binding}",
                                t_desc.label, t_desc.format
                            ),
                        });
                    }
                }
                BindingKind::Texture2d => {
                    if t_desc.format.is_depth() {
                        return Err(GpuError::InvalidDescriptor {
                            field: "BindGroupEntry.resource",
                            detail: format!(
                                "depth texture `{}` ({:?}) cannot bind to BindingKind::Texture2d at binding {binding}; use BindingKind::DepthTexture2d",
                                t_desc.label, t_desc.format
                            ),
                        });
                    }
                    if !t_desc.format.is_filterable() {
                        return Err(GpuError::InvalidDescriptor {
                            field: "BindGroupEntry.resource",
                            detail: format!(
                                "texture `{}` ({:?}) is not filterable but binding {binding} is BindingKind::Texture2d; use BindingKind::Texture2dUnfilterable",
                                t_desc.label, t_desc.format
                            ),
                        });
                    }
                }
                BindingKind::Texture2dUnfilterable => {
                    if t_desc.format.is_depth() {
                        return Err(GpuError::InvalidDescriptor {
                            field: "BindGroupEntry.resource",
                            detail: format!(
                                "depth texture `{}` ({:?}) cannot bind to BindingKind::Texture2dUnfilterable at binding {binding}; use BindingKind::DepthTexture2d",
                                t_desc.label, t_desc.format
                            ),
                        });
                    }
                }
                _ => {
                    return Err(GpuError::InvalidDescriptor {
                        field: "BindGroupEntry.resource",
                        detail: format!(
                            "texture `{}` cannot bind to non-texture layout binding {binding} ({kind:?})",
                            t_desc.label
                        ),
                    });
                }
            }
            Ok(())
        };

        // Collect borrowed texture view arrays separately so references stay valid for `create_bind_group`.
        let mut texture_arrays: Vec<Vec<&'a wgpu::TextureView>> = Vec::new();
        for entry in &desc.entries {
            if let BindingResource::TextureArray(handles) = &entry.resource {
                let le = layout_desc
                    .entries
                    .iter()
                    .find(|e| e.binding == entry.binding)
                    .ok_or_else(|| GpuError::InvalidDescriptor {
                        field: "BindGroupEntry.binding",
                        detail: format!("unknown binding {}", entry.binding),
                    })?;
                let Some(expected_len) = le.array_count else {
                    return Err(GpuError::InvalidDescriptor {
                        field: "BindGroupEntry.resource",
                        detail: format!(
                            "binding {} in `{}` is not a binding_array layout entry",
                            entry.binding, layout_desc.label
                        ),
                    });
                };
                if u32::try_from(handles.len()).ok() != Some(expected_len) {
                    return Err(GpuError::InvalidDescriptor {
                        field: "BindGroupEntry.resource",
                        detail: format!(
                            "binding_array at binding {} expects {expected_len} textures, got {}",
                            entry.binding,
                            handles.len()
                        ),
                    });
                }
                let mut views = Vec::with_capacity(handles.len());
                for &tex in handles {
                    let (view, t_desc) = resolve_texture(tex)?;
                    validate_sampled_tex(entry.binding, le.kind, t_desc)?;
                    views.push(view);
                }
                texture_arrays.push(views);
            }
        }

        let mut array_cursor = 0usize;
        let mut raw_entries = Vec::with_capacity(desc.entries.len());
        for entry in &desc.entries {
            let le = layout_desc
                .entries
                .iter()
                .find(|e| e.binding == entry.binding)
                .ok_or_else(|| GpuError::InvalidDescriptor {
                    field: "BindGroupEntry.binding",
                    detail: format!("unknown binding {}", entry.binding),
                })?;
            if le.array_count.is_some()
                && !matches!(entry.resource, BindingResource::TextureArray(_))
            {
                return Err(GpuError::InvalidDescriptor {
                    field: "BindGroupEntry.resource",
                    detail: format!(
                        "binding {} in `{}` requires BindingResource::TextureArray",
                        entry.binding, layout_desc.label
                    ),
                });
            }
            let resource = match &entry.resource {
                BindingResource::Buffer {
                    buffer,
                    offset,
                    size,
                } => {
                    let (raw_buf, buf_desc) = resolve_buffer(*buffer)?;
                    if *size == Some(0) {
                        return Err(GpuError::InvalidDescriptor {
                            field: "BindGroupEntry.resource",
                            detail: format!(
                                "buffer `{}` binding {} size cannot be Some(0)",
                                buf_desc.label, entry.binding
                            ),
                        });
                    }
                    let bound_size = size.unwrap_or(buf_desc.size_bytes.saturating_sub(*offset));
                    if bound_size == 0 {
                        return Err(GpuError::InvalidDescriptor {
                            field: "BindGroupEntry.resource",
                            detail: format!(
                                "buffer `{}` binding {} at offset {offset} has 0 remaining bytes",
                                buf_desc.label, entry.binding
                            ),
                        });
                    }
                    checked_buffer_range(
                        &buf_desc.label,
                        *offset,
                        bound_size,
                        buf_desc.size_bytes,
                    )?;
                    match le.kind {
                        BindingKind::UniformBuffer => {
                            if !buf_desc.usage.contains(BufferUsage::UNIFORM) {
                                return Err(GpuError::InvalidDescriptor {
                                    field: "BindGroupEntry.resource",
                                    detail: format!(
                                        "buffer `{}` lacks BufferUsage::UNIFORM for binding {}",
                                        buf_desc.label, entry.binding
                                    ),
                                });
                            }
                            let align =
                                u64::from(capabilities.min_uniform_buffer_offset_alignment.max(1));
                            if !offset.is_multiple_of(align) {
                                return Err(GpuError::InvalidDescriptor {
                                    field: "BindGroupEntry.resource",
                                    detail: format!(
                                        "uniform buffer `{}` offset {offset} must be a multiple of {align}",
                                        buf_desc.label
                                    ),
                                });
                            }
                            if bound_size > capabilities.max_uniform_buffer_binding_bytes {
                                return Err(GpuError::SizeOutOfBounds {
                                    label: format!("{}.binding[{}]", desc.label, entry.binding),
                                    requested: bound_size,
                                    limit: capabilities.max_uniform_buffer_binding_bytes,
                                });
                            }
                        }
                        BindingKind::StorageBufferReadOnly
                        | BindingKind::StorageBufferReadWrite => {
                            if !buf_desc.usage.contains(BufferUsage::STORAGE) {
                                return Err(GpuError::InvalidDescriptor {
                                    field: "BindGroupEntry.resource",
                                    detail: format!(
                                        "buffer `{}` lacks BufferUsage::STORAGE for binding {}",
                                        buf_desc.label, entry.binding
                                    ),
                                });
                            }
                            let align =
                                u64::from(capabilities.min_storage_buffer_offset_alignment.max(1));
                            if !offset.is_multiple_of(align) {
                                return Err(GpuError::InvalidDescriptor {
                                    field: "BindGroupEntry.resource",
                                    detail: format!(
                                        "storage buffer `{}` offset {offset} must be a multiple of {align}",
                                        buf_desc.label
                                    ),
                                });
                            }
                            const STORAGE_BINDING_SIZE_ALIGNMENT_BYTES: u64 = 4;
                            if !bound_size.is_multiple_of(STORAGE_BINDING_SIZE_ALIGNMENT_BYTES) {
                                return Err(GpuError::InvalidDescriptor {
                                    field: "BindGroupEntry.resource",
                                    detail: format!(
                                        "storage buffer `{}` bound size {bound_size} must be a multiple of {STORAGE_BINDING_SIZE_ALIGNMENT_BYTES} bytes",
                                        buf_desc.label
                                    ),
                                });
                            }
                            if bound_size > capabilities.max_storage_buffer_binding_bytes {
                                return Err(GpuError::SizeOutOfBounds {
                                    label: format!("{}.binding[{}]", desc.label, entry.binding),
                                    requested: bound_size,
                                    limit: capabilities.max_storage_buffer_binding_bytes,
                                });
                            }
                        }
                        other => {
                            return Err(GpuError::InvalidDescriptor {
                                field: "BindGroupEntry.resource",
                                detail: format!(
                                    "buffer `{}` cannot bind to non-buffer layout binding {} ({other:?})",
                                    buf_desc.label, entry.binding
                                ),
                            });
                        }
                    }
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: raw_buf,
                        offset: *offset,
                        size: size.and_then(std::num::NonZeroU64::new),
                    })
                }
                BindingResource::Texture(tex) => {
                    let (view, t_desc) = resolve_texture(*tex)?;
                    validate_sampled_tex(entry.binding, le.kind, t_desc)?;
                    wgpu::BindingResource::TextureView(view)
                }
                BindingResource::TextureArray(_) => {
                    let views = &texture_arrays[array_cursor];
                    array_cursor += 1;
                    wgpu::BindingResource::TextureViewArray(views.as_slice())
                }
                BindingResource::Sampler(sampler) => {
                    let (raw_samp, s_desc) = resolve_sampler(*sampler)?;
                    match le.kind {
                        BindingKind::ComparisonSampler => {
                            if s_desc.compare.is_none() {
                                return Err(GpuError::InvalidDescriptor {
                                    field: "BindGroupEntry.resource",
                                    detail: format!(
                                        "non-comparison sampler `{}` cannot bind to BindingKind::ComparisonSampler at binding {}",
                                        s_desc.label, entry.binding
                                    ),
                                });
                            }
                        }
                        BindingKind::Sampler => {
                            if s_desc.compare.is_some() {
                                return Err(GpuError::InvalidDescriptor {
                                    field: "BindGroupEntry.resource",
                                    detail: format!(
                                        "comparison sampler `{}` cannot bind to BindingKind::Sampler at binding {}",
                                        s_desc.label, entry.binding
                                    ),
                                });
                            }
                        }
                        BindingKind::NonFilteringSampler => {
                            if s_desc.compare.is_some() {
                                return Err(GpuError::InvalidDescriptor {
                                    field: "BindGroupEntry.resource",
                                    detail: format!(
                                        "comparison sampler `{}` cannot bind to BindingKind::NonFilteringSampler at binding {}",
                                        s_desc.label, entry.binding
                                    ),
                                });
                            }
                            if s_desc.mag_filter == crate::FilterMode::Linear
                                || s_desc.min_filter == crate::FilterMode::Linear
                                || s_desc.mipmap_filter == crate::FilterMode::Linear
                            {
                                return Err(GpuError::InvalidDescriptor {
                                    field: "BindGroupEntry.resource",
                                    detail: format!(
                                        "filtering sampler `{}` cannot bind to BindingKind::NonFilteringSampler at binding {}",
                                        s_desc.label, entry.binding
                                    ),
                                });
                            }
                        }
                        other => {
                            return Err(GpuError::InvalidDescriptor {
                                field: "BindGroupEntry.resource",
                                detail: format!(
                                    "sampler `{}` cannot bind to non-sampler layout binding {} ({other:?})",
                                    s_desc.label, entry.binding
                                ),
                            });
                        }
                    }
                    wgpu::BindingResource::Sampler(raw_samp)
                }
            };
            raw_entries.push(wgpu::BindGroupEntry {
                binding: entry.binding,
                resource,
            });
        }

        Ok(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&desc.label),
            layout: raw_layout,
            entries: &raw_entries,
        }))
    }

    /// Destroys a bind group handle.
    pub fn destroy_bind_group(&mut self, handle: BindGroupHandle) -> Result<(), GpuError> {
        let _ = self
            .bind_groups
            .remove(handle.index(), handle.generation())?;
        Ok(())
    }

    /// Returns `true` when `handle` resolves to a currently live bind group on this device.
    #[must_use]
    pub fn is_bind_group_alive(&self, handle: BindGroupHandle) -> bool {
        self.bind_groups
            .get(handle.index(), handle.generation())
            .is_ok()
    }

    /// Creates a graphics render pipeline from generational handles.
    pub fn create_render_pipeline(
        &mut self,
        desc: &RenderPipelineDesc,
    ) -> Result<RenderPipelineHandle, GpuError> {
        self.create_render_pipeline_ext(desc, &RenderPipelineExt::default())
    }

    /// Creates a graphics render pipeline with extra settings: hardware stencil state, a colour
    /// write mask and the front-face winding
    /// (e.g. a stencil-only mask writer with [`crate::ColorWriteMask::NONE`], or a mask test with
    /// [`crate::StencilState::test_equal`]). The settings are kept with the handle, so device-loss
    /// recovery and shader hot-reload rebuild the same pipeline.
    pub fn create_render_pipeline_ext(
        &mut self,
        desc: &RenderPipelineDesc,
        ext: &RenderPipelineExt,
    ) -> Result<RenderPipelineHandle, GpuError> {
        let shader_desc = self
            .shaders
            .get(desc.shader.index(), desc.shader.generation())?
            .desc
            .clone();
        let (raw, layout_descs) = self.compile_render_pipeline_raw(desc, ext, None, None)?;
        let (idx, generation) = self.render_pipelines.insert(RenderPipelineEntry {
            raw,
            desc: desc.clone(),
            ext: *ext,
            shader_desc,
            layout_descs,
        })?;
        Ok(RenderPipelineHandle::from_raw_parts(idx, generation))
    }

    fn compile_render_pipeline_raw(
        &self,
        desc: &RenderPipelineDesc,
        ext: &RenderPipelineExt,
        shader_override: Option<&wgpu::ShaderModule>,
        fallback_layouts: Option<&[BindGroupLayoutDesc]>,
    ) -> Result<(wgpu::RenderPipeline, Vec<BindGroupLayoutDesc>), GpuError> {
        let shader_module = match shader_override {
            Some(m) => m,
            None => {
                let shader_entry = self
                    .shaders
                    .get(desc.shader.index(), desc.shader.generation())?;
                match shader_entry.entry_points.get(&desc.vertex_entry) {
                    Some(m) if m.stage == wgpu::naga::ShaderStage::Vertex => {}
                    other => {
                        return Err(GpuError::InvalidDescriptor {
                            field: "RenderPipelineDesc.vertex_entry",
                            detail: format!(
                                "render pipeline `{}` requires @vertex entry point `{}` in shader `{}` (found {:?})",
                                desc.label,
                                desc.vertex_entry,
                                shader_entry.desc.label,
                                other.map(|m| m.stage)
                            ),
                        });
                    }
                }
                if let Some(frag) = &desc.fragment_entry {
                    match shader_entry.entry_points.get(frag) {
                        Some(m) if m.stage == wgpu::naga::ShaderStage::Fragment => {}
                        other => {
                            return Err(GpuError::InvalidDescriptor {
                                field: "RenderPipelineDesc.fragment_entry",
                                detail: format!(
                                    "render pipeline `{}` requires @fragment entry point `{frag}` in shader `{}` (found {:?})",
                                    desc.label,
                                    shader_entry.desc.label,
                                    other.map(|m| m.stage)
                                ),
                            });
                        }
                    }
                }
                &shader_entry.raw
            }
        };
        let mut ephemeral_bgls = Vec::new();
        let mut layout_descs = Vec::with_capacity(desc.bind_group_layouts.len());
        for (bi, &bgl) in desc.bind_group_layouts.iter().enumerate() {
            if let Ok(entry) = self.bind_group_layouts.get(bgl.index(), bgl.generation()) {
                layout_descs.push(entry.desc.clone());
            } else if let Some(l_desc) = fallback_layouts.and_then(|ls| ls.get(bi)) {
                ephemeral_bgls.push((
                    bi,
                    Self::build_bind_group_layout_on(&self.device, &self.capabilities, l_desc)?,
                ));
                layout_descs.push(l_desc.clone());
            } else {
                return Err(GpuError::InvalidHandle {
                    kind: "bind_group_layout",
                    index: bgl.index(),
                    generation: bgl.generation(),
                });
            }
        }
        let mut bgl_refs = Vec::with_capacity(desc.bind_group_layouts.len());
        for (bi, &bgl) in desc.bind_group_layouts.iter().enumerate() {
            if let Ok(entry) = self.bind_group_layouts.get(bgl.index(), bgl.generation()) {
                bgl_refs.push(&entry.raw);
            } else if let Some((_, raw_l)) = ephemeral_bgls.iter().find(|(i, _)| *i == bi) {
                bgl_refs.push(raw_l);
            }
        }
        let raw = Self::compile_render_pipeline_on(
            &self.device,
            &self.capabilities,
            desc,
            ext,
            shader_module,
            &bgl_refs,
            &layout_descs,
        )?;
        Ok((raw, layout_descs))
    }

    fn validate_pipeline_bind_group_layouts(
        device: &wgpu::Device,
        capabilities: &GpuCapabilities,
        pipeline_label: &str,
        layout_descs: &[BindGroupLayoutDesc],
    ) -> Result<(), GpuError> {
        let mut sampled_tex_per_stage = [0_u64; 3];
        let mut array_tex_per_stage = [0_u64; 3];
        let mut storage_buf_per_stage = [0_u64; 3];
        let mut uniform_buf_per_stage = [0_u64; 3];
        let mut sampler_per_stage = [0_u64; 3];
        let max_arr = u64::from(capabilities.max_binding_array_elements);
        let max_tex = u64::from(capabilities.max_sampled_textures_per_stage);
        let max_sb = u64::from(capabilities.max_storage_buffers_per_stage);
        let max_ub = u64::from(device.limits().max_uniform_buffers_per_shader_stage);
        let max_samp = u64::from(device.limits().max_samplers_per_shader_stage);
        let stages = [
            wgpu::ShaderStages::VERTEX,
            wgpu::ShaderStages::FRAGMENT,
            wgpu::ShaderStages::COMPUTE,
        ];
        for l_desc in layout_descs {
            for entry in &l_desc.entries {
                let vis = entry.visibility.to_wgpu();
                for (si, stage_flag) in stages.into_iter().enumerate() {
                    if !vis.contains(stage_flag) {
                        continue;
                    }
                    match entry.kind {
                        BindingKind::Texture2d
                        | BindingKind::Texture2dUnfilterable
                        | BindingKind::DepthTexture2d => {
                            if let Some(arr_len) = entry.array_count {
                                array_tex_per_stage[si] =
                                    array_tex_per_stage[si].saturating_add(u64::from(arr_len));
                                if array_tex_per_stage[si] > max_arr {
                                    return Err(GpuError::SizeOutOfBounds {
                                        label: format!(
                                            "{pipeline_label}.binding_array_elements_per_stage"
                                        ),
                                        requested: array_tex_per_stage[si],
                                        limit: max_arr,
                                    });
                                }
                            } else {
                                sampled_tex_per_stage[si] =
                                    sampled_tex_per_stage[si].saturating_add(1);
                                if sampled_tex_per_stage[si] > max_tex {
                                    return Err(GpuError::SizeOutOfBounds {
                                        label: format!(
                                            "{pipeline_label}.sampled_textures_per_stage"
                                        ),
                                        requested: sampled_tex_per_stage[si],
                                        limit: max_tex,
                                    });
                                }
                            }
                        }
                        BindingKind::StorageBufferReadOnly
                        | BindingKind::StorageBufferReadWrite => {
                            storage_buf_per_stage[si] = storage_buf_per_stage[si].saturating_add(1);
                            if storage_buf_per_stage[si] > max_sb {
                                return Err(GpuError::SizeOutOfBounds {
                                    label: format!("{pipeline_label}.storage_buffers_per_stage"),
                                    requested: storage_buf_per_stage[si],
                                    limit: max_sb,
                                });
                            }
                        }
                        BindingKind::UniformBuffer => {
                            uniform_buf_per_stage[si] = uniform_buf_per_stage[si].saturating_add(1);
                            if uniform_buf_per_stage[si] > max_ub {
                                return Err(GpuError::SizeOutOfBounds {
                                    label: format!("{pipeline_label}.uniform_buffers_per_stage"),
                                    requested: uniform_buf_per_stage[si],
                                    limit: max_ub,
                                });
                            }
                        }
                        BindingKind::Sampler
                        | BindingKind::NonFilteringSampler
                        | BindingKind::ComparisonSampler => {
                            sampler_per_stage[si] = sampler_per_stage[si].saturating_add(1);
                            if sampler_per_stage[si] > max_samp {
                                return Err(GpuError::SizeOutOfBounds {
                                    label: format!("{pipeline_label}.samplers_per_stage"),
                                    requested: sampler_per_stage[si],
                                    limit: max_samp,
                                });
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_render_pipeline_on(
        device: &wgpu::Device,
        capabilities: &GpuCapabilities,
        desc: &RenderPipelineDesc,
        ext: &RenderPipelineExt,
        shader_module: &wgpu::ShaderModule,
        bgl_refs: &[&wgpu::BindGroupLayout],
        layout_descs: &[BindGroupLayoutDesc],
    ) -> Result<wgpu::RenderPipeline, GpuError> {
        let samples = desc.sample_count.max(1);
        if desc.fragment_entry.is_none() && !desc.color_targets.is_empty() {
            return Err(GpuError::InvalidDescriptor {
                field: "RenderPipelineDesc.fragment_entry",
                detail: format!(
                    "render pipeline `{}` specifies {} color target(s) without a fragment_entry",
                    desc.label,
                    desc.color_targets.len()
                ),
            });
        }
        if (desc.fragment_entry.is_none() || desc.color_targets.is_empty()) && desc.depth.is_none()
        {
            return Err(GpuError::InvalidDescriptor {
                field: "RenderPipelineDesc.color_targets",
                detail: format!(
                    "render pipeline `{}` must declare at least one color target or a depth/stencil attachment",
                    desc.label
                ),
            });
        }
        if samples != 1 {
            if samples != 4 {
                return Err(GpuError::InvalidDescriptor {
                    field: "RenderPipelineDesc.sample_count",
                    detail: format!(
                        "render pipeline `{}` sample_count must be 1 or 4, got {samples}",
                        desc.label
                    ),
                });
            }
            let uses_hdr = desc
                .color_targets
                .iter()
                .any(|ct| ct.format == TextureFormat::Rgba16Float);
            let max_samples = if uses_hdr {
                capabilities.max_msaa_samples_hdr
            } else {
                capabilities.max_msaa_samples_rgba8
            };
            if samples > max_samples {
                return Err(GpuError::UnsupportedCapability {
                    capability: "msaa_4x",
                    active_tier: capabilities.tier,
                    fix_hint: "fall back to sample_count = 1 when max_msaa_samples < 4",
                });
            }
        }
        let device_limits = device.limits();
        let max_color_attachments =
            usize::try_from(device_limits.max_color_attachments.min(8)).unwrap_or(4);
        let max_vb_stride = u64::from(device_limits.max_vertex_buffer_array_stride).min(2048);
        if desc.color_targets.len() > max_color_attachments {
            return Err(GpuError::InvalidDescriptor {
                field: "RenderPipelineDesc.color_targets",
                detail: format!(
                    "render pipeline `{}` declares {} color targets, exceeding active device limit {max_color_attachments}",
                    desc.label,
                    desc.color_targets.len()
                ),
            });
        }
        let max_vbs = usize::try_from(device_limits.max_vertex_buffers.min(8)).unwrap_or(8);
        if desc.vertex_buffers.len() > max_vbs {
            return Err(GpuError::InvalidDescriptor {
                field: "RenderPipelineDesc.vertex_buffers",
                detail: format!(
                    "render pipeline `{}` declares {} vertex buffers, exceeding active device limit {max_vbs}",
                    desc.label,
                    desc.vertex_buffers.len()
                ),
            });
        }
        let max_bgs_plus_vbs =
            usize::try_from(device_limits.max_bind_groups_plus_vertex_buffers).unwrap_or(24);
        let total_bgs_plus_vbs = desc
            .bind_group_layouts
            .len()
            .saturating_add(desc.vertex_buffers.len());
        if total_bgs_plus_vbs > max_bgs_plus_vbs {
            return Err(GpuError::SizeOutOfBounds {
                label: format!("{}.bind_groups_plus_vertex_buffers", desc.label),
                requested: u64::try_from(total_bgs_plus_vbs).unwrap_or(u64::MAX),
                limit: u64::try_from(max_bgs_plus_vbs).unwrap_or(24),
            });
        }
        let mut seen_vertex_locations: u32 = 0;
        for (slot, vb) in desc.vertex_buffers.iter().enumerate() {
            if vb.array_stride > max_vb_stride || !vb.array_stride.is_multiple_of(4) {
                return Err(GpuError::InvalidDescriptor {
                    field: "VertexBufferLayout.array_stride",
                    detail: format!(
                        "render pipeline `{}` vertex buffer {slot}: array_stride {} must be a 4-byte multiple <= {max_vb_stride}",
                        desc.label, vb.array_stride
                    ),
                });
            }
            for attr in &vb.attributes {
                if attr.shader_location >= 16 {
                    return Err(GpuError::InvalidDescriptor {
                        field: "VertexAttribute.shader_location",
                        detail: format!(
                            "render pipeline `{}` vertex buffer {slot}: shader_location {} must be < 16",
                            desc.label, attr.shader_location
                        ),
                    });
                }
                let loc_bit = 1u32 << attr.shader_location;
                if (seen_vertex_locations & loc_bit) != 0 {
                    return Err(GpuError::InvalidDescriptor {
                        field: "VertexAttribute.shader_location",
                        detail: format!(
                            "render pipeline `{}` declares duplicate @location({}) across vertex attributes",
                            desc.label, attr.shader_location
                        ),
                    });
                }
                seen_vertex_locations |= loc_bit;
                if !attr.offset.is_multiple_of(4) {
                    return Err(GpuError::InvalidDescriptor {
                        field: "VertexAttribute.offset",
                        detail: format!(
                            "render pipeline `{}` vertex buffer {slot} @location({}): offset {} must be 4-byte aligned",
                            desc.label, attr.shader_location, attr.offset
                        ),
                    });
                }
                let attr_end = attr
                    .offset
                    .checked_add(attr.format.byte_size())
                    .ok_or_else(|| GpuError::InvalidDescriptor {
                        field: "VertexAttribute.offset",
                        detail: format!(
                            "render pipeline `{}` vertex buffer {slot} @location({}): offset {} overflowed u64",
                            desc.label, attr.shader_location, attr.offset
                        ),
                    })?;
                let max_end = if vb.array_stride > 0 {
                    vb.array_stride
                } else {
                    2048
                };
                if attr_end > max_end {
                    return Err(GpuError::InvalidDescriptor {
                        field: "VertexAttribute.offset",
                        detail: format!(
                            "render pipeline `{}` vertex buffer {slot} @location({}): attribute byte range {}..{attr_end} exceeds stride {max_end}",
                            desc.label, attr.shader_location, attr.offset
                        ),
                    });
                }
            }
        }
        for (i, ct) in desc.color_targets.iter().enumerate() {
            if ct.format.is_depth() {
                return Err(GpuError::InvalidDescriptor {
                    field: "ColorTargetState.format",
                    detail: format!(
                        "render pipeline `{}` target {i}: depth/stencil format {:?} cannot be used as a color target",
                        desc.label, ct.format
                    ),
                });
            }
            if ct.format == TextureFormat::Rgba16Float && !capabilities.has_hdr_render_targets {
                return Err(GpuError::UnsupportedCapability {
                    capability: "hdr_render_targets",
                    active_tier: capabilities.tier,
                    fix_hint: "use TextureFormat::Rgba8Unorm when capabilities.has_hdr_render_targets is false",
                });
            }
            if let BlendMode::Custom(state) = ct.blend
                && !state.is_valid()
            {
                return Err(GpuError::InvalidDescriptor {
                    field: "ColorTargetState.blend",
                    detail: format!(
                        "render pipeline `{}` target {i}: Min/Max blend operations need One factors, got {state:?}",
                        desc.label
                    ),
                });
            }
            if ct.format == TextureFormat::Rgba32Float {
                if samples != 1 {
                    return Err(GpuError::UnsupportedCapability {
                        capability: "rgba32float_msaa",
                        active_tier: capabilities.tier,
                        fix_hint: "use sample_count = 1 for TextureFormat::Rgba32Float",
                    });
                }
                if ct.blend != BlendMode::Opaque {
                    return Err(GpuError::InvalidDescriptor {
                        field: "ColorTargetState.blend",
                        detail: format!(
                            "render pipeline `{}` target {i}: Rgba32Float is not blendable; use BlendMode::Opaque",
                            desc.label
                        ),
                    });
                }
            }
        }
        validate_mrt_bytes_per_sample(
            &desc.label,
            desc.color_targets.iter().map(|ct| ct.format.to_wgpu()),
            device.limits().max_color_attachment_bytes_per_sample,
        )?;
        if let Some(d) = desc.depth {
            if !d.format.is_depth() {
                return Err(GpuError::InvalidDescriptor {
                    field: "DepthState.format",
                    detail: format!(
                        "render pipeline `{}` depth format {:?} is not a depth/stencil format",
                        desc.label, d.format
                    ),
                });
            }
            if d.bias != crate::types::DepthBias::default()
                && !matches!(
                    desc.topology,
                    crate::types::PrimitiveTopology::TriangleList
                        | crate::types::PrimitiveTopology::TriangleStrip
                )
            {
                return Err(GpuError::InvalidDescriptor {
                    field: "DepthState.bias",
                    detail: format!(
                        "render pipeline `{}` sets non-zero DepthBias {:?} on non-triangle topology {:?} (WebGPU requires zero bias for lines/points)",
                        desc.label, d.bias, desc.topology
                    ),
                });
            }
        }
        if ext.stencil.is_enabled() && !desc.depth.is_some_and(|d| d.format.has_stencil()) {
            return Err(GpuError::InvalidDescriptor {
                field: "RenderPipelineExt.stencil",
                detail: format!(
                    "render pipeline `{}` enables stencil but its depth format is {:?}; use TextureFormat::Depth24PlusStencil8",
                    desc.label,
                    desc.depth.map(|d| d.format)
                ),
            });
        }
        if desc.bind_group_layouts.len()
            > usize::try_from(capabilities.max_bind_groups).unwrap_or(usize::MAX)
        {
            return Err(GpuError::SizeOutOfBounds {
                label: format!("{}.bind_group_layouts", desc.label),
                requested: u64::try_from(desc.bind_group_layouts.len()).unwrap_or(u64::MAX),
                limit: u64::from(capabilities.max_bind_groups),
            });
        }
        Self::validate_pipeline_bind_group_layouts(
            device,
            capabilities,
            &desc.label,
            layout_descs,
        )?;

        let layouts: Vec<Option<&wgpu::BindGroupLayout>> =
            bgl_refs.iter().map(|&l| Some(l)).collect();
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{}_layout", desc.label)),
            bind_group_layouts: &layouts,
            immediate_size: 0,
        });

        let attr_storage: Vec<Vec<wgpu::VertexAttribute>> = desc
            .vertex_buffers
            .iter()
            .map(|vb| {
                vb.attributes
                    .iter()
                    .map(|a| wgpu::VertexAttribute {
                        format: a.format.to_wgpu(),
                        offset: a.offset,
                        shader_location: a.shader_location,
                    })
                    .collect()
            })
            .collect();

        let vertex_buffers: Vec<Option<wgpu::VertexBufferLayout<'_>>> = desc
            .vertex_buffers
            .iter()
            .zip(attr_storage.iter())
            .map(|(vb, attrs)| {
                Some(wgpu::VertexBufferLayout {
                    array_stride: vb.array_stride,
                    step_mode: vb.step_mode.to_wgpu(),
                    attributes: attrs.as_slice(),
                })
            })
            .collect();

        let color_targets: Vec<Option<wgpu::ColorTargetState>> = desc
            .color_targets
            .iter()
            .map(|ct| {
                Some(wgpu::ColorTargetState {
                    format: ct.format.to_wgpu(),
                    blend: ct.blend.to_wgpu(),
                    write_mask: ext.color_write_mask.to_wgpu(),
                })
            })
            .collect();

        let fragment = desc
            .fragment_entry
            .as_deref()
            .map(|entry_point| wgpu::FragmentState {
                module: shader_module,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &color_targets,
            });

        let depth_stencil = desc.depth.map(|d| wgpu::DepthStencilState {
            format: d.format.to_wgpu(),
            depth_write_enabled: Some(d.depth_write),
            depth_compare: Some(d.depth_compare.to_wgpu()),
            stencil: ext.stencil.to_wgpu(),
            bias: wgpu::DepthBiasState {
                constant: d.bias.constant,
                slope_scale: d.bias.slope_scale(),
                clamp: d.bias.clamp(),
            },
        });

        Ok(
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(&desc.label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: shader_module,
                    entry_point: Some(&desc.vertex_entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &vertex_buffers,
                },
                primitive: wgpu::PrimitiveState {
                    topology: desc.topology.to_wgpu(),
                    strip_index_format: None,
                    front_face: ext.front_face.to_wgpu(),
                    cull_mode: desc.cull_mode.to_wgpu(),
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil,
                multisample: wgpu::MultisampleState {
                    count: samples,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                fragment,
                multiview_mask: None,
                cache: None,
            }),
        )
    }

    /// Destroys a render pipeline handle.
    pub fn destroy_render_pipeline(
        &mut self,
        handle: RenderPipelineHandle,
    ) -> Result<(), GpuError> {
        let _ = self
            .render_pipelines
            .remove(handle.index(), handle.generation())?;
        Ok(())
    }

    /// Creates a compute pipeline (gated on `capabilities.has_compute`).
    pub fn create_compute_pipeline(
        &mut self,
        desc: &ComputePipelineDesc,
    ) -> Result<ComputePipelineHandle, GpuError> {
        let shader_desc = self
            .shaders
            .get(desc.shader.index(), desc.shader.generation())?
            .desc
            .clone();
        let (raw, layout_descs) = self.compile_compute_pipeline_raw(desc, None, None)?;
        let (idx, generation) = self.compute_pipelines.insert(ComputePipelineEntry {
            raw,
            desc: desc.clone(),
            shader_desc,
            layout_descs,
        })?;
        Ok(ComputePipelineHandle::from_raw_parts(idx, generation))
    }

    fn compile_compute_pipeline_raw(
        &self,
        desc: &ComputePipelineDesc,
        shader_override: Option<(&wgpu::ShaderModule, Option<EntryPointMeta>)>,
        fallback_layouts: Option<&[BindGroupLayoutDesc]>,
    ) -> Result<(wgpu::ComputePipeline, Vec<BindGroupLayoutDesc>), GpuError> {
        if !self.capabilities.has_compute {
            return Err(GpuError::UnsupportedCapability {
                capability: "compute_shaders",
                active_tier: self.capabilities.tier,
                fix_hint: "run the CPU/raster fallback pass when capabilities.has_compute is false",
            });
        }
        let (shader_module, ep_meta) = match shader_override {
            Some((m, meta)) => (m, meta),
            None => {
                let shader_entry = self
                    .shaders
                    .get(desc.shader.index(), desc.shader.generation())?;
                let meta = match shader_entry.entry_points.get(&desc.entry_point) {
                    Some(&m) if m.stage == wgpu::naga::ShaderStage::Compute => m,
                    other => {
                        return Err(GpuError::InvalidDescriptor {
                            field: "ComputePipelineDesc.entry_point",
                            detail: format!(
                                "compute pipeline `{}` requires @compute entry point `{}` in shader `{}` (found {:?})",
                                desc.label,
                                desc.entry_point,
                                shader_entry.desc.label,
                                other.map(|m| m.stage)
                            ),
                        });
                    }
                };
                (&shader_entry.raw, Some(meta))
            }
        };
        let mut ephemeral_bgls = Vec::new();
        let mut layout_descs = Vec::with_capacity(desc.bind_group_layouts.len());
        for (bi, &bgl) in desc.bind_group_layouts.iter().enumerate() {
            if let Ok(entry) = self.bind_group_layouts.get(bgl.index(), bgl.generation()) {
                layout_descs.push(entry.desc.clone());
            } else if let Some(l_desc) = fallback_layouts.and_then(|ls| ls.get(bi)) {
                ephemeral_bgls.push((
                    bi,
                    Self::build_bind_group_layout_on(&self.device, &self.capabilities, l_desc)?,
                ));
                layout_descs.push(l_desc.clone());
            } else {
                return Err(GpuError::InvalidHandle {
                    kind: "bind_group_layout",
                    index: bgl.index(),
                    generation: bgl.generation(),
                });
            }
        }
        let mut bgl_refs = Vec::with_capacity(desc.bind_group_layouts.len());
        for (bi, &bgl) in desc.bind_group_layouts.iter().enumerate() {
            if let Ok(entry) = self.bind_group_layouts.get(bgl.index(), bgl.generation()) {
                bgl_refs.push(&entry.raw);
            } else if let Some((_, raw_l)) = ephemeral_bgls.iter().find(|(i, _)| *i == bi) {
                bgl_refs.push(raw_l);
            }
        }
        let raw = Self::compile_compute_pipeline_on(
            &self.device,
            &self.capabilities,
            desc,
            shader_module,
            ep_meta,
            &bgl_refs,
            &layout_descs,
        )?;
        Ok((raw, layout_descs))
    }

    fn compile_compute_pipeline_on(
        device: &wgpu::Device,
        capabilities: &GpuCapabilities,
        desc: &ComputePipelineDesc,
        shader_module: &wgpu::ShaderModule,
        ep_meta: Option<EntryPointMeta>,
        bgl_refs: &[&wgpu::BindGroupLayout],
        layout_descs: &[BindGroupLayoutDesc],
    ) -> Result<wgpu::ComputePipeline, GpuError> {
        if !capabilities.has_compute {
            return Err(GpuError::UnsupportedCapability {
                capability: "compute_shaders",
                active_tier: capabilities.tier,
                fix_hint: "run the CPU/raster fallback pass when capabilities.has_compute is false",
            });
        }
        if let Some(meta) = ep_meta {
            let limits = device.limits();
            let [wx, wy, wz] = meta.workgroup_size;
            if wx == 0 || wy == 0 || wz == 0 {
                return Err(GpuError::InvalidDescriptor {
                    field: "ComputePipelineDesc.entry_point",
                    detail: format!(
                        "compute pipeline `{}` entry point `{}` has zero workgroup dimension {:?}",
                        desc.label, desc.entry_point, meta.workgroup_size
                    ),
                });
            }
            for (axis, dim, limit) in [
                ("x", wx, limits.max_compute_workgroup_size_x),
                ("y", wy, limits.max_compute_workgroup_size_y),
                ("z", wz, limits.max_compute_workgroup_size_z),
            ] {
                if dim > limit {
                    return Err(GpuError::SizeOutOfBounds {
                        label: format!("{}.workgroup_size.{axis}", desc.label),
                        requested: u64::from(dim),
                        limit: u64::from(limit),
                    });
                }
            }
            let total_invocations = u64::from(wx)
                .saturating_mul(u64::from(wy))
                .saturating_mul(u64::from(wz));
            let max_invocations = u64::from(limits.max_compute_invocations_per_workgroup).min(
                u64::from(capabilities.max_compute_invocations_per_workgroup.max(1)),
            );
            if total_invocations > max_invocations {
                return Err(GpuError::SizeOutOfBounds {
                    label: format!("{}.workgroup_invocations", desc.label),
                    requested: total_invocations,
                    limit: max_invocations,
                });
            }
            let max_wg_bytes = u64::from(limits.max_compute_workgroup_storage_size);
            if meta.workgroup_bytes > max_wg_bytes {
                return Err(GpuError::SizeOutOfBounds {
                    label: format!("{}.workgroup_storage_bytes", desc.label),
                    requested: meta.workgroup_bytes,
                    limit: max_wg_bytes,
                });
            }
        }
        if desc.bind_group_layouts.len()
            > usize::try_from(capabilities.max_bind_groups).unwrap_or(usize::MAX)
        {
            return Err(GpuError::SizeOutOfBounds {
                label: format!("{}.bind_group_layouts", desc.label),
                requested: u64::try_from(desc.bind_group_layouts.len()).unwrap_or(u64::MAX),
                limit: u64::from(capabilities.max_bind_groups),
            });
        }
        Self::validate_pipeline_bind_group_layouts(
            device,
            capabilities,
            &desc.label,
            layout_descs,
        )?;

        let layouts: Vec<Option<&wgpu::BindGroupLayout>> =
            bgl_refs.iter().map(|&l| Some(l)).collect();
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{}_layout", desc.label)),
            bind_group_layouts: &layouts,
            immediate_size: 0,
        });

        Ok(
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&desc.label),
                layout: Some(&pipeline_layout),
                module: shader_module,
                entry_point: Some(&desc.entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            }),
        )
    }

    /// Destroys a compute pipeline handle.
    pub fn destroy_compute_pipeline(
        &mut self,
        handle: ComputePipelineHandle,
    ) -> Result<(), GpuError> {
        let _ = self
            .compute_pipelines
            .remove(handle.index(), handle.generation())?;
        Ok(())
    }

    /// Begins recording GPU commands for a frame or offscreen batch.
    #[must_use]
    pub fn create_encoder(&self, label: &str) -> FrameEncoder {
        static NEXT_ENCODER_ID: AtomicU64 = AtomicU64::new(1);
        let encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        FrameEncoder {
            encoder_id: NEXT_ENCODER_ID.fetch_add(1, Ordering::Relaxed),
            encoder: Some(encoder),
            next_query_index: 0,
            recorded_passes: Vec::new(),
            submission_state: Arc::new(AtomicU8::new(ENCODER_STATE_OPEN)),
        }
    }

    /// Reads back pass timings for a [`TimestampSubmission`] produced before submitting.
    ///
    /// When `capabilities.has_timestamps` is `true`, resolves real GPU ticks into nanoseconds;
    /// otherwise returns an explicit [`TimingSource::CpuOnly`] report with `gpu_ns: None`.
    #[cfg(not(target_family = "wasm"))]
    pub fn readback_timings(
        &self,
        submission: &TimestampSubmission,
    ) -> Result<FrameTimings, GpuError> {
        if self.is_device_lost() {
            return Err(GpuError::DeviceLost {
                detail: "cannot readback timings while GPU device is lost; call recreate_device()"
                    .to_owned(),
            });
        }
        let Some(pool) = self.timestamps.as_ref() else {
            return Ok(FrameTimings {
                source: TimingSource::CpuOnly,
                timestamp_period_ns: 0.0,
                passes: submission
                    .passes
                    .iter()
                    .map(|(name, _)| PassTiming {
                        pass_name: name.clone(),
                        gpu_ns: None,
                        source: TimingSource::CpuOnly,
                    })
                    .collect(),
            });
        };
        if submission.query_count == 0 {
            return Ok(FrameTimings {
                source: TimingSource::GpuTimestamp,
                timestamp_period_ns: pool.period_ns,
                passes: Vec::new(),
            });
        }

        let byte_len = u64::from(submission.query_count) * u64::from(wgpu::QUERY_SIZE);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine_gpu_timestamp_staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("engine_gpu_timestamp_readback"),
            });
        encoder.copy_buffer_to_buffer(&pool.resolve_buffer, 0, &staging, 0, byte_len);
        self.queue.submit(std::iter::once(encoder.finish()));

        let (tx, rx) = mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::ReadbackFailed {
                detail: format!("timestamp poll failed: {e}"),
            })?;
        rx.recv()
            .map_err(|e| GpuError::ReadbackFailed {
                detail: format!("timestamp callback dropped: {e}"),
            })?
            .map_err(|e| GpuError::ReadbackFailed {
                detail: format!("timestamp map failed: {e}"),
            })?;

        let ticks: Vec<u64> = {
            let mapped = staging
                .get_mapped_range(..)
                .map_err(|e| GpuError::ReadbackFailed {
                    detail: format!("timestamp mapped range unavailable: {e:?}"),
                })?;
            mapped
                .as_chunks::<8>()
                .0
                .iter()
                .map(|chunk| u64::from_le_bytes(*chunk))
                .collect()
        };
        staging.unmap();
        staging.destroy();

        let passes = submission
            .passes
            .iter()
            .map(|(name, slot)| {
                let gpu_ns = slot.and_then(|(begin, end)| {
                    let b = *ticks.get(usize::try_from(begin).ok()?)?;
                    let e = *ticks.get(usize::try_from(end).ok()?)?;
                    Some(ticks_to_nanos(b, e, pool.period_ns))
                });
                PassTiming {
                    pass_name: name.clone(),
                    gpu_ns,
                    source: if gpu_ns.is_some() {
                        TimingSource::GpuTimestamp
                    } else {
                        TimingSource::CpuOnly
                    },
                }
            })
            .collect();

        Ok(FrameTimings {
            source: TimingSource::GpuTimestamp,
            timestamp_period_ns: pool.period_ns,
            passes,
        })
    }

    /// Submits a finished [`FrameEncoder`] to the GPU queue, returning [`GpuError::DeviceLost`]
    /// without submitting if the device has reported loss.
    pub fn try_submit(&self, mut encoder: FrameEncoder) -> Result<(), GpuError> {
        if self.is_device_lost() {
            encoder
                .submission_state
                .store(ENCODER_STATE_ABANDONED, Ordering::Release);
            return Err(GpuError::DeviceLost {
                detail: "cannot submit commands while GPU device is lost; call recreate_device()"
                    .to_owned(),
            });
        }
        if let Some(raw_enc) = encoder.encoder.take() {
            self.queue.submit(std::iter::once(raw_enc.finish()));
            encoder
                .submission_state
                .store(ENCODER_STATE_SUBMITTED, Ordering::Release);
        }
        Ok(())
    }

    /// Submits a finished [`FrameEncoder`] to the GPU queue (stops submitting safely if device is lost).
    pub fn submit(&self, encoder: FrameEncoder) {
        if let Err(err) = self.try_submit(encoder) {
            log::warn!("{err}");
        }
    }

    /// Presents an acquired [`SurfaceFrame`] after submitting its rendering commands.
    pub fn present(&self, frame: SurfaceFrame) {
        drop(frame.view);
        self.queue.present(frame.texture);
    }

    /// Copies a 4-byte-per-texel offscreen color texture (`Rgba8*` / `Bgra8*`) back to CPU memory.
    ///
    /// Texture must have been created with [`TextureUsage::COPY_SRC`]. Blocks until GPU
    /// completion (native only).
    #[cfg(not(target_family = "wasm"))]
    pub fn readback_rgba8(&self, texture: TextureHandle) -> Result<Vec<u8>, GpuError> {
        let entry = self.textures.get(texture.index(), texture.generation())?;
        if entry.desc.format.bytes_per_texel() != Some(4) {
            return Err(GpuError::InvalidDescriptor {
                field: "TextureDesc.format",
                detail: format!(
                    "readback_rgba8 requires a 4-byte color format, got {:?}",
                    entry.desc.format
                ),
            });
        }
        self.readback_texture_bytes(texture)
    }

    /// Copies mip 0 of any colour texture back to CPU memory as tightly packed rows of
    /// `format.bytes_per_texel()` bytes per texel (e.g. 16 for [`TextureFormat::Rgba32Float`]).
    ///
    /// Texture must have been created with [`TextureUsage::COPY_SRC`]. Blocks until GPU
    /// completion (native only).
    #[cfg(not(target_family = "wasm"))]
    pub fn readback_texture_bytes(&self, texture: TextureHandle) -> Result<Vec<u8>, GpuError> {
        if self.is_device_lost() {
            return Err(GpuError::DeviceLost {
                detail: "cannot read back while device is lost; call recreate_device first"
                    .to_owned(),
            });
        }
        let entry = self.textures.get(texture.index(), texture.generation())?;
        self.readback_texture_region_bytes(
            texture,
            0,
            [0, 0],
            [entry.desc.width, entry.desc.height],
        )
    }

    /// Copies a `size[0] × size[1]` sub-rectangle starting at `origin` of `mip_level` from any
    /// single-sample `COPY_SRC` colour texture back to CPU memory as tightly packed rows of
    /// `format.bytes_per_texel()` bytes per texel (native only).
    #[cfg(not(target_family = "wasm"))]
    pub fn readback_texture_region_bytes(
        &self,
        texture: TextureHandle,
        mip_level: u32,
        origin: [u32; 2],
        size: [u32; 2],
    ) -> Result<Vec<u8>, GpuError> {
        if self.is_device_lost() {
            return Err(GpuError::DeviceLost {
                detail: "cannot read back while device is lost; call recreate_device first"
                    .to_owned(),
            });
        }
        let entry = self.textures.get(texture.index(), texture.generation())?;
        if entry.desc.sample_count.max(1) != 1 {
            return Err(GpuError::InvalidDescriptor {
                field: "TextureDesc.sample_count",
                detail: format!(
                    "readback requires sample_count == 1; resolve multisampled texture `{}` first",
                    entry.desc.label
                ),
            });
        }
        if !entry.desc.usage.contains(TextureUsage::COPY_SRC) {
            return Err(GpuError::InvalidDescriptor {
                field: "TextureDesc.usage",
                detail: format!(
                    "texture `{}` lacks COPY_SRC usage required for readback",
                    entry.desc.label
                ),
            });
        }
        let mip_count = entry.desc.mip_levels.max(1);
        if mip_level >= mip_count {
            return Err(GpuError::InvalidDescriptor {
                field: "mip_level",
                detail: format!(
                    "texture `{}` mip_level {mip_level} >= mip_levels {mip_count}",
                    entry.desc.label
                ),
            });
        }
        let bpp =
            entry
                .desc
                .format
                .bytes_per_texel()
                .ok_or_else(|| GpuError::InvalidDescriptor {
                    field: "TextureDesc.format",
                    detail: format!(
                        "readback requires a colour format, got depth format {:?}",
                        entry.desc.format
                    ),
                })?;
        let (mip_w, mip_h) = mip_extent_2d(entry.desc.width, entry.desc.height, mip_level);
        let [x, y] = origin;
        let [width, height] = size;
        let fits = |o: u32, n: u32, max: u32| o.checked_add(n).is_some_and(|end| end <= max);
        if width == 0 || height == 0 || !fits(x, width, mip_w) || !fits(y, height, mip_h) {
            return Err(GpuError::InvalidDescriptor {
                field: "region",
                detail: format!(
                    "texture `{}` mip {mip_level} is {mip_w}x{mip_h}; readback region {width}x{height} at ({x}, {y}) is empty or out of bounds",
                    entry.desc.label
                ),
            });
        }
        let (unpadded, padded, staging_bytes) = checked_readback_layout(width, height, bpp)?;
        if staging_bytes > self.capabilities.max_buffer_size_bytes {
            return Err(GpuError::SizeOutOfBounds {
                label: format!("{}.readback_staging", entry.desc.label),
                requested: staging_bytes,
                limit: self.capabilities.max_buffer_size_bytes,
            });
        }

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine_gpu_readback_staging"),
            size: staging_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("engine_gpu_readback_encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &entry.raw,
                mip_level,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let (tx, rx) = mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::ReadbackFailed {
                detail: format!("device poll failed: {e}"),
            })?;
        rx.recv()
            .map_err(|e| GpuError::ReadbackFailed {
                detail: format!("map callback channel dropped: {e}"),
            })?
            .map_err(|e| GpuError::ReadbackFailed {
                detail: format!("staging buffer map failed: {e}"),
            })?;

        let unpadded_usize =
            usize::try_from(unpadded).map_err(|_| GpuError::ArithmeticOverflow {
                context: "readback_rgba8::unpadded_usize",
            })?;
        let padded_usize = usize::try_from(padded).map_err(|_| GpuError::ArithmeticOverflow {
            context: "readback_rgba8::padded_usize",
        })?;
        let height_usize = usize::try_from(height).map_err(|_| GpuError::ArithmeticOverflow {
            context: "readback_rgba8::height_usize",
        })?;
        let out_len =
            unpadded_usize
                .checked_mul(height_usize)
                .ok_or(GpuError::ArithmeticOverflow {
                    context: "readback_rgba8::out_len",
                })?;

        let mut out = Vec::with_capacity(out_len);
        {
            let mapped = staging
                .get_mapped_range(..)
                .map_err(|e| GpuError::ReadbackFailed {
                    detail: format!("mapped range unavailable: {e:?}"),
                })?;
            for row in mapped.chunks(padded_usize).take(height_usize) {
                out.extend_from_slice(&row[..unpadded_usize]);
            }
        }
        staging.unmap();
        staging.destroy();
        Ok(out)
    }

    /// Reads back full `mip_level` of an 8-bit `Rgba8*` or `Bgra8*` single-sample `COPY_SRC`
    /// texture into a canonical `[R, G, B, A]` [`crate::capture::CapturedImageRgba8`] (native only).
    #[cfg(not(target_family = "wasm"))]
    pub fn readback_rgba8_canonical(
        &self,
        texture: TextureHandle,
        mip_level: u32,
    ) -> Result<crate::capture::CapturedImageRgba8, GpuError> {
        let entry = self.textures.get(texture.index(), texture.generation())?;
        let mip_count = entry.desc.mip_levels.max(1);
        if mip_level >= mip_count {
            return Err(GpuError::InvalidDescriptor {
                field: "mip_level",
                detail: format!(
                    "texture `{}` mip_level {mip_level} >= mip_levels {mip_count}",
                    entry.desc.label
                ),
            });
        }
        let (mip_w, mip_h) = mip_extent_2d(entry.desc.width, entry.desc.height, mip_level);
        self.readback_rgba8_canonical_region(texture, mip_level, [0, 0], [mip_w, mip_h])
    }

    /// Reads back a `size[0] × size[1]` sub-rectangle starting at `origin` of `mip_level` from an
    /// 8-bit `Rgba8*` or `Bgra8*` single-sample `COPY_SRC` texture into a canonical `[R, G, B, A]`
    /// [`crate::capture::CapturedImageRgba8`], normalizing any `Bgra8*` byte order automatically
    /// (native only).
    #[cfg(not(target_family = "wasm"))]
    pub fn readback_rgba8_canonical_region(
        &self,
        texture: TextureHandle,
        mip_level: u32,
        origin: [u32; 2],
        size: [u32; 2],
    ) -> Result<crate::capture::CapturedImageRgba8, GpuError> {
        let entry = self.textures.get(texture.index(), texture.generation())?;
        let swizzle_bgra =
            crate::capture::is_canonical_rgba8_readback_format(entry.desc.format).ok_or_else(
                || GpuError::InvalidDescriptor {
                    field: "TextureDesc.format",
                    detail: format!(
                        "readback_rgba8_canonical_region requires an 8-bit RGBA/BGRA color format, got {:?}",
                        entry.desc.format
                    ),
                },
            )?;
        let mut bytes = self.readback_texture_region_bytes(texture, mip_level, origin, size)?;
        if swizzle_bgra {
            crate::capture::swizzle_bgra8_in_place(&mut bytes);
        }
        crate::capture::CapturedImageRgba8::new(size[0], size[1], bytes)
    }

    /// Reads back a `MAP_READ` / `COPY_SRC` GPU buffer on native platforms (useful for compute
    /// verification tests without creating a texture).
    #[cfg(not(target_family = "wasm"))]
    pub fn readback_buffer(&self, buffer: BufferHandle) -> Result<Vec<u8>, GpuError> {
        if self.is_device_lost() {
            return Err(GpuError::DeviceLost {
                detail: "cannot read back while device is lost; call recreate_device first"
                    .to_owned(),
            });
        }
        let entry = self.buffers.get(buffer.index(), buffer.generation())?;
        if !entry.desc.usage.contains(BufferUsage::COPY_SRC) {
            return Err(GpuError::InvalidDescriptor {
                field: "BufferDesc.usage",
                detail: format!(
                    "buffer `{}` lacks COPY_SRC usage required for readback_buffer",
                    entry.desc.label
                ),
            });
        }
        let size = entry.desc.size_bytes;
        if !size.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) {
            return Err(GpuError::InvalidDescriptor {
                field: "BufferDesc.size_bytes",
                detail: format!(
                    "buffer `{}` size_bytes {size} must be a multiple of {} bytes for readback_buffer",
                    entry.desc.label,
                    wgpu::COPY_BUFFER_ALIGNMENT
                ),
            });
        }
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine_gpu_buffer_readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("engine_gpu_buffer_readback_encoder"),
            });
        encoder.copy_buffer_to_buffer(&entry.raw, 0, &staging, 0, size);
        self.queue.submit(std::iter::once(encoder.finish()));

        let (tx, rx) = mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::ReadbackFailed {
                detail: format!("device poll failed: {e}"),
            })?;
        rx.recv()
            .map_err(|e| GpuError::ReadbackFailed {
                detail: format!("map callback channel dropped: {e}"),
            })?
            .map_err(|e| GpuError::ReadbackFailed {
                detail: format!("buffer map failed: {e}"),
            })?;

        let bytes = {
            let mapped = staging
                .get_mapped_range(..)
                .map_err(|e| GpuError::ReadbackFailed {
                    detail: format!("mapped range unavailable: {e:?}"),
                })?;
            mapped.to_vec()
        };
        staging.unmap();
        staging.destroy();
        Ok(bytes)
    }

    /// Explicitly unstable raw-`wgpu` escape hatch (opt-in `raw-wgpu` feature only).
    ///
    /// Exists strictly so Studio's `egui-wgpu` viewport bridge can interoperate without
    /// leaking `wgpu` types into gameplay, scene, or core crates.
    #[cfg(feature = "raw-wgpu")]
    #[must_use]
    pub fn raw_wgpu(&self) -> RawWgpuRefs<'_> {
        RawWgpuRefs {
            adapter: &self.adapter,
            device: &self.device,
            queue: &self.queue,
        }
    }
}

/// Borrowed raw `wgpu` references exposed ONLY when the opt-in `raw-wgpu` feature is enabled.
#[cfg(feature = "raw-wgpu")]
#[derive(Debug, Clone, Copy)]
pub struct RawWgpuRefs<'a> {
    /// Underlying `wgpu::Adapter`.
    pub adapter: &'a wgpu::Adapter,
    /// Underlying `wgpu::Device`.
    pub device: &'a wgpu::Device,
    /// Underlying `wgpu::Queue`.
    pub queue: &'a wgpu::Queue,
}

/// Managed presentation surface (e.g. browser `<canvas>` swapchain).
#[derive(Debug)]
pub struct SurfaceContext {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    format: TextureFormat,
    needs_reconfigure: bool,
}

/// Acquired frame from a [`SurfaceContext`]. Pass to [`GpuDevice::present`] after submitting draws.
#[derive(Debug)]
pub struct SurfaceFrame {
    texture: wgpu::SurfaceTexture,
    view: wgpu::TextureView,
}

impl SurfaceFrame {
    /// Physical pixel `(width, height)` of this acquired swapchain texture.
    #[must_use]
    pub fn dimensions(&self) -> (u32, u32) {
        (self.texture.texture.width(), self.texture.texture.height())
    }
}

impl SurfaceContext {
    #[allow(dead_code)]
    fn new(
        gpu: &GpuDevice,
        surface: wgpu::Surface<'static>,
        settings: &SurfaceConfig,
    ) -> Result<Self, GpuError> {
        let max_dim = gpu.capabilities().max_texture_dimension_2d.max(1);
        let width = settings.width.clamp(1, max_dim);
        let height = settings.height.clamp(1, max_dim);
        let mut config = surface
            .get_default_config(&gpu.adapter, width, height)
            .ok_or_else(|| GpuError::SurfaceUnsupported {
                detail: format!(
                    "adapter `{}` returned no default config for surface",
                    gpu.capabilities().adapter_name
                ),
            })?;
        let caps = surface.get_capabilities(&gpu.adapter);
        let format =
            choose_surface_format(&caps.formats, settings.prefer_srgb).ok_or_else(|| {
                GpuError::SurfaceUnsupported {
                    detail: format!("no supported 8-bit surface format in {:?}", caps.formats),
                }
            })?;
        config.format = format.to_wgpu();
        config.present_mode = if settings.vsync {
            wgpu::PresentMode::AutoVsync
        } else {
            wgpu::PresentMode::AutoNoVsync
        };
        if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::Opaque) {
            config.alpha_mode = wgpu::CompositeAlphaMode::Opaque;
        }
        surface.configure(&gpu.device, &config);
        Ok(Self {
            surface,
            config,
            format,
            needs_reconfigure: false,
        })
    }

    /// Configured swapchain pixel format.
    #[must_use]
    pub const fn format(&self) -> TextureFormat {
        self.format
    }

    /// Configured physical dimensions `(width, height)`.
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// Resizes the presentation surface, clamping to `1..=max_texture_dimension_2d`.
    pub fn resize(&mut self, gpu: &GpuDevice, width: u32, height: u32) {
        let max_dim = gpu.capabilities().max_texture_dimension_2d.max(1);
        let width = width.clamp(1, max_dim);
        let height = height.clamp(1, max_dim);
        if self.config.width == width && self.config.height == height && !self.needs_reconfigure {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&gpu.device, &self.config);
        self.needs_reconfigure = false;
    }

    /// Acquires the next frame to render into, or `Ok(None)` if this frame should be skipped.
    pub fn acquire(&mut self, gpu: &GpuDevice) -> Result<Option<SurfaceFrame>, GpuError> {
        if self.needs_reconfigure {
            self.surface.configure(&gpu.device, &self.config);
            self.needs_reconfigure = false;
        }
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture) => {
                let view = texture
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                Ok(Some(SurfaceFrame { texture, view }))
            }
            wgpu::CurrentSurfaceTexture::Suboptimal(texture) => {
                self.needs_reconfigure = true;
                let view = texture
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                Ok(Some(SurfaceFrame { texture, view }))
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&gpu.device, &self.config);
                Ok(None)
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&gpu.device, &self.config);
                Ok(None)
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                Ok(None)
            }
            other => Err(GpuError::SurfaceCreation {
                detail: format!("unexpected surface acquire state: {other:?}"),
            }),
        }
    }
}

/// Lightweight handle reporting whether an associated [`FrameEncoder`] has finished (submitted or dropped).
#[derive(Debug, Clone)]
pub struct EncoderLifecycleToken(Arc<AtomicU8>);

impl EncoderLifecycleToken {
    /// Returns `true` once the associated [`FrameEncoder`] has been submitted or dropped.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.0.load(Ordering::Acquire) != ENCODER_STATE_OPEN
    }

    /// Returns `true` when both tokens report on the same [`FrameEncoder`].
    #[must_use]
    pub fn same_encoder(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Command recorder created by [`GpuDevice::create_encoder`].
#[derive(Debug)]
pub struct FrameEncoder {
    encoder_id: u64,
    encoder: Option<wgpu::CommandEncoder>,
    next_query_index: u32,
    recorded_passes: Vec<(String, Option<(u32, u32)>)>,
    submission_state: Arc<AtomicU8>,
}

impl Drop for FrameEncoder {
    fn drop(&mut self) {
        let _ = self.submission_state.compare_exchange(
            ENCODER_STATE_OPEN,
            ENCODER_STATE_ABANDONED,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
}

impl FrameEncoder {
    /// Monotonic `u64` identifier unique to this [`FrameEncoder`] instance.
    #[must_use]
    pub const fn encoder_id(&self) -> u64 {
        self.encoder_id
    }

    /// Clones an [`EncoderLifecycleToken`] reporting when this encoder has been submitted or dropped.
    #[must_use]
    pub fn lifecycle_token(&self) -> EncoderLifecycleToken {
        EncoderLifecycleToken(Arc::clone(&self.submission_state))
    }

    pub(crate) fn raw_encoder_mut(&mut self) -> &mut wgpu::CommandEncoder {
        self.encoder
            .as_mut()
            .expect("FrameEncoder active prior to submission")
    }

    pub(crate) fn submission_state_token(&self) -> Arc<AtomicU8> {
        Arc::clone(&self.submission_state)
    }

    fn alloc_timestamp_slot(&mut self, gpu: &GpuDevice, label: &str) -> Option<(u32, u32)> {
        let slot = if gpu.timestamps.is_some() && self.next_query_index + 2 <= TIMESTAMP_QUERY_COUNT
        {
            let begin = self.next_query_index;
            let end = begin + 1;
            self.next_query_index += 2;
            Some((begin, end))
        } else {
            None
        };
        self.recorded_passes.push((label.to_owned(), slot));
        slot
    }

    /// Resolves any GPU timestamp queries recorded in this encoder into the device resolve
    /// buffer and returns a [`TimestampSubmission`] for readback after submitting.
    pub fn resolve_timestamps(&mut self, gpu: &GpuDevice) -> TimestampSubmission {
        let query_count = self.next_query_index;
        if let Some(pool) = gpu.timestamps.as_ref() {
            if query_count > 0 {
                self.raw_encoder_mut().resolve_query_set(
                    &pool.query_set,
                    0..query_count,
                    &pool.resolve_buffer,
                    0,
                );
            }
            TimestampSubmission {
                source: TimingSource::GpuTimestamp,
                passes: self.recorded_passes.clone(),
                query_count,
            }
        } else {
            TimestampSubmission {
                source: TimingSource::CpuOnly,
                passes: self.recorded_passes.clone(),
                query_count: 0,
            }
        }
    }

    /// Records one compute pass (`Tier1WebGpuCore` or higher).
    pub fn compute_pass<F>(
        &mut self,
        gpu: &GpuDevice,
        label: &str,
        record: F,
    ) -> Result<(), GpuError>
    where
        F: FnOnce(&mut ComputePassEncoder<'_>) -> Result<(), GpuError>,
    {
        if !gpu.capabilities.has_compute {
            return Err(GpuError::UnsupportedCapability {
                capability: "compute_shaders",
                active_tier: gpu.capabilities.tier,
                fix_hint: "use the CPU/raster fallback path when has_compute is false",
            });
        }
        let slot = self.alloc_timestamp_slot(gpu, label);
        let timestamp_writes = slot.and_then(|(begin, end)| {
            gpu.timestamps
                .as_ref()
                .map(|pool| wgpu::ComputePassTimestampWrites {
                    query_set: &pool.query_set,
                    beginning_of_pass_write_index: Some(begin),
                    end_of_pass_write_index: Some(end),
                })
        });
        let pass = self
            .raw_encoder_mut()
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes,
            });
        let max_bgs = usize::try_from(gpu.capabilities.max_bind_groups).unwrap_or(4);
        let mut wrapper = ComputePassEncoder {
            gpu,
            pass,
            bound_pipeline: None,
            bound_bind_groups: vec![None; max_bgs],
        };
        record(&mut wrapper)
    }

    /// Records one render pass into offscreen texture(s) and/or an acquired [`SurfaceFrame`].
    pub fn render_pass<F>(
        &mut self,
        gpu: &GpuDevice,
        surface: Option<&SurfaceFrame>,
        desc: &RenderPassDesc,
        record: F,
    ) -> Result<(), GpuError>
    where
        F: FnOnce(&mut RenderPassEncoder<'_>) -> Result<(), GpuError>,
    {
        if desc.color_attachments.is_empty() && desc.depth_attachment.is_none() {
            return Err(GpuError::InvalidDescriptor {
                field: "RenderPassDesc",
                detail: format!(
                    "render pass `{}` must declare at least one color or depth attachment",
                    desc.label
                ),
            });
        }
        let max_color_attachments =
            usize::try_from(gpu.device.limits().max_color_attachments.min(8)).unwrap_or(4);
        if desc.color_attachments.len() > max_color_attachments {
            return Err(GpuError::InvalidDescriptor {
                field: "RenderPassDesc.color_attachments",
                detail: format!(
                    "render pass `{}` declares {} color attachments, exceeding active device limit {max_color_attachments}",
                    desc.label,
                    desc.color_attachments.len()
                ),
            });
        }

        let mut pass_extent: Option<(u32, u32, u32)> = None;
        let mut color_formats: Vec<wgpu::TextureFormat> =
            Vec::with_capacity(desc.color_attachments.len());
        let mut seen_color_targets: Vec<ColorTarget> =
            Vec::with_capacity(desc.color_attachments.len() * 2);
        let mut color_attachments: Vec<Option<wgpu::RenderPassColorAttachment<'_>>> =
            Vec::with_capacity(desc.color_attachments.len());
        for attachment in &desc.color_attachments {
            if seen_color_targets.contains(&attachment.target) {
                return Err(GpuError::InvalidDescriptor {
                    field: "ColorAttachment.target",
                    detail: format!(
                        "render pass `{}` binds duplicate/aliased color target {:?}",
                        desc.label, attachment.target
                    ),
                });
            }
            seen_color_targets.push(attachment.target);
            let resolve_view = |target: ColorTarget,
                                field: &'static str|
             -> Result<
                (&wgpu::TextureView, u32, u32, u32, wgpu::TextureFormat),
                GpuError,
            > {
                match target {
                    ColorTarget::Texture(tex) => {
                        let entry = gpu.textures.get(tex.index(), tex.generation())?;
                        if entry.desc.format.is_depth() {
                            return Err(GpuError::InvalidDescriptor {
                                field,
                                detail: format!(
                                    "texture `{}` has depth format {:?} and cannot be bound as a color attachment",
                                    entry.desc.label, entry.desc.format
                                ),
                            });
                        }
                        if !entry.desc.usage.contains(TextureUsage::RENDER_ATTACHMENT) {
                            return Err(GpuError::InvalidDescriptor {
                                field,
                                detail: format!(
                                    "texture `{}` lacks RENDER_ATTACHMENT usage",
                                    entry.desc.label
                                ),
                            });
                        }
                        if entry.desc.mip_levels > 1 {
                            return Err(GpuError::InvalidDescriptor {
                                field,
                                detail: format!(
                                    "texture `{}` has mip_levels={} (> 1) and cannot be bound directly as a single-level render attachment",
                                    entry.desc.label, entry.desc.mip_levels
                                ),
                            });
                        }
                        Ok((
                            &entry.view,
                            entry.desc.width,
                            entry.desc.height,
                            entry.desc.sample_count.max(1),
                            entry.desc.format.to_wgpu(),
                        ))
                    }
                    ColorTarget::Surface => {
                        let frame = surface.ok_or_else(|| GpuError::InvalidDescriptor {
                            field,
                            detail:
                                "ColorTarget::Surface requested but no SurfaceFrame was supplied"
                                    .to_owned(),
                        })?;
                        Ok((
                            &frame.view,
                            frame.texture.texture.width(),
                            frame.texture.texture.height(),
                            frame.texture.texture.sample_count(),
                            frame.texture.texture.format(),
                        ))
                    }
                }
            };
            let (view, tw, th, ts, tfmt) =
                resolve_view(attachment.target, "ColorAttachment.target")?;
            color_formats.push(tfmt);
            if let Some((pw, ph, ps)) = pass_extent {
                if (tw, th) != (pw, ph) || ts != ps {
                    return Err(GpuError::InvalidDescriptor {
                        field: "ColorAttachment.target",
                        detail: format!(
                            "render pass `{}` color attachment ({tw}x{th}, {ts}x) mismatches pass extent ({pw}x{ph}, {ps}x)",
                            desc.label
                        ),
                    });
                }
            } else {
                pass_extent = Some((tw, th, ts));
            }
            let resolve_target = match attachment.resolve_target {
                Some(rt) => {
                    if seen_color_targets.contains(&rt) {
                        return Err(GpuError::InvalidDescriptor {
                            field: "ColorAttachment.resolve_target",
                            detail: format!(
                                "render pass `{}` binds duplicate/aliased resolve_target {rt:?}",
                                desc.label
                            ),
                        });
                    }
                    seen_color_targets.push(rt);
                    let (rview, rw, rh, rs, rfmt) =
                        resolve_view(rt, "ColorAttachment.resolve_target")?;
                    if ts <= 1 {
                        return Err(GpuError::InvalidDescriptor {
                            field: "ColorAttachment.resolve_target",
                            detail: format!(
                                "render pass `{}` specifies resolve_target on a non-multisampled ({ts}x) attachment",
                                desc.label
                            ),
                        });
                    }
                    if rs != 1 || (rw, rh) != (tw, th) || rfmt != tfmt {
                        return Err(GpuError::InvalidDescriptor {
                            field: "ColorAttachment.resolve_target",
                            detail: format!(
                                "render pass `{}` resolve_target ({rw}x{rh}, {rs}x, {rfmt:?}) must be 1x matching ({tw}x{th}, {tfmt:?})",
                                desc.label
                            ),
                        });
                    }
                    Some(rview)
                }
                None => None,
            };
            let load = match attachment.load {
                LoadOp::Clear(c) => {
                    if !c.r.is_finite() || !c.g.is_finite() || !c.b.is_finite() || !c.a.is_finite()
                    {
                        return Err(GpuError::InvalidDescriptor {
                            field: "ColorAttachment.load",
                            detail: format!(
                                "render pass `{}` color clear value must be finite, got {c:?}",
                                desc.label
                            ),
                        });
                    }
                    wgpu::LoadOp::Clear(c.to_wgpu())
                }
                LoadOp::Load => wgpu::LoadOp::Load,
            };
            color_attachments.push(Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations {
                    load,
                    store: attachment.store.to_wgpu(),
                },
            }));
        }
        validate_mrt_bytes_per_sample(
            &desc.label,
            color_formats.iter().copied(),
            gpu.device.limits().max_color_attachment_bytes_per_sample,
        )?;

        let mut depth_format = None;
        let depth_stencil_attachment = if let Some(depth) = &desc.depth_attachment {
            let entry = gpu
                .textures
                .get(depth.texture.index(), depth.texture.generation())?;
            if !entry.desc.format.is_depth() {
                return Err(GpuError::InvalidDescriptor {
                    field: "DepthAttachment.texture",
                    detail: format!(
                        "depth attachment `{}` has non-depth format {:?}",
                        entry.desc.label, entry.desc.format
                    ),
                });
            }
            if !entry.desc.usage.contains(TextureUsage::RENDER_ATTACHMENT) {
                return Err(GpuError::InvalidDescriptor {
                    field: "DepthAttachment.texture",
                    detail: format!(
                        "depth attachment `{}` lacks TextureUsage::RENDER_ATTACHMENT",
                        entry.desc.label
                    ),
                });
            }
            if entry.desc.mip_levels > 1 {
                return Err(GpuError::InvalidDescriptor {
                    field: "DepthAttachment.texture",
                    detail: format!(
                        "depth attachment `{}` has mip_levels={} (> 1) and cannot be bound directly as a single-level depth attachment",
                        entry.desc.label, entry.desc.mip_levels
                    ),
                });
            }
            let (dw, dh, ds) = (
                entry.desc.width,
                entry.desc.height,
                entry.desc.sample_count.max(1),
            );
            if let Some((pw, ph, ps)) = pass_extent {
                if (dw, dh) != (pw, ph) || ds != ps {
                    return Err(GpuError::InvalidDescriptor {
                        field: "DepthAttachment.texture",
                        detail: format!(
                            "render pass `{}` depth attachment `{}` ({dw}x{dh}, {ds}x) mismatches color attachment ({pw}x{ph}, {ps}x)",
                            desc.label, entry.desc.label
                        ),
                    });
                }
            } else {
                pass_extent = Some((dw, dh, ds));
            }
            let depth_load = match depth.load {
                LoadOp::Clear(v) => {
                    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                        return Err(GpuError::InvalidDescriptor {
                            field: "DepthAttachment.load",
                            detail: format!(
                                "render pass `{}` depth clear value must be finite in [0.0, 1.0], got {v}",
                                desc.label
                            ),
                        });
                    }
                    wgpu::LoadOp::Clear(v)
                }
                LoadOp::Load => wgpu::LoadOp::Load,
            };
            let stencil_ops = if entry.desc.format.has_stencil() {
                let ops = depth.stencil.unwrap_or(StencilOps {
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                });
                Some(wgpu::Operations {
                    load: match ops.load {
                        LoadOp::Clear(v) => wgpu::LoadOp::Clear(v),
                        LoadOp::Load => wgpu::LoadOp::Load,
                    },
                    store: ops.store.to_wgpu(),
                })
            } else if depth.stencil.is_some() {
                return Err(GpuError::InvalidDescriptor {
                    field: "DepthAttachment.stencil",
                    detail: format!(
                        "depth attachment `{}` has no stencil aspect ({:?}); use TextureFormat::Depth24PlusStencil8",
                        entry.desc.label, entry.desc.format
                    ),
                });
            } else {
                None
            };
            depth_format = Some(entry.desc.format.to_wgpu());
            Some(wgpu::RenderPassDepthStencilAttachment {
                view: &entry.view,
                depth_ops: Some(wgpu::Operations {
                    load: depth_load,
                    store: depth.store.to_wgpu(),
                }),
                stencil_ops,
            })
        } else {
            None
        };

        let (target_width, target_height, sample_count) = pass_extent.unwrap_or((1, 1, 1));
        let slot = self.alloc_timestamp_slot(gpu, &desc.label);
        let timestamp_writes = slot.and_then(|(begin, end)| {
            gpu.timestamps
                .as_ref()
                .map(|pool| wgpu::RenderPassTimestampWrites {
                    query_set: &pool.query_set,
                    beginning_of_pass_write_index: Some(begin),
                    end_of_pass_write_index: Some(end),
                })
        });

        let pass = self
            .raw_encoder_mut()
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(&desc.label),
                color_attachments: &color_attachments,
                depth_stencil_attachment,
                timestamp_writes,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        let max_bgs = usize::try_from(gpu.capabilities.max_bind_groups).unwrap_or(4);
        let max_vbs = usize::try_from(gpu.device.limits().max_vertex_buffers.min(8)).unwrap_or(8);
        let mut wrapper = RenderPassEncoder {
            gpu,
            pass,
            target_width,
            target_height,
            sample_count,
            color_formats,
            depth_format,
            bound_pipeline: None,
            bound_bind_groups: vec![None; max_bgs],
            bound_vertex_buffers: vec![None; max_vbs],
            bound_index_buffer: None,
            validation_error: None,
        };
        record(&mut wrapper)?;
        if let Some(err) = wrapper.validation_error {
            return Err(err);
        }
        Ok(())
    }

    /// Copies a `u64` byte range between two buffers after checked bounds validation.
    pub fn copy_buffer_to_buffer(
        &mut self,
        gpu: &GpuDevice,
        src: BufferHandle,
        src_offset: u64,
        dst: BufferHandle,
        dst_offset: u64,
        size_bytes: u64,
    ) -> Result<(), GpuError> {
        if src == dst {
            return Err(GpuError::InvalidDescriptor {
                field: "dst",
                detail: "copy_buffer_to_buffer source and destination buffers must be distinct"
                    .to_owned(),
            });
        }
        let src_entry = gpu.buffers.get(src.index(), src.generation())?;
        let dst_entry = gpu.buffers.get(dst.index(), dst.generation())?;
        if !src_entry.desc.usage.contains(BufferUsage::COPY_SRC) {
            return Err(GpuError::InvalidDescriptor {
                field: "src.usage",
                detail: format!("buffer `{}` lacks COPY_SRC", src_entry.desc.label),
            });
        }
        if !dst_entry.desc.usage.contains(BufferUsage::COPY_DST) {
            return Err(GpuError::InvalidDescriptor {
                field: "dst.usage",
                detail: format!("buffer `{}` lacks COPY_DST", dst_entry.desc.label),
            });
        }
        let align = wgpu::COPY_BUFFER_ALIGNMENT;
        if !src_offset.is_multiple_of(align)
            || !dst_offset.is_multiple_of(align)
            || !size_bytes.is_multiple_of(align)
        {
            return Err(GpuError::InvalidDescriptor {
                field: "copy_alignment",
                detail: format!(
                    "copy_buffer_to_buffer src_offset ({src_offset}), dst_offset ({dst_offset}), and size_bytes ({size_bytes}) must be multiples of {align} bytes"
                ),
            });
        }
        checked_buffer_range(
            &src_entry.desc.label,
            src_offset,
            size_bytes,
            src_entry.desc.size_bytes,
        )?;
        checked_buffer_range(
            &dst_entry.desc.label,
            dst_offset,
            size_bytes,
            dst_entry.desc.size_bytes,
        )?;
        self.raw_encoder_mut().copy_buffer_to_buffer(
            &src_entry.raw,
            src_offset,
            &dst_entry.raw,
            dst_offset,
            size_bytes,
        );
        Ok(())
    }

    /// Copies a `256`-byte row-aligned region from a `COPY_SRC` buffer into `mip_level` of a
    /// `COPY_DST` 2D texture, validating all bounds and alignments with checked `u64` arithmetic.
    pub fn copy_buffer_to_texture_mip(
        &mut self,
        gpu: &GpuDevice,
        src: BufferHandle,
        src_offset: u64,
        bytes_per_row: u32,
        dst: TextureHandle,
        mip_level: u32,
    ) -> Result<(), GpuError> {
        let src_entry = gpu.buffers.get(src.index(), src.generation())?;
        let dst_entry = gpu.textures.get(dst.index(), dst.generation())?;
        if !src_entry.desc.usage.contains(BufferUsage::COPY_SRC) {
            return Err(GpuError::InvalidDescriptor {
                field: "src.usage",
                detail: format!("buffer `{}` lacks COPY_SRC", src_entry.desc.label),
            });
        }
        if !dst_entry.desc.usage.contains(TextureUsage::COPY_DST) {
            return Err(GpuError::InvalidDescriptor {
                field: "dst.usage",
                detail: format!("texture `{}` lacks COPY_DST", dst_entry.desc.label),
            });
        }
        if dst_entry.desc.sample_count.max(1) != 1 {
            return Err(GpuError::InvalidDescriptor {
                field: "dst.sample_count",
                detail: format!(
                    "copy_buffer_to_texture_mip requires sample_count == 1 on `{}`",
                    dst_entry.desc.label
                ),
            });
        }
        let mip_count = dst_entry.desc.mip_levels.max(1);
        if mip_level >= mip_count {
            return Err(GpuError::InvalidDescriptor {
                field: "mip_level",
                detail: format!(
                    "texture `{}` mip_level {mip_level} >= mip_levels {mip_count}",
                    dst_entry.desc.label
                ),
            });
        }
        let bpp =
            dst_entry
                .desc
                .format
                .bytes_per_texel()
                .ok_or_else(|| GpuError::InvalidDescriptor {
                    field: "dst.format",
                    detail: format!(
                        "cannot copy raw buffer bytes into depth format {:?}",
                        dst_entry.desc.format
                    ),
                })?;
        let (mip_w, mip_h) = mip_extent_2d(dst_entry.desc.width, dst_entry.desc.height, mip_level);
        let unpadded_row =
            u64::from(mip_w)
                .checked_mul(u64::from(bpp))
                .ok_or(GpuError::ArithmeticOverflow {
                    context: "copy_buffer_to_texture_mip::unpadded_row",
                })?;
        if bytes_per_row == 0 || !bytes_per_row.is_multiple_of(256) {
            return Err(GpuError::InvalidDescriptor {
                field: "bytes_per_row",
                detail: format!(
                    "bytes_per_row ({bytes_per_row}) must be a non-zero multiple of 256"
                ),
            });
        }
        if u64::from(bytes_per_row) < unpadded_row {
            return Err(GpuError::InvalidDescriptor {
                field: "bytes_per_row",
                detail: format!(
                    "bytes_per_row ({bytes_per_row}) < unpadded row size ({unpadded_row}) for `{}` mip {mip_level}",
                    dst_entry.desc.label
                ),
            });
        }
        let block_align = u64::from(bpp).max(wgpu::COPY_BUFFER_ALIGNMENT);
        if !src_offset.is_multiple_of(block_align) {
            return Err(GpuError::InvalidDescriptor {
                field: "src_offset",
                detail: format!(
                    "src_offset ({src_offset}) must be aligned to {block_align} bytes for {:?}",
                    dst_entry.desc.format
                ),
            });
        }
        let required_bytes = if mip_h == 0 {
            0
        } else {
            u64::from(mip_h - 1)
                .checked_mul(u64::from(bytes_per_row))
                .and_then(|rows| rows.checked_add(unpadded_row))
                .ok_or(GpuError::ArithmeticOverflow {
                    context: "copy_buffer_to_texture_mip::required_bytes",
                })?
        };
        checked_buffer_range(
            &src_entry.desc.label,
            src_offset,
            required_bytes,
            src_entry.desc.size_bytes,
        )?;
        self.raw_encoder_mut().copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &src_entry.raw,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: src_offset,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(mip_h),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: &dst_entry.raw,
                mip_level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: mip_w,
                height: mip_h,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    /// Copies a `width × height` top-left region from `src` (`src_mip`, `COPY_SRC`) into `dst`
    /// (`dst_mip`, `COPY_DST`), validating matching formats and checked mip extents.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_texture_to_texture_mip(
        &mut self,
        gpu: &GpuDevice,
        src: TextureHandle,
        src_mip: u32,
        dst: TextureHandle,
        dst_mip: u32,
        width: u32,
        height: u32,
    ) -> Result<(), GpuError> {
        let src_entry = gpu.textures.get(src.index(), src.generation())?;
        let dst_entry = gpu.textures.get(dst.index(), dst.generation())?;
        if !src_entry.desc.usage.contains(TextureUsage::COPY_SRC) {
            return Err(GpuError::InvalidDescriptor {
                field: "src.usage",
                detail: format!("texture `{}` lacks COPY_SRC", src_entry.desc.label),
            });
        }
        if !dst_entry.desc.usage.contains(TextureUsage::COPY_DST) {
            return Err(GpuError::InvalidDescriptor {
                field: "dst.usage",
                detail: format!("texture `{}` lacks COPY_DST", dst_entry.desc.label),
            });
        }
        if src_entry.desc.format != dst_entry.desc.format {
            return Err(GpuError::InvalidDescriptor {
                field: "dst.format",
                detail: format!(
                    "texture format mismatch: `{}` ({:?}) vs `{}` ({:?})",
                    src_entry.desc.label,
                    src_entry.desc.format,
                    dst_entry.desc.label,
                    dst_entry.desc.format
                ),
            });
        }
        if src_mip >= src_entry.desc.mip_levels.max(1) {
            return Err(GpuError::InvalidDescriptor {
                field: "src_mip",
                detail: format!(
                    "texture `{}` src_mip {src_mip} >= mip_levels {}",
                    src_entry.desc.label,
                    src_entry.desc.mip_levels.max(1)
                ),
            });
        }
        if dst_mip >= dst_entry.desc.mip_levels.max(1) {
            return Err(GpuError::InvalidDescriptor {
                field: "dst_mip",
                detail: format!(
                    "texture `{}` dst_mip {dst_mip} >= mip_levels {}",
                    dst_entry.desc.label,
                    dst_entry.desc.mip_levels.max(1)
                ),
            });
        }
        if src == dst && src_mip == dst_mip {
            return Err(GpuError::InvalidDescriptor {
                field: "dst",
                detail: format!(
                    "cannot copy texture `{}` mip {src_mip} into itself",
                    src_entry.desc.label
                ),
            });
        }
        let src_samples = src_entry.desc.sample_count.max(1);
        let dst_samples = dst_entry.desc.sample_count.max(1);
        if src_samples != dst_samples {
            return Err(GpuError::InvalidDescriptor {
                field: "dst.sample_count",
                detail: format!(
                    "texture sample_count mismatch: `{}` ({src_samples}) vs `{}` ({dst_samples})",
                    src_entry.desc.label, dst_entry.desc.label
                ),
            });
        }
        let (src_w, src_h) = mip_extent_2d(src_entry.desc.width, src_entry.desc.height, src_mip);
        let (dst_w, dst_h) = mip_extent_2d(dst_entry.desc.width, dst_entry.desc.height, dst_mip);
        if width == 0
            || height == 0
            || width > src_w
            || height > src_h
            || width > dst_w
            || height > dst_h
        {
            return Err(GpuError::InvalidDescriptor {
                field: "copy_extent",
                detail: format!(
                    "copy extent {width}x{height} out of bounds for src({src_w}x{src_h}) -> dst({dst_w}x{dst_h})"
                ),
            });
        }
        if (src_entry.desc.format.is_depth() || src_samples > 1)
            && (width != src_w || height != src_h || width != dst_w || height != dst_h)
        {
            return Err(GpuError::InvalidDescriptor {
                field: "copy_extent",
                detail: format!(
                    "depth or multisampled texture `{}` requires full-mip copy ({src_w}x{src_h})",
                    src_entry.desc.label
                ),
            });
        }
        self.raw_encoder_mut().copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &src_entry.raw,
                mip_level: src_mip,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &dst_entry.raw,
                mip_level: dst_mip,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    /// Copies a `size[0] × size[1]` sub-rectangle starting at `origin` of `mip_level` from a
    /// single-sample `COPY_SRC` color texture into a `256`-byte row-aligned `COPY_DST` buffer,
    /// validating all bounds and alignments with checked `u64` arithmetic.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_texture_region_to_buffer(
        &mut self,
        gpu: &GpuDevice,
        src: TextureHandle,
        mip_level: u32,
        origin: [u32; 2],
        size: [u32; 2],
        dst: BufferHandle,
        dst_offset: u64,
        bytes_per_row: u32,
    ) -> Result<(), GpuError> {
        let src_entry = gpu.textures.get(src.index(), src.generation())?;
        let dst_entry = gpu.buffers.get(dst.index(), dst.generation())?;
        if !src_entry.desc.usage.contains(TextureUsage::COPY_SRC) {
            return Err(GpuError::InvalidDescriptor {
                field: "src.usage",
                detail: format!("texture `{}` lacks COPY_SRC", src_entry.desc.label),
            });
        }
        if !dst_entry.desc.usage.contains(BufferUsage::COPY_DST) {
            return Err(GpuError::InvalidDescriptor {
                field: "dst.usage",
                detail: format!("buffer `{}` lacks COPY_DST", dst_entry.desc.label),
            });
        }
        if src_entry.desc.sample_count.max(1) != 1 {
            return Err(GpuError::InvalidDescriptor {
                field: "src.sample_count",
                detail: format!(
                    "copy_texture_region_to_buffer requires sample_count == 1 on `{}`",
                    src_entry.desc.label
                ),
            });
        }
        let mip_count = src_entry.desc.mip_levels.max(1);
        if mip_level >= mip_count {
            return Err(GpuError::InvalidDescriptor {
                field: "mip_level",
                detail: format!(
                    "texture `{}` mip_level {mip_level} >= mip_levels {mip_count}",
                    src_entry.desc.label
                ),
            });
        }
        let bpp =
            src_entry
                .desc
                .format
                .bytes_per_texel()
                .ok_or_else(|| GpuError::InvalidDescriptor {
                    field: "src.format",
                    detail: format!(
                        "cannot copy depth format {:?} directly to raw buffer",
                        src_entry.desc.format
                    ),
                })?;
        let (mip_w, mip_h) = mip_extent_2d(src_entry.desc.width, src_entry.desc.height, mip_level);
        let [x, y] = origin;
        let [w, h] = size;
        let fits = |o: u32, n: u32, max: u32| o.checked_add(n).is_some_and(|end| end <= max);
        if w == 0 || h == 0 || !fits(x, w, mip_w) || !fits(y, h, mip_h) {
            return Err(GpuError::InvalidDescriptor {
                field: "region",
                detail: format!(
                    "texture `{}` mip {mip_level} is {mip_w}x{mip_h}; region {w}x{h} at ({x}, {y}) is empty or out of bounds",
                    src_entry.desc.label
                ),
            });
        }
        let unpadded_row =
            u64::from(w)
                .checked_mul(u64::from(bpp))
                .ok_or(GpuError::ArithmeticOverflow {
                    context: "copy_texture_region_to_buffer::unpadded_row",
                })?;
        if bytes_per_row == 0 || !bytes_per_row.is_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) {
            return Err(GpuError::InvalidDescriptor {
                field: "bytes_per_row",
                detail: format!(
                    "bytes_per_row ({bytes_per_row}) must be a non-zero multiple of {}",
                    wgpu::COPY_BYTES_PER_ROW_ALIGNMENT
                ),
            });
        }
        if u64::from(bytes_per_row) < unpadded_row {
            return Err(GpuError::InvalidDescriptor {
                field: "bytes_per_row",
                detail: format!(
                    "bytes_per_row ({bytes_per_row}) < unpadded row size ({unpadded_row}) for `{}` region {w}x{h}",
                    src_entry.desc.label
                ),
            });
        }
        let block_align = u64::from(bpp).max(wgpu::COPY_BUFFER_ALIGNMENT);
        if !dst_offset.is_multiple_of(block_align) {
            return Err(GpuError::InvalidDescriptor {
                field: "dst_offset",
                detail: format!(
                    "dst_offset ({dst_offset}) must be aligned to {block_align} bytes for {:?}",
                    src_entry.desc.format
                ),
            });
        }
        let required_bytes = u64::from(h - 1)
            .checked_mul(u64::from(bytes_per_row))
            .and_then(|rows| rows.checked_add(unpadded_row))
            .ok_or(GpuError::ArithmeticOverflow {
                context: "copy_texture_region_to_buffer::required_bytes",
            })?;
        checked_buffer_range(
            &dst_entry.desc.label,
            dst_offset,
            required_bytes,
            dst_entry.desc.size_bytes,
        )?;
        self.raw_encoder_mut().copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &src_entry.raw,
                mip_level,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &dst_entry.raw,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: dst_offset,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_raw_texture_region_to_staging_buffer(
        &mut self,
        gpu: &GpuDevice,
        src: TextureHandle,
        mip_level: u32,
        origin: [u32; 2],
        size: [u32; 2],
        dst: &wgpu::Buffer,
        padded_bytes_per_row: u32,
    ) -> Result<(), GpuError> {
        let src_entry = gpu.textures.get(src.index(), src.generation())?;
        self.raw_encoder_mut().copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &src_entry.raw,
                mip_level,
                origin: wgpu::Origin3d {
                    x: origin[0],
                    y: origin[1],
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: dst,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(size[1]),
                },
            },
            wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }
}

fn validate_bind_group_resources_alive(
    gpu: &GpuDevice,
    desc: &BindGroupDesc,
) -> Result<(), GpuError> {
    for entry in &desc.entries {
        match &entry.resource {
            BindingResource::Buffer { buffer, .. } => {
                let _ = gpu.buffers.get(buffer.index(), buffer.generation())?;
            }
            BindingResource::Texture(tex) => {
                let _ = gpu.textures.get(tex.index(), tex.generation())?;
            }
            BindingResource::TextureArray(texs) => {
                for tex in texs {
                    let _ = gpu.textures.get(tex.index(), tex.generation())?;
                }
            }
            BindingResource::Sampler(sampler) => {
                let _ = gpu.samplers.get(sampler.index(), sampler.generation())?;
            }
        }
    }
    Ok(())
}

fn bind_group_layouts_compatible(
    expected: &BindGroupLayoutDesc,
    assigned: &BindGroupLayoutDesc,
) -> bool {
    expected.entries.len() == assigned.entries.len()
        && expected.entries.iter().all(|exp| {
            assigned.entries.iter().any(|got| {
                got.binding == exp.binding
                    && got.visibility.to_wgpu() == exp.visibility.to_wgpu()
                    && got.kind == exp.kind
                    && got.array_count == exp.array_count
            })
        })
}

/// Scoped graphics render pass recorder operating purely on generational handles.
pub struct RenderPassEncoder<'a> {
    gpu: &'a GpuDevice,
    pass: wgpu::RenderPass<'a>,
    target_width: u32,
    target_height: u32,
    sample_count: u32,
    color_formats: Vec<wgpu::TextureFormat>,
    depth_format: Option<wgpu::TextureFormat>,
    bound_pipeline: Option<RenderPipelineHandle>,
    bound_bind_groups: Vec<Option<BindGroupHandle>>,
    bound_vertex_buffers: Vec<Option<u64>>,
    bound_index_buffer: Option<(IndexFormat, u64)>,
    validation_error: Option<GpuError>,
}

impl RenderPassEncoder<'_> {
    fn validate_draw_state(
        &self,
        field: &'static str,
        indexed: bool,
    ) -> Result<(u64, u64, u64), GpuError> {
        let Some(pipe_h) = self.bound_pipeline else {
            return Err(GpuError::InvalidDescriptor {
                field,
                detail: format!("{field} called without an active bound render pipeline"),
            });
        };
        let pipe = self
            .gpu
            .render_pipelines
            .get(pipe_h.index(), pipe_h.generation())?;
        for (group_idx, exp_bgl) in pipe.layout_descs.iter().enumerate() {
            let Some(bg_h) = self.bound_bind_groups.get(group_idx).copied().flatten() else {
                if exp_bgl.entries.is_empty() {
                    continue;
                }
                return Err(GpuError::InvalidDescriptor {
                    field,
                    detail: format!(
                        "pipeline `{}` requires @group({group_idx}) (`{}`), but no bind group is bound",
                        pipe.desc.label, exp_bgl.label
                    ),
                });
            };
            let bg = self.gpu.bind_groups.get(bg_h.index(), bg_h.generation())?;
            validate_bind_group_resources_alive(self.gpu, &bg.desc)?;
            if !bind_group_layouts_compatible(exp_bgl, &bg.layout_desc) {
                return Err(GpuError::InvalidDescriptor {
                    field,
                    detail: format!(
                        "pipeline `{}` @group({group_idx}) expects layout `{}`, but bound bind group `{}` has incompatible layout `{}`",
                        pipe.desc.label, exp_bgl.label, bg.desc.label, bg.layout_desc.label
                    ),
                });
            }
        }
        let mut vertex_limit = u64::MAX;
        let mut instance_limit = u64::MAX;
        for (vb_slot, vb_layout) in pipe.desc.vertex_buffers.iter().enumerate() {
            let Some(bound_bytes) = self.bound_vertex_buffers.get(vb_slot).copied().flatten()
            else {
                return Err(GpuError::InvalidDescriptor {
                    field,
                    detail: format!(
                        "pipeline `{}` requires vertex buffer slot {vb_slot}, but none is bound",
                        pipe.desc.label
                    ),
                });
            };
            if !vb_layout.attributes.is_empty() {
                let last_stride = vb_layout
                    .attributes
                    .iter()
                    .map(|a| a.offset.saturating_add(a.format.byte_size()))
                    .max()
                    .unwrap_or(0);
                let limit = if bound_bytes < last_stride {
                    0
                } else {
                    (bound_bytes - last_stride)
                        .checked_div(vb_layout.array_stride)
                        .map_or(u64::MAX, |q| q.saturating_add(1))
                };
                match vb_layout.step_mode {
                    crate::VertexStepMode::Vertex => vertex_limit = vertex_limit.min(limit),
                    crate::VertexStepMode::Instance => instance_limit = instance_limit.min(limit),
                }
            }
        }
        if indexed {
            if pipe.desc.topology == crate::PrimitiveTopology::TriangleStrip {
                return Err(GpuError::InvalidDescriptor {
                    field,
                    detail: format!(
                        "pipeline `{}` uses PrimitiveTopology::TriangleStrip without strip_index_format and cannot execute indexed draws",
                        pipe.desc.label
                    ),
                });
            }
            let Some((_, idx_limit)) = self.bound_index_buffer else {
                return Err(GpuError::InvalidDescriptor {
                    field,
                    detail: format!(
                        "indexed draw on pipeline `{}` requires set_index_buffer before drawing",
                        pipe.desc.label
                    ),
                });
            };
            Ok((vertex_limit, instance_limit, idx_limit))
        } else {
            Ok((vertex_limit, instance_limit, 0))
        }
    }

    /// Binds a render pipeline handle after verifying attachment format, depth, and sample-count compatibility.
    pub fn set_pipeline(&mut self, pipeline: RenderPipelineHandle) -> Result<(), GpuError> {
        let entry = self
            .gpu
            .render_pipelines
            .get(pipeline.index(), pipeline.generation())?;
        let pipe_samples = entry.desc.sample_count.max(1);
        if pipe_samples != self.sample_count {
            return Err(GpuError::InvalidDescriptor {
                field: "RenderPassEncoder::set_pipeline",
                detail: format!(
                    "pipeline `{}` sample_count ({pipe_samples}) mismatches render pass sample_count ({})",
                    entry.desc.label, self.sample_count
                ),
            });
        }
        let expected_colors = if entry.desc.fragment_entry.is_some() {
            entry.desc.color_targets.len()
        } else {
            0
        };
        if expected_colors != self.color_formats.len() {
            return Err(GpuError::InvalidDescriptor {
                field: "RenderPassEncoder::set_pipeline",
                detail: format!(
                    "pipeline `{}` declares {expected_colors} color target(s), but render pass has {} color attachment(s)",
                    entry.desc.label,
                    self.color_formats.len()
                ),
            });
        }
        if entry.desc.fragment_entry.is_some() {
            for (slot, (&pass_fmt, ct)) in self
                .color_formats
                .iter()
                .zip(entry.desc.color_targets.iter())
                .enumerate()
            {
                let pipe_fmt = ct.format.to_wgpu();
                if pipe_fmt != pass_fmt {
                    return Err(GpuError::InvalidDescriptor {
                        field: "RenderPassEncoder::set_pipeline",
                        detail: format!(
                            "pipeline `{}` color target [{slot}] format ({pipe_fmt:?}) mismatches render pass attachment ({pass_fmt:?})",
                            entry.desc.label
                        ),
                    });
                }
            }
        }
        let pipe_depth = entry.desc.depth.as_ref().map(|d| d.format.to_wgpu());
        if pipe_depth != self.depth_format {
            return Err(GpuError::InvalidDescriptor {
                field: "RenderPassEncoder::set_pipeline",
                detail: format!(
                    "pipeline `{}` depth attachment format ({pipe_depth:?}) mismatches render pass depth attachment ({:?})",
                    entry.desc.label, self.depth_format
                ),
            });
        }
        self.pass.set_pipeline(&entry.raw);
        self.bound_pipeline = Some(pipeline);
        Ok(())
    }

    /// Binds a bind group handle to `@group(slot)`.
    pub fn set_bind_group(
        &mut self,
        slot: u32,
        bind_group: BindGroupHandle,
    ) -> Result<(), GpuError> {
        if slot >= self.gpu.capabilities.max_bind_groups {
            return Err(GpuError::SizeOutOfBounds {
                label: "RenderPass.bind_group_slot".to_owned(),
                requested: u64::from(slot),
                limit: u64::from(self.gpu.capabilities.max_bind_groups.saturating_sub(1)),
            });
        }
        let entry = self
            .gpu
            .bind_groups
            .get(bind_group.index(), bind_group.generation())?;
        validate_bind_group_resources_alive(self.gpu, &entry.desc)?;
        self.pass.set_bind_group(slot, &entry.raw, &[]);
        if let Ok(idx) = usize::try_from(slot)
            && let Some(dst) = self.bound_bind_groups.get_mut(idx)
        {
            *dst = Some(bind_group);
        }
        Ok(())
    }

    /// Binds a vertex buffer handle to vertex buffer `slot`.
    pub fn set_vertex_buffer(&mut self, slot: u32, buffer: BufferHandle) -> Result<(), GpuError> {
        self.set_vertex_buffer_slice(slot, buffer, 0, None)
    }

    /// Binds a `u64` byte subrange of a vertex buffer handle (e.g. from [`crate::DynamicBufferRing`]).
    pub fn set_vertex_buffer_slice(
        &mut self,
        slot: u32,
        buffer: BufferHandle,
        offset: u64,
        size: Option<u64>,
    ) -> Result<(), GpuError> {
        let max_vbs = self.gpu.device.limits().max_vertex_buffers.min(8);
        if slot >= max_vbs {
            return Err(GpuError::SizeOutOfBounds {
                label: "RenderPass.vertex_buffer_slot".to_owned(),
                requested: u64::from(slot),
                limit: u64::from(max_vbs.saturating_sub(1)),
            });
        }
        if !offset.is_multiple_of(wgpu::VERTEX_ALIGNMENT) {
            return Err(GpuError::InvalidDescriptor {
                field: "RenderPassEncoder::set_vertex_buffer_slice::offset",
                detail: format!(
                    "vertex buffer offset {offset} must be a multiple of {} bytes",
                    wgpu::VERTEX_ALIGNMENT
                ),
            });
        }
        let entry = self.gpu.buffers.get(buffer.index(), buffer.generation())?;
        if !entry.desc.usage.contains(BufferUsage::VERTEX) {
            return Err(GpuError::InvalidDescriptor {
                field: "BufferDesc.usage",
                detail: format!("buffer `{}` lacks VERTEX usage", entry.desc.label),
            });
        }
        let len = size.unwrap_or(entry.desc.size_bytes.saturating_sub(offset));
        checked_buffer_range(&entry.desc.label, offset, len, entry.desc.size_bytes)?;
        let end = offset + len;
        self.pass
            .set_vertex_buffer(slot, entry.raw.slice(offset..end));
        if let Ok(idx) = usize::try_from(slot)
            && let Some(dst) = self.bound_vertex_buffers.get_mut(idx)
        {
            *dst = Some(len);
        }
        Ok(())
    }

    /// Binds an index buffer handle.
    pub fn set_index_buffer(
        &mut self,
        buffer: BufferHandle,
        format: IndexFormat,
    ) -> Result<(), GpuError> {
        self.set_index_buffer_slice(buffer, format, 0, None)
    }

    /// Binds a `u64` byte subrange of an index buffer handle.
    pub fn set_index_buffer_slice(
        &mut self,
        buffer: BufferHandle,
        format: IndexFormat,
        offset: u64,
        size: Option<u64>,
    ) -> Result<(), GpuError> {
        let align = match format {
            IndexFormat::Uint16 => 2_u64,
            IndexFormat::Uint32 => 4_u64,
        };
        if !offset.is_multiple_of(align) {
            return Err(GpuError::InvalidDescriptor {
                field: "RenderPassEncoder::set_index_buffer_slice::offset",
                detail: format!(
                    "index buffer offset {offset} must be a multiple of {align} bytes for {format:?}"
                ),
            });
        }
        let entry = self.gpu.buffers.get(buffer.index(), buffer.generation())?;
        if !entry.desc.usage.contains(BufferUsage::INDEX) {
            return Err(GpuError::InvalidDescriptor {
                field: "BufferDesc.usage",
                detail: format!("buffer `{}` lacks INDEX usage", entry.desc.label),
            });
        }
        let len = size.unwrap_or(entry.desc.size_bytes.saturating_sub(offset));
        checked_buffer_range(&entry.desc.label, offset, len, entry.desc.size_bytes)?;
        let end = offset + len;
        self.pass
            .set_index_buffer(entry.raw.slice(offset..end), format.to_wgpu());
        self.bound_index_buffer = Some((format, len / align));
        Ok(())
    }

    /// Sets the viewport rectangle, recording a structured validation error if non-finite or
    /// outside the render pass attachment bounds.
    pub fn set_viewport(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    ) {
        let valid = x.is_finite()
            && y.is_finite()
            && width.is_finite()
            && height.is_finite()
            && min_depth.is_finite()
            && max_depth.is_finite()
            && x >= 0.0
            && y >= 0.0
            && width > 0.0
            && height > 0.0
            && f64::from(x) + f64::from(width) <= f64::from(self.target_width)
            && f64::from(y) + f64::from(height) <= f64::from(self.target_height)
            && (0.0..=1.0).contains(&min_depth)
            && (0.0..=1.0).contains(&max_depth);
        if !valid {
            self.validation_error
                .get_or_insert_with(|| GpuError::InvalidDescriptor {
                    field: "RenderPassEncoder::set_viewport",
                    detail: format!(
                        "invalid viewport ({x}, {y}, {width}x{height}, depth {min_depth}..{max_depth}) for {}x{} pass",
                        self.target_width, self.target_height
                    ),
                });
            return;
        }
        self.pass
            .set_viewport(x, y, width, height, min_depth, max_depth);
    }

    /// Sets the scissor clipping rectangle, recording a structured validation error if zero-sized
    /// or outside the render pass attachment bounds.
    pub fn set_scissor_rect(&mut self, x: u32, y: u32, width: u32, height: u32) {
        let valid = width > 0
            && height > 0
            && x.checked_add(width)
                .is_some_and(|ex| ex <= self.target_width)
            && y.checked_add(height)
                .is_some_and(|ey| ey <= self.target_height);
        if !valid {
            self.validation_error
                .get_or_insert_with(|| GpuError::InvalidDescriptor {
                    field: "RenderPassEncoder::set_scissor_rect",
                    detail: format!(
                        "invalid scissor rect [{x}, {y}, {width}, {height}] for {}x{} pass",
                        self.target_width, self.target_height
                    ),
                });
            return;
        }
        self.pass.set_scissor_rect(x, y, width, height);
    }

    /// Sets the stencil reference value used by stencil tests and `Replace` operations.
    pub fn set_stencil_reference(&mut self, reference: u32) {
        self.pass.set_stencil_reference(reference);
    }

    /// Issues a non-indexed draw call.
    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        if vertices.end < vertices.start || instances.end < instances.start {
            self.validation_error
                .get_or_insert_with(|| GpuError::InvalidDescriptor {
                    field: "RenderPassEncoder::draw",
                    detail: format!(
                        "inverted draw range: vertices={vertices:?}, instances={instances:?}"
                    ),
                });
            return;
        }
        let (vertex_limit, instance_limit, _) =
            match self.validate_draw_state("RenderPassEncoder::draw", false) {
                Ok(limits) => limits,
                Err(err) => {
                    self.validation_error.get_or_insert(err);
                    return;
                }
            };
        if u64::from(vertices.end) > vertex_limit || u64::from(instances.end) > instance_limit {
            self.validation_error
                .get_or_insert_with(|| GpuError::InvalidDescriptor {
                    field: "RenderPassEncoder::draw",
                    detail: format!(
                        "draw range out of bounds: vertices.end={} (limit {vertex_limit}), instances.end={} (limit {instance_limit})",
                        vertices.end, instances.end
                    ),
                });
            return;
        }
        self.pass.draw(vertices, instances);
    }

    /// Issues an indexed draw call.
    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        if indices.end < indices.start || instances.end < instances.start {
            self.validation_error
                .get_or_insert_with(|| GpuError::InvalidDescriptor {
                    field: "RenderPassEncoder::draw_indexed",
                    detail: format!(
                        "inverted draw_indexed range: indices={indices:?}, instances={instances:?}"
                    ),
                });
            return;
        }
        let (vertex_limit, instance_limit, index_limit) =
            match self.validate_draw_state("RenderPassEncoder::draw_indexed", true) {
                Ok(limits) => limits,
                Err(err) => {
                    self.validation_error.get_or_insert(err);
                    return;
                }
            };
        if u64::from(indices.end) > index_limit
            || u64::from(instances.end) > instance_limit
            || (indices.start < indices.end && instances.start < instances.end && vertex_limit == 0)
        {
            self.validation_error
                .get_or_insert_with(|| GpuError::InvalidDescriptor {
                    field: "RenderPassEncoder::draw_indexed",
                    detail: format!(
                        "draw_indexed range out of bounds: indices.end={} (limit {index_limit}), instances.end={} (limit {instance_limit}), vertex_limit={vertex_limit}",
                        indices.end, instances.end
                    ),
                });
            return;
        }
        self.pass.draw_indexed(indices, base_vertex, instances);
    }

    /// Issues a GPU-driven non-indexed indirect draw reading a 16-byte [`crate::DrawIndirectArgs`]
    /// struct at `indirect_offset` (`Tier1WebGpuCore`+ / `capabilities.has_indirect_draw`).
    pub fn draw_indirect(
        &mut self,
        indirect_buffer: BufferHandle,
        indirect_offset: u64,
    ) -> Result<(), GpuError> {
        let _ = self.validate_draw_state("RenderPassEncoder::draw_indirect", false)?;
        let entry = validate_indirect_arg(self.gpu, indirect_buffer, indirect_offset, 16)?;
        self.pass.draw_indirect(&entry.raw, indirect_offset);
        Ok(())
    }

    /// Issues a GPU-driven indexed indirect draw reading a 20-byte [`crate::DrawIndexedIndirectArgs`]
    /// struct at `indirect_offset` (`Tier1WebGpuCore`+ / `capabilities.has_indirect_draw`).
    pub fn draw_indexed_indirect(
        &mut self,
        indirect_buffer: BufferHandle,
        indirect_offset: u64,
    ) -> Result<(), GpuError> {
        let _ = self.validate_draw_state("RenderPassEncoder::draw_indexed_indirect", true)?;
        let entry = validate_indirect_arg(self.gpu, indirect_buffer, indirect_offset, 20)?;
        self.pass.draw_indexed_indirect(&entry.raw, indirect_offset);
        Ok(())
    }
}

fn validate_indirect_arg(
    gpu: &GpuDevice,
    indirect_buffer: BufferHandle,
    indirect_offset: u64,
    arg_bytes: u64,
) -> Result<&BufferEntry, GpuError> {
    if !gpu.capabilities.has_indirect_draw {
        return Err(GpuError::UnsupportedCapability {
            capability: "indirect_draw",
            active_tier: gpu.capabilities.tier,
            fix_hint: "submit CPU draw lists via draw/draw_indexed on Tier0WebGl2Compat",
        });
    }
    if !indirect_offset.is_multiple_of(4) {
        return Err(GpuError::InvalidDescriptor {
            field: "indirect_offset",
            detail: format!("indirect_offset {indirect_offset} must be a multiple of 4 bytes"),
        });
    }
    let entry = gpu
        .buffers
        .get(indirect_buffer.index(), indirect_buffer.generation())?;
    if !entry.desc.usage.contains(BufferUsage::INDIRECT) {
        return Err(GpuError::InvalidDescriptor {
            field: "BufferDesc.usage",
            detail: format!("buffer `{}` lacks INDIRECT usage", entry.desc.label),
        });
    }
    checked_buffer_range(
        &entry.desc.label,
        indirect_offset,
        arg_bytes,
        entry.desc.size_bytes,
    )?;
    Ok(entry)
}

/// Scoped compute pass recorder operating purely on generational handles.
pub struct ComputePassEncoder<'a> {
    gpu: &'a GpuDevice,
    pass: wgpu::ComputePass<'a>,
    bound_pipeline: Option<ComputePipelineHandle>,
    bound_bind_groups: Vec<Option<BindGroupHandle>>,
}

impl ComputePassEncoder<'_> {
    fn validate_dispatch_state(&self, field: &'static str) -> Result<(), GpuError> {
        let Some(pipe_h) = self.bound_pipeline else {
            return Err(GpuError::InvalidDescriptor {
                field,
                detail: format!("{field} called without an active bound compute pipeline"),
            });
        };
        let pipe = self
            .gpu
            .compute_pipelines
            .get(pipe_h.index(), pipe_h.generation())?;
        for (group_idx, exp_bgl) in pipe.layout_descs.iter().enumerate() {
            let Some(bg_h) = self.bound_bind_groups.get(group_idx).copied().flatten() else {
                if exp_bgl.entries.is_empty() {
                    continue;
                }
                return Err(GpuError::InvalidDescriptor {
                    field,
                    detail: format!(
                        "compute pipeline `{}` requires @group({group_idx}) (`{}`), but no bind group is bound",
                        pipe.desc.label, exp_bgl.label
                    ),
                });
            };
            let bg = self.gpu.bind_groups.get(bg_h.index(), bg_h.generation())?;
            validate_bind_group_resources_alive(self.gpu, &bg.desc)?;
            if !bind_group_layouts_compatible(exp_bgl, &bg.layout_desc) {
                return Err(GpuError::InvalidDescriptor {
                    field,
                    detail: format!(
                        "compute pipeline `{}` @group({group_idx}) expects layout `{}`, but bound bind group `{}` has incompatible layout `{}`",
                        pipe.desc.label, exp_bgl.label, bg.desc.label, bg.layout_desc.label
                    ),
                });
            }
        }
        Ok(())
    }

    /// Binds a compute pipeline handle.
    pub fn set_pipeline(&mut self, pipeline: ComputePipelineHandle) -> Result<(), GpuError> {
        let entry = self
            .gpu
            .compute_pipelines
            .get(pipeline.index(), pipeline.generation())?;
        self.pass.set_pipeline(&entry.raw);
        self.bound_pipeline = Some(pipeline);
        Ok(())
    }

    /// Binds a bind group handle to `@group(slot)`.
    pub fn set_bind_group(
        &mut self,
        slot: u32,
        bind_group: BindGroupHandle,
    ) -> Result<(), GpuError> {
        if slot >= self.gpu.capabilities.max_bind_groups {
            return Err(GpuError::SizeOutOfBounds {
                label: "ComputePass.bind_group_slot".to_owned(),
                requested: u64::from(slot),
                limit: u64::from(self.gpu.capabilities.max_bind_groups.saturating_sub(1)),
            });
        }
        let entry = self
            .gpu
            .bind_groups
            .get(bind_group.index(), bind_group.generation())?;
        validate_bind_group_resources_alive(self.gpu, &entry.desc)?;
        self.pass.set_bind_group(slot, &entry.raw, &[]);
        if let Ok(idx) = usize::try_from(slot)
            && let Some(dst) = self.bound_bind_groups.get_mut(idx)
        {
            *dst = Some(bind_group);
        }
        Ok(())
    }

    /// Dispatches `(x, y, z)` compute workgroups after checking queried workgroup limits.
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) -> Result<(), GpuError> {
        self.validate_dispatch_state("ComputePassEncoder::dispatch")?;
        let limit = self.gpu.capabilities.max_compute_workgroups_per_dim;
        for (axis, count) in [("x", x), ("y", y), ("z", z)] {
            if count > limit {
                return Err(GpuError::SizeOutOfBounds {
                    label: format!("compute.dispatch.{axis}"),
                    requested: u64::from(count),
                    limit: u64::from(limit),
                });
            }
        }
        self.pass.dispatch_workgroups(x, y, z);
        Ok(())
    }

    /// Issues a GPU-driven indirect compute dispatch reading a 12-byte
    /// [`crate::DispatchIndirectArgs`] struct at `indirect_offset`.
    pub fn dispatch_indirect(
        &mut self,
        indirect_buffer: BufferHandle,
        indirect_offset: u64,
    ) -> Result<(), GpuError> {
        self.validate_dispatch_state("ComputePassEncoder::dispatch_indirect")?;
        if !self.gpu.capabilities.has_indirect_draw {
            return Err(GpuError::UnsupportedCapability {
                capability: "indirect_draw",
                active_tier: self.gpu.capabilities.tier,
                fix_hint: "use CPU-driven dispatch or fallback on Tier0WebGl2Compat",
            });
        }
        if !indirect_offset.is_multiple_of(4) {
            return Err(GpuError::InvalidDescriptor {
                field: "indirect_offset",
                detail: format!("indirect_offset {indirect_offset} must be a multiple of 4 bytes"),
            });
        }
        let entry = self
            .gpu
            .buffers
            .get(indirect_buffer.index(), indirect_buffer.generation())?;
        if !entry.desc.usage.contains(BufferUsage::INDIRECT) {
            return Err(GpuError::InvalidDescriptor {
                field: "BufferDesc.usage",
                detail: format!("buffer `{}` lacks INDIRECT usage", entry.desc.label),
            });
        }
        checked_buffer_range(
            &entry.desc.label,
            indirect_offset,
            12,
            entry.desc.size_bytes,
        )?;
        self.pass
            .dispatch_workgroups_indirect(&entry.raw, indirect_offset);
        Ok(())
    }
}

/// The exact `PATINA_EXPECT_GPU_BACKEND` names [`validate_expected_backend`] accepts, and the
/// backend each one requires. The error text is built from this table, so it always names every
/// accepted value.
const EXPECTED_BACKEND_NAMES: [(&str, crate::BackendKind); 5] = [
    ("vulkan", crate::BackendKind::Vulkan),
    ("gl", crate::BackendKind::Gl),
    ("metal", crate::BackendKind::Metal),
    ("dx12", crate::BackendKind::Dx12),
    ("webgpu", crate::BackendKind::BrowserWebGpu),
];

/// `"vulkan", "gl", "metal", "dx12" or "webgpu"`, for error text.
fn accepted_backend_names() -> String {
    let quoted: Vec<String> = EXPECTED_BACKEND_NAMES
        .iter()
        .map(|(name, _)| format!("{name:?}"))
        .collect();
    match quoted.split_last() {
        Some((last, rest)) if !rest.is_empty() => format!("{} or {last}", rest.join(", ")),
        _ => quoted.concat(),
    }
}

/// Validates a negotiated [`crate::BackendKind`] against an optional `PATINA_EXPECT_GPU_BACKEND`
/// value fail-closed (used by CI's `gpu-tests` matrix to guarantee the exact requested backend).
///
/// - `None` (the variable is unset) passes without restriction.
/// - A set but blank or whitespace-only value fails closed with [`GpuError::NoAdapter`]: a
///   malformed CI setting never silently means "any backend".
/// - Exact `"vulkan"`, `"gl"`, `"metal"`, `"dx12"`, or `"webgpu"` (trimmed, case-insensitive)
///   requires that exact backend.
/// - Shorthand aliases (`"vk"`, `"gles"`, `"opengl"`), multi-backend lists (`"vulkan,gl"`) and
///   any other value fail closed with [`GpuError::NoAdapter`].
///
/// [`GpuDevice`] reads the variable itself on native targets and also fails closed when it is
/// set but not valid UTF-8.
pub fn validate_expected_backend(
    actual: crate::BackendKind,
    adapter_name: &str,
    patina_expect: Option<&str>,
) -> Result<(), GpuError> {
    let Some(raw) = patina_expect else {
        return Ok(());
    };
    let name = raw.trim().to_ascii_lowercase();
    if name.is_empty() {
        return Err(GpuError::NoAdapter {
            detail: format!(
                "GPU test fail-closed: PATINA_EXPECT_GPU_BACKEND is set but blank ({raw:?}); name exactly one of {}, or unset it to allow any backend",
                accepted_backend_names()
            ),
        });
    }
    let Some(&(_, expected)) = EXPECTED_BACKEND_NAMES
        .iter()
        .find(|(accepted, _)| *accepted == name)
    else {
        let kind = if matches!(name.as_str(), "vk" | "gles" | "opengl") {
            "unsupported backend alias"
        } else {
            "invalid"
        };
        return Err(GpuError::NoAdapter {
            detail: format!(
                "GPU test fail-closed: {kind} PATINA_EXPECT_GPU_BACKEND={raw:?}; aliases (\"vk\", \"gles\", \"opengl\") and multi-backend lists are rejected — expected exactly one of {}",
                accepted_backend_names()
            ),
        });
    };
    if actual == expected {
        Ok(())
    } else {
        Err(GpuError::NoAdapter {
            detail: format!(
                "PATINA_EXPECT_GPU_BACKEND required {expected:?} adapter, got {actual:?} ({adapter_name})"
            ),
        })
    }
}

/// Validates `actual` against a raw `PATINA_EXPECT_GPU_BACKEND` environment value.
///
/// `None` (unset) passes. A set value that is not valid UTF-8 fails closed instead of being
/// ignored; every other value goes through [`validate_expected_backend`].
#[cfg(not(target_family = "wasm"))]
fn validate_expected_backend_env(
    actual: crate::BackendKind,
    adapter_name: &str,
    raw: Option<&std::ffi::OsStr>,
) -> Result<(), GpuError> {
    let Some(raw) = raw else {
        return Ok(());
    };
    let Some(value) = raw.to_str() else {
        return Err(GpuError::NoAdapter {
            detail: format!(
                "GPU test fail-closed: PATINA_EXPECT_GPU_BACKEND is set but not valid UTF-8 ({raw:?}); name exactly one of {}, or unset it to allow any backend",
                accepted_backend_names()
            ),
        });
    };
    validate_expected_backend(actual, adapter_name, Some(value))
}

/// Selects a portable 8-bit swapchain surface format preferring linear vs. sRGB per `prefer_srgb`.
#[must_use]
pub(crate) fn choose_surface_format(
    formats: &[wgpu::TextureFormat],
    prefer_srgb: bool,
) -> Option<TextureFormat> {
    let linear = [
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Rgba8Unorm,
    ];
    let srgb = [
        wgpu::TextureFormat::Bgra8UnormSrgb,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    ];
    let (first, second) = if prefer_srgb {
        (srgb, linear)
    } else {
        (linear, srgb)
    };
    first
        .iter()
        .chain(second.iter())
        .copied()
        .find(|f| formats.contains(f))
        .and_then(TextureFormat::from_wgpu)
        .or_else(|| formats.iter().copied().find_map(TextureFormat::from_wgpu))
}

async fn create_instance() -> wgpu::Instance {
    #[cfg(target_family = "wasm")]
    let desc = {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::BROWSER_WEBGPU | wgpu::Backends::GL;
        desc
    };
    #[cfg(not(target_family = "wasm"))]
    let desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();

    wgpu::util::new_instance_with_webgpu_detection(desc).await
}

async fn request_adapter(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'static>>,
    policy: &NegotiationPolicy,
) -> Result<wgpu::Adapter, GpuError> {
    instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: policy.power_preference.to_wgpu(),
            force_fallback_adapter: false,
            compatible_surface: surface,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|e| GpuError::NoAdapter {
            detail: e.to_string(),
        })
}

async fn request_device_attempt(
    adapter: &wgpu::Adapter,
    label: &str,
    attempt: &crate::capabilities::DeviceRequestAttempt,
) -> Result<(wgpu::Device, wgpu::Queue), String> {
    adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some(label),
            required_features: attempt.required_features,
            required_limits: attempt.required_limits.clone(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        })
        .await
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod expected_backend_tests {
    use super::*;
    use crate::BackendKind;

    #[test]
    fn error_text_names_every_accepted_backend() {
        assert_eq!(
            accepted_backend_names(),
            "\"vulkan\", \"gl\", \"metal\", \"dx12\" or \"webgpu\""
        );
        for bad in ["", "  ", "vk", "bogus"] {
            let detail = validate_expected_backend(BackendKind::Vulkan, "lvp", Some(bad))
                .unwrap_err()
                .to_string();
            for (name, _) in EXPECTED_BACKEND_NAMES {
                assert!(
                    detail.contains(&format!("{name:?}")),
                    "error for {bad:?} must name {name:?}: {detail}"
                );
            }
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn env_reader_passes_unset_and_delegates_utf8_values() {
        use std::ffi::OsStr;
        assert!(validate_expected_backend_env(BackendKind::Gl, "llvmpipe", None).is_ok());
        assert!(
            validate_expected_backend_env(BackendKind::Gl, "llvmpipe", Some(OsStr::new(" GL ")))
                .is_ok()
        );
        let blank =
            validate_expected_backend_env(BackendKind::Gl, "llvmpipe", Some(OsStr::new("")))
                .unwrap_err()
                .to_string();
        assert!(blank.contains("set but blank"), "{blank}");
        let mismatch =
            validate_expected_backend_env(BackendKind::Gl, "llvmpipe", Some(OsStr::new("vulkan")))
                .unwrap_err()
                .to_string();
        assert!(
            mismatch.contains("PATINA_EXPECT_GPU_BACKEND required Vulkan adapter, got Gl"),
            "{mismatch}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn env_reader_fails_closed_on_non_utf8_unix() {
        use std::os::unix::ffi::OsStrExt;
        let raw = std::ffi::OsStr::from_bytes(b"vulkan\xff");
        let detail = validate_expected_backend_env(BackendKind::Vulkan, "lvp", Some(raw))
            .unwrap_err()
            .to_string();
        assert!(detail.contains("set but not valid UTF-8"), "{detail}");
        assert!(detail.contains("\"webgpu\""), "{detail}");
    }

    #[cfg(windows)]
    #[test]
    fn env_reader_fails_closed_on_non_utf8_windows() {
        use std::os::windows::ffi::OsStringExt;
        let raw = std::ffi::OsString::from_wide(&[0x0076, 0xD800]);
        let detail =
            validate_expected_backend_env(BackendKind::Vulkan, "lvp", Some(raw.as_os_str()))
                .unwrap_err()
                .to_string();
        assert!(detail.contains("set but not valid UTF-8"), "{detail}");
    }
}
