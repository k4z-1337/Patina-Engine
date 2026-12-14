//! Lean, memory-safe Rust graphics boundary over `wgpu`.
//!
//! `engine_gpu` confines `wgpu` behind stable fixed-width generational handles, four
//! individually negotiated capability tiers (`Tier0WebGl2Compat` through `Tier3NativeModern`),
//! declared frame passes with GPU-free validation, checked `u64` resource sizing/offsets,
//! and structured startup diagnostics.
//!
//! - **WebGPU primary, WebGL2 fallback only:** WebGL2 is a genuine raster-only fallback tier
//!   (`Tier0WebGl2Compat`), never the ceiling for modern adapters.
//! - **Pointer-width clean:** handles are 8 bytes (`u32` index + `u32` generation), byte sizes
//!   and offsets are `u64`, and browser gates use `target_family = "wasm"`.
//! - **Memory-safe core:** `#![forbid(unsafe_code)]`; experimental unsafe `wgpu` extensions
//!   are never enabled in the core device.

#![forbid(unsafe_code)]
#![warn(
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

pub mod capabilities;
pub mod capture;
pub mod device;
pub mod error;
pub mod feature;
pub mod handle;
pub mod pass_plan;
pub mod profiler;
pub mod resource_table;
pub mod ring;
#[cfg(feature = "naga-validate")]
pub mod shader_contract;
pub mod types;

pub use capabilities::{
    BackendKind, DeviceKind, DiagnosticReport, GpuCapabilities, GpuTier, NegotiationPolicy,
    PowerPreference, ResourceTableMode,
};
pub use capture::{
    ALLOWED_CAPTURE_BUNDLE_FILENAMES, CaptureAnnotationSpec, CaptureBundleEntry,
    CaptureBundleError, CaptureFrameTag, CaptureRing, CaptureZipBundle, CapturedImageRgba8,
    CompletedCapture, CompressedCaptureFrame, DEFAULT_CAPTURE_RING_SLOTS,
    DEFAULT_ROLLING_HISTORY_MAX_BYTES, ImageDiffReport, MAX_CAPTURE_BUNDLE_BYTES,
    MAX_CAPTURE_IMAGE_BYTES, MAX_CAPTURE_IMAGE_DIM, MAX_ROLLING_HISTORY_CAP_BYTES, PRV1_MAGIC,
    PRV1_VERSION, PinMarkerKind, RollingCaptureHistory, RollingTapPacer, VerifiedArtifactRef,
    build_allowlisted_debug_bundle_zip, decode_qoi_rgba8, encode_capture_bundle_zip,
    encode_qoi_rgba8, sha256_bytes, sha256_hex,
};
#[cfg(feature = "raw-wgpu")]
pub use device::RawWgpuRefs;
#[cfg(feature = "hot-reload")]
pub use device::ReloadReport;
pub use device::{
    AsyncTimestampRing, ComputePassEncoder, EncoderLifecycleToken, FrameEncoder, GpuDevice,
    RecoveryReport, RenderPassEncoder, ResourceMemoryStats, ResourceStats, SurfaceContext,
    SurfaceFrame, TimestampSubmission, validate_expected_backend,
};
pub use error::GpuError;
pub use feature::{
    CompiledFeaturePlan, FeatureManifest, FeaturePlanError, FeatureStatus, RenderFeature,
    RenderFeatureRegistry,
};
pub use handle::{
    BindGroupHandle, BindGroupLayoutHandle, BufferHandle, ComputePipelineHandle,
    RenderPipelineHandle, SamplerHandle, ShaderHandle, TextureHandle,
};
pub use pass_plan::{
    DeclaredPass, DeclaredTarget, PassKind, PassPlan, PassValidationError, ResolvedPassPlan,
    ResolvedPassStatus,
};
pub use profiler::{
    BudgetBreach, BudgetBreachKind, DEFAULT_PROFILER_WINDOW_FRAMES, DIAGNOSTICS_HUD_BASE_HEIGHT_PX,
    DIAGNOSTICS_HUD_BASE_WIDTH_PX, FrameBudgetPolicy, FrameBudgetReport, FrameTimingPercentiles,
    FrameTimings, GpuDiagnosticsSnapshot, HudOverlaySpec, MAX_PROFILER_WINDOW_FRAMES, PassTiming,
    PassTimingSummary, RollingFrameProfiler, TimingSource, diagnostics_hud_panel_rgba8,
    evaluate_frame_budget, percentile_ceil_rank_ns, render_diagnostics_hud_rgba8, ticks_to_nanos,
};
pub use resource_table::{
    ERROR_TEXTURE_RGBA8, MAX_TEXTURE_TABLE_SLOTS, ResolvedTextureBinding, TextureSlotHandle,
    TextureTable, TextureTableDesc, TextureTableStats,
};
pub use ring::{BufferRingDesc, BufferRingStats, DynamicBufferRing, RingAllocator, RingSlice};
#[cfg(feature = "naga-validate")]
pub use shader_contract::{
    EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, StructFieldLayout, StructLayout,
    ValidatedShader, validate_contract,
};
pub use types::{
    AddressMode, BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry,
    BindingKind, BindingResource, BlendComponent, BlendFactor, BlendMode, BlendOperation,
    BlendState, BufferDesc, BufferUsage, ClearColor, ColorAttachment, ColorTarget,
    ColorTargetState, ColorWriteMask, CompareOp, ComputePipelineDesc, CullMode, DepthAttachment,
    DepthBias, DepthState, DispatchIndirectArgs, DrawIndexedIndirectArgs, DrawIndirectArgs,
    FilterMode, FrontFace, IndexFormat, LoadOp, MAX_MIP_CHAIN_DIM_2D, MipFilterMode,
    PrimitiveTopology, RenderPassDesc, RenderPipelineDesc, RenderPipelineExt, SamplerDesc,
    ShaderDesc, ShaderStages, StencilFaceState, StencilOperation, StencilOps, StencilState,
    StoreOp, SurfaceConfig, TextureDesc, TextureFormat, TextureUsage, VertexAttribute,
    VertexBufferLayout, VertexFormat, VertexStepMode, checked_buffer_range,
    checked_readback_layout, checked_texture_byte_size, generate_rgba8_mip_chain, mip_extent_2d,
    mip_level_count_2d,
};
