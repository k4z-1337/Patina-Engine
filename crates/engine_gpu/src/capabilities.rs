//! Runtime capability negotiation, four tested tiers, and structured startup diagnostics.
//!
//! Capabilities are queried **individually** from the selected adapter and granted device —
//! never inferred from GPU vendor, release year, OS, or API version string. WebGPU is the
//! primary browser path; WebGL2 / GLES 3.0 (`Tier0WebGl2Compat`) is a real raster-only
//! fallback tier, never the ceiling for modern adapters.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

/// Adapter power preference for device selection.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PowerPreference {
    /// Prefer discrete / highest-throughput GPU when available.
    #[default]
    HighPerformance,
    /// Prefer integrated / battery-saving GPU when available.
    LowPower,
    /// Defer choice to platform default.
    None,
}

impl PowerPreference {
    pub(crate) fn to_wgpu(self) -> wgpu::PowerPreference {
        match self {
            Self::HighPerformance => wgpu::PowerPreference::HighPerformance,
            Self::LowPower => wgpu::PowerPreference::LowPower,
            Self::None => wgpu::PowerPreference::None,
        }
    }
}

/// Active graphics backend reported by `wgpu`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BackendKind {
    /// Browser WebGPU (`navigator.gpu`). Primary web renderer.
    BrowserWebGpu,
    /// Native Vulkan (Linux/Windows/Android).
    Vulkan,
    /// Native Metal (macOS/iOS).
    Metal,
    /// Native Direct3D 12 (Windows).
    Dx12,
    /// WebGL2 in browser or OpenGL/GLES on desktop. Fallback raster-only tier.
    Gl,
    /// Unrecognized or future backend.
    Unknown,
}

impl BackendKind {
    pub(crate) fn from_wgpu(backend: wgpu::Backend) -> Self {
        match backend {
            wgpu::Backend::BrowserWebGpu => Self::BrowserWebGpu,
            wgpu::Backend::Vulkan => Self::Vulkan,
            wgpu::Backend::Metal => Self::Metal,
            wgpu::Backend::Dx12 => Self::Dx12,
            wgpu::Backend::Gl => Self::Gl,
            _ => Self::Unknown,
        }
    }

    /// Stable backend identifier matching `wgpu::Backend` debug names used in browser verify scripts.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BrowserWebGpu => "BrowserWebGpu",
            Self::Vulkan => "Vulkan",
            Self::Metal => "Metal",
            Self::Dx12 => "Dx12",
            Self::Gl => "Gl",
            Self::Unknown => "Unknown",
        }
    }

    /// Whether this backend is a native desktop/mobile modern API (Vulkan, Metal, or DX12).
    #[must_use]
    pub const fn is_native_modern_api(self) -> bool {
        matches!(self, Self::Vulkan | Self::Metal | Self::Dx12)
    }
}

/// Physical adapter device class.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeviceKind {
    /// Dedicated GPU with its own VRAM.
    DiscreteGpu,
    /// Integrated GPU sharing system memory.
    IntegratedGpu,
    /// Paravirtualized or remote GPU.
    VirtualGpu,
    /// Software rasterizer (e.g. Lavapipe, llvmpipe, SwiftShader, WARP).
    Cpu,
    /// Unknown or unclassified adapter type.
    Other,
}

impl DeviceKind {
    pub(crate) fn from_wgpu(kind: wgpu::DeviceType) -> Self {
        match kind {
            wgpu::DeviceType::DiscreteGpu => Self::DiscreteGpu,
            wgpu::DeviceType::IntegratedGpu => Self::IntegratedGpu,
            wgpu::DeviceType::VirtualGpu => Self::VirtualGpu,
            wgpu::DeviceType::Cpu => Self::Cpu,
            wgpu::DeviceType::Other => Self::Other,
        }
    }

    /// Stable human-readable label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DiscreteGpu => "DiscreteGpu",
            Self::IntegratedGpu => "IntegratedGpu",
            Self::VirtualGpu => "VirtualGpu",
            Self::Cpu => "Cpu",
            Self::Other => "Other",
        }
    }
}

/// Four tested capability tiers from the lean graphics plan.
///
/// Ordered from lowest (`Tier0WebGl2Compat`) to highest (`Tier3NativeModern`).
/// Higher tiers are strict supersets of lower tiers' logical features, while individual
/// capabilities (compute, storage buffers, timestamps, HDR targets, texture binding arrays,
/// subgroups) are still queried directly on [`GpuCapabilities`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GpuTier {
    /// WebGL2 / GLES 3.0 raster-only fallback: zero compute, zero storage buffers, zero indirect.
    Tier0WebGl2Compat = 0,
    /// Core WebGPU (and native adapters without optional enhanced/native extensions):
    /// compute shaders, storage buffers, indirect draw, >= 8192 2D textures, bounded bind groups.
    Tier1WebGpuCore = 1,
    /// Enhanced WebGPU: Tier 1 plus individually granted optional modern features
    /// (subgroups and/or timestamp queries and/or renderable filterable HDR targets).
    Tier2WebGpuEnhanced = 2,
    /// Native Vulkan/Metal/DX12 modern: Tier 1+ plus native texture binding arrays with
    /// non-uniform indexing (and higher limits / timestamps where granted).
    Tier3NativeModern = 3,
}

impl GpuTier {
    /// Short stable label for logs, JSON diagnostics, and shader/pass gating.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tier0WebGl2Compat => "Tier0WebGl2Compat",
            Self::Tier1WebGpuCore => "Tier1WebGpuCore",
            Self::Tier2WebGpuEnhanced => "Tier2WebGpuEnhanced",
            Self::Tier3NativeModern => "Tier3NativeModern",
        }
    }
}

/// Physical lowering chosen for logical resource tables.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResourceTableMode {
    /// WebGL2 / GLES compatibility: atlases, bounded textures, and per-slot cached bind groups.
    CompatBatched,
    /// Core/Enhanced WebGPU: bounded bind groups with deferred slot retirement.
    WebGpuBounded,
    /// Native modern: `TEXTURE_BINDING_ARRAY` + non-uniform indexing table.
    NativeBindingArray,
}

impl ResourceTableMode {
    /// Stable diagnostic string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CompatBatched => "compat_batched",
            Self::WebGpuBounded => "webgpu_bounded",
            Self::NativeBindingArray => "native_binding_array",
        }
    }
}

/// Explicit startup capability-negotiation policy.
///
/// Follows the lean graphics plan: start from conservative needed limits, bump only what
/// enabled systems need (strictly clamped to the adapter), never pass unfiltered adapter
/// limits blindly on WebGPU, and allow forcing `Tier0WebGl2Compat` for fallback verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NegotiationPolicy {
    /// Adapter selection power preference.
    pub power_preference: PowerPreference,
    /// Request native texture binding arrays when the adapter supports both
    /// `TEXTURE_BINDING_ARRAY` and non-uniform sampled-texture indexing.
    pub request_binding_arrays: bool,
    /// Request GPU timestamp queries when supported by the adapter.
    pub request_timestamps: bool,
    /// Request shader subgroups when supported by the adapter.
    pub request_subgroups: bool,
    /// Maximum 2D texture dimension to request (clamped down to adapter support).
    pub max_requested_texture_dim_2d: u32,
    /// Maximum texture binding array slots to request when native binding arrays are enabled.
    pub max_requested_binding_array_elements: u32,
    /// Maximum single GPU buffer size to request in bytes (`u64`, clamped to adapter).
    pub max_requested_buffer_bytes: u64,
    /// Maximum storage buffer binding size to request in bytes (`u64`, clamped to adapter).
    pub max_requested_storage_binding_bytes: u64,
    /// Maximum uniform buffer binding size to request in bytes (`u64`, clamped to adapter).
    pub max_requested_uniform_binding_bytes: u64,
    /// Force the WebGL2-style raster-only `Tier0WebGl2Compat` profile even on a modern adapter.
    /// Useful for testing fallback scenes deterministically on desktop Vulkan/Metal/DX12.
    pub force_tier0_compat: bool,
    /// Maximum cumulative CPU bytes retained for device-loss recovery of uploaded buffers and
    /// textures (`0` disables CPU copy retention to minimize linear memory on constrained Wasm).
    pub max_retained_recovery_bytes: u64,
    /// Optional debug label attached to the `wgpu::Device`.
    pub device_label: String,
}

impl Default for NegotiationPolicy {
    fn default() -> Self {
        Self {
            power_preference: PowerPreference::HighPerformance,
            request_binding_arrays: true,
            request_timestamps: cfg!(feature = "profiling"),
            request_subgroups: false,
            max_requested_texture_dim_2d: 8192,
            max_requested_binding_array_elements: 256,
            max_requested_buffer_bytes: 256 * 1024 * 1024,
            max_requested_storage_binding_bytes: 128 * 1024 * 1024,
            max_requested_uniform_binding_bytes: 65_536,
            force_tier0_compat: false,
            max_retained_recovery_bytes: 16 * 1024 * 1024,
            device_label: "engine_gpu_device".to_owned(),
        }
    }
}

/// Immutable capability snapshot frozen at device creation.
///
/// Every field uses explicit fixed-width types (`u32`, `u64`, `bool`, `String`) — never `usize` —
/// so diagnostic reports serialize identically on 32-bit Wasm and 64-bit native targets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuCapabilities {
    /// Derived capability tier.
    pub tier: GpuTier,
    /// Active graphics backend.
    pub backend: BackendKind,
    /// Active physical device class.
    pub device_kind: DeviceKind,
    /// Adapter name reported by the driver/browser.
    pub adapter_name: String,
    /// Compute shader dispatch is available (`DownlevelFlags::COMPUTE_SHADERS` + non-zero workgroups).
    pub has_compute: bool,
    /// Storage buffers are usable in shaders (`max_storage_buffers_per_shader_stage > 0` and non-zero size).
    pub has_storage_buffers: bool,
    /// Indirect draw / indirect compute dispatch is available (`DownlevelFlags::INDIRECT_EXECUTION`).
    pub has_indirect_draw: bool,
    /// GPU timestamp queries were requested and granted (`Features::TIMESTAMP_QUERY`).
    pub has_timestamps: bool,
    /// `Rgba16Float` is both renderable and filterable on this device.
    pub has_hdr_render_targets: bool,
    /// Native texture binding arrays + non-uniform indexing were granted with non-zero array limit.
    pub has_texture_binding_arrays: bool,
    /// Shader subgroups (`Features::SUBGROUP`) were requested and granted.
    pub has_subgroups: bool,
    /// Active resource-table lowering selected from granted capabilities.
    pub resource_table_mode: ResourceTableMode,
    /// Negotiated maximum 2D texture edge in texels.
    pub max_texture_dimension_2d: u32,
    /// Negotiated maximum 2D texture array layers.
    pub max_texture_array_layers: u32,
    /// Negotiated maximum bind groups per pipeline.
    pub max_bind_groups: u32,
    /// Negotiated maximum sampled textures per shader stage.
    pub max_sampled_textures_per_stage: u32,
    /// Negotiated maximum storage buffers per shader stage (`0` on `Tier0WebGl2Compat`).
    pub max_storage_buffers_per_stage: u32,
    /// Negotiated maximum texture binding array elements (`0` unless `has_texture_binding_arrays`).
    pub max_binding_array_elements: u32,
    /// Negotiated maximum uniform buffer binding size in bytes (`u64`).
    pub max_uniform_buffer_binding_bytes: u64,
    /// Negotiated maximum storage buffer binding size in bytes (`u64`).
    pub max_storage_buffer_binding_bytes: u64,
    /// Negotiated maximum single buffer allocation size in bytes (`u64`).
    pub max_buffer_size_bytes: u64,
    /// Negotiated maximum compute workgroups per dispatch dimension (`0` on `Tier0WebGl2Compat`).
    pub max_compute_workgroups_per_dim: u32,
    /// Negotiated maximum compute invocations per workgroup (`0` on `Tier0WebGl2Compat`).
    pub max_compute_invocations_per_workgroup: u32,
    /// Maximum supported MSAA sample count for `Rgba8Unorm` render targets (`1` or `4`).
    pub max_msaa_samples_rgba8: u32,
    /// Maximum supported MSAA sample count for `Rgba16Float` HDR targets (`1` or `4`).
    pub max_msaa_samples_hdr: u32,
    /// Required byte alignment for uniform buffer offsets (`min_uniform_buffer_offset_alignment`).
    pub min_uniform_buffer_offset_alignment: u32,
    /// Required byte alignment for storage buffer offsets (`min_storage_buffer_offset_alignment`).
    pub min_storage_buffer_offset_alignment: u32,
    /// Documented reason if a fallback tier or reduced profile was selected.
    pub fallback_reason: Option<String>,
}

impl GpuCapabilities {
    /// Returns `true` if `self.tier` satisfies `required`.
    #[must_use]
    pub const fn satisfies_tier(&self, required: GpuTier) -> bool {
        (self.tier as u8) >= (required as u8)
    }
}

/// Structured, deterministic startup diagnostic report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticReport {
    /// Fixed schema version for tooling/MCP consumption.
    pub schema_version: u32,
    /// Frozen startup capabilities.
    pub capabilities: GpuCapabilities,
    /// Driver identifier reported by adapter (empty on browser WebGPU/WebGL2).
    pub driver: String,
    /// Driver version/details reported by adapter.
    pub driver_info: String,
    /// Deterministic map of subsystem name -> chosen runtime path.
    pub active_paths: BTreeMap<String, String>,
    /// Honest operational notes (fallbacks, limitations, software rasterizer warnings).
    pub notes: Vec<String>,
}

impl DiagnosticReport {
    /// Current schema version for [`DiagnosticReport`].
    pub const SCHEMA_VERSION: u32 = 1;

    /// Builds a structured report from frozen capabilities and adapter driver strings.
    #[must_use]
    pub fn build(capabilities: GpuCapabilities, driver: String, driver_info: String) -> Self {
        let mut active_paths = BTreeMap::new();
        active_paths.insert(
            "compute".to_owned(),
            if capabilities.has_compute && capabilities.has_storage_buffers {
                "gpu_compute_storage".to_owned()
            } else {
                "cpu_raster_fallback".to_owned()
            },
        );
        active_paths.insert(
            "indirect_draw".to_owned(),
            if capabilities.has_indirect_draw {
                "gpu_indirect".to_owned()
            } else {
                "cpu_draw_list".to_owned()
            },
        );
        active_paths.insert(
            "resource_table".to_owned(),
            capabilities.resource_table_mode.as_str().to_owned(),
        );
        active_paths.insert(
            "hdr_targets".to_owned(),
            if capabilities.has_hdr_render_targets {
                "rgba16float_renderable_filterable".to_owned()
            } else {
                "rgba8unorm_sdr_fallback".to_owned()
            },
        );
        active_paths.insert(
            "timestamps".to_owned(),
            if capabilities.has_timestamps {
                "gpu_timestamp_query".to_owned()
            } else {
                "cpu_timing_only".to_owned()
            },
        );

        let mut notes = Vec::new();
        if let Some(reason) = &capabilities.fallback_reason {
            notes.push(format!("Fallback active: {reason}"));
        }
        if capabilities.device_kind == DeviceKind::Cpu {
            notes.push(
                "Software rasterizer detected: visual correctness is testable, but frame timings reflect CPU cost only.".to_owned(),
            );
        }
        if capabilities.tier == GpuTier::Tier0WebGl2Compat {
            notes.push(
                "Tier0WebGl2Compat raster-only path: compute shaders, storage buffers, and indirect draws are disabled.".to_owned(),
            );
        }

        Self {
            schema_version: Self::SCHEMA_VERSION,
            capabilities,
            driver,
            driver_info,
            active_paths,
            notes,
        }
    }

    /// Formats a compact one-line startup log matching browser verification expectations.
    #[must_use]
    pub fn adapter_summary_line(&self) -> String {
        format!(
            "engine_gpu adapter: {} ({}, {}) tier={} resource_table={}",
            self.capabilities.adapter_name,
            self.capabilities.backend.as_str(),
            self.capabilities.device_kind.as_str(),
            self.capabilities.tier.as_str(),
            self.capabilities.resource_table_mode.as_str(),
        )
    }
}

impl fmt::Display for DiagnosticReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}", self.adapter_summary_line())?;
        if !self.driver.is_empty() || !self.driver_info.is_empty() {
            writeln!(f, "  driver: {} {}", self.driver, self.driver_info)?;
        }
        writeln!(
            f,
            "  caps: compute={} storage={} indirect={} hdr={} binding_arrays={}({}) subgroups={} timestamps={}",
            self.capabilities.has_compute,
            self.capabilities.has_storage_buffers,
            self.capabilities.has_indirect_draw,
            self.capabilities.has_hdr_render_targets,
            self.capabilities.has_texture_binding_arrays,
            self.capabilities.max_binding_array_elements,
            self.capabilities.has_subgroups,
            self.capabilities.has_timestamps,
        )?;
        writeln!(
            f,
            "  limits: max_tex2d={} max_buf={} max_storage={} max_ubo={} msaa_rgba8={} msaa_hdr={}",
            self.capabilities.max_texture_dimension_2d,
            self.capabilities.max_buffer_size_bytes,
            self.capabilities.max_storage_buffer_binding_bytes,
            self.capabilities.max_uniform_buffer_binding_bytes,
            self.capabilities.max_msaa_samples_rgba8,
            self.capabilities.max_msaa_samples_hdr,
        )?;
        for (subsystem, path) in &self.active_paths {
            writeln!(f, "  path[{subsystem}]: {path}")?;
        }
        for note in &self.notes {
            writeln!(f, "  note: {note}")?;
        }
        Ok(())
    }
}

/// Pure snapshot of an adapter's advertised capabilities used by [`plan_device_request`].
///
/// Kept free of live GPU handles so all 4 tiers, limit clamping, and fallback retry
/// behavior can be tested deterministically without a GPU.
#[derive(Debug, Clone)]
pub(crate) struct AdapterProbe {
    pub(crate) backend: BackendKind,
    pub(crate) device_kind: DeviceKind,
    pub(crate) adapter_name: String,
    pub(crate) driver: String,
    pub(crate) driver_info: String,
    pub(crate) features: wgpu::Features,
    pub(crate) limits: wgpu::Limits,
    pub(crate) downlevel_flags: wgpu::DownlevelFlags,
    pub(crate) rgba16f_renderable_filterable: bool,
    pub(crate) rgba8_msaa_4x: bool,
    pub(crate) rgba16f_msaa_4x: bool,
}

impl AdapterProbe {
    pub(crate) fn from_adapter(adapter: &wgpu::Adapter) -> Self {
        let info = adapter.get_info();
        let downlevel = adapter.get_downlevel_capabilities();
        let msaa4_flags = wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4
            | wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE;
        let rgba8_features = adapter.get_texture_format_features(wgpu::TextureFormat::Rgba8Unorm);
        let rgba8_msaa_4x = rgba8_features.flags.contains(msaa4_flags);
        let hdr_features = adapter.get_texture_format_features(wgpu::TextureFormat::Rgba16Float);
        let rgba16f_renderable_filterable = hdr_features.allowed_usages.contains(
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        ) && hdr_features
            .flags
            .contains(wgpu::TextureFormatFeatureFlags::FILTERABLE);
        let rgba16f_msaa_4x =
            rgba16f_renderable_filterable && hdr_features.flags.contains(msaa4_flags);

        Self {
            backend: BackendKind::from_wgpu(info.backend),
            device_kind: DeviceKind::from_wgpu(info.device_type),
            adapter_name: info.name,
            driver: info.driver,
            driver_info: info.driver_info,
            features: adapter.features(),
            limits: adapter.limits(),
            downlevel_flags: downlevel.flags,
            rgba16f_renderable_filterable,
            rgba8_msaa_4x,
            rgba16f_msaa_4x,
        }
    }
}

/// One planned `request_device` attempt (primary or reduced fallback).
#[derive(Debug, Clone)]
pub(crate) struct DeviceRequestAttempt {
    pub(crate) required_features: wgpu::Features,
    pub(crate) required_limits: wgpu::Limits,
    pub(crate) forced_compat: bool,
    pub(crate) fallback_reason: Option<String>,
}

/// Primary + optional single reduced-profile retry plan.
#[derive(Debug, Clone)]
pub(crate) struct DeviceRequestPlan {
    pub(crate) primary: DeviceRequestAttempt,
    pub(crate) reduced_retry: Option<DeviceRequestAttempt>,
}

/// Clamps every field of `desired` so it never exceeds `available`, preventing
/// `request_device` rejections on constrained adapters while avoiding requesting
/// raw unfiltered adapter limits.
pub(crate) fn clamp_limits_to_available(
    desired: &wgpu::Limits,
    available: &wgpu::Limits,
) -> wgpu::Limits {
    let mut out = desired.clone();
    out.max_texture_dimension_1d = out
        .max_texture_dimension_1d
        .min(available.max_texture_dimension_1d);
    out.max_texture_dimension_2d = out
        .max_texture_dimension_2d
        .min(available.max_texture_dimension_2d);
    out.max_texture_dimension_3d = out
        .max_texture_dimension_3d
        .min(available.max_texture_dimension_3d);
    out.max_texture_array_layers = out
        .max_texture_array_layers
        .min(available.max_texture_array_layers);
    out.max_bind_groups = out.max_bind_groups.min(available.max_bind_groups);
    out.max_bind_groups_plus_vertex_buffers = out
        .max_bind_groups_plus_vertex_buffers
        .min(available.max_bind_groups_plus_vertex_buffers);
    out.max_bindings_per_bind_group = out
        .max_bindings_per_bind_group
        .min(available.max_bindings_per_bind_group);
    out.max_dynamic_uniform_buffers_per_pipeline_layout = out
        .max_dynamic_uniform_buffers_per_pipeline_layout
        .min(available.max_dynamic_uniform_buffers_per_pipeline_layout);
    out.max_dynamic_storage_buffers_per_pipeline_layout = out
        .max_dynamic_storage_buffers_per_pipeline_layout
        .min(available.max_dynamic_storage_buffers_per_pipeline_layout);
    out.max_sampled_textures_per_shader_stage = out
        .max_sampled_textures_per_shader_stage
        .min(available.max_sampled_textures_per_shader_stage);
    out.max_samplers_per_shader_stage = out
        .max_samplers_per_shader_stage
        .min(available.max_samplers_per_shader_stage);
    out.max_storage_buffers_per_shader_stage = out
        .max_storage_buffers_per_shader_stage
        .min(available.max_storage_buffers_per_shader_stage);
    out.max_storage_textures_per_shader_stage = out
        .max_storage_textures_per_shader_stage
        .min(available.max_storage_textures_per_shader_stage);
    out.max_uniform_buffers_per_shader_stage = out
        .max_uniform_buffers_per_shader_stage
        .min(available.max_uniform_buffers_per_shader_stage);
    out.max_binding_array_elements_per_shader_stage = out
        .max_binding_array_elements_per_shader_stage
        .min(available.max_binding_array_elements_per_shader_stage);
    out.max_binding_array_sampler_elements_per_shader_stage = out
        .max_binding_array_sampler_elements_per_shader_stage
        .min(available.max_binding_array_sampler_elements_per_shader_stage);
    out.max_uniform_buffer_binding_size = out
        .max_uniform_buffer_binding_size
        .min(available.max_uniform_buffer_binding_size);
    out.max_storage_buffer_binding_size = out
        .max_storage_buffer_binding_size
        .min(available.max_storage_buffer_binding_size);
    out.max_vertex_buffers = out.max_vertex_buffers.min(available.max_vertex_buffers);
    out.max_buffer_size = out.max_buffer_size.min(available.max_buffer_size);
    out.max_vertex_attributes = out
        .max_vertex_attributes
        .min(available.max_vertex_attributes);
    out.max_vertex_buffer_array_stride = out
        .max_vertex_buffer_array_stride
        .min(available.max_vertex_buffer_array_stride);
    out.max_inter_stage_shader_variables = out
        .max_inter_stage_shader_variables
        .min(available.max_inter_stage_shader_variables);
    out.max_color_attachments = out
        .max_color_attachments
        .min(available.max_color_attachments);
    out.max_color_attachment_bytes_per_sample = out
        .max_color_attachment_bytes_per_sample
        .min(available.max_color_attachment_bytes_per_sample);
    out.max_compute_workgroup_storage_size = out
        .max_compute_workgroup_storage_size
        .min(available.max_compute_workgroup_storage_size);
    out.max_compute_invocations_per_workgroup = out
        .max_compute_invocations_per_workgroup
        .min(available.max_compute_invocations_per_workgroup);
    out.max_compute_workgroup_size_x = out
        .max_compute_workgroup_size_x
        .min(available.max_compute_workgroup_size_x);
    out.max_compute_workgroup_size_y = out
        .max_compute_workgroup_size_y
        .min(available.max_compute_workgroup_size_y);
    out.max_compute_workgroup_size_z = out
        .max_compute_workgroup_size_z
        .min(available.max_compute_workgroup_size_z);
    out.max_compute_workgroups_per_dimension = out
        .max_compute_workgroups_per_dimension
        .min(available.max_compute_workgroups_per_dimension);
    out.min_uniform_buffer_offset_alignment = out
        .min_uniform_buffer_offset_alignment
        .max(available.min_uniform_buffer_offset_alignment);
    out.min_storage_buffer_offset_alignment = out
        .min_storage_buffer_offset_alignment
        .max(available.min_storage_buffer_offset_alignment);
    out.max_non_sampler_bindings = out
        .max_non_sampler_bindings
        .min(available.max_non_sampler_bindings);
    out
}

/// Computes the primary and optional reduced-retry device request from an adapter probe.
pub(crate) fn plan_device_request(
    probe: &AdapterProbe,
    policy: &NegotiationPolicy,
) -> DeviceRequestPlan {
    let mut base_webgl2 =
        wgpu::Limits::downlevel_webgl2_defaults().using_resolution(probe.limits.clone());
    if policy.max_requested_texture_dim_2d > 0 {
        base_webgl2.max_texture_dimension_2d = base_webgl2
            .max_texture_dimension_2d
            .min(policy.max_requested_texture_dim_2d);
    }
    if policy.max_requested_buffer_bytes > 0 {
        base_webgl2.max_buffer_size = base_webgl2
            .max_buffer_size
            .min(policy.max_requested_buffer_bytes);
    }
    if policy.max_requested_uniform_binding_bytes > 0 {
        base_webgl2.max_uniform_buffer_binding_size = base_webgl2
            .max_uniform_buffer_binding_size
            .min(policy.max_requested_uniform_binding_bytes);
    }
    let webgl2_limits = clamp_limits_to_available(&base_webgl2, &probe.limits);

    let adapter_supports_compute_core = probe.backend != BackendKind::Gl
        && probe
            .downlevel_flags
            .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        && probe.limits.max_storage_buffers_per_shader_stage > 0
        && probe.limits.max_compute_workgroups_per_dimension > 0;

    if policy.force_tier0_compat || !adapter_supports_compute_core {
        let reason = if policy.force_tier0_compat {
            Some("forced Tier0WebGl2Compat by NegotiationPolicy".to_owned())
        } else if probe.backend == BackendKind::Gl {
            Some("adapter uses WebGL2/GL raster-only backend".to_owned())
        } else {
            Some("adapter does not expose WebGPU core compute/storage capabilities".to_owned())
        };
        return DeviceRequestPlan {
            primary: DeviceRequestAttempt {
                required_features: wgpu::Features::empty(),
                required_limits: webgl2_limits,
                forced_compat: true,
                fallback_reason: reason,
            },
            reduced_retry: None,
        };
    }

    // Start from WebGPU core defaults (NEVER raw unfiltered `probe.limits` on WebGPU, and NEVER
    // `downlevel_defaults` on Desktop Vulkan/Metal/DX12!), bumping only explicitly requested fields
    // clamped to adapter availability.
    let mut desired_limits = wgpu::Limits::default();
    if policy.max_requested_texture_dim_2d > 0 {
        desired_limits.max_texture_dimension_2d = policy.max_requested_texture_dim_2d.max(2048);
    }
    if policy.max_requested_buffer_bytes > 0 {
        desired_limits.max_buffer_size = policy.max_requested_buffer_bytes.max(1 << 20);
    }
    if policy.max_requested_storage_binding_bytes > 0 {
        desired_limits.max_storage_buffer_binding_size =
            policy.max_requested_storage_binding_bytes.max(1 << 20);
    }
    if policy.max_requested_uniform_binding_bytes > 0 {
        desired_limits.max_uniform_buffer_binding_size =
            policy.max_requested_uniform_binding_bytes.max(16_384);
    }

    let mut desired_features = wgpu::Features::empty();
    if policy.request_timestamps && probe.features.contains(wgpu::Features::TIMESTAMP_QUERY) {
        desired_features |= wgpu::Features::TIMESTAMP_QUERY;
    }
    if policy.request_subgroups && probe.features.contains(wgpu::Features::SUBGROUP) {
        desired_features |= wgpu::Features::SUBGROUP;
    }

    let native_binding_array_req = wgpu::Features::TEXTURE_BINDING_ARRAY
        | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING;
    if policy.request_binding_arrays
        && probe.backend.is_native_modern_api()
        && probe.features.contains(native_binding_array_req)
        && probe.limits.max_binding_array_elements_per_shader_stage > 0
        && policy.max_requested_binding_array_elements > 0
    {
        desired_features |= native_binding_array_req;
        desired_limits.max_binding_array_elements_per_shader_stage = policy
            .max_requested_binding_array_elements
            .min(probe.limits.max_binding_array_elements_per_shader_stage);
    }

    let primary_limits = clamp_limits_to_available(&desired_limits, &probe.limits);

    DeviceRequestPlan {
        primary: DeviceRequestAttempt {
            required_features: desired_features,
            required_limits: primary_limits,
            forced_compat: false,
            fallback_reason: None,
        },
        reduced_retry: Some(DeviceRequestAttempt {
            required_features: wgpu::Features::empty(),
            required_limits: webgl2_limits,
            forced_compat: true,
            fallback_reason: Some(
                "primary device request failed; retried with reduced Tier0WebGl2Compat profile"
                    .to_owned(),
            ),
        }),
    }
}

/// Freezes the immutable [`GpuCapabilities`] snapshot from the actually granted features, limits,
/// and caller [`NegotiationPolicy`] budget caps.
pub(crate) fn freeze_capabilities(
    probe: &AdapterProbe,
    policy: &NegotiationPolicy,
    granted_features: wgpu::Features,
    granted_limits: &wgpu::Limits,
    forced_compat: bool,
    fallback_reason: Option<String>,
) -> GpuCapabilities {
    let has_compute = !forced_compat
        && probe.backend != BackendKind::Gl
        && probe
            .downlevel_flags
            .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        && granted_limits.max_compute_workgroups_per_dimension > 0
        && granted_limits.max_compute_invocations_per_workgroup > 0;

    let has_storage_buffers = !forced_compat
        && probe.backend != BackendKind::Gl
        && granted_limits.max_storage_buffers_per_shader_stage > 0
        && granted_limits.max_storage_buffer_binding_size > 0;

    let has_indirect_draw = !forced_compat
        && probe.backend != BackendKind::Gl
        && probe
            .downlevel_flags
            .contains(wgpu::DownlevelFlags::INDIRECT_EXECUTION);

    let has_timestamps =
        !forced_compat && granted_features.contains(wgpu::Features::TIMESTAMP_QUERY);
    let has_subgroups = !forced_compat && granted_features.contains(wgpu::Features::SUBGROUP);

    let native_binding_array_req = wgpu::Features::TEXTURE_BINDING_ARRAY
        | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING;
    let has_texture_binding_arrays = !forced_compat
        && probe.backend.is_native_modern_api()
        && granted_features.contains(native_binding_array_req)
        && granted_limits.max_binding_array_elements_per_shader_stage > 0;

    let strip_optional_hdr =
        policy.force_tier0_compat || (forced_compat && probe.backend != BackendKind::Gl);
    let has_hdr_render_targets = !strip_optional_hdr && probe.rgba16f_renderable_filterable;

    let tier = if !has_compute || !has_storage_buffers {
        GpuTier::Tier0WebGl2Compat
    } else if has_texture_binding_arrays {
        GpuTier::Tier3NativeModern
    } else if has_subgroups
        || has_timestamps
        || (probe.backend == BackendKind::BrowserWebGpu && has_hdr_render_targets)
    {
        GpuTier::Tier2WebGpuEnhanced
    } else {
        GpuTier::Tier1WebGpuCore
    };

    let resource_table_mode = if has_texture_binding_arrays {
        ResourceTableMode::NativeBindingArray
    } else if tier >= GpuTier::Tier1WebGpuCore {
        ResourceTableMode::WebGpuBounded
    } else {
        ResourceTableMode::CompatBatched
    };

    GpuCapabilities {
        tier,
        backend: probe.backend,
        device_kind: probe.device_kind,
        adapter_name: probe.adapter_name.clone(),
        has_compute,
        has_storage_buffers,
        has_indirect_draw,
        has_timestamps,
        has_hdr_render_targets,
        has_texture_binding_arrays,
        has_subgroups,
        resource_table_mode,
        max_texture_dimension_2d: if policy.max_requested_texture_dim_2d > 0 {
            granted_limits
                .max_texture_dimension_2d
                .min(policy.max_requested_texture_dim_2d)
        } else {
            granted_limits.max_texture_dimension_2d
        },
        max_texture_array_layers: granted_limits.max_texture_array_layers,
        max_bind_groups: granted_limits.max_bind_groups,
        max_sampled_textures_per_stage: granted_limits.max_sampled_textures_per_shader_stage,
        max_storage_buffers_per_stage: if has_storage_buffers {
            granted_limits.max_storage_buffers_per_shader_stage
        } else {
            0
        },
        max_binding_array_elements: if has_texture_binding_arrays {
            granted_limits.max_binding_array_elements_per_shader_stage
        } else {
            0
        },
        max_uniform_buffer_binding_bytes: if policy.max_requested_uniform_binding_bytes > 0 {
            granted_limits
                .max_uniform_buffer_binding_size
                .min(policy.max_requested_uniform_binding_bytes)
        } else {
            granted_limits.max_uniform_buffer_binding_size
        },
        max_storage_buffer_binding_bytes: if has_storage_buffers {
            if policy.max_requested_storage_binding_bytes > 0 {
                granted_limits
                    .max_storage_buffer_binding_size
                    .min(policy.max_requested_storage_binding_bytes)
            } else {
                granted_limits.max_storage_buffer_binding_size
            }
        } else {
            0
        },
        max_buffer_size_bytes: if policy.max_requested_buffer_bytes > 0 {
            granted_limits
                .max_buffer_size
                .min(policy.max_requested_buffer_bytes)
        } else {
            granted_limits.max_buffer_size
        },
        max_compute_workgroups_per_dim: if has_compute {
            granted_limits.max_compute_workgroups_per_dimension
        } else {
            0
        },
        max_compute_invocations_per_workgroup: if has_compute {
            granted_limits.max_compute_invocations_per_workgroup
        } else {
            0
        },
        max_msaa_samples_rgba8: if probe.rgba8_msaa_4x { 4 } else { 1 },
        max_msaa_samples_hdr: if !strip_optional_hdr && probe.rgba16f_msaa_4x {
            4
        } else {
            1
        },
        min_uniform_buffer_offset_alignment: granted_limits
            .min_uniform_buffer_offset_alignment
            .max(16),
        min_storage_buffer_offset_alignment: granted_limits
            .min_storage_buffer_offset_alignment
            .max(16),
        fallback_reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_probe(
        backend: BackendKind,
        features: wgpu::Features,
        limits: wgpu::Limits,
        downlevel_flags: wgpu::DownlevelFlags,
        hdr: bool,
    ) -> AdapterProbe {
        AdapterProbe {
            backend,
            device_kind: DeviceKind::IntegratedGpu,
            adapter_name: format!("Synthetic-{:?}", backend),
            driver: "synthetic".to_owned(),
            driver_info: "1.0".to_owned(),
            features,
            limits,
            downlevel_flags,
            rgba16f_renderable_filterable: hdr,
            rgba8_msaa_4x: true,
            rgba16f_msaa_4x: hdr,
        }
    }

    #[test]
    fn webgl2_adapter_selects_tier0_raster_fallback() {
        let mut limits = wgpu::Limits::downlevel_webgl2_defaults();
        limits.max_texture_dimension_2d = 4096;
        let probe = synthetic_probe(
            BackendKind::Gl,
            wgpu::Features::empty(),
            limits,
            wgpu::DownlevelFlags::empty(),
            false,
        );
        let default_policy = NegotiationPolicy::default();
        let plan = plan_device_request(&probe, &default_policy);
        assert!(plan.primary.forced_compat);
        assert!(plan.reduced_retry.is_none());
        let caps = freeze_capabilities(
            &probe,
            &default_policy,
            plan.primary.required_features,
            &plan.primary.required_limits,
            plan.primary.forced_compat,
            plan.primary.fallback_reason,
        );
        assert_eq!(caps.tier, GpuTier::Tier0WebGl2Compat);
        assert!(!caps.has_compute);
        assert!(!caps.has_storage_buffers);
        assert!(!caps.has_indirect_draw);
        assert_eq!(caps.resource_table_mode, ResourceTableMode::CompatBatched);
        assert_eq!(caps.max_texture_dimension_2d, 4096);
        assert!(caps.fallback_reason.is_some());
    }

    #[test]
    fn webgpu_adapter_clamps_limits_never_passes_unfiltered_available() {
        // Adapter advertises huge limits; policy must request only what it asks for (not 2 GiB).
        let adapter_limits = wgpu::Limits {
            max_buffer_size: 2 * 1024 * 1024 * 1024,
            max_texture_dimension_2d: 16384,
            ..wgpu::Limits::default()
        };
        let probe = synthetic_probe(
            BackendKind::BrowserWebGpu,
            wgpu::Features::empty(),
            adapter_limits,
            wgpu::DownlevelFlags::all(),
            false,
        );
        let policy = NegotiationPolicy {
            max_requested_texture_dim_2d: 8192,
            max_requested_buffer_bytes: 256 * 1024 * 1024,
            ..NegotiationPolicy::default()
        };
        let plan = plan_device_request(&probe, &policy);
        assert!(!plan.primary.forced_compat);
        assert_eq!(plan.primary.required_limits.max_texture_dimension_2d, 8192);
        assert_eq!(
            plan.primary.required_limits.max_buffer_size,
            256 * 1024 * 1024
        );
        assert!(plan.reduced_retry.is_some());

        let caps = freeze_capabilities(
            &probe,
            &policy,
            plan.primary.required_features,
            &plan.primary.required_limits,
            plan.primary.forced_compat,
            plan.primary.fallback_reason,
        );
        assert_eq!(caps.tier, GpuTier::Tier1WebGpuCore);
        assert!(caps.has_compute);
        assert!(caps.has_storage_buffers);
        assert!(caps.has_indirect_draw);
        assert!(!caps.has_texture_binding_arrays);
        assert_eq!(caps.resource_table_mode, ResourceTableMode::WebGpuBounded);
    }

    #[test]
    fn webgpu_with_subgroups_or_hdr_selects_tier2_enhanced() {
        let probe = synthetic_probe(
            BackendKind::BrowserWebGpu,
            wgpu::Features::SUBGROUP | wgpu::Features::TIMESTAMP_QUERY,
            wgpu::Limits::default(),
            wgpu::DownlevelFlags::all(),
            true,
        );
        let policy = NegotiationPolicy {
            request_subgroups: true,
            request_timestamps: true,
            ..NegotiationPolicy::default()
        };
        let plan = plan_device_request(&probe, &policy);
        let caps = freeze_capabilities(
            &probe,
            &policy,
            plan.primary.required_features,
            &plan.primary.required_limits,
            plan.primary.forced_compat,
            plan.primary.fallback_reason,
        );
        assert_eq!(caps.tier, GpuTier::Tier2WebGpuEnhanced);
        assert!(caps.has_subgroups);
        assert!(caps.has_timestamps);
        assert!(caps.has_hdr_render_targets);
        assert!(!caps.has_texture_binding_arrays);
    }

    #[test]
    fn native_vulkan_with_binding_arrays_selects_tier3_modern() {
        let limits = wgpu::Limits {
            max_binding_array_elements_per_shader_stage: 1024,
            max_texture_dimension_2d: 16384,
            ..wgpu::Limits::default()
        };
        let features = wgpu::Features::TEXTURE_BINDING_ARRAY
            | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
            | wgpu::Features::TIMESTAMP_QUERY;
        let probe = synthetic_probe(
            BackendKind::Vulkan,
            features,
            limits,
            wgpu::DownlevelFlags::all(),
            true,
        );
        let policy = NegotiationPolicy {
            request_binding_arrays: true,
            request_timestamps: true,
            max_requested_binding_array_elements: 256,
            ..NegotiationPolicy::default()
        };
        let plan = plan_device_request(&probe, &policy);
        assert_eq!(
            plan.primary
                .required_limits
                .max_binding_array_elements_per_shader_stage,
            256
        );
        let caps = freeze_capabilities(
            &probe,
            &policy,
            plan.primary.required_features,
            &plan.primary.required_limits,
            plan.primary.forced_compat,
            plan.primary.fallback_reason,
        );
        assert_eq!(caps.tier, GpuTier::Tier3NativeModern);
        assert!(caps.has_texture_binding_arrays);
        assert_eq!(caps.max_binding_array_elements, 256);
        assert_eq!(
            caps.resource_table_mode,
            ResourceTableMode::NativeBindingArray
        );
    }

    #[test]
    fn forced_tier0_compat_drops_modern_adapter_cleanly_to_fallback() {
        let limits = wgpu::Limits {
            max_binding_array_elements_per_shader_stage: 512,
            ..wgpu::Limits::default()
        };
        let probe = synthetic_probe(
            BackendKind::Vulkan,
            wgpu::Features::TEXTURE_BINDING_ARRAY
                | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
            limits,
            wgpu::DownlevelFlags::all(),
            true,
        );
        let policy = NegotiationPolicy {
            force_tier0_compat: true,
            ..NegotiationPolicy::default()
        };
        let plan = plan_device_request(&probe, &policy);
        let caps = freeze_capabilities(
            &probe,
            &policy,
            plan.primary.required_features,
            &plan.primary.required_limits,
            plan.primary.forced_compat,
            plan.primary.fallback_reason,
        );
        assert_eq!(caps.tier, GpuTier::Tier0WebGl2Compat);
        assert!(!caps.has_compute);
        assert!(!caps.has_storage_buffers);
        assert!(!caps.has_texture_binding_arrays);
        assert_eq!(caps.resource_table_mode, ResourceTableMode::CompatBatched);
        assert!(
            caps.fallback_reason
                .as_deref()
                .is_some_and(|r| r.contains("forced"))
        );

        // Also verify reduced_retry (`forced_compat = true` while `policy.force_tier0_compat = false`)
        // strips `has_hdr_render_targets` and clamps `max_msaa_samples_hdr` to 1:
        let default_policy = NegotiationPolicy::default();
        let mut hdr_probe = probe.clone();
        hdr_probe.rgba16f_renderable_filterable = true;
        hdr_probe.rgba16f_msaa_4x = true;
        let retry = plan_device_request(&hdr_probe, &default_policy)
            .reduced_retry
            .expect("reduced_retry present");
        let retry_caps = freeze_capabilities(
            &hdr_probe,
            &default_policy,
            retry.required_features,
            &retry.required_limits,
            retry.forced_compat,
            retry.fallback_reason,
        );
        assert_eq!(retry_caps.tier, GpuTier::Tier0WebGl2Compat);
        assert!(!retry_caps.has_hdr_render_targets);
        assert_eq!(retry_caps.max_msaa_samples_hdr, 1);
    }

    #[test]
    fn diagnostic_report_roundtrips_json_deterministically() {
        let probe = synthetic_probe(
            BackendKind::BrowserWebGpu,
            wgpu::Features::empty(),
            wgpu::Limits::default(),
            wgpu::DownlevelFlags::all(),
            false,
        );
        let default_policy = NegotiationPolicy::default();
        let plan = plan_device_request(&probe, &default_policy);
        let caps = freeze_capabilities(
            &probe,
            &default_policy,
            plan.primary.required_features,
            &plan.primary.required_limits,
            plan.primary.forced_compat,
            plan.primary.fallback_reason,
        );
        let report = DiagnosticReport::build(caps, "dawn".to_owned(), "0.1".to_owned());
        let json = serde_json::to_string(&report).unwrap();
        let parsed: DiagnosticReport = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, report);
        assert!(report.adapter_summary_line().contains(
            "engine_gpu adapter: Synthetic-BrowserWebGpu (BrowserWebGpu, IntegratedGpu)"
        ));
    }
}
