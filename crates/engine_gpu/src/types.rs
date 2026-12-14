//! Lean, sokol-inspired GPU resource and pipeline descriptors.
//!
//! All public enums are `#[non_exhaustive]` for additive evolution. All byte sizes and
//! offsets use explicit `u64` (never `usize`). Every descriptor implements `Default` where
//! sensible so future options can be added cleanly without breaking callers.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::error::GpuError;
use crate::handle::{
    BindGroupLayoutHandle, BufferHandle, SamplerHandle, ShaderHandle, TextureHandle,
};

/// Fixed-width RGBA clear color (`f64` channels matching WebGPU precision).
#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClearColor {
    /// Red channel (`0.0..=1.0` for SDR, unbounded for HDR).
    pub r: f64,
    /// Green channel.
    pub g: f64,
    /// Blue channel.
    pub b: f64,
    /// Alpha channel.
    pub a: f64,
}

impl ClearColor {
    /// Opaque black `(0, 0, 0, 1)`.
    pub const BLACK: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    };

    /// Transparent black `(0, 0, 0, 0)`.
    pub const TRANSPARENT: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.0,
    };

    /// Constructs a clear color from `f64` channels.
    #[must_use]
    pub const fn new(r: f64, g: f64, b: f64, a: f64) -> Self {
        Self { r, g, b, a }
    }

    /// Constructs a clear color from normalized 8-bit sRGB/linear channel bytes.
    #[must_use]
    pub fn from_rgba8(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self {
            r: f64::from(r) / 255.0,
            g: f64::from(g) / 255.0,
            b: f64::from(b) / 255.0,
            a: f64::from(a) / 255.0,
        }
    }

    pub(crate) fn to_wgpu(self) -> wgpu::Color {
        wgpu::Color {
            r: self.r,
            g: self.g,
            b: self.b,
            a: self.a,
        }
    }
}

/// Buffer usage bitflags (fixed-width `u32`, `#[non_exhaustive]` constants via methods).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct BufferUsage(u32);

impl BufferUsage {
    const ALL_BITS: u32 = (1 << 8) - 1;

    /// Empty usage flags.
    pub const NONE: Self = Self(0);
    /// Vertex input stream.
    pub const VERTEX: Self = Self(1 << 0);
    /// Index input stream.
    pub const INDEX: Self = Self(1 << 1);
    /// Uniform buffer binding (`var<uniform>`).
    pub const UNIFORM: Self = Self(1 << 2);
    /// Storage buffer binding (`var<storage>`, requires `Tier1WebGpuCore` or higher).
    pub const STORAGE: Self = Self(1 << 3);
    /// Buffer may be used as a copy destination (`write_buffer` / `copy_buffer_to_buffer`).
    pub const COPY_DST: Self = Self(1 << 4);
    /// Buffer may be used as a copy source.
    pub const COPY_SRC: Self = Self(1 << 5);
    /// Buffer may be mapped for CPU readback.
    pub const MAP_READ: Self = Self(1 << 6);
    /// Indirect draw / dispatch argument buffer (requires `has_indirect_draw`).
    pub const INDIRECT: Self = Self(1 << 7);

    /// Bitwise union of two usage sets.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` if all bits in `flag` are set.
    #[must_use]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// Returns `true` when no usage bits are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        (self.0 & Self::ALL_BITS) == 0
    }

    pub(crate) fn to_wgpu(self) -> wgpu::BufferUsages {
        let mut out = wgpu::BufferUsages::empty();
        if self.contains(Self::VERTEX) {
            out |= wgpu::BufferUsages::VERTEX;
        }
        if self.contains(Self::INDEX) {
            out |= wgpu::BufferUsages::INDEX;
        }
        if self.contains(Self::UNIFORM) {
            out |= wgpu::BufferUsages::UNIFORM;
        }
        if self.contains(Self::STORAGE) {
            out |= wgpu::BufferUsages::STORAGE;
        }
        if self.contains(Self::COPY_DST) {
            out |= wgpu::BufferUsages::COPY_DST;
        }
        if self.contains(Self::COPY_SRC) {
            out |= wgpu::BufferUsages::COPY_SRC;
        }
        if self.contains(Self::MAP_READ) {
            out |= wgpu::BufferUsages::MAP_READ;
        }
        if self.contains(Self::INDIRECT) {
            out |= wgpu::BufferUsages::INDIRECT;
        }
        out
    }
}

impl std::ops::BitOr for BufferUsage {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl<'de> Deserialize<'de> for BufferUsage {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = u32::deserialize(deserializer)?;
        let unknown = raw & !Self::ALL_BITS;
        if unknown != 0 {
            return Err(serde::de::Error::custom(format!(
                "unknown BufferUsage bits: 0x{unknown:x}"
            )));
        }
        Ok(Self(raw))
    }
}

/// Descriptor for creating a GPU buffer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferDesc {
    /// Debug label shown in diagnostics and GPU tools.
    pub label: String,
    /// Buffer size in bytes (`u64`, checked against `capabilities.max_buffer_size_bytes`).
    pub size_bytes: u64,
    /// Allowed buffer usages.
    pub usage: BufferUsage,
}

impl Default for BufferDesc {
    fn default() -> Self {
        Self {
            label: "engine_gpu_buffer".to_owned(),
            size_bytes: 0,
            usage: BufferUsage::COPY_DST,
        }
    }
}

/// Portable texture formats exposed by `engine_gpu`.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TextureFormat {
    /// 8-bit unsigned normalized RGBA (linear bytes).
    #[default]
    Rgba8Unorm,
    /// 8-bit unsigned normalized RGBA with hardware sRGB decode/encode.
    Rgba8UnormSrgb,
    /// 8-bit unsigned normalized BGRA (common desktop/browser swapchain).
    Bgra8Unorm,
    /// 8-bit unsigned normalized BGRA with hardware sRGB decode/encode.
    Bgra8UnormSrgb,
    /// 8-bit single-channel mask (e.g. shadow mask, glyph coverage).
    R8Unorm,
    /// 16-bit half-float HDR color target (requires `capabilities.has_hdr_render_targets` for render+filter).
    Rgba16Float,
    /// 24-bit+ depth buffer (universally supported including WebGL2).
    Depth24Plus,
    /// 32-bit floating-point depth buffer (reverse-Z / high-precision 3D).
    Depth32Float,
    /// 24-bit+ depth with an 8-bit hardware stencil (required on WebGPU, WebGL2, Vulkan and GL).
    Depth24PlusStencil8,
    /// 32-bit float RGBA (not filterable; rendering to it needs adapter support, which WebGL2
    /// only has with `EXT_color_buffer_float`).
    Rgba32Float,
    /// 16-bit normalized depth (compact occlusion / shadow depth).
    Depth16Unorm,
    /// 10-bit RGB + 2-bit alpha normalized colour (wide swapchains).
    Rgb10a2Unorm,
}

impl TextureFormat {
    /// Returns bytes per texel for uncompressed single-plane color formats, or `None` for depth.
    #[must_use]
    pub const fn bytes_per_texel(self) -> Option<u32> {
        match self {
            Self::Rgba8Unorm | Self::Rgba8UnormSrgb | Self::Bgra8Unorm | Self::Bgra8UnormSrgb => {
                Some(4)
            }
            Self::R8Unorm => Some(1),
            Self::Rgba16Float => Some(8),
            Self::Rgba32Float => Some(16),
            Self::Rgb10a2Unorm => Some(4),
            Self::Depth24Plus
            | Self::Depth32Float
            | Self::Depth24PlusStencil8
            | Self::Depth16Unorm => None,
        }
    }

    /// Estimated uncompressed GPU memory footprint per sample-texel (`u64` bytes), covering both
    /// single-plane color formats and depth/stencil attachment formats.
    #[must_use]
    pub const fn estimated_vram_bytes_per_texel(self) -> u64 {
        match self {
            Self::R8Unorm => 1,
            Self::Depth16Unorm => 2,
            Self::Rgba8Unorm
            | Self::Rgba8UnormSrgb
            | Self::Bgra8Unorm
            | Self::Bgra8UnormSrgb
            | Self::Rgb10a2Unorm
            | Self::Depth24Plus
            | Self::Depth32Float
            | Self::Depth24PlusStencil8 => 4,
            Self::Rgba16Float => 8,
            Self::Rgba32Float => 16,
        }
    }

    /// Whether this format is a depth attachment format.
    #[must_use]
    pub const fn is_depth(self) -> bool {
        matches!(
            self,
            Self::Depth24Plus | Self::Depth32Float | Self::Depth24PlusStencil8 | Self::Depth16Unorm
        )
    }

    /// Whether shaders may sample this format through a filtering sampler without optional
    /// device features (`false` for [`Self::Rgba32Float`] and depth formats).
    #[must_use]
    pub const fn is_filterable(self) -> bool {
        !matches!(self, Self::Rgba32Float) && !self.is_depth()
    }

    /// Whether this format carries a stencil aspect.
    #[must_use]
    pub const fn has_stencil(self) -> bool {
        matches!(self, Self::Depth24PlusStencil8)
    }

    /// Whether this format performs hardware sRGB conversion.
    #[must_use]
    pub const fn is_srgb(self) -> bool {
        matches!(self, Self::Rgba8UnormSrgb | Self::Bgra8UnormSrgb)
    }

    /// Whether this format is valid with [`TextureUsage::STORAGE`] in core WebGPU without
    /// optional adapter-specific storage extensions.
    #[must_use]
    pub const fn supports_storage(self) -> bool {
        matches!(
            self,
            Self::Rgba8Unorm | Self::Rgba16Float | Self::Rgba32Float
        )
    }

    pub(crate) fn to_wgpu(self) -> wgpu::TextureFormat {
        match self {
            Self::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
            Self::Rgba8UnormSrgb => wgpu::TextureFormat::Rgba8UnormSrgb,
            Self::Bgra8Unorm => wgpu::TextureFormat::Bgra8Unorm,
            Self::Bgra8UnormSrgb => wgpu::TextureFormat::Bgra8UnormSrgb,
            Self::R8Unorm => wgpu::TextureFormat::R8Unorm,
            Self::Rgba16Float => wgpu::TextureFormat::Rgba16Float,
            Self::Depth24Plus => wgpu::TextureFormat::Depth24Plus,
            Self::Depth32Float => wgpu::TextureFormat::Depth32Float,
            Self::Depth24PlusStencil8 => wgpu::TextureFormat::Depth24PlusStencil8,
            Self::Rgba32Float => wgpu::TextureFormat::Rgba32Float,
            Self::Depth16Unorm => wgpu::TextureFormat::Depth16Unorm,
            Self::Rgb10a2Unorm => wgpu::TextureFormat::Rgb10a2Unorm,
        }
    }

    pub(crate) fn from_wgpu(format: wgpu::TextureFormat) -> Option<Self> {
        match format {
            wgpu::TextureFormat::Rgba8Unorm => Some(Self::Rgba8Unorm),
            wgpu::TextureFormat::Rgba8UnormSrgb => Some(Self::Rgba8UnormSrgb),
            wgpu::TextureFormat::Bgra8Unorm => Some(Self::Bgra8Unorm),
            wgpu::TextureFormat::Bgra8UnormSrgb => Some(Self::Bgra8UnormSrgb),
            wgpu::TextureFormat::R8Unorm => Some(Self::R8Unorm),
            wgpu::TextureFormat::Rgba16Float => Some(Self::Rgba16Float),
            wgpu::TextureFormat::Depth24Plus => Some(Self::Depth24Plus),
            wgpu::TextureFormat::Depth32Float => Some(Self::Depth32Float),
            wgpu::TextureFormat::Depth24PlusStencil8 => Some(Self::Depth24PlusStencil8),
            wgpu::TextureFormat::Rgba32Float => Some(Self::Rgba32Float),
            wgpu::TextureFormat::Depth16Unorm => Some(Self::Depth16Unorm),
            wgpu::TextureFormat::Rgb10a2Unorm => Some(Self::Rgb10a2Unorm),
            _ => None,
        }
    }
}

/// Texture usage bitflags (fixed-width `u32`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct TextureUsage(u32);

impl TextureUsage {
    const ALL_BITS: u32 = (1 << 5) - 1;

    /// Empty usage flags.
    pub const NONE: Self = Self(0);
    /// Sampleable in shaders.
    pub const SAMPLED: Self = Self(1 << 0);
    /// Render target color or depth attachment.
    pub const RENDER_ATTACHMENT: Self = Self(1 << 1);
    /// Copy destination (CPU upload or GPU blit source).
    pub const COPY_DST: Self = Self(1 << 2);
    /// Copy source (readback or GPU copy).
    pub const COPY_SRC: Self = Self(1 << 3);
    /// Storage texture binding (requires `Tier1WebGpuCore` or higher).
    pub const STORAGE: Self = Self(1 << 4);

    /// Bitwise union of two usage sets.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` if all bits in `flag` are set.
    #[must_use]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// Returns `true` when no usage bits are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        (self.0 & Self::ALL_BITS) == 0
    }

    pub(crate) fn to_wgpu(self) -> wgpu::TextureUsages {
        let mut out = wgpu::TextureUsages::empty();
        if self.contains(Self::SAMPLED) {
            out |= wgpu::TextureUsages::TEXTURE_BINDING;
        }
        if self.contains(Self::RENDER_ATTACHMENT) {
            out |= wgpu::TextureUsages::RENDER_ATTACHMENT;
        }
        if self.contains(Self::COPY_DST) {
            out |= wgpu::TextureUsages::COPY_DST;
        }
        if self.contains(Self::COPY_SRC) {
            out |= wgpu::TextureUsages::COPY_SRC;
        }
        if self.contains(Self::STORAGE) {
            out |= wgpu::TextureUsages::STORAGE_BINDING;
        }
        out
    }
}

impl std::ops::BitOr for TextureUsage {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl<'de> Deserialize<'de> for TextureUsage {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = u32::deserialize(deserializer)?;
        let unknown = raw & !Self::ALL_BITS;
        if unknown != 0 {
            return Err(serde::de::Error::custom(format!(
                "unknown TextureUsage bits: 0x{unknown:x}"
            )));
        }
        Ok(Self(raw))
    }
}

/// Descriptor for creating a 2D GPU texture.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextureDesc {
    /// Debug label.
    pub label: String,
    /// Texture width in texels (`1..=capabilities.max_texture_dimension_2d`).
    pub width: u32,
    /// Texture height in texels (`1..=capabilities.max_texture_dimension_2d`).
    pub height: u32,
    /// Mipmap count (default `1`).
    pub mip_levels: u32,
    /// Sample count (`1` for non-MSAA).
    pub sample_count: u32,
    /// Texel format.
    pub format: TextureFormat,
    /// Allowed texture usages.
    pub usage: TextureUsage,
}

impl Default for TextureDesc {
    fn default() -> Self {
        Self {
            label: "engine_gpu_texture".to_owned(),
            width: 1,
            height: 1,
            mip_levels: 1,
            sample_count: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        }
    }
}

/// Texture sampling filter mode.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FilterMode {
    /// Nearest-neighbor (pixel-art crisp).
    #[default]
    Nearest,
    /// Bilinear interpolation.
    Linear,
}

impl FilterMode {
    pub(crate) fn to_wgpu(self) -> wgpu::FilterMode {
        match self {
            Self::Nearest => wgpu::FilterMode::Nearest,
            Self::Linear => wgpu::FilterMode::Linear,
        }
    }

    pub(crate) fn to_wgpu_mipmap(self) -> wgpu::MipmapFilterMode {
        match self {
            Self::Nearest => wgpu::MipmapFilterMode::Nearest,
            Self::Linear => wgpu::MipmapFilterMode::Linear,
        }
    }
}

/// Texture coordinate wrap/clamp mode.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AddressMode {
    /// Clamp coordinates to edge texels.
    #[default]
    ClampToEdge,
    /// Repeat seamlessly.
    Repeat,
    /// Mirror every tile repeat.
    MirrorRepeat,
}

impl AddressMode {
    pub(crate) fn to_wgpu(self) -> wgpu::AddressMode {
        match self {
            Self::ClampToEdge => wgpu::AddressMode::ClampToEdge,
            Self::Repeat => wgpu::AddressMode::Repeat,
            Self::MirrorRepeat => wgpu::AddressMode::MirrorRepeat,
        }
    }
}

/// Descriptor for creating a GPU sampler.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SamplerDesc {
    /// Debug label.
    pub label: String,
    /// Minification filter.
    pub min_filter: FilterMode,
    /// Magnification filter.
    pub mag_filter: FilterMode,
    /// Mipmap filter.
    pub mipmap_filter: FilterMode,
    /// Horizontal address mode.
    pub address_u: AddressMode,
    /// Vertical address mode.
    pub address_v: AddressMode,
    /// Depth / third-axis address mode.
    #[serde(default)]
    pub address_w: AddressMode,
    /// Optional depth comparison function (`Some(...)` creates a hardware comparison sampler
    /// for PCF shadow maps bound as [`BindingKind::ComparisonSampler`]).
    pub compare: Option<CompareOp>,
}

impl Default for SamplerDesc {
    fn default() -> Self {
        Self {
            label: "engine_gpu_sampler".to_owned(),
            min_filter: FilterMode::Nearest,
            mag_filter: FilterMode::Nearest,
            mipmap_filter: FilterMode::Nearest,
            address_u: AddressMode::ClampToEdge,
            address_v: AddressMode::ClampToEdge,
            address_w: AddressMode::ClampToEdge,
            compare: None,
        }
    }
}

/// Descriptor for creating a WGSL shader module.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShaderDesc {
    /// Debug label / logical contract name.
    pub label: String,
    /// Canonical WGSL source text.
    pub wgsl: String,
}

impl Default for ShaderDesc {
    fn default() -> Self {
        Self {
            label: "engine_gpu_shader".to_owned(),
            wgsl: String::new(),
        }
    }
}

/// Shader stage visibility flags for bind group layout entries.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct ShaderStages(u32);

impl ShaderStages {
    const ALL_BITS: u32 = (1 << 3) - 1;

    /// Visible in vertex shaders.
    pub const VERTEX: Self = Self(1 << 0);
    /// Visible in fragment shaders.
    pub const FRAGMENT: Self = Self(1 << 1);
    /// Visible in compute shaders.
    pub const COMPUTE: Self = Self(1 << 2);
    /// Visible in both vertex and fragment shaders.
    pub const VERTEX_FRAGMENT: Self = Self((1 << 0) | (1 << 1));

    /// Bitwise union.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` if `flag` bits are all set.
    #[must_use]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    pub(crate) fn to_wgpu(self) -> wgpu::ShaderStages {
        let mut out = wgpu::ShaderStages::empty();
        if self.contains(Self::VERTEX) {
            out |= wgpu::ShaderStages::VERTEX;
        }
        if self.contains(Self::FRAGMENT) {
            out |= wgpu::ShaderStages::FRAGMENT;
        }
        if self.contains(Self::COMPUTE) {
            out |= wgpu::ShaderStages::COMPUTE;
        }
        out
    }
}

impl std::ops::BitOr for ShaderStages {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl<'de> Deserialize<'de> for ShaderStages {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = u32::deserialize(deserializer)?;
        let unknown = raw & !Self::ALL_BITS;
        if unknown != 0 {
            return Err(serde::de::Error::custom(format!(
                "unknown ShaderStages bits: 0x{unknown:x}"
            )));
        }
        Ok(Self(raw))
    }
}

/// Resource kind for one bind group layout slot.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BindingKind {
    /// Uniform buffer (`var<uniform>`).
    UniformBuffer,
    /// Read-only storage buffer (`var<storage, read>`, requires `Tier1+`).
    StorageBufferReadOnly,
    /// Read-write storage buffer (`var<storage, read_write>`, requires `Tier1+`).
    StorageBufferReadWrite,
    /// 2D sampled float texture (filterable).
    Texture2d,
    /// 2D sampled float texture read without filtering (`textureLoad`, or float32 formats such
    /// as [`TextureFormat::Rgba32Float`]).
    Texture2dUnfilterable,
    /// Non-filtering sampler (pairs with [`BindingKind::Texture2dUnfilterable`]).
    NonFilteringSampler,
    /// 2D sampled depth texture (`texture_depth_2d`, e.g. shadow map).
    DepthTexture2d,
    /// Filtering sampler (`sampler`).
    Sampler,
    /// Depth comparison sampler (`sampler_comparison`, for hardware PCF shadow sampling).
    ComparisonSampler,
}

/// One entry in a [`BindGroupLayoutDesc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BindGroupLayoutEntry {
    /// WGSL `@binding(N)` slot index.
    pub binding: u32,
    /// Which shader stages read/write this binding.
    pub visibility: ShaderStages,
    /// Bound resource kind.
    pub kind: BindingKind,
    /// Optional native binding array length (requires `Tier3NativeModern` / `has_texture_binding_arrays`).
    pub array_count: Option<u32>,
}

/// Descriptor for creating a bind group layout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BindGroupLayoutDesc {
    /// Debug label.
    pub label: String,
    /// Binding layout entries.
    pub entries: Vec<BindGroupLayoutEntry>,
}

impl Default for BindGroupLayoutDesc {
    fn default() -> Self {
        Self {
            label: "engine_gpu_bind_group_layout".to_owned(),
            entries: Vec::new(),
        }
    }
}

/// Concrete resource bound to a `@binding(N)` slot in a [`BindGroupDesc`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindingResource {
    /// Entire buffer bound as uniform or storage.
    Buffer {
        /// Handle to the buffer.
        buffer: BufferHandle,
        /// Byte offset (`u64`).
        offset: u64,
        /// Optional byte size (`None` = to end of buffer).
        size: Option<u64>,
    },
    /// Single 2D texture view.
    Texture(TextureHandle),
    /// Array of 2D texture views (for `Tier3NativeModern` binding arrays).
    TextureArray(Vec<TextureHandle>),
    /// Single sampler.
    Sampler(SamplerHandle),
}

/// One concrete binding entry in a [`BindGroupDesc`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindGroupEntry {
    /// WGSL `@binding(N)` slot index.
    pub binding: u32,
    /// Concrete bound resource.
    pub resource: BindingResource,
}

/// Descriptor for creating a bind group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindGroupDesc {
    /// Debug label.
    pub label: String,
    /// Layout this bind group implements.
    pub layout: BindGroupLayoutHandle,
    /// Concrete resource bindings.
    pub entries: Vec<BindGroupEntry>,
}

/// Vertex attribute format.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VertexFormat {
    /// Two 32-bit floats (`vec2<f32>`).
    Float32x2,
    /// Three 32-bit floats (`vec3<f32>`).
    Float32x3,
    /// Four 32-bit floats (`vec4<f32>`).
    Float32x4,
    /// Four normalized unsigned bytes (`vec4<f32>` in WGSL, 4 bytes in vertex buffer).
    Unorm8x4,
    /// Single unsigned 32-bit integer (`u32`).
    Uint32,
    /// Single 32-bit float (`f32`).
    Float32,
    /// Four unsigned 32-bit integers (`vec4<u32>`).
    Uint32x4,
}

impl VertexFormat {
    /// Width of one attribute element in bytes.
    #[must_use]
    pub const fn byte_size(self) -> u64 {
        match self {
            Self::Float32 | Self::Uint32 | Self::Unorm8x4 => 4,
            Self::Float32x2 => 8,
            Self::Float32x3 => 12,
            Self::Float32x4 | Self::Uint32x4 => 16,
        }
    }

    pub(crate) fn to_wgpu(self) -> wgpu::VertexFormat {
        match self {
            Self::Float32x2 => wgpu::VertexFormat::Float32x2,
            Self::Float32x3 => wgpu::VertexFormat::Float32x3,
            Self::Float32x4 => wgpu::VertexFormat::Float32x4,
            Self::Unorm8x4 => wgpu::VertexFormat::Unorm8x4,
            Self::Uint32 => wgpu::VertexFormat::Uint32,
            Self::Float32 => wgpu::VertexFormat::Float32,
            Self::Uint32x4 => wgpu::VertexFormat::Uint32x4,
        }
    }
}

/// Per-vertex or per-instance step mode.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VertexStepMode {
    /// Advance once per vertex.
    #[default]
    Vertex,
    /// Advance once per instance.
    Instance,
}

impl VertexStepMode {
    pub(crate) fn to_wgpu(self) -> wgpu::VertexStepMode {
        match self {
            Self::Vertex => wgpu::VertexStepMode::Vertex,
            Self::Instance => wgpu::VertexStepMode::Instance,
        }
    }
}

/// One vertex attribute inside a [`VertexBufferLayout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VertexAttribute {
    /// Byte offset inside the vertex struct (`u64`).
    pub offset: u64,
    /// WGSL `@location(N)`.
    pub shader_location: u32,
    /// Attribute element format.
    pub format: VertexFormat,
}

/// Layout of one vertex buffer slot.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VertexBufferLayout {
    /// Stride between consecutive vertices/instances in bytes (`u64`).
    pub array_stride: u64,
    /// Vertex vs. instance stepping.
    pub step_mode: VertexStepMode,
    /// Attributes read from this buffer.
    pub attributes: Vec<VertexAttribute>,
}

/// Predefined blend modes (permutation-disciplined per lean graphics plan §7).
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlendMode {
    /// Opaque replacement (no blending).
    #[default]
    Opaque,
    /// Straight alpha blending (`src.a`, `1 - src.a`).
    AlphaBlend,
    /// Premultiplied alpha blending (`1`, `1 - src.a`).
    PremultipliedAlpha,
    /// Additive light/glow blending (`1`, `1`).
    Additive,
    /// Explicit per-channel blend factors and operations (e.g. `Max` shadow masks, additive
    /// light accumulation on both colour and alpha).
    Custom(BlendState),
}

/// Blend factor applied to the source or destination term.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlendFactor {
    /// `0`.
    Zero,
    /// `1`.
    One,
    /// Source colour.
    Src,
    /// `1 - source colour`.
    OneMinusSrc,
    /// Source alpha.
    SrcAlpha,
    /// `1 - source alpha`.
    OneMinusSrcAlpha,
    /// Destination colour.
    Dst,
    /// `1 - destination colour`.
    OneMinusDst,
    /// Destination alpha.
    DstAlpha,
    /// `1 - destination alpha`.
    OneMinusDstAlpha,
}

impl BlendFactor {
    fn to_wgpu(self) -> wgpu::BlendFactor {
        match self {
            Self::Zero => wgpu::BlendFactor::Zero,
            Self::One => wgpu::BlendFactor::One,
            Self::Src => wgpu::BlendFactor::Src,
            Self::OneMinusSrc => wgpu::BlendFactor::OneMinusSrc,
            Self::SrcAlpha => wgpu::BlendFactor::SrcAlpha,
            Self::OneMinusSrcAlpha => wgpu::BlendFactor::OneMinusSrcAlpha,
            Self::Dst => wgpu::BlendFactor::Dst,
            Self::OneMinusDst => wgpu::BlendFactor::OneMinusDst,
            Self::DstAlpha => wgpu::BlendFactor::DstAlpha,
            Self::OneMinusDstAlpha => wgpu::BlendFactor::OneMinusDstAlpha,
        }
    }
}

/// How the weighted source and destination terms combine.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlendOperation {
    /// `src + dst`.
    Add,
    /// `src - dst`.
    Subtract,
    /// `dst - src`.
    ReverseSubtract,
    /// `min(src, dst)` (factors must be `One`).
    Min,
    /// `max(src, dst)` (factors must be `One`).
    Max,
}

impl BlendOperation {
    fn to_wgpu(self) -> wgpu::BlendOperation {
        match self {
            Self::Add => wgpu::BlendOperation::Add,
            Self::Subtract => wgpu::BlendOperation::Subtract,
            Self::ReverseSubtract => wgpu::BlendOperation::ReverseSubtract,
            Self::Min => wgpu::BlendOperation::Min,
            Self::Max => wgpu::BlendOperation::Max,
        }
    }
}

/// One channel group's blend equation: `operation(src * src_factor, dst * dst_factor)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BlendComponent {
    /// Factor applied to the fragment output.
    pub src_factor: BlendFactor,
    /// Factor applied to the stored value.
    pub dst_factor: BlendFactor,
    /// How the two terms combine.
    pub operation: BlendOperation,
}

impl BlendComponent {
    /// `src * 1 + dst * 0` (replace).
    pub const REPLACE: Self = Self {
        src_factor: BlendFactor::One,
        dst_factor: BlendFactor::Zero,
        operation: BlendOperation::Add,
    };
    /// `src + dst`.
    pub const ADD: Self = Self {
        src_factor: BlendFactor::One,
        dst_factor: BlendFactor::One,
        operation: BlendOperation::Add,
    };
    /// `max(src, dst)`.
    pub const MAX: Self = Self {
        src_factor: BlendFactor::One,
        dst_factor: BlendFactor::One,
        operation: BlendOperation::Max,
    };
    /// Porter-Duff over for premultiplied values: `src + dst * (1 - src.a)`.
    pub const OVER: Self = Self {
        src_factor: BlendFactor::One,
        dst_factor: BlendFactor::OneMinusSrcAlpha,
        operation: BlendOperation::Add,
    };

    fn to_wgpu(self) -> wgpu::BlendComponent {
        wgpu::BlendComponent {
            src_factor: self.src_factor.to_wgpu(),
            dst_factor: self.dst_factor.to_wgpu(),
            operation: self.operation.to_wgpu(),
        }
    }

    fn is_valid(self) -> bool {
        !matches!(self.operation, BlendOperation::Min | BlendOperation::Max)
            || (self.src_factor == BlendFactor::One && self.dst_factor == BlendFactor::One)
    }
}

/// Explicit colour and alpha blend equations for [`BlendMode::Custom`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BlendState {
    /// RGB blend equation.
    pub color: BlendComponent,
    /// Alpha blend equation.
    pub alpha: BlendComponent,
}

impl BlendState {
    /// Whether `Min`/`Max` operations use `One` factors, as WebGPU requires.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.color.is_valid() && self.alpha.is_valid()
    }
}

impl BlendMode {
    pub(crate) fn to_wgpu(self) -> Option<wgpu::BlendState> {
        match self {
            Self::Opaque => None,
            Self::AlphaBlend => Some(wgpu::BlendState::ALPHA_BLENDING),
            Self::PremultipliedAlpha => Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            Self::Additive => Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent::OVER,
            }),
            Self::Custom(state) => Some(wgpu::BlendState {
                color: state.color.to_wgpu(),
                alpha: state.alpha.to_wgpu(),
            }),
        }
    }
}

/// Face culling mode.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CullMode {
    /// No face culling (2D sprites, double-sided cards).
    #[default]
    None,
    /// Cull back-facing triangles.
    Back,
    /// Cull front-facing triangles.
    Front,
}

impl CullMode {
    pub(crate) fn to_wgpu(self) -> Option<wgpu::Face> {
        match self {
            Self::None => None,
            Self::Back => Some(wgpu::Face::Back),
            Self::Front => Some(wgpu::Face::Front),
        }
    }
}

/// Depth/stencil comparison function.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CompareOp {
    /// Always pass.
    Always,
    /// Pass when incoming depth `<` stored depth.
    Less,
    /// Pass when incoming depth `<=` stored depth.
    #[default]
    LessEqual,
    /// Pass when incoming depth `>=` stored depth (reverse-Z).
    GreaterEqual,
    /// Never pass.
    Never,
    /// Pass when the incoming value equals the stored value (stencil masks).
    Equal,
    /// Pass when the incoming value differs from the stored value.
    NotEqual,
    /// Pass when incoming `>` stored.
    Greater,
}

impl CompareOp {
    pub(crate) fn to_wgpu(self) -> wgpu::CompareFunction {
        match self {
            Self::Always => wgpu::CompareFunction::Always,
            Self::Less => wgpu::CompareFunction::Less,
            Self::LessEqual => wgpu::CompareFunction::LessEqual,
            Self::GreaterEqual => wgpu::CompareFunction::GreaterEqual,
            Self::Never => wgpu::CompareFunction::Never,
            Self::Equal => wgpu::CompareFunction::Equal,
            Self::NotEqual => wgpu::CompareFunction::NotEqual,
            Self::Greater => wgpu::CompareFunction::Greater,
        }
    }
}

/// What a stencil test does to the stored stencil value.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StencilOperation {
    /// Keep the stored value.
    #[default]
    Keep,
    /// Set the stored value to `0`.
    Zero,
    /// Replace the stored value with the pass's stencil reference.
    Replace,
    /// Bitwise-invert the stored value.
    Invert,
    /// Increment, clamping at the maximum.
    IncrementClamp,
    /// Decrement, clamping at `0`.
    DecrementClamp,
    /// Increment, wrapping to `0`.
    IncrementWrap,
    /// Decrement, wrapping to the maximum.
    DecrementWrap,
}

impl StencilOperation {
    pub(crate) fn to_wgpu(self) -> wgpu::StencilOperation {
        match self {
            Self::Keep => wgpu::StencilOperation::Keep,
            Self::Zero => wgpu::StencilOperation::Zero,
            Self::Replace => wgpu::StencilOperation::Replace,
            Self::Invert => wgpu::StencilOperation::Invert,
            Self::IncrementClamp => wgpu::StencilOperation::IncrementClamp,
            Self::DecrementClamp => wgpu::StencilOperation::DecrementClamp,
            Self::IncrementWrap => wgpu::StencilOperation::IncrementWrap,
            Self::DecrementWrap => wgpu::StencilOperation::DecrementWrap,
        }
    }
}

/// Stencil test and operations for one primitive face.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StencilFaceState {
    /// Comparison between the reference and the stored value.
    pub compare: CompareOp,
    /// Operation when the stencil test fails.
    pub fail_op: StencilOperation,
    /// Operation when the stencil test passes but the depth test fails.
    pub depth_fail_op: StencilOperation,
    /// Operation when both tests pass.
    pub pass_op: StencilOperation,
}

impl StencilFaceState {
    /// Always passes and never changes the stored value.
    pub const IGNORE: Self = Self {
        compare: CompareOp::Always,
        fail_op: StencilOperation::Keep,
        depth_fail_op: StencilOperation::Keep,
        pass_op: StencilOperation::Keep,
    };

    fn to_wgpu(self) -> wgpu::StencilFaceState {
        wgpu::StencilFaceState {
            compare: self.compare.to_wgpu(),
            fail_op: self.fail_op.to_wgpu(),
            depth_fail_op: self.depth_fail_op.to_wgpu(),
            pass_op: self.pass_op.to_wgpu(),
        }
    }
}

impl Default for StencilFaceState {
    fn default() -> Self {
        Self::IGNORE
    }
}

/// Hardware stencil configuration for a render pipeline (all-zero masks = stencil unused).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StencilState {
    /// Front-face stencil behaviour.
    pub front: StencilFaceState,
    /// Back-face stencil behaviour.
    pub back: StencilFaceState,
    /// Bits of the stored value and the reference compared by the test.
    pub read_mask: u32,
    /// Bits of the stored value written by stencil operations.
    pub write_mask: u32,
}

impl StencilState {
    /// Whether this state reads or writes the stencil buffer at all.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.read_mask != 0
            || self.write_mask != 0
            || self.front != StencilFaceState::IGNORE
            || self.back != StencilFaceState::IGNORE
    }

    /// Stencil-only mask writer: always passes and writes the reference into `write_bits`.
    #[must_use]
    pub const fn write_reference(write_bits: u32) -> Self {
        let face = StencilFaceState {
            compare: CompareOp::Always,
            fail_op: StencilOperation::Keep,
            depth_fail_op: StencilOperation::Keep,
            pass_op: StencilOperation::Replace,
        };
        Self {
            front: face,
            back: face,
            read_mask: 0,
            write_mask: write_bits,
        }
    }

    /// Mask test: passes where `stored & read_bits == reference & read_bits`, never writes.
    #[must_use]
    pub const fn test_equal(read_bits: u32) -> Self {
        let face = StencilFaceState {
            compare: CompareOp::Equal,
            fail_op: StencilOperation::Keep,
            depth_fail_op: StencilOperation::Keep,
            pass_op: StencilOperation::Keep,
        };
        Self {
            front: face,
            back: face,
            read_mask: read_bits,
            write_mask: 0,
        }
    }

    pub(crate) fn to_wgpu(self) -> wgpu::StencilState {
        wgpu::StencilState {
            front: self.front.to_wgpu(),
            back: self.back.to_wgpu(),
            read_mask: self.read_mask,
            write_mask: self.write_mask,
        }
    }
}

/// Which colour channels a pipeline writes (fixed-width bitflags).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct ColorWriteMask(u8);

impl ColorWriteMask {
    const ALL_BITS: u8 = (1 << 4) - 1;

    /// No colour writes (stencil-only or depth-only passes).
    pub const NONE: Self = Self(0);
    /// Red channel.
    pub const RED: Self = Self(1);
    /// Green channel.
    pub const GREEN: Self = Self(2);
    /// Blue channel.
    pub const BLUE: Self = Self(4);
    /// Alpha channel.
    pub const ALPHA: Self = Self(8);
    /// All channels.
    pub const ALL: Self = Self(15);

    /// Raw bits.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Union of two masks.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self((self.0 | other.0) & 15)
    }

    pub(crate) fn to_wgpu(self) -> wgpu::ColorWrites {
        wgpu::ColorWrites::from_bits_truncate(u32::from(self.0))
    }
}

impl Default for ColorWriteMask {
    fn default() -> Self {
        Self::ALL
    }
}

impl<'de> Deserialize<'de> for ColorWriteMask {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = u8::deserialize(deserializer)?;
        let unknown = raw & !Self::ALL_BITS;
        if unknown != 0 {
            return Err(serde::de::Error::custom(format!(
                "unknown ColorWriteMask bits: 0x{unknown:x}"
            )));
        }
        Ok(Self(raw))
    }
}

/// Which triangle winding counts as front-facing.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FrontFace {
    /// Counter-clockwise triangles face the viewer (WebGPU default).
    #[default]
    Ccw,
    /// Clockwise triangles face the viewer (mirrored meshes, some imported content).
    Cw,
}

impl FrontFace {
    pub(crate) fn to_wgpu(self) -> wgpu::FrontFace {
        match self {
            Self::Ccw => wgpu::FrontFace::Ccw,
            Self::Cw => wgpu::FrontFace::Cw,
        }
    }
}

/// Extra pipeline settings applied on top of a [`RenderPipelineDesc`] by
/// [`crate::GpuDevice::create_render_pipeline_ext`] (kept separate so existing descriptor
/// literals keep compiling).
///
/// The default (stencil unused, all colour channels written, counter-clockwise front faces)
/// is exactly what [`crate::GpuDevice::create_render_pipeline`] builds.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RenderPipelineExt {
    /// Hardware stencil test and operations (requires a stencil depth format when enabled).
    pub stencil: StencilState,
    /// Colour channels written by every colour target.
    pub color_write_mask: ColorWriteMask,
    /// Front-face winding used by `CullMode` and `@builtin(front_facing)`.
    pub front_face: FrontFace,
}

/// Stencil load and store for a [`DepthAttachment`] on a stencil format.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StencilOps {
    /// Clear value or load the previous contents.
    pub load: LoadOp<u32>,
    /// Store or discard after the pass.
    pub store: StoreOp,
}

/// Hardware polygon depth bias applied during rasterization (commonly used for shadow maps).
///
/// Slope and clamp parameters are stored as fixed-point hundredths (`i16`) so [`DepthState`]
/// and [`RenderPipelineDesc`] remain deterministically `Eq + Hash` across all targets.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DepthBias {
    /// Constant depth bias in minimum resolvable depth units (default `0`).
    pub constant: i32,
    /// Slope-scaled bias in hundredths (`200` = `2.0`; default `0`).
    pub slope_scale_hundredths: i16,
    /// Maximum depth bias clamp in hundredths (`0` disables clamping; default `0`).
    pub clamp_hundredths: i16,
}

impl DepthBias {
    /// Recommended shadow-map bias (`constant = 2`, `slope_scale = 2.0`).
    #[must_use]
    pub const fn shadow_default() -> Self {
        Self {
            constant: 2,
            slope_scale_hundredths: 200,
            clamp_hundredths: 0,
        }
    }

    /// Converts slope-scale hundredths losslessly to `f32`.
    #[must_use]
    pub fn slope_scale(self) -> f32 {
        f32::from(self.slope_scale_hundredths) * 0.01
    }

    /// Converts clamp hundredths losslessly to `f32`.
    #[must_use]
    pub fn clamp(self) -> f32 {
        f32::from(self.clamp_hundredths) * 0.01
    }
}

/// Depth testing configuration for a render pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DepthState {
    /// Depth attachment texture format.
    pub format: TextureFormat,
    /// Whether passing fragments write new depth values.
    pub depth_write: bool,
    /// Depth test comparison function.
    pub depth_compare: CompareOp,
    /// Optional hardware depth bias (default all zeros).
    pub bias: DepthBias,
}

impl Default for DepthState {
    fn default() -> Self {
        Self {
            format: TextureFormat::Depth24Plus,
            depth_write: true,
            depth_compare: CompareOp::LessEqual,
            bias: DepthBias::default(),
        }
    }
}

/// Primitive topology for raster draws.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrimitiveTopology {
    /// Independent triangles (`3 * N` vertices).
    #[default]
    TriangleList,
    /// Connected triangle strip.
    TriangleStrip,
    /// Independent line segments.
    LineList,
}

impl PrimitiveTopology {
    pub(crate) fn to_wgpu(self) -> wgpu::PrimitiveTopology {
        match self {
            Self::TriangleList => wgpu::PrimitiveTopology::TriangleList,
            Self::TriangleStrip => wgpu::PrimitiveTopology::TriangleStrip,
            Self::LineList => wgpu::PrimitiveTopology::LineList,
        }
    }
}

/// Index buffer element format.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IndexFormat {
    /// 16-bit unsigned indices.
    #[default]
    Uint16,
    /// 32-bit unsigned indices.
    Uint32,
}

impl IndexFormat {
    pub(crate) fn to_wgpu(self) -> wgpu::IndexFormat {
        match self {
            Self::Uint16 => wgpu::IndexFormat::Uint16,
            Self::Uint32 => wgpu::IndexFormat::Uint32,
        }
    }
}

/// Color target description inside a [`RenderPipelineDesc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ColorTargetState {
    /// Output attachment texture format.
    pub format: TextureFormat,
    /// Blending rule.
    pub blend: BlendMode,
}

impl Default for ColorTargetState {
    fn default() -> Self {
        Self {
            format: TextureFormat::Rgba8Unorm,
            blend: BlendMode::Opaque,
        }
    }
}

/// Descriptor for creating a graphics render pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderPipelineDesc {
    /// Debug label.
    pub label: String,
    /// Shader module handle containing vertex (and optional fragment) entry points.
    pub shader: ShaderHandle,
    /// Vertex entry point name.
    pub vertex_entry: String,
    /// Optional fragment entry point name (`None` for depth-only shadow passes).
    pub fragment_entry: Option<String>,
    /// Bind group layouts in `@group(0..N)` order.
    pub bind_group_layouts: Vec<BindGroupLayoutHandle>,
    /// Vertex buffer layouts.
    pub vertex_buffers: Vec<VertexBufferLayout>,
    /// Color attachment targets (empty for depth-only passes).
    pub color_targets: Vec<ColorTargetState>,
    /// Optional depth test configuration.
    pub depth: Option<DepthState>,
    /// Primitive topology.
    pub topology: PrimitiveTopology,
    /// Face culling.
    pub cull_mode: CullMode,
    /// MSAA sample count (`1` for non-MSAA).
    pub sample_count: u32,
}

impl Default for RenderPipelineDesc {
    fn default() -> Self {
        Self {
            label: "engine_gpu_render_pipeline".to_owned(),
            shader: ShaderHandle::invalid(),
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            bind_group_layouts: Vec::new(),
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState::default()],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        }
    }
}

/// Descriptor for creating a compute pipeline (`Tier1WebGpuCore` or higher).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputePipelineDesc {
    /// Debug label.
    pub label: String,
    /// Shader module handle containing the compute entry point.
    pub shader: ShaderHandle,
    /// Compute entry point name.
    pub entry_point: String,
    /// Bind group layouts in `@group(0..N)` order.
    pub bind_group_layouts: Vec<BindGroupLayoutHandle>,
}

impl Default for ComputePipelineDesc {
    fn default() -> Self {
        Self {
            label: "engine_gpu_compute_pipeline".to_owned(),
            shader: ShaderHandle::invalid(),
            entry_point: "cs_main".to_owned(),
            bind_group_layouts: Vec::new(),
        }
    }
}

/// Load operation at the start of a render pass.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LoadOp<T> {
    /// Clear attachment to a fixed value.
    Clear(T),
    /// Preserve previous contents.
    Load,
}

impl<T> Default for LoadOp<T>
where
    T: Default,
{
    fn default() -> Self {
        Self::Clear(T::default())
    }
}

/// Store operation at the end of a render pass.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StoreOp {
    /// Write rendered contents back to memory.
    #[default]
    Store,
    /// Discard rendered contents (e.g. transient depth).
    Discard,
}

impl StoreOp {
    pub(crate) fn to_wgpu(self) -> wgpu::StoreOp {
        match self {
            Self::Store => wgpu::StoreOp::Store,
            Self::Discard => wgpu::StoreOp::Discard,
        }
    }
}

/// Target texture bound as a render pass color attachment.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorTarget {
    /// Offscreen texture managed by [`crate::GpuDevice`].
    Texture(TextureHandle),
    /// Currently acquired swapchain surface frame.
    Surface,
}

/// Color attachment specification for a render pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorAttachment {
    /// Color render target (single-sample or MSAA).
    pub target: ColorTarget,
    /// Optional single-sample resolve target when `target` is multisampled (`sample_count > 1`).
    pub resolve_target: Option<ColorTarget>,
    /// Load / clear behavior.
    pub load: LoadOp<ClearColor>,
    /// Store / discard behavior.
    pub store: StoreOp,
}

impl ColorAttachment {
    /// Clears an offscreen texture target and stores the result.
    #[must_use]
    pub const fn clear_texture(texture: TextureHandle, color: ClearColor) -> Self {
        Self {
            target: ColorTarget::Texture(texture),
            resolve_target: None,
            load: LoadOp::Clear(color),
            store: StoreOp::Store,
        }
    }

    /// Clears a multisampled (`sample_count > 1`) offscreen texture and resolves it into
    /// `resolve_texture` (`sample_count == 1`), discarding transient MSAA storage afterward.
    #[must_use]
    pub const fn clear_texture_msaa(
        msaa_texture: TextureHandle,
        resolve_texture: TextureHandle,
        color: ClearColor,
    ) -> Self {
        Self {
            target: ColorTarget::Texture(msaa_texture),
            resolve_target: Some(ColorTarget::Texture(resolve_texture)),
            load: LoadOp::Clear(color),
            store: StoreOp::Discard,
        }
    }

    /// Clears the acquired presentation surface and stores the result.
    #[must_use]
    pub const fn clear_surface(color: ClearColor) -> Self {
        Self {
            target: ColorTarget::Surface,
            resolve_target: None,
            load: LoadOp::Clear(color),
            store: StoreOp::Store,
        }
    }
}

/// GPU-side arguments layout for non-indexed `draw_indirect` (16 bytes, WebGPU spec §13.3).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct DrawIndirectArgs {
    /// Number of vertices to draw.
    pub vertex_count: u32,
    /// Number of instances to draw.
    pub instance_count: u32,
    /// First vertex index.
    pub first_vertex: u32,
    /// First instance index.
    pub first_instance: u32,
}

/// GPU-side arguments layout for `draw_indexed_indirect` (20 bytes, WebGPU spec §13.3).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct DrawIndexedIndirectArgs {
    /// Number of indices to draw.
    pub index_count: u32,
    /// Number of instances to draw.
    pub instance_count: u32,
    /// First index in the index buffer.
    pub first_index: u32,
    /// Signed value added to each index before fetching vertices.
    pub base_vertex: i32,
    /// First instance index.
    pub first_instance: u32,
}

/// GPU-side arguments layout for `dispatch_indirect` (12 bytes, WebGPU spec §13.3).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct DispatchIndirectArgs {
    /// Number of workgroups along X.
    pub x: u32,
    /// Number of workgroups along Y.
    pub y: u32,
    /// Number of workgroups along Z.
    pub z: u32,
}

const _: () = {
    assert!(std::mem::size_of::<DrawIndirectArgs>() == 16);
    assert!(std::mem::size_of::<DrawIndexedIndirectArgs>() == 20);
    assert!(std::mem::size_of::<DispatchIndirectArgs>() == 12);
};

/// Depth attachment specification for a render pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepthAttachment {
    /// Offscreen depth texture.
    pub texture: TextureHandle,
    /// Depth load / clear value (`1.0` for standard depth, `0.0` for reverse-Z).
    pub load: LoadOp<f32>,
    /// Store or discard after the pass.
    pub store: StoreOp,
    /// Stencil load/store for stencil formats (`None` loads and stores the stencil unchanged).
    pub stencil: Option<StencilOps>,
}

impl DepthAttachment {
    /// Clears depth to `clear_depth` and stores it.
    #[must_use]
    pub const fn clear(texture: TextureHandle, clear_depth: f32) -> Self {
        Self {
            texture,
            load: LoadOp::Clear(clear_depth),
            store: StoreOp::Store,
            stencil: None,
        }
    }

    /// Clears depth to `clear_depth` and stencil to `clear_stencil`, storing both
    /// (requires a stencil format such as [`TextureFormat::Depth24PlusStencil8`]).
    #[must_use]
    pub const fn clear_depth_stencil(
        texture: TextureHandle,
        clear_depth: f32,
        clear_stencil: u32,
    ) -> Self {
        Self {
            texture,
            load: LoadOp::Clear(clear_depth),
            store: StoreOp::Store,
            stencil: Some(StencilOps {
                load: LoadOp::Clear(clear_stencil),
                store: StoreOp::Store,
            }),
        }
    }
}

/// Descriptor for starting a render pass on a [`crate::FrameEncoder`].
#[derive(Debug, Clone, PartialEq)]
pub struct RenderPassDesc {
    /// Debug label.
    pub label: String,
    /// Color attachments rendered in this pass.
    pub color_attachments: Vec<ColorAttachment>,
    /// Optional depth attachment.
    pub depth_attachment: Option<DepthAttachment>,
}

impl Default for RenderPassDesc {
    fn default() -> Self {
        Self {
            label: "engine_gpu_render_pass".to_owned(),
            color_attachments: Vec::new(),
            depth_attachment: None,
        }
    }
}

/// Surface presentation settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SurfaceConfig {
    /// Width in physical pixels (clamped to `1..=max_texture_dimension_2d`).
    pub width: u32,
    /// Height in physical pixels (clamped to `1..=max_texture_dimension_2d`).
    pub height: u32,
    /// Enable vsync (`AutoVsync`) vs. uncapped (`AutoNoVsync`).
    pub vsync: bool,
    /// Prefer an `*Srgb` surface format when offered; `false` prefers linear `Unorm`.
    pub prefer_srgb: bool,
}

impl Default for SurfaceConfig {
    fn default() -> Self {
        Self {
            width: 320,
            height: 180,
            vsync: true,
            prefer_srgb: false,
        }
    }
}

/// Checked `u64` byte-range check for buffer uploads and copies (pointer-width clean).
pub fn checked_buffer_range(
    label: &str,
    offset: u64,
    len_bytes: u64,
    buffer_size: u64,
) -> Result<(), GpuError> {
    let end = offset
        .checked_add(len_bytes)
        .ok_or(GpuError::ArithmeticOverflow {
            context: "checked_buffer_range",
        })?;
    if end > buffer_size {
        return Err(GpuError::SizeOutOfBounds {
            label: label.to_owned(),
            requested: end,
            limit: buffer_size,
        });
    }
    Ok(())
}

/// Checked `u64` texture upload layout calculation (pointer-width clean, no 32-bit overflow).
pub fn checked_texture_byte_size(
    label: &str,
    width: u32,
    height: u32,
    bytes_per_texel: u32,
) -> Result<(u32, u64), GpuError> {
    if width == 0 || height == 0 {
        return Err(GpuError::InvalidDescriptor {
            field: "texture.dimensions",
            detail: format!("texture `{label}` dimensions must be non-zero, got {width}x{height}"),
        });
    }
    if bytes_per_texel == 0 {
        return Err(GpuError::InvalidDescriptor {
            field: "texture.bytes_per_texel",
            detail: format!("texture `{label}` bytes_per_texel must be non-zero"),
        });
    }
    let bytes_per_row = width
        .checked_mul(bytes_per_texel)
        .ok_or(GpuError::ArithmeticOverflow {
            context: "checked_texture_byte_size::bytes_per_row",
        })?;
    let total_bytes = u64::from(bytes_per_row)
        .checked_mul(u64::from(height))
        .ok_or(GpuError::ArithmeticOverflow {
            context: "checked_texture_byte_size::total_bytes",
        })?;
    Ok((bytes_per_row, total_bytes))
}

/// Checked `u64` padded readback buffer size (`COPY_BYTES_PER_ROW_ALIGNMENT = 256`).
pub fn checked_readback_layout(
    width: u32,
    height: u32,
    bytes_per_texel: u32,
) -> Result<(u32, u32, u64), GpuError> {
    if width == 0 || height == 0 {
        return Err(GpuError::InvalidDescriptor {
            field: "texture.dimensions",
            detail: format!("readback dimensions must be non-zero, got {width}x{height}"),
        });
    }
    if bytes_per_texel == 0 {
        return Err(GpuError::InvalidDescriptor {
            field: "texture.bytes_per_texel",
            detail: "readback bytes_per_texel must be non-zero".to_owned(),
        });
    }
    let unpadded = width
        .checked_mul(bytes_per_texel)
        .ok_or(GpuError::ArithmeticOverflow {
            context: "checked_readback_layout::unpadded",
        })?;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded =
        unpadded
            .div_ceil(align)
            .checked_mul(align)
            .ok_or(GpuError::ArithmeticOverflow {
                context: "checked_readback_layout::padded",
            })?;
    let total_bytes =
        u64::from(padded)
            .checked_mul(u64::from(height))
            .ok_or(GpuError::ArithmeticOverflow {
                context: "checked_readback_layout::total_bytes",
            })?;
    Ok((unpadded, padded, total_bytes))
}

/// Computes the full 2D mip-chain level count for a texture of size `width x height` (`>= 1`).
#[must_use]
pub const fn mip_level_count_2d(width: u32, height: u32) -> u32 {
    let max_dim = if width > height { width } else { height };
    if max_dim == 0 {
        1
    } else {
        32 - max_dim.leading_zeros()
    }
}

/// Computes the `(width, height)` pixel dimensions at `mip_level` (`>= 1 x 1`).
#[must_use]
pub const fn mip_extent_2d(width: u32, height: u32, mip_level: u32) -> (u32, u32) {
    if mip_level >= 32 {
        return (1, 1);
    }
    let mw = width >> mip_level;
    let mh = height >> mip_level;
    (if mw == 0 { 1 } else { mw }, if mh == 0 { 1 } else { mh })
}

/// Filtering policy for CPU mip-chain generation via [`generate_rgba8_mip_chain`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MipFilterMode {
    /// Gamma-correct linear-space box filter for sRGB albedo/color textures.
    SrgbColor,
    /// Straight linear box filter for linear data maps (ORM, roughness, occlusion, metallic).
    LinearData,
    /// Tangent-space normal-map box filter with unit-vector renormalization per mip level.
    TangentNormal,
}

fn srgb_u8_to_lin(v: u8) -> f32 {
    let s = f32::from(v) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn lin_to_srgb_u8(l: f32) -> u8 {
    let x = l.clamp(0.0, 1.0);
    let s = if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    // Clamped to `[0.0, 255.5]` above, so truncation to `u8` (`0..=255`) is lossless in range.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let out = (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    out
}

fn unit_to_u8(v: f32) -> u8 {
    // Clamped to `[0.0, 255.5]` above, so truncation to `u8` (`0..=255`) is lossless in range.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let out = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    out
}

struct SrgbMipLuts {
    srgb_to_lin: [f32; 256],
    lin_to_srgb: Vec<u8>,
}

fn srgb_mip_luts() -> &'static SrgbMipLuts {
    static LUTS: std::sync::OnceLock<SrgbMipLuts> = std::sync::OnceLock::new();
    LUTS.get_or_init(|| {
        let mut srgb_to_lin = [0.0f32; 256];
        for (b, slot) in srgb_to_lin.iter_mut().enumerate() {
            let b_u8 = u8::try_from(b).unwrap_or(255);
            *slot = srgb_u8_to_lin(b_u8);
        }
        let mut lin_to_srgb = vec![0u8; 16_385];
        for (i, slot) in lin_to_srgb.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let lin = (i as f32) / 16_384.0;
            *slot = lin_to_srgb_u8(lin);
        }
        SrgbMipLuts {
            srgb_to_lin,
            lin_to_srgb,
        }
    })
}

#[inline]
fn encode_linear_to_srgb_u8_lut(luts: &SrgbMipLuts, lin: f32) -> u8 {
    let clamped = if lin.is_finite() {
        lin.clamp(0.0, 1.0)
    } else {
        0.0
    };
    // Clamped to `[0.0, 16_384.5]`, so truncation to `usize` (`0..=16_384`) is lossless in range.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let idx = (clamped * 16_384.0 + 0.5) as usize;
    luts.lin_to_srgb[idx.min(16_384)]
}

/// Explicit policy cap on 2D texture dimensions accepted by [`generate_rgba8_mip_chain`] (`16,384` px).
pub const MAX_MIP_CHAIN_DIM_2D: u32 = 16_384;

/// Generates a complete deterministic RGBA8 mipmap chain starting with `(width, height, mip0)`
/// down to `1 x 1` using `filter`.
///
/// - [`MipFilterMode::SrgbColor`] uses alpha-weighted linear-light sRGB averaging (matching
///   `engine_render::mesh3d::build_cpu_mipmap_chain` cutout fringe immunity: transparent `[0, 0, 0, 0]` neighbors never darken
///   opaque cutout texels, while all-zero-alpha footprints fall back to unweighted linear mean).
/// - Non-power-of-two / odd dimensions use proportional `u64` box footprints so trailing odd
///   rows and columns are never dropped.
///
/// Returns `Vec<(mip_w, mip_h, rgba8_bytes)>` indexed by mip level `0..mip_level_count_2d(w, h)`.
/// Returns an empty `Vec` if dimensions are `0`, exceed [`MAX_MIP_CHAIN_DIM_2D`], or `mip0.len()`
/// does not equal `width * height * 4` (checked in `u64` with no 32-bit `usize` wrap/zero bypass).
#[must_use]
pub fn generate_rgba8_mip_chain(
    width: u32,
    height: u32,
    mip0: &[u8],
    filter: MipFilterMode,
) -> Vec<(u32, u32, Vec<u8>)> {
    if width == 0 || height == 0 || width > MAX_MIP_CHAIN_DIM_2D || height > MAX_MIP_CHAIN_DIM_2D {
        return Vec::new();
    }
    let Some(expected_u64) = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(4))
    else {
        return Vec::new();
    };
    let Ok(expected) = usize::try_from(expected_u64) else {
        return Vec::new();
    };
    if mip0.len() != expected {
        return Vec::new();
    }
    let levels = mip_level_count_2d(width, height);
    let mut chain = Vec::with_capacity(usize::try_from(levels).unwrap_or(1));
    chain.push((width, height, mip0.to_vec()));

    let srgb_luts = matches!(filter, MipFilterMode::SrgbColor).then(srgb_mip_luts);

    let mut cur_w = width;
    let mut cur_h = height;
    for _ in 1..levels {
        let next_w = (cur_w / 2).max(1);
        let next_h = (cur_h / 2).max(1);
        let prev = &chain.last().expect("mip0 present").2;
        let next_bytes = usize::try_from(u64::from(next_w) * u64::from(next_h) * 4).unwrap_or(0);
        let mut next = vec![0u8; next_bytes];

        if cur_w == next_w * 2 && cur_h == next_h * 2 {
            let src_row_bytes = usize::try_from(u64::from(cur_w) * 4).unwrap_or(0);
            let dst_row_bytes = usize::try_from(u64::from(next_w) * 4).unwrap_or(0);
            let dst_h_usize = usize::try_from(next_h).unwrap_or(0);
            let dst_w_usize = usize::try_from(next_w).unwrap_or(0);
            for dy in 0..dst_h_usize {
                let r0 = &prev[(dy * 2) * src_row_bytes..(dy * 2 + 1) * src_row_bytes];
                let r1 = &prev[(dy * 2 + 1) * src_row_bytes..(dy * 2 + 2) * src_row_bytes];
                let out_row = &mut next[dy * dst_row_bytes..(dy + 1) * dst_row_bytes];
                for dx in 0..dst_w_usize {
                    let s_off = dx * 8;
                    let d_off = dx * 4;
                    let p00 = [r0[s_off], r0[s_off + 1], r0[s_off + 2], r0[s_off + 3]];
                    let p10 = [r0[s_off + 4], r0[s_off + 5], r0[s_off + 6], r0[s_off + 7]];
                    let p01 = [r1[s_off], r1[s_off + 1], r1[s_off + 2], r1[s_off + 3]];
                    let p11 = [r1[s_off + 4], r1[s_off + 5], r1[s_off + 6], r1[s_off + 7]];
                    let out_px = match filter {
                        MipFilterMode::SrgbColor => {
                            let luts = srgb_luts.expect("sRGB LUTs initialized");
                            let s2l = &luts.srgb_to_lin;
                            let a00 = u32::from(p00[3]);
                            let a10 = u32::from(p10[3]);
                            let a01 = u32::from(p01[3]);
                            let a11 = u32::from(p11[3]);
                            let sum_a = a00 + a10 + a01 + a11;
                            let (lr, lg, lb) = if sum_a == 1020 || sum_a == 0 {
                                (
                                    0.25 * (s2l[usize::from(p00[0])]
                                        + s2l[usize::from(p10[0])]
                                        + s2l[usize::from(p01[0])]
                                        + s2l[usize::from(p11[0])]),
                                    0.25 * (s2l[usize::from(p00[1])]
                                        + s2l[usize::from(p10[1])]
                                        + s2l[usize::from(p01[1])]
                                        + s2l[usize::from(p11[1])]),
                                    0.25 * (s2l[usize::from(p00[2])]
                                        + s2l[usize::from(p10[2])]
                                        + s2l[usize::from(p01[2])]
                                        + s2l[usize::from(p11[2])]),
                                )
                            } else {
                                #[allow(clippy::cast_precision_loss)]
                                let (w00, w10, w01, w11, inv_a) = (
                                    a00 as f32,
                                    a10 as f32,
                                    a01 as f32,
                                    a11 as f32,
                                    1.0 / (sum_a as f32),
                                );
                                (
                                    (s2l[usize::from(p00[0])] * w00
                                        + s2l[usize::from(p10[0])] * w10
                                        + s2l[usize::from(p01[0])] * w01
                                        + s2l[usize::from(p11[0])] * w11)
                                        * inv_a,
                                    (s2l[usize::from(p00[1])] * w00
                                        + s2l[usize::from(p10[1])] * w10
                                        + s2l[usize::from(p01[1])] * w01
                                        + s2l[usize::from(p11[1])] * w11)
                                        * inv_a,
                                    (s2l[usize::from(p00[2])] * w00
                                        + s2l[usize::from(p10[2])] * w10
                                        + s2l[usize::from(p01[2])] * w01
                                        + s2l[usize::from(p11[2])] * w11)
                                        * inv_a,
                                )
                            };
                            [
                                encode_linear_to_srgb_u8_lut(luts, lr),
                                encode_linear_to_srgb_u8_lut(luts, lg),
                                encode_linear_to_srgb_u8_lut(luts, lb),
                                u8::try_from((sum_a + 2) / 4).unwrap_or(255),
                            ]
                        }
                        MipFilterMode::LinearData => {
                            let avg = |c: usize| -> u8 {
                                let sum = u16::from(p00[c])
                                    + u16::from(p10[c])
                                    + u16::from(p01[c])
                                    + u16::from(p11[c])
                                    + 2;
                                u8::try_from(sum / 4).unwrap_or(255)
                            };
                            [avg(0), avg(1), avg(2), avg(3)]
                        }
                        MipFilterMode::TangentNormal => {
                            let mut nx = 0.0_f32;
                            let mut ny = 0.0_f32;
                            let mut nz = 0.0_f32;
                            for p in [p00, p10, p01, p11] {
                                nx += (f32::from(p[0]) / 255.0) * 2.0 - 1.0;
                                ny += (f32::from(p[1]) / 255.0) * 2.0 - 1.0;
                                nz += (f32::from(p[2]) / 255.0) * 2.0 - 1.0;
                            }
                            let len = (nx * nx + ny * ny + nz * nz).sqrt();
                            let (ux, uy, uz) = if len > 1e-5 {
                                (nx / len, ny / len, nz / len)
                            } else {
                                (0.0, 0.0, 1.0)
                            };
                            [
                                unit_to_u8(ux * 0.5 + 0.5),
                                unit_to_u8(uy * 0.5 + 0.5),
                                unit_to_u8(uz * 0.5 + 0.5),
                                255,
                            ]
                        }
                    };
                    out_row[d_off..d_off + 4].copy_from_slice(&out_px);
                }
            }
        } else {
            let sw = u64::from(cur_w);
            let sh = u64::from(cur_h);
            let dw = u64::from(next_w);
            let dh = u64::from(next_h);
            for y in 0..next_h {
                let y_start = u32::try_from((u64::from(y) * sh) / dh).unwrap_or(0);
                let y_end = u32::try_from(((u64::from(y) + 1) * sh) / dh)
                    .unwrap_or(cur_h)
                    .max(y_start + 1)
                    .min(cur_h);
                for x in 0..next_w {
                    let x_start = u32::try_from((u64::from(x) * sw) / dw).unwrap_or(0);
                    let x_end = u32::try_from(((u64::from(x) + 1) * sw) / dw)
                        .unwrap_or(cur_w)
                        .max(x_start + 1)
                        .min(cur_w);
                    let count = u64::from(x_end - x_start) * u64::from(y_end - y_start);
                    let out_px = match filter {
                        MipFilterMode::SrgbColor => {
                            let luts = srgb_luts.expect("sRGB LUTs initialized");
                            let s2l = &luts.srgb_to_lin;
                            let mut sum_wr = 0.0_f64;
                            let mut sum_wg = 0.0_f64;
                            let mut sum_wb = 0.0_f64;
                            let mut sum_ur = 0.0_f64;
                            let mut sum_ug = 0.0_f64;
                            let mut sum_ub = 0.0_f64;
                            let mut sum_a = 0_u64;
                            for sy in y_start..y_end {
                                for sx in x_start..x_end {
                                    let i =
                                        usize::try_from((u64::from(sy) * sw + u64::from(sx)) * 4)
                                            .unwrap_or(0);
                                    let lr = f64::from(s2l[usize::from(prev[i])]);
                                    let lg = f64::from(s2l[usize::from(prev[i + 1])]);
                                    let lb = f64::from(s2l[usize::from(prev[i + 2])]);
                                    let a = u64::from(prev[i + 3]);
                                    #[allow(clippy::cast_precision_loss)]
                                    let af = a as f64;
                                    sum_wr += lr * af;
                                    sum_wg += lg * af;
                                    sum_wb += lb * af;
                                    sum_ur += lr;
                                    sum_ug += lg;
                                    sum_ub += lb;
                                    sum_a += a;
                                }
                            }
                            let (mr, mg, mb) = if sum_a > 0 {
                                #[allow(clippy::cast_precision_loss)]
                                let inv_a = 1.0 / (sum_a as f64);
                                (sum_wr * inv_a, sum_wg * inv_a, sum_wb * inv_a)
                            } else {
                                #[allow(clippy::cast_precision_loss)]
                                let inv_c = 1.0 / (count.max(1) as f64);
                                (sum_ur * inv_c, sum_ug * inv_c, sum_ub * inv_c)
                            };
                            #[allow(clippy::cast_possible_truncation)]
                            let (mrf, mgf, mbf) = (mr as f32, mg as f32, mb as f32);
                            let out_a =
                                u8::try_from((sum_a + count / 2) / count.max(1)).unwrap_or(255);
                            [
                                encode_linear_to_srgb_u8_lut(luts, mrf),
                                encode_linear_to_srgb_u8_lut(luts, mgf),
                                encode_linear_to_srgb_u8_lut(luts, mbf),
                                out_a,
                            ]
                        }
                        MipFilterMode::LinearData => {
                            let mut sums = [0_u64; 4];
                            for sy in y_start..y_end {
                                for sx in x_start..x_end {
                                    let i =
                                        usize::try_from((u64::from(sy) * sw + u64::from(sx)) * 4)
                                            .unwrap_or(0);
                                    for c in 0..4 {
                                        sums[c] += u64::from(prev[i + c]);
                                    }
                                }
                            }
                            let half = count / 2;
                            let denom = count.max(1);
                            [
                                u8::try_from((sums[0] + half) / denom).unwrap_or(255),
                                u8::try_from((sums[1] + half) / denom).unwrap_or(255),
                                u8::try_from((sums[2] + half) / denom).unwrap_or(255),
                                u8::try_from((sums[3] + half) / denom).unwrap_or(255),
                            ]
                        }
                        MipFilterMode::TangentNormal => {
                            let mut nx = 0.0_f64;
                            let mut ny = 0.0_f64;
                            let mut nz = 0.0_f64;
                            for sy in y_start..y_end {
                                for sx in x_start..x_end {
                                    let i =
                                        usize::try_from((u64::from(sy) * sw + u64::from(sx)) * 4)
                                            .unwrap_or(0);
                                    nx += (f64::from(prev[i]) / 255.0) * 2.0 - 1.0;
                                    ny += (f64::from(prev[i + 1]) / 255.0) * 2.0 - 1.0;
                                    nz += (f64::from(prev[i + 2]) / 255.0) * 2.0 - 1.0;
                                }
                            }
                            let len = (nx * nx + ny * ny + nz * nz).sqrt();
                            let (ux, uy, uz) = if len > 1e-5 {
                                #[allow(clippy::cast_possible_truncation)]
                                let u = ((nx / len) as f32, (ny / len) as f32, (nz / len) as f32);
                                u
                            } else {
                                (0.0, 0.0, 1.0)
                            };
                            [
                                unit_to_u8(ux * 0.5 + 0.5),
                                unit_to_u8(uy * 0.5 + 0.5),
                                unit_to_u8(uz * 0.5 + 0.5),
                                255,
                            ]
                        }
                    };
                    let dst =
                        usize::try_from((u64::from(y) * u64::from(next_w) + u64::from(x)) * 4)
                            .unwrap_or(0);
                    next[dst..dst + 4].copy_from_slice(&out_px);
                }
            }
        }
        chain.push((next_w, next_h, next));
        cur_w = next_w;
        cur_h = next_h;
    }
    chain
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_u64_buffer_offsets_beyond_4gib_validate_without_allocating() {
        let five_gib = 5u64 * 1024 * 1024 * 1024;
        let offset = (1u64 << 32) + 64;
        assert!(checked_buffer_range("large_buf", offset, 1024, five_gib).is_ok());

        let err = checked_buffer_range("large_buf", offset, 1024, 1u64 << 32).unwrap_err();
        assert_eq!(
            err,
            GpuError::SizeOutOfBounds {
                label: "large_buf".to_owned(),
                requested: offset + 1024,
                limit: 1u64 << 32,
            }
        );

        let overflow =
            checked_buffer_range("overflow_buf", u64::MAX - 8, 16, u64::MAX).unwrap_err();
        assert_eq!(
            overflow,
            GpuError::ArithmeticOverflow {
                context: "checked_buffer_range"
            }
        );
    }

    #[test]
    fn readback_layout_computes_u64_size_safely_for_large_dimensions() {
        // 65536 x 65536 x 4 = 16 GiB (> u32::MAX), computed accurately in u64 without overflow.
        let (unpadded, padded, total) = checked_readback_layout(65_536, 65_536, 4).unwrap();
        assert_eq!(unpadded, 262_144);
        assert_eq!(padded, 262_144);
        assert_eq!(total, 16u64 * 1024 * 1024 * 1024);

        // Non-multiple of 256 rounds up cleanly.
        let (u, p, t) = checked_readback_layout(10, 4, 4).unwrap();
        assert_eq!(u, 40);
        assert_eq!(p, 256);
        assert_eq!(t, 1024);
    }

    #[test]
    fn zero_dimension_texture_is_rejected() {
        let err = checked_texture_byte_size("empty", 0, 16, 4).unwrap_err();
        assert!(matches!(err, GpuError::InvalidDescriptor { .. }));
    }

    #[test]
    fn mip_chain_generation_handles_srgb_linear_and_renormalized_normals() {
        assert_eq!(mip_level_count_2d(64, 64), 7);
        assert_eq!(mip_extent_2d(64, 32, 2), (16, 8));
        assert_eq!(mip_extent_2d(64, 32, 6), (1, 1));

        // 4x4 flat normal map -> 3 mip levels (4x4, 2x2, 1x1), all renormalized to (128,128,255,255)
        let mut flat_n = Vec::with_capacity(4 * 4 * 4);
        for _ in 0..16 {
            flat_n.extend_from_slice(&[128, 128, 255, 255]);
        }
        let n_chain = generate_rgba8_mip_chain(4, 4, &flat_n, MipFilterMode::TangentNormal);
        assert_eq!(n_chain.len(), 3);
        assert_eq!((n_chain[2].0, n_chain[2].1), (1, 1));
        assert_eq!(n_chain[2].2, vec![128, 128, 255, 255]);

        // 2x2 black + white sRGB checker averages in linear light (~0.5 linear -> ~188 sRGB, NOT 128!)
        let checker = [
            0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 255,
        ];
        let srgb_chain = generate_rgba8_mip_chain(2, 2, &checker, MipFilterMode::SrgbColor);
        assert_eq!(srgb_chain.len(), 2);
        assert!(
            srgb_chain[1].2[0] > 180 && srgb_chain[1].2[0] < 195,
            "sRGB linear-space mip average of black+white should be ~188, got {}",
            srgb_chain[1].2[0]
        );
    }

    #[test]
    fn front_face_and_sampler_address_w_defaults_and_serde_round_trip() {
        let ext = RenderPipelineExt::default();
        assert_eq!(ext.front_face, FrontFace::Ccw);
        assert_eq!(ext.color_write_mask, ColorWriteMask::ALL);
        assert!(!ext.stencil.is_enabled());

        // Legacy serialized SamplerDesc without address_w defaults to ClampToEdge.
        let legacy = r#"{
            "label": "s",
            "min_filter": "Linear",
            "mag_filter": "Linear",
            "mipmap_filter": "Nearest",
            "address_u": "Repeat",
            "address_v": "Repeat",
            "compare": null
        }"#;
        let parsed: SamplerDesc = serde_json::from_str(legacy).unwrap();
        assert_eq!(parsed.address_w, AddressMode::ClampToEdge);

        let repeat_3d = SamplerDesc {
            address_u: AddressMode::Repeat,
            address_v: AddressMode::Repeat,
            address_w: AddressMode::Repeat,
            ..SamplerDesc::default()
        };
        let json = serde_json::to_string(&repeat_3d).unwrap();
        let round_trip: SamplerDesc = serde_json::from_str(&json).unwrap();
        assert_eq!(round_trip, repeat_3d);
    }
}
