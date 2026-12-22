//! Pixel-art and native `Opaque3d` passes, stabilized 1/2-cascade
//! `Depth24Plus` + `sampler_comparison` directional shadow prepass (`M4`), frustum culling, and
//! WebGL2-safe instanced batching (`ADR-0010` §§4.1–4.3).

mod limits;
mod order;
pub use order::Mesh3dInputError;
mod native;
mod screen;

use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use engine_assets::AssetServer;
use engine_core::{Color, RenderOrderKey3d, Resources};
use engine_mesh::{
    AlphaMode3d, BoundingSphere3d, Camera3d, Frustum3d, HeightFogSettings3d,
    MAX_DIRECTIONAL_SHADOW_CASCADES, MeshInstanceGpu, SkyDomeSettings3d, SkyMode3d, Vertex3d,
    compute_base_fog_inscatter_linear, compute_stabilized_directional_cascades_with_limit,
};
use glam::{Mat4, UVec2, Vec3};
use wgpu::util::DeviceExt;

use super::extract::{
    ExtractedLocalLightKind3d, ExtractedScene3d, MAX_DIR_LIGHTS_3D, MAX_LOCAL_LIGHTS_3D,
};
use super::gpu_cache::Mesh3dGpuCache;
use crate::gpu::GpuContext;
use crate::scene_target::SceneTarget;

pub use limits::Mesh3dLimitError;
pub use native::NativeTargetError;

// Orthographic volume determines the magnitude of the determinant. Even
// a well-conditioned 20 km view can be below 1e-12. Retain the usual f32
// path for ordinary lenses and handle small or overflowing products in f64.
fn inverse_view_projection(matrix: Mat4) -> Option<Mat4> {
    let det = matrix.determinant();
    if det.is_finite() && det.abs() > 1e-12 {
        let inverse = matrix.inverse();
        if inverse.is_finite() {
            return Some(inverse);
        }
    }
    let wide = matrix.as_dmat4();
    let det = wide.determinant();
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    let inverse = wide.inverse().as_mat4();
    inverse.is_finite().then_some(inverse)
}

/// Uniform layouts are fixed Pod records, all below the WebGL2 uniform limit.
/// The alignment and exact byte sizes are asserted by the shader ABI tests.
fn uniform_bytes<T: Pod>() -> u64 {
    u64::try_from(std::mem::size_of::<T>()).expect("fixed shader uniform fits the GPU byte domain")
}
pub(crate) use native::Plan as NativePlan;
pub(crate) const NATIVE_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth24Plus;

// Pixel art shares the sprite depth/stencil attachment. Native colour and
// depth are isolated and discard depth, even at one sample.
#[derive(Clone, Copy)]
enum WorldTarget {
    Pixel,
    Native,
    Native4,
}
impl WorldTarget {
    fn from_stats(stats: &Mesh3dFrameStats) -> Self {
        if stats.native_size == UVec2::ZERO {
            Self::Pixel
        } else if stats.msaa_samples == 4 {
            Self::Native4
        } else {
            Self::Native
        }
    }

    fn slot(self) -> usize {
        match self {
            Self::Pixel => 0,
            Self::Native => 1,
            Self::Native4 => 2,
        }
    }

    fn samples(self) -> u32 {
        if matches!(self, Self::Native4) { 4 } else { 1 }
    }

    fn depth(self) -> wgpu::TextureFormat {
        match self {
            Self::Pixel => SceneTarget::DEPTH_FORMAT,
            Self::Native | Self::Native4 => NATIVE_DEPTH_FORMAT,
        }
    }
}

/// WGSL source of the 3D surface, stabilized `3×3` PCF shadow-receiver, & analytical height-fog shader (`mesh3d.wgsl`).
pub const MESH3D_WGSL: &str = include_str!("../shaders/mesh3d.wgsl");

/// WGSL source of the Milestone `M4` directional shadow depth-prepass shader (`shadow3d.wgsl`).
pub const SHADOW3D_WGSL: &str = include_str!("shadow3d.wgsl");

/// WGSL source of the Milestone `M6` procedural Rayleigh/Mie sky-dome & starfield shader (`sky3d.wgsl`).
pub const SKY3D_WGSL: &str = include_str!("sky3d.wgsl");

/// Tone-mapping operator applied to `ShadingModel3d::Pbr` linear radiance before `sRGB` encode.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Tonemap3d {
    /// Clamped linear -> sRGB without highlight compression.
    None = 0,
    /// Khronos PBR Neutral highlight compression (preserves hue/saturation up to `0.76` linear).
    #[default]
    PbrNeutral = 1,
    /// Fitted ACES filmic curve.
    AcesFitted = 2,
}

/// Per-frame 3D counters stored in `RenderResources` when `mesh3d` is enabled.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Mesh3dFrameStats {
    /// Failed instance or draw preflight. No part of this frame was drawn.
    pub limit_error: Option<Mesh3dLimitError>,
    /// Missing authored mesh, material, texture or other unreproducible input.
    pub input_error: Option<Mesh3dInputError>,
    /// Authored/eligible counts with the camera identity before view culling.
    pub report: super::extract::ExtractionReport3d,
    /// Number of render entities rejected by the authored ordering audit.
    pub render_order_rejected: u32,
    /// Eligible directionals beyond the stable four-light limit.
    pub capped_directional_lights: u32,
    /// Authored scene ID of an actual shadow caster, never an ECS handle.
    pub shadow_caster_id: Option<u64>,
    /// A selected caster's cascades could not be planned for this view.
    pub shadow_unplannable: bool,
    /// Whether a pixel-art or native 3D camera owns the frame.
    pub active: bool,
    /// Physical 3D colour/depth dimensions before any resampling. Zero outside Route B.
    pub native_size: UVec2,
    /// Actual main colour and depth sample count (1 or 4). Zero when inactive.
    pub msaa_samples: u32,
    /// The native attachment set was allocated or replaced this frame.
    pub native_targets_rebuilt: bool,
    /// A scaled 3D intermediate is resampled into the output-sized post target.
    pub native_resampled: bool,
    /// Requested render scale for a native camera. The actual dimensions are in native_size.
    pub requested_scale: f32,
    /// Requested sample count before device negotiation.
    pub requested_samples: u32,
    /// Four-sample capabilities of the active renderer for native 3D.
    pub msaa4_support: crate::Msaa4Support,
    /// Stable reason the native camera used a single sample, when requested 4× was unavailable.
    pub msaa_fallback: Option<&'static str>,
    /// Additional native draws for the camera background or resolution conversion.
    pub native_aux_draws: u32,
    /// Submesh instances drawn in the main colour pass after frustum culling.
    pub drawn_submeshes: u32,
    /// Submesh instances culled by [`Frustum3d`] in the main colour pass.
    pub culled_submeshes: u32,
    /// Indexed instanced draw calls recorded in the main colour pass.
    pub draw_calls: u32,
    /// Directional lights packed into `LightRig3dUniform`.
    pub directional_lights: u32,
    /// Local (`PointLight2d` + `SpotLight`) lights packed into `LightRig3dUniform` after
    /// [`Frustum3d`] sphere culling and [`MAX_LOCAL_LIGHTS_3D`] (`32`) nearest-camera capping.
    pub local_lights: u32,
    /// Local (`PointLight2d` + `SpotLight`) lights culled outside [`Frustum3d`] (`BoundingSphere3d`).
    pub culled_local_lights: u32,
    /// In-frustum local (`PointLight2d` + `SpotLight`) lights dropped beyond [`MAX_LOCAL_LIGHTS_3D`] (`32`).
    pub capped_local_lights: u32,
    /// Active directional shadow cascade views rendered in the `Depth24Plus` shadow prepass (`0`, `1`, or `2`).
    pub shadow_passes: u32,
    /// Indexed instanced shadow-caster draw calls recorded across all active shadow cascades.
    pub shadow_caster_draws: u32,
    /// Whether the `shadow3d.wgsl` directional shadow shader module, bind-group layouts, and
    /// per-cascade uniform buffers have been lazily initialized (`true` after the first frame
    /// where directional shadows execute; individual render pipelines compile on demand and are
    /// counted in [`Self::shadow_pipeline_variants_compiled`]). Remains `false` on unshadowed 3D
    /// startup so apps with shadows off incur `0` shadow module or pipeline allocations.
    pub shadow_pipelines_compiled: bool,
    /// Number of currently compiled `(Ccw/Cw × double_sided × Opaque/Mask)` directional shadow
    /// render pipeline variants (`0..=8`). Resets and re-populates on demand whenever hardware
    /// depth bias `(constant_depth_bias, slope_depth_bias)` changes.
    pub shadow_pipeline_variants_compiled: u32,
    /// Resident VRAM bytes of the 2D `Depth24Plus` directional shadow atlas (`4 * width * height`),
    /// dropping immediately to `0` whenever directional shadows are absent or disabled.
    pub shadow_atlas_bytes: u64,
    /// Shadow uniform buffer `queue.write_buffer` calls executed this frame (`0` on steady-state
    /// disabled/absent frames, `1` on an enabled -> disabled transition, `1 + shadow_passes` when active).
    pub shadow_ubo_writes: u32,
    /// Whether the procedural Rayleigh/Mie sky-dome fullscreen triangle (`sky3d.wgsl`) drew this frame (`M6`).
    pub sky_drawn: bool,
    /// Whether `sky3d.wgsl` and its render pipeline have been lazily compiled (`false` until a frame
    /// actually enables [`SkyDomeSettings3d`], `M6`).
    pub sky_pipeline_compiled: bool,
    /// Resolved finite normalized `[0.0..=1.0]` 3D height-fog density active this frame (`0.0` when
    /// [`HeightFogSettings3d`] is absent, disabled, or `WeatherState::CLEAR`, `M6`).
    pub active_fog_density: f32,
    /// Atmosphere (`SkyDomeSettings3d` + `HeightFogSettings3d`) uniform buffer `queue.write_buffer`
    /// calls executed this frame (`0` on steady-state disabled/absent frames, `1` on an enabled ->
    /// disabled zeroing transition, `1` when sky or height fog is active, `M6`).
    pub atmosphere_ubo_writes: u32,
}

impl Mesh3dFrameStats {
    /// Keep the full error for this frame. A changing instance count alone
    /// should not log another line while the same resource stays over budget.
    fn record_limit_error(
        &mut self,
        previous: Option<Mesh3dLimitError>,
        error: Mesh3dLimitError,
    ) -> bool {
        self.limit_error = Some(error);
        previous.is_none_or(|last| last.resource != error.resource)
    }
}

/// Alias exposing 3D frame & directional shadow statistics (`ADR-0010` Milestone `M4`).
pub type RenderStats3d = Mesh3dFrameStats;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Frame3dUniform {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    camera_pos_exposure: [f32; 4],
    viewport_near_far: [f32; 4],
    flags: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct LocalLight3dUniform {
    position_radius: [f32; 4],
    color_bands: [f32; 4],
    direction_kind: [f32; 4],
    cone_cosines: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct LightRig3dUniform {
    sky_color_intensity: [f32; 4],
    ground_bounce_lamp_scale: [f32; 4],
    stylized_ref_e_up: [f32; 4],
    stylized_ref_exposure: [f32; 4],
    counts: [u32; 4],
    dir_directions: [[f32; 4]; MAX_DIR_LIGHTS_3D],
    dir_colors: [[f32; 4]; MAX_DIR_LIGHTS_3D],
    local_lights: [LocalLight3dUniform; MAX_LOCAL_LIGHTS_3D],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Shadow3dUniform {
    cascade_view_proj: [[[f32; 4]; 4]; MAX_DIRECTIONAL_SHADOW_CASCADES],
    cascade_uv_scale_offset: [[f32; 4]; MAX_DIRECTIONAL_SHADOW_CASCADES],
    cascade_uv_bounds: [[f32; 4]; MAX_DIRECTIONAL_SHADOW_CASCADES],
    splits_and_texel_sizes: [f32; 4],
    bias_and_inv_atlas: [f32; 4],
    cascade1_bias_and_fade: [f32; 4],
    flags: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ShadowCascadeUniform {
    view_proj: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Atmosphere3dUniform {
    fog_geometry: [f32; 4],
    fog_inscatter_and_max_opacity: [f32; 4],
    fog_sun_color_and_strength: [f32; 4],
    fog_sun_dir_and_power: [f32; 4],
    sky_curve_and_sun_disc: [f32; 4],
    sky_radiance_and_weather: [f32; 4],
    sky_clock_and_fog_blend: [f32; 4],
    flags: [u32; 4],
}

struct CompiledSkyPipeline3d {
    _layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    pipeline: wgpu::RenderPipeline,
}

impl CompiledSkyPipeline3d {
    fn new(
        device: &wgpu::Device,
        frame_buffer: &wgpu::Buffer,
        lights_buffer: &wgpu::Buffer,
        atmosphere_buffer: &wgpu::Buffer,
        target: WorldTarget,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mesh3d_sky_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            uniform_bytes::<Frame3dUniform>(),
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(uniform_bytes::<
                            LightRig3dUniform,
                        >()),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(uniform_bytes::<
                            Atmosphere3dUniform,
                        >()),
                    },
                    count: None,
                },
            ],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mesh3d_sky_bg"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lights_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: atmosphere_buffer.as_entire_binding(),
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sky3d.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SKY3D_WGSL.into()),
        });
        let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh3d_sky_pipeline_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mesh3d_sky_dome_pipeline"),
            layout: Some(&pipe_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: target.depth(),
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: target.samples(),
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: SceneTarget::COLOR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            _layout: layout,
            bind_group,
            pipeline,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct PipelineKey3d {
    mirrored_cw: bool,
    double_sided: bool,
    alpha_blend: bool,
}

impl PipelineKey3d {
    fn index(self) -> usize {
        (usize::from(self.alpha_blend) << 2)
            | (usize::from(self.double_sided) << 1)
            | usize::from(self.mirrored_cw)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ShadowPipelineKey3d {
    mirrored_cw: bool,
    double_sided: bool,
    alpha_mask: bool,
}

impl ShadowPipelineKey3d {
    fn variant_index(self) -> usize {
        (usize::from(self.double_sided) << 1) | usize::from(self.mirrored_cw)
    }
}

#[derive(Debug, Clone)]
struct PreparedDraw3d {
    key: order::DrawKey,
    pipeline: PipelineKey3d,
    mesh_id: u64,
    first_index: u32,
    index_count: u32,
    material_id: Option<u64>,
    sort_depth_sq: f32,
    instance: MeshInstanceGpu,
}

#[derive(Debug, Clone)]
struct InstancedBatch3d {
    pipeline: PipelineKey3d,
    mesh_id: u64,
    first_index: u32,
    index_count: u32,
    material_id: Option<u64>,
    instances: Range<u32>,
}

#[derive(Debug, Clone)]
struct PreparedShadowDraw3d {
    key: order::DrawKey,
    pipeline: ShadowPipelineKey3d,
    mesh_id: u64,
    first_index: u32,
    index_count: u32,
    material_id: Option<u64>,
    instance: MeshInstanceGpu,
}

#[derive(Debug, Clone)]
struct ShadowBatch3d {
    pipeline: ShadowPipelineKey3d,
    mesh_id: u64,
    first_index: u32,
    index_count: u32,
    material_id: Option<u64>,
    instances: Range<u32>,
}

struct ShadowAtlasGpu3d {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: UVec2,
}

mod shadow_binding {
    use glam::UVec2;

    use super::{ShadowAtlasGpu3d, create_frame_bind_group, create_shadow_depth_texture};

    /// Encapsulates `(shadow_atlas, frame_bind_group, bound_shadow_atlas_size)` with private
    /// fields so callers outside this module can ONLY mutate them together via [`Self::bind_atlas`]
    /// or [`Self::rebind_fallback`], preventing a stale `wgpu::BindGroup` from retaining a dropped
    /// `Depth24Plus` shadow atlas texture (`#2169` Item 9).
    pub(super) struct FrameShadowBinding3d {
        shadow_atlas: Option<ShadowAtlasGpu3d>,
        frame_bind_group: wgpu::BindGroup,
        bound_shadow_atlas_size: Option<UVec2>,
        rebind_generation: u64,
    }

    impl FrameShadowBinding3d {
        #[allow(clippy::too_many_arguments)]
        pub(super) fn new_fallback(
            device: &wgpu::Device,
            layout: &wgpu::BindGroupLayout,
            frame_buffer: &wgpu::Buffer,
            lights_buffer: &wgpu::Buffer,
            fallback_view: &wgpu::TextureView,
            shadow_comp_sampler: &wgpu::Sampler,
            shadow_buffer: &wgpu::Buffer,
            atmosphere_buffer: &wgpu::Buffer,
        ) -> Self {
            Self {
                shadow_atlas: None,
                frame_bind_group: create_frame_bind_group(
                    device,
                    layout,
                    frame_buffer,
                    lights_buffer,
                    fallback_view,
                    shadow_comp_sampler,
                    shadow_buffer,
                    atmosphere_buffer,
                    None,
                ),
                bound_shadow_atlas_size: None,
                rebind_generation: 0,
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn bind_atlas(
            &mut self,
            device: &wgpu::Device,
            layout: &wgpu::BindGroupLayout,
            frame_buffer: &wgpu::Buffer,
            lights_buffer: &wgpu::Buffer,
            shadow_comp_sampler: &wgpu::Sampler,
            shadow_buffer: &wgpu::Buffer,
            atmosphere_buffer: &wgpu::Buffer,
            desired_size: UVec2,
        ) {
            let needs_atlas = self
                .shadow_atlas
                .as_ref()
                .is_none_or(|a| a.size != desired_size);
            if needs_atlas {
                let (tex, view) = create_shadow_depth_texture(
                    device,
                    desired_size,
                    "mesh3d_directional_shadow_atlas",
                );
                self.shadow_atlas = Some(ShadowAtlasGpu3d {
                    _texture: tex,
                    view,
                    size: desired_size,
                });
                self.bound_shadow_atlas_size = None;
            }
            if self.bound_shadow_atlas_size != Some(desired_size)
                && let Some(ref atlas) = self.shadow_atlas
            {
                self.frame_bind_group = create_frame_bind_group(
                    device,
                    layout,
                    frame_buffer,
                    lights_buffer,
                    &atlas.view,
                    shadow_comp_sampler,
                    shadow_buffer,
                    atmosphere_buffer,
                    Some(&mut self.rebind_generation),
                );
                self.bound_shadow_atlas_size = Some(desired_size);
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn rebind_fallback(
            &mut self,
            device: &wgpu::Device,
            layout: &wgpu::BindGroupLayout,
            frame_buffer: &wgpu::Buffer,
            lights_buffer: &wgpu::Buffer,
            fallback_view: &wgpu::TextureView,
            shadow_comp_sampler: &wgpu::Sampler,
            shadow_buffer: &wgpu::Buffer,
            atmosphere_buffer: &wgpu::Buffer,
        ) {
            if self.shadow_atlas.is_some() || self.bound_shadow_atlas_size.is_some() {
                self.shadow_atlas = None;
                self.frame_bind_group = create_frame_bind_group(
                    device,
                    layout,
                    frame_buffer,
                    lights_buffer,
                    fallback_view,
                    shadow_comp_sampler,
                    shadow_buffer,
                    atmosphere_buffer,
                    Some(&mut self.rebind_generation),
                );
                self.bound_shadow_atlas_size = None;
            }
        }

        pub(super) fn frame_bind_group(&self) -> &wgpu::BindGroup {
            &self.frame_bind_group
        }

        pub(super) fn atlas_view(&self) -> Option<&wgpu::TextureView> {
            self.shadow_atlas.as_ref().map(|a| &a.view)
        }

        pub(super) fn has_resident_atlas(&self) -> bool {
            self.shadow_atlas.is_some()
        }

        pub(super) fn uses_fallback(&self) -> bool {
            self.bound_shadow_atlas_size.is_none()
        }

        pub(super) fn rebind_generation(&self) -> u64 {
            self.rebind_generation
        }

        pub(super) fn resident_atlas_bytes(&self) -> u64 {
            self.shadow_atlas
                .as_ref()
                .map_or(0, |a| 4 * u64::from(a.size.x) * u64::from(a.size.y))
        }
    }
}

/// Lazily initialized directional shadow depth-prepass shader/layouts, per-cascade uniform
/// bindings, and on-demand per-variant `(Ccw/Cw × double_sided × Opaque/Mask)` render pipelines,
/// allocated only on the first frame where directional shadows actually execute (`ADR-0010` `M4`).
struct CompiledShadowPipelines3d {
    shader: wgpu::ShaderModule,
    opaque_layout: wgpu::PipelineLayout,
    mask_layout: wgpu::PipelineLayout,
    bias_key: (i32, u32),
    opaque_pipelines: [Option<wgpu::RenderPipeline>; 4],
    mask_pipelines: [Option<wgpu::RenderPipeline>; 4],
    cascade_buffers: [wgpu::Buffer; MAX_DIRECTIONAL_SHADOW_CASCADES],
    cascade_bgs: [wgpu::BindGroup; MAX_DIRECTIONAL_SHADOW_CASCADES],
}

impl CompiledShadowPipelines3d {
    fn new(
        device: &wgpu::Device,
        material_bgl: &wgpu::BindGroupLayout,
        constant_bias: i32,
        slope_bias: f32,
    ) -> Self {
        let shadow_cascade_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mesh3d_shadow_cascade_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(uniform_bytes::<
                            ShadowCascadeUniform,
                        >()),
                    },
                    count: None,
                }],
            });
        let cascade_buffers: [wgpu::Buffer; MAX_DIRECTIONAL_SHADOW_CASCADES] =
            std::array::from_fn(|ci| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(if ci == 0 {
                        "mesh3d_shadow_cascade0_ubo"
                    } else {
                        "mesh3d_shadow_cascade1_ubo"
                    }),
                    size: uniform_bytes::<ShadowCascadeUniform>(),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            });
        let cascade_bgs: [wgpu::BindGroup; MAX_DIRECTIONAL_SHADOW_CASCADES] =
            std::array::from_fn(|ci| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mesh3d_shadow_cascade_bg"),
                    layout: &shadow_cascade_bgl,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: cascade_buffers[ci].as_entire_binding(),
                    }],
                })
            });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow3d.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADOW3D_WGSL.into()),
        });
        let opaque_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh3d_shadow_opaque_layout"),
            bind_group_layouts: &[Some(&shadow_cascade_bgl)],
            immediate_size: 0,
        });
        let mask_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh3d_shadow_mask_layout"),
            bind_group_layouts: &[Some(&shadow_cascade_bgl), Some(material_bgl)],
            immediate_size: 0,
        });

        Self {
            shader,
            opaque_layout,
            mask_layout,
            bias_key: (constant_bias, slope_bias.to_bits()),
            opaque_pipelines: [None, None, None, None],
            mask_pipelines: [None, None, None, None],
            cascade_buffers,
            cascade_bgs,
        }
    }

    fn ensure_hardware_depth_bias(&mut self, constant_bias: i32, slope_bias: f32) {
        let desired_key = (constant_bias, slope_bias.to_bits());
        if self.bias_key == desired_key {
            return;
        }
        (self.opaque_pipelines, self.mask_pipelines) =
            ([None, None, None, None], [None, None, None, None]);
        self.bias_key = desired_key;
    }

    fn compiled_variant_count(&self) -> u32 {
        // Exactly four slots per array.
        self.opaque_pipelines
            .iter()
            .chain(&self.mask_pipelines)
            .filter(|p| p.is_some())
            .fold(0u32, |total, _| total + 1)
    }

    fn ensure_variant(&mut self, device: &wgpu::Device, key: ShadowPipelineKey3d) {
        let idx = key.variant_index();
        let slot = if key.alpha_mask {
            &mut self.mask_pipelines[idx]
        } else {
            &mut self.opaque_pipelines[idx]
        };
        if slot.is_none() {
            let bias_state = wgpu::DepthBiasState {
                constant: self.bias_key.0,
                slope_scale: f32::from_bits(self.bias_key.1),
                clamp: 0.0,
            };
            let layout = if key.alpha_mask {
                &self.mask_layout
            } else {
                &self.opaque_layout
            };
            *slot = Some(create_shadow3d_pipeline(
                device,
                &self.shader,
                layout,
                key,
                bias_state,
            ));
        }
    }
}

/// Lazy GPU state for 3D rendering, instantiated by [`crate::Renderer`] only on the first frame an
/// [`ExtractedScene3d`] is present so pure 2D apps incur zero GPU pipeline or buffer allocations.
pub struct Mesh3dState {
    cache: Mesh3dGpuCache,
    frame_layout: wgpu::BindGroupLayout,
    frame_buffer: wgpu::Buffer,
    lights_buffer: wgpu::Buffer,
    shadow_buffer: wgpu::Buffer,
    shadow_ubo_is_disabled: bool,
    atmosphere_buffer: wgpu::Buffer,
    atmosphere_ubo_is_disabled: bool,
    shadow_comp_sampler: wgpu::Sampler,
    _fallback_shadow_tex: wgpu::Texture,
    fallback_shadow_view: wgpu::TextureView,
    shadow_binding: shadow_binding::FrameShadowBinding3d,
    shader: wgpu::ShaderModule,
    pipeline_layout: wgpu::PipelineLayout,
    pipelines: [[Option<wgpu::RenderPipeline>; 8]; 3],
    native: native::NativeState,
    shadow_pipelines: Option<CompiledShadowPipelines3d>,
    sky_pipelines: [Option<CompiledSkyPipeline3d>; 3],
    sky_active: bool,
    opaque_batch_count: usize,
    warned_unplannable_shadows: bool,
    unplannable_shadow_warnings: u32,
    active_shadow_cascades: usize,
    shadow_viewports: [[u32; 4]; MAX_DIRECTIONAL_SHADOW_CASCADES],
    scratch_shadow: Vec<PreparedShadowDraw3d>,
    shadow_batches: [Vec<ShadowBatch3d>; MAX_DIRECTIONAL_SHADOW_CASCADES],
    instance_buffer: wgpu::Buffer,
    instances: Vec<MeshInstanceGpu>,
    order: order::Order,
    scratch_local_lights: Vec<(f32, RenderOrderKey3d, usize)>,
    scratch_opaque: Vec<PreparedDraw3d>,
    scratch_blend: Vec<PreparedDraw3d>,
    batches: Vec<InstancedBatch3d>,
    clear_color: Color,
    tonemap: Tonemap3d,
    stats: Mesh3dFrameStats,
}

impl std::fmt::Debug for Mesh3dState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mesh3dState")
            .field("cache", &self.cache)
            .field("instance_buffer_bytes", &self.instance_buffer.size())
            .field("active_shadow_cascades", &self.active_shadow_cascades)
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

const VERTEX3D_ATTRIBUTES: [wgpu::VertexAttribute; 5] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: Vertex3d::OFFSET_POSITION,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: Vertex3d::OFFSET_NORMAL,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x2,
        offset: Vertex3d::OFFSET_UV0,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: Vertex3d::OFFSET_TANGENT,
        shader_location: 3,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: Vertex3d::OFFSET_COLOR0,
        shader_location: 4,
    },
];

const INSTANCE3D_ATTRIBUTES: [wgpu::VertexAttribute; 8] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 0,
        shader_location: 5,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 16,
        shader_location: 6,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 32,
        shader_location: 7,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 48,
        shader_location: 8,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 64,
        shader_location: 9,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 80,
        shader_location: 10,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 96,
        shader_location: 11,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 112,
        shader_location: 12,
    },
];

impl Mesh3dState {
    /// Compiles `mesh3d.wgsl`, initializes the `1×1` `Depth24Plus` unoccluded fallback shadow
    /// texture + `sampler_comparison` + zero-initialized disabled `Shadow3dUniform` buffer, and
    /// creates the 8 WebGL2-safe main surface render pipelines (`shadow3d.wgsl` pipelines and the
    /// `Depth24Plus` shadow atlas remain unallocated until a frame actually runs with shadows enabled).
    pub fn new(gpu: &GpuContext) -> Self {
        let cache = Mesh3dGpuCache::new(gpu);

        let frame_layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mesh3d_frame_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(uniform_bytes::<
                                Frame3dUniform,
                            >(
                            )),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(uniform_bytes::<
                                LightRig3dUniform,
                            >(
                            )),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(uniform_bytes::<
                                Shadow3dUniform,
                            >(
                            )),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(uniform_bytes::<
                                Atmosphere3dUniform,
                            >(
                            )),
                        },
                        count: None,
                    },
                ],
            });

        let frame_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mesh3d_frame_ubo"),
            size: uniform_bytes::<Frame3dUniform>(),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lights_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mesh3d_lights_ubo"),
            size: uniform_bytes::<LightRig3dUniform>(),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mesh3d_shadow_ubo"),
                contents: bytemuck::bytes_of(&Shadow3dUniform::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let atmosphere_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mesh3d_atmosphere_ubo"),
                contents: bytemuck::bytes_of(&Atmosphere3dUniform::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });

        let shadow_comp_sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mesh3d_shadow_comparison_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        // Create and clear the single-sampled (`sample_count: 1`) `1×1` `Depth24Plus` fallback
        // shadow texture once to `1.0` so non-shadowed frames incur zero extra render passes.
        let (fallback_shadow_tex, fallback_shadow_view) =
            create_shadow_depth_texture(&gpu.device, UVec2::ONE, "mesh3d_shadow_fallback_1x1");
        {
            let mut init_enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("mesh3d_shadow_fallback_clear"),
                });
            let _pass = init_enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mesh3d_shadow_fallback_clear_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &fallback_shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            drop(_pass);
            gpu.queue.submit([init_enc.finish()]);
        }

        let shadow_binding = shadow_binding::FrameShadowBinding3d::new_fallback(
            &gpu.device,
            &frame_layout,
            &frame_buffer,
            &lights_buffer,
            &fallback_shadow_view,
            &shadow_comp_sampler,
            &shadow_buffer,
            &atmosphere_buffer,
        );

        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("mesh3d.wgsl"),
                source: wgpu::ShaderSource::Wgsl(MESH3D_WGSL.into()),
            });
        let pipeline_layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mesh3d_pipeline_layout"),
                bind_group_layouts: &[Some(&frame_layout), Some(cache.material_layout())],
                immediate_size: 0,
            });

        let initial_bytes = (64 * MeshInstanceGpu::STRIDE).min(gpu.device.limits().max_buffer_size);
        let instance_buffer = create_instance_buffer(&gpu.device, initial_bytes);

        Self {
            cache,
            frame_layout,
            frame_buffer,
            lights_buffer,
            shadow_buffer,
            shadow_ubo_is_disabled: true,
            atmosphere_buffer,
            atmosphere_ubo_is_disabled: true,
            shadow_comp_sampler,
            _fallback_shadow_tex: fallback_shadow_tex,
            fallback_shadow_view,
            shadow_binding,
            shader,
            pipeline_layout,
            pipelines: std::array::from_fn(|_| std::array::from_fn(|_| None)),
            native: native::NativeState::default(),
            shadow_pipelines: None,
            sky_pipelines: [None, None, None],
            sky_active: false,
            opaque_batch_count: 0,
            warned_unplannable_shadows: false,
            unplannable_shadow_warnings: 0,
            active_shadow_cascades: 0,
            shadow_viewports: [[0; 4]; MAX_DIRECTIONAL_SHADOW_CASCADES],
            scratch_shadow: Vec::new(),
            shadow_batches: [Vec::new(), Vec::new()],
            instance_buffer,
            instances: Vec::new(),
            order: order::Order::default(),
            scratch_local_lights: Vec::new(),
            scratch_opaque: Vec::new(),
            scratch_blend: Vec::new(),
            batches: Vec::new(),
            clear_color: Color::BLACK,
            tonemap: Tonemap3d::PbrNeutral,
            stats: Mesh3dFrameStats::default(),
        }
    }

    /// Consumes 3D mesh/material asset events.
    pub fn handle_events(&mut self, res: &Resources) {
        self.cache.handle_events(res);
    }

    /// Evicts a modified/unloaded [`engine_assets::ImageAsset`] from 3D texture caches.
    pub fn invalidate_image(&mut self, image_id: u64) {
        self.cache.invalidate_image(image_id);
    }

    pub(crate) fn discard_stats(&mut self) {
        self.stats = Mesh3dFrameStats::default();
    }

    /// Last frame's 3D draw/cull/shadow statistics.
    pub fn stats(&self) -> Mesh3dFrameStats {
        self.stats
    }

    /// Resets per-frame stats and immediately drops any resident `Depth24Plus` shadow atlas
    /// (rebinding the `1×1` fallback depth view) when a frame renders pure 2D after an earlier 3D frame.
    pub fn reset_inactive_frame(&mut self, device: &wgpu::Device) {
        self.native.release_targets();
        self.active_shadow_cascades = 0;
        self.sky_active = false;
        self.opaque_batch_count = 0;
        self.warned_unplannable_shadows = false;
        self.shadow_binding.rebind_fallback(
            device,
            &self.frame_layout,
            &self.frame_buffer,
            &self.lights_buffer,
            &self.fallback_shadow_view,
            &self.shadow_comp_sampler,
            &self.shadow_buffer,
            &self.atmosphere_buffer,
        );
        self.stats = Mesh3dFrameStats::default();
    }

    /// Bytes of the native targets and the shadow atlas held now.
    pub(crate) fn target_bytes(&self) -> u64 {
        self.native.target_bytes() + self.shadow_binding.resident_atlas_bytes()
    }

    /// Returns `true` when a `Depth24Plus` directional shadow atlas texture is currently resident.
    pub fn has_resident_shadow_atlas(&self) -> bool {
        self.shadow_binding.has_resident_atlas()
    }

    /// Returns `true` when `frame_bind_group` currently binds the `1×1` fallback shadow depth view.
    pub fn shadow_bind_group_uses_fallback(&self) -> bool {
        self.shadow_binding.uses_fallback()
    }

    /// Returns the cumulative number of post-init `wgpu::BindGroup` rebuilds executed inside
    /// `create_frame_bind_group` for `(shadow_atlas <-> fallback_shadow_view)` transitions.
    pub fn shadow_frame_bind_group_generation(&self) -> u64 {
        self.shadow_binding.rebind_generation()
    }

    /// Cumulative number of edge-triggered unplannable-directional-shadow `warn` transitions emitted.
    pub fn unplannable_shadow_warning_count(&self) -> u32 {
        self.unplannable_shadow_warnings
    }

    /// Uploads frame/light/shadow uniforms, frustum-culls visible submeshes & directional shadow
    /// casters, and packs WebGL2-safe instanced draw batches for `Route A2`.
    pub fn prepare(
        &mut self,
        gpu: &GpuContext,
        extracted: &ExtractedScene3d,
        scene_target: &SceneTarget,
        viewport_clear: Color,
        assets: &AssetServer,
    ) -> Mesh3dFrameStats {
        self.native.release_targets();
        self.prepare_frame(
            gpu,
            extracted,
            scene_target.logical_size(),
            viewport_clear,
            assets,
            None,
        )
    }

    // Both routes share the camera, culling, light and shadow calculations. Keep the
    // projection tied to the displayed aperture, independent of render-scale rounding.
    fn prepare_frame(
        &mut self,
        gpu: &GpuContext,
        extracted: &ExtractedScene3d,
        aperture: UVec2,
        viewport_clear: Color,
        assets: &AssetServer,
        native_plan: Option<NativePlan>,
    ) -> Mesh3dFrameStats {
        match self.try_prepare_frame(
            gpu,
            extracted,
            aperture,
            viewport_clear,
            assets,
            native_plan,
        ) {
            Ok(frame) => self.stats = frame,
            Err(error) => {
                let prev_limit = self.stats.limit_error;
                let prev_input = self.stats.input_error;
                self.reset_inactive_frame(&gpu.device);
                self.batches.clear();
                self.stats.report = extracted.report;
                self.stats.render_order_rejected = extracted.report.render_order_rejected;
                match error {
                    order::PrepareError::Input(e) => {
                        self.stats.input_error = Some(e);
                        if prev_input != Some(e) {
                            log::error!("{e}");
                        }
                    }
                    order::PrepareError::Limit(e) => {
                        if self.stats.record_limit_error(prev_limit, e) {
                            log::error!("{e}");
                        }
                    }
                }
            }
        }
        self.stats
    }

    fn try_prepare_frame(
        &mut self,
        gpu: &GpuContext,
        extracted: &ExtractedScene3d,
        aperture: UVec2,
        viewport_clear: Color,
        assets: &AssetServer,
        native_plan: Option<NativePlan>,
    ) -> Result<Mesh3dFrameStats, order::PrepareError> {
        self.instances.clear();
        self.scratch_opaque.clear();
        self.scratch_blend.clear();
        self.batches.clear();
        for sb in &mut self.shadow_batches {
            sb.clear();
        }
        self.active_shadow_cascades = 0;
        self.sky_active = false;
        self.opaque_batch_count = 0;
        self.clear_color = extracted.resolve_clear_color(viewport_clear);
        self.tonemap = extracted.tonemap;

        let inner = aperture.max(UVec2::ONE).as_vec2();
        let aspect = inner.x / inner.y;
        let cam = &extracted.camera.camera;
        let cam_tr = &extracted.camera.transform;
        let view = Camera3d::view_matrix(cam_tr);
        let proj = cam.projection_matrix(aspect);
        let view_proj = proj * view;
        let inv_view_proj = match inverse_view_projection(view_proj) {
            Some(inverse) => inverse,
            None if extracted.report.authored => {
                return Err(order::Mesh3dInputError {
                    key: RenderOrderKey3d::root(extracted.camera.entity_bits),
                    code: "invalid_view_projection",
                    expected: "a finite, invertible camera projection at the output aspect",
                    fix: "Reduce the clip range, vertical size or camera offset and retry.",
                }
                .into());
            }
            None => Mat4::IDENTITY,
        };
        let (near, far) = cam.projection.near_far();

        let frame_u = Frame3dUniform {
            view_proj: view_proj.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            camera_pos_exposure: [
                cam_tr.position.x,
                cam_tr.position.y,
                cam_tr.position.z,
                cam.exposure.max(1e-4),
            ],
            viewport_near_far: [inner.x, inner.y, near, far],
            // Both colour targets are raw `Rgba8Unorm`, so `encode_srgb = 1` (`ADR-0010` §5.2).
            flags: [self.tonemap as u32, 1, 0, 0],
        };
        gpu.queue
            .write_buffer(&self.frame_buffer, 0, bytemuck::bytes_of(&frame_u));

        let frustum = Frustum3d::from_view_proj(view_proj);
        let cam_pos = cam_tr.position;

        let rig = &extracted.lights;
        let dir_count = rig.directionals.len().min(MAX_DIR_LIGHTS_3D);
        let mut dir_directions = [[0.0f32; 4]; MAX_DIR_LIGHTS_3D];
        let mut dir_colors = [[0.0f32; 4]; MAX_DIR_LIGHTS_3D];
        for (k, d) in rig.directionals.iter().take(dir_count).enumerate() {
            dir_directions[k] = [
                d.direction_yup.x,
                d.direction_yup.y,
                d.direction_yup.z,
                if d.shadows { 1.0 } else { 0.0 },
            ];
            dir_colors[k] = [
                d.color_times_intensity.x,
                d.color_times_intensity.y,
                d.color_times_intensity.z,
                d.intensity,
            ];
        }

        // Frustum-sphere cull local point/spot lights (`BoundingSphere3d { center, radius }`)
        // against `Camera3d`'s `Frustum3d`, then deterministically select up to
        // `MAX_LOCAL_LIGHTS_3D = 32` by ascending squared distance to camera tie-broken by
        // ascending source key (entity bits only for unmarked worlds).
        self.scratch_local_lights.clear();
        let mut culled_local_lights = 0u32;
        for (idx, loc) in rig.locals.iter().enumerate() {
            if !frustum.intersects_sphere(BoundingSphere3d {
                center: loc.position_yup,
                radius: loc.radius_m,
            }) {
                culled_local_lights = limits::add(culled_local_lights, 1, "culled_local_lights")?;
                continue;
            }
            let dist_sq = (loc.position_yup - cam_pos).length_squared();
            if extracted.report.authored && !dist_sq.is_finite() {
                return Err(Mesh3dInputError::nonfinite(loc.order_key).into());
            }
            self.scratch_local_lights
                .push((dist_sq, loc.order_key, idx));
        }
        self.scratch_local_lights.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let in_frustum_locals = self.scratch_local_lights.len();
        let local_count = in_frustum_locals.min(MAX_LOCAL_LIGHTS_3D);
        let capped_local_lights =
            limits::count(in_frustum_locals - local_count, "capped_local_lights")?;
        let directional_lights = limits::count(dir_count, "directional_lights")?;
        let capped_directional_lights = limits::count(
            rig.directionals.len() - dir_count,
            "capped_directional_lights",
        )?;
        let packed_local_count = limits::count(local_count, "local_lights")?;
        let mut local_lights = [LocalLight3dUniform::zeroed(); MAX_LOCAL_LIGHTS_3D];
        for (slot, &(_, _, src_idx)) in self
            .scratch_local_lights
            .iter()
            .take(local_count)
            .enumerate()
        {
            let loc = &rig.locals[src_idx];
            let (dir_yup, is_spot, cos_inner, cos_outer) = match loc.kind {
                ExtractedLocalLightKind3d::Point => (glam::Vec3::NEG_Y, 0.0f32, -1.0f32, -1.0f32),
                ExtractedLocalLightKind3d::Spot {
                    direction_yup,
                    cos_inner,
                    cos_outer,
                } => (direction_yup, 1.0f32, cos_inner, cos_outer),
            };
            local_lights[slot] = LocalLight3dUniform {
                position_radius: [
                    loc.position_yup.x,
                    loc.position_yup.y,
                    loc.position_yup.z,
                    loc.radius_m,
                ],
                color_bands: [
                    loc.color_times_intensity.x,
                    loc.color_times_intensity.y,
                    loc.color_times_intensity.z,
                    loc.bands as f32,
                ],
                direction_kind: [dir_yup.x, dir_yup.y, dir_yup.z, is_spot],
                cone_cosines: [cos_inner, cos_outer, 0.0, 0.0],
            };
        }

        let lights_u = LightRig3dUniform {
            sky_color_intensity: [
                rig.sky.sky.x,
                rig.sky.sky.y,
                rig.sky.sky.z,
                rig.sky.intensity.max(0.0),
            ],
            ground_bounce_lamp_scale: [
                rig.sky.ground_bounce.x,
                rig.sky.ground_bounce.y,
                rig.sky.ground_bounce.z,
                rig.lamp_scale,
            ],
            stylized_ref_e_up: [
                rig.stylized_e_ref_up.x,
                rig.stylized_e_ref_up.y,
                rig.stylized_e_ref_up.z,
                rig.max_gain,
            ],
            stylized_ref_exposure: [
                rig.rig_exposure,
                if rig.has_reference { 1.0 } else { 0.0 },
                rig.ref_wrap,
                rig.ref_sun_bands as f32,
            ],
            counts: [directional_lights, packed_local_count, 0, 0],
            dir_directions,
            dir_colors,
            local_lights,
        };
        gpu.queue
            .write_buffer(&self.lights_buffer, 0, bytemuck::bytes_of(&lights_u));

        // Select the highest-intensity shadow-eligible `DirectionalLight` (tie-broken by
        // deterministic ascending `Entity::to_bits()`, since `rig.directionals` is sorted by
        // `stable_id`) ONLY when `DirectionalShadowSettings3d` is present and `enabled`.
        let max_tex_dim = gpu.device.limits().max_texture_dimension_2d;
        let shadow_selection = match extracted.shadow_settings.filter(|s| s.enabled) {
            Some(settings) => {
                let mut best: Option<(usize, f32)> = None;
                for (k, d) in rig.directionals.iter().take(dir_count).enumerate() {
                    if !d.shadows || d.intensity <= 0.0 || !d.intensity.is_finite() {
                        continue;
                    }
                    if best.is_none_or(|(_, best_int)| d.intensity > best_int) {
                        best = Some((k, d.intensity));
                    }
                }
                match best {
                    Some((k, _)) => match compute_stabilized_directional_cascades_with_limit(
                        cam,
                        cam_tr,
                        aspect,
                        rig.directionals[k].direction_yup,
                        &settings.config,
                        max_tex_dim,
                    ) {
                        Some(plan) => {
                            self.warned_unplannable_shadows = false;
                            Some((k, plan))
                        }
                        None => {
                            if !self.warned_unplannable_shadows {
                                self.warned_unplannable_shadows = true;
                                self.unplannable_shadow_warnings =
                                    self.unplannable_shadow_warnings.saturating_add(1);
                                log::warn!(
                                    concat!(
                                        "engine_render::mesh3d: directional shadows enabled with an ",
                                        "eligible DirectionalLight, but cascade planning returned None ",
                                        "(degenerate camera/config or max_texture_dimension_2d={} too small); ",
                                        "rendering unshadowed frame"
                                    ),
                                    max_tex_dim
                                );
                            }
                            None
                        }
                    },
                    None => {
                        self.warned_unplannable_shadows = false;
                        None
                    }
                }
            }
            None => {
                self.warned_unplannable_shadows = false;
                None
            }
        };

        let shadow_caster_id = shadow_selection.as_ref().and_then(|(index, _)| {
            extracted
                .report
                .authored
                .then_some(rig.directionals[*index].order_key.scene_entity)
        });
        // Allocate dense IDs on first use in extraction order, before culling.
        self.order
            .prepare(extracted, gpu, &mut self.cache, assets)?;
        let mut culled_submeshes = 0u32;

        for item in &extracted.meshes {
            if !extracted.report.authored && !assets.owns_handle(&item.mesh) {
                continue;
            }
            let mesh_id = item.mesh.id().raw();
            let Some(gpu_mesh) = self.cache.get_mesh(mesh_id) else {
                continue;
            };

            for (ordinal, sm) in gpu_mesh.submeshes.iter().enumerate() {
                let world_aabb = sm.local_aabb.transformed(item.world_matrix);
                if !frustum.intersects_aabb(&world_aabb) {
                    culled_submeshes = limits::add(culled_submeshes, 1, "culled_submeshes")?;
                    continue;
                }
                let mat_id = item
                    .materials
                    .get(sm.material_slot)
                    .or_else(|| item.materials.first())
                    .filter(|handle| extracted.report.authored || assets.owns_handle(handle))
                    .and_then(|mh| self.cache.lookup_material_id(mh));
                let gpu_mat = self.cache.get_material(mat_id);
                let alpha_blend = matches!(gpu_mat.alpha_mode, AlphaMode3d::Blend);
                let pipeline = PipelineKey3d {
                    mirrored_cw: item.mirrored,
                    double_sided: gpu_mat.double_sided,
                    alpha_blend,
                };
                let center_ws = world_aabb.center();
                let sort_depth_sq = (center_ws - cam_pos).length_squared();
                let draw = PreparedDraw3d {
                    key: self.order.key(
                        item.order_key,
                        ordinal,
                        mat_id,
                        mesh_id,
                        sm.first_index,
                        sm.index_count,
                    )?,
                    pipeline,
                    mesh_id,
                    first_index: sm.first_index,
                    index_count: sm.index_count,
                    material_id: mat_id,
                    sort_depth_sq,
                    instance: item.instance,
                };
                if alpha_blend {
                    self.scratch_blend.push(draw);
                } else {
                    self.scratch_opaque.push(draw);
                }
            }
        }

        // Coalesce equivalent batches; the source key breaks ties within batches.
        self.scratch_opaque
            .sort_by_key(|draw| (draw.pipeline, draw.key));
        self.scratch_blend.sort_by(|a, b| {
            if extracted.report.authored {
                b.sort_depth_sq
                    .total_cmp(&a.sort_depth_sq)
                    .then_with(|| a.key.source.cmp(&b.key.source))
            } else {
                b.sort_depth_sq
                    .partial_cmp(&a.sort_depth_sq)
                    .unwrap_or(std::cmp::Ordering::Equal)
            }
        });

        let max_buffer = gpu.device.limits().max_buffer_size;
        let ordered = self.scratch_opaque.iter().chain(&self.scratch_blend);
        let main_count = self
            .scratch_opaque
            .len()
            .checked_add(self.scratch_blend.len())
            .ok_or(Mesh3dLimitError {
                resource: "instances",
                requested: None,
                maximum: u64::from(u32::MAX),
            })?;
        let indices = limits::instance_range(0, main_count, max_buffer)?;
        let drawn_main_submeshes = indices.end;
        for (inst_idx, draw) in indices.zip(ordered) {
            self.instances.push(draw.instance);
            let can_coalesce = !draw.pipeline.alpha_blend
                && self.batches.last().is_some_and(|last| {
                    last.pipeline == draw.pipeline
                        && last.mesh_id == draw.mesh_id
                        && last.first_index == draw.first_index
                        && last.index_count == draw.index_count
                        && last.material_id == draw.material_id
                        && last.instances.end == inst_idx
                });
            if can_coalesce {
                if let Some(last) = self.batches.last_mut() {
                    last.instances.end = inst_idx + 1;
                }
            } else {
                self.batches.push(InstancedBatch3d {
                    pipeline: draw.pipeline,
                    mesh_id: draw.mesh_id,
                    first_index: draw.first_index,
                    index_count: draw.index_count,
                    material_id: draw.material_id,
                    instances: inst_idx..(inst_idx + 1),
                });
            }
        }
        self.opaque_batch_count = self
            .batches
            .partition_point(|batch| !batch.pipeline.alpha_blend);

        // Milestone M6 opt-in procedural sky dome (`SkyDomeSettings3d`) & analytical 3D exponential
        // height fog (`HeightFogSettings3d` coupled to `Environment::weather().fog_density`):
        let sky_cfg_opt = extracted
            .atmosphere
            .sky_dome
            .map(SkyDomeSettings3d::sanitized);
        let sky_enabled = sky_cfg_opt.is_some_and(|s| s.enabled)
            && !matches!(cam.sky_mode, SkyMode3d::Transparent);
        self.sky_active = sky_enabled;

        let fog_cfg_opt = extracted
            .atmosphere
            .height_fog
            .map(HeightFogSettings3d::sanitized);
        let active_fog_density = fog_cfg_opt.map_or(0.0, |f| {
            f.resolve_effective_fog_density(extracted.atmosphere.env_fog_density)
        });
        let fog_enabled = fog_cfg_opt.is_some_and(|f| f.enabled && f.max_extinction > 0.0)
            && active_fog_density > 0.0;
        let mut atmosphere_ubo_writes = 0u32;

        if sky_enabled || fog_enabled {
            let sky_cfg = sky_cfg_opt.unwrap_or_else(SkyDomeSettings3d::disabled);
            let fog_cfg = fog_cfg_opt.unwrap_or_else(HeightFogSettings3d::disabled);
            let cloud_cover = sky_cfg.resolve_cloud_cover(extracted.atmosphere.env_cloud_cover);
            let sigma_0 = if fog_enabled {
                active_fog_density * fog_cfg.max_extinction
            } else {
                0.0
            };
            let base_inscatter = compute_base_fog_inscatter_linear(
                &fog_cfg,
                rig.sky.sky,
                rig.sky.ground_bounce,
                rig.sky.intensity,
            );
            // Select highest-intensity directional light (`directionals` is sorted by `stable_id`)
            // as primary sun/moon for Mie forward fog inscattering & diurnal starfield glare:
            let sky_dirs = if extracted.report.authored {
                &rig.directionals[..dir_count]
            } else {
                &rig.directionals[..]
            };
            let primary_dir = sky_dirs.iter().max_by(|a, b| {
                a.intensity
                    .total_cmp(&b.intensity)
                    .then_with(|| b.order_key.cmp(&a.order_key))
            });
            let (has_primary_sun, sun_dir_yup, sun_col_lin) = match primary_dir {
                Some(d) => (1u32, d.direction_yup, d.color_times_intensity),
                None => (0u32, Vec3::Y, Vec3::ZERO),
            };
            // Physical sky/solar glare attenuates night stars automatically:
            // bright Rayleigh daylight sky (`luma >= 0.10`) or an above-horizon sun (`dir.y > 0.02`,
            // `luma >= 0.45`) reduces star visibility to exact `0.0` at Noon while preserving
            // full stars on moonless or moonlit (`moon_luma < 0.35`, `sky_luma < 0.08`) nights.
            let sky_zenith_lin = rig.sky.sky * rig.sky.intensity.max(0.0);
            let sky_luma = sky_zenith_lin.dot(Vec3::new(0.2126, 0.7152, 0.0722));
            let mut max_above_horizon_luma = 0.0f32;
            for d in &rig.directionals {
                if d.direction_yup.y > 0.02 {
                    let dl = d
                        .color_times_intensity
                        .dot(Vec3::new(0.2126, 0.7152, 0.0722));
                    let elev_w = (d.direction_yup.y * 4.0).clamp(0.0, 1.0);
                    max_above_horizon_luma = max_above_horizon_luma.max(dl * elev_w);
                }
            }
            let daylight_glare = (sky_luma / 0.10).max(max_above_horizon_luma / 0.45);
            let night_star_vis = (1.0 - daylight_glare).clamp(0.0, 1.0);
            let star_intensity_eff = sky_cfg.star_intensity * night_star_vis;

            let atmo_u = Atmosphere3dUniform {
                fog_geometry: [
                    sigma_0,
                    fog_cfg.base_height_m,
                    fog_cfg.height_falloff_per_m,
                    fog_cfg.start_distance_m,
                ],
                fog_inscatter_and_max_opacity: [
                    base_inscatter.x,
                    base_inscatter.y,
                    base_inscatter.z,
                    fog_cfg.max_opacity,
                ],
                fog_sun_color_and_strength: [
                    sun_col_lin.x,
                    sun_col_lin.y,
                    sun_col_lin.z,
                    fog_cfg.inscatter_sun_strength,
                ],
                fog_sun_dir_and_power: [
                    sun_dir_yup.x,
                    sun_dir_yup.y,
                    sun_dir_yup.z,
                    fog_cfg.inscatter_sun_power,
                ],
                sky_curve_and_sun_disc: [
                    sky_cfg.horizon_blend_power,
                    sky_cfg.horizon_glow_strength,
                    sky_cfg.sun_disc_cos_inner,
                    sky_cfg.sun_disc_cos_outer,
                ],
                sky_radiance_and_weather: [
                    sky_cfg.sun_disc_intensity,
                    star_intensity_eff,
                    cloud_cover,
                    sky_cfg.cloud_desaturation,
                ],
                sky_clock_and_fog_blend: [
                    extracted.atmosphere.clock_phase_radians,
                    sky_cfg.horizon_fog_blend,
                    active_fog_density,
                    0.0,
                ],
                flags: [
                    u32::from(fog_enabled),
                    u32::from(sky_enabled),
                    has_primary_sun,
                    0,
                ],
            };
            gpu.queue
                .write_buffer(&self.atmosphere_buffer, 0, bytemuck::bytes_of(&atmo_u));
            self.atmosphere_ubo_is_disabled = false;
            atmosphere_ubo_writes += 1;
        } else if !self.atmosphere_ubo_is_disabled {
            let disabled_atmo = Atmosphere3dUniform::zeroed();
            gpu.queue.write_buffer(
                &self.atmosphere_buffer,
                0,
                bytemuck::bytes_of(&disabled_atmo),
            );
            self.atmosphere_ubo_is_disabled = true;
            atmosphere_ubo_writes += 1;
        }

        let mut shadow_passes = 0u32;
        let mut shadow_caster_draws = 0u32;
        let mut shadow_ubo_writes = 0u32;

        if let Some((shadow_dir_idx, plan)) = shadow_selection {
            // Lazily initialize `shadow3d.wgsl` on the first shadowed frame; invalidate cached
            // pipeline slots only when `(constant_depth_bias, slope_depth_bias.to_bits())` changes
            // (receiver & normal-offset biases live purely in `Shadow3dUniform`), compiling only
            // the variants actually present in `self.shadow_batches` on demand.
            let sp = match self.shadow_pipelines {
                Some(ref mut sp) => {
                    sp.ensure_hardware_depth_bias(plan.constant_depth_bias, plan.slope_depth_bias);
                    sp
                }
                None => {
                    let compiled = CompiledShadowPipelines3d::new(
                        &gpu.device,
                        self.cache.material_layout(),
                        plan.constant_depth_bias,
                        plan.slope_depth_bias,
                    );
                    self.shadow_pipelines.insert(compiled)
                }
            };

            let fade_start = 0.9 * plan.max_distance;
            let inv_fade_span = 1.0 / (0.1 * plan.max_distance).max(1.0e-4);
            let shadow_u = Shadow3dUniform {
                cascade_view_proj: [
                    plan.cascades[0].view_proj.to_cols_array_2d(),
                    plan.cascades[1].view_proj.to_cols_array_2d(),
                ],
                cascade_uv_scale_offset: [
                    plan.cascades[0].atlas_uv_scale_offset,
                    plan.cascades[1].atlas_uv_scale_offset,
                ],
                cascade_uv_bounds: [
                    plan.cascades[0].atlas_uv_bounds,
                    plan.cascades[1].atlas_uv_bounds,
                ],
                splits_and_texel_sizes: [
                    plan.cascades[0].split_far,
                    plan.max_distance,
                    plan.cascades[0].world_texel_size,
                    plan.cascades[1].world_texel_size,
                ],
                bias_and_inv_atlas: [
                    plan.normal_bias_texels,
                    plan.cascades[0].receiver_depth_bias_ndc,
                    1.0 / (plan.atlas_size.x.max(1) as f32),
                    1.0 / (plan.atlas_size.y.max(1) as f32),
                ],
                cascade1_bias_and_fade: [
                    plan.cascades[1].receiver_depth_bias_ndc,
                    fade_start,
                    inv_fade_span,
                    0.0,
                ],
                flags: [
                    1,
                    limits::count(plan.cascade_count, "shadow_cascades")?,
                    limits::count(shadow_dir_idx, "shadow_directional_index")?,
                    u32::from(plan.pcf_3x3),
                ],
            };
            gpu.queue
                .write_buffer(&self.shadow_buffer, 0, bytemuck::bytes_of(&shadow_u));
            self.shadow_ubo_is_disabled = false;
            shadow_ubo_writes += 1;

            self.active_shadow_cascades = plan.cascade_count;
            shadow_passes = limits::count(plan.cascade_count, "shadow_cascades")?;

            for ci in 0..plan.cascade_count {
                let cascade = &plan.cascades[ci];
                self.shadow_viewports[ci] = cascade.viewport_rect;
                let cu = ShadowCascadeUniform {
                    view_proj: cascade.view_proj.to_cols_array_2d(),
                };
                gpu.queue
                    .write_buffer(&sp.cascade_buffers[ci], 0, bytemuck::bytes_of(&cu));
                shadow_ubo_writes += 1;

                self.scratch_shadow.clear();
                for item in &extracted.meshes {
                    if !item.cast_shadows {
                        continue;
                    }
                    if !extracted.report.authored && !assets.owns_handle(&item.mesh) {
                        continue;
                    }
                    let mesh_id = item.mesh.id().raw();
                    let Some(gpu_mesh) = self.cache.get_mesh(mesh_id) else {
                        continue;
                    };

                    for (ordinal, sm) in gpu_mesh.submeshes.iter().enumerate() {
                        let world_aabb = sm.local_aabb.transformed(item.world_matrix);
                        if !cascade.intersects_aabb_shadow_caster(&world_aabb) {
                            continue;
                        }
                        let mat_id = item
                            .materials
                            .get(sm.material_slot)
                            .or_else(|| item.materials.first())
                            .filter(|handle| {
                                extracted.report.authored || assets.owns_handle(handle)
                            })
                            .and_then(|mh| self.cache.lookup_material_id(mh));
                        let gpu_mat = self.cache.get_material(mat_id);
                        if matches!(gpu_mat.alpha_mode, AlphaMode3d::Blend)
                            && !item.blend_shadow_opted_in
                        {
                            continue;
                        }
                        let alpha_mask = matches!(gpu_mat.alpha_mode, AlphaMode3d::Mask(_));
                        let spipeline = ShadowPipelineKey3d {
                            mirrored_cw: item.mirrored,
                            double_sided: gpu_mat.double_sided,
                            alpha_mask,
                        };
                        let material_id = if alpha_mask { mat_id } else { None };
                        self.scratch_shadow.push(PreparedShadowDraw3d {
                            key: self.order.key(
                                item.order_key,
                                ordinal,
                                material_id,
                                mesh_id,
                                sm.first_index,
                                sm.index_count,
                            )?,
                            pipeline: spipeline,
                            mesh_id,
                            first_index: sm.first_index,
                            index_count: sm.index_count,
                            // Opaque shadow draws do not bind `@group(1)`, so clear `material_id`
                            // to coalesce identical mesh submeshes across different materials!
                            material_id,
                            instance: item.instance,
                        });
                    }
                }

                self.scratch_shadow
                    .sort_by_key(|draw| (draw.pipeline.alpha_mask, draw.pipeline, draw.key));

                let indices = limits::instance_range(
                    self.instances.len(),
                    self.scratch_shadow.len(),
                    max_buffer,
                )?;
                for (inst_idx, sdraw) in indices.zip(&self.scratch_shadow) {
                    self.instances.push(sdraw.instance);
                    let can_coalesce = self.shadow_batches[ci].last().is_some_and(|last| {
                        last.pipeline == sdraw.pipeline
                            && last.mesh_id == sdraw.mesh_id
                            && last.first_index == sdraw.first_index
                            && last.index_count == sdraw.index_count
                            && last.material_id == sdraw.material_id
                            && last.instances.end == inst_idx
                    });
                    if can_coalesce {
                        if let Some(last) = self.shadow_batches[ci].last_mut() {
                            last.instances.end = inst_idx + 1;
                        }
                    } else {
                        self.shadow_batches[ci].push(ShadowBatch3d {
                            pipeline: sdraw.pipeline,
                            mesh_id: sdraw.mesh_id,
                            first_index: sdraw.first_index,
                            index_count: sdraw.index_count,
                            material_id: sdraw.material_id,
                            instances: inst_idx..(inst_idx + 1),
                        });
                    }
                }
                for sbatch in &self.shadow_batches[ci] {
                    sp.ensure_variant(&gpu.device, sbatch.pipeline);
                }
                shadow_caster_draws = limits::add(
                    shadow_caster_draws,
                    limits::count(self.shadow_batches[ci].len(), "shadow_draws")?,
                    "shadow_draws",
                )?;
            }
        } else {
            // Immediately release any resident `Depth24Plus` shadow atlas and rebind the `1×1`
            // fallback texture once on transition so disabled/absent frames keep `0` atlas VRAM
            // and perform `0` steady-state `write_buffer` calls on `shadow_buffer`.
            self.shadow_binding.rebind_fallback(
                &gpu.device,
                &self.frame_layout,
                &self.frame_buffer,
                &self.lights_buffer,
                &self.fallback_shadow_view,
                &self.shadow_comp_sampler,
                &self.shadow_buffer,
                &self.atmosphere_buffer,
            );
            if !self.shadow_ubo_is_disabled {
                let disabled_u = Shadow3dUniform::zeroed();
                gpu.queue
                    .write_buffer(&self.shadow_buffer, 0, bytemuck::bytes_of(&disabled_u));
                self.shadow_ubo_is_disabled = true;
                shadow_ubo_writes += 1;
            }
        }

        let draw_calls = limits::add(
            limits::count(self.batches.len(), "draws")?,
            u32::from(self.sky_active),
            "draws",
        )?;
        limits::add(draw_calls, shadow_caster_draws, "total_mesh_draws")?;
        if !self.instances.is_empty() {
            let size = limits::allocation_bytes(
                limits::count(self.instances.len(), "instances")?,
                max_buffer,
            )?;
            if self.instance_buffer.size() < size {
                self.instance_buffer = create_instance_buffer(&gpu.device, size);
            }
            gpu.queue.write_buffer(
                &self.instance_buffer,
                0,
                bytemuck::cast_slice(&self.instances),
            );
        }

        // The colour pass and all shadow cascades share one instance buffer.
        // Allocate attachments only after the combined stream and draw counts fit.
        let stats = match native_plan {
            Some(plan) => self
                .native
                .prepare(gpu, plan, viewport_clear, self.clear_color),
            None => Mesh3dFrameStats {
                msaa_samples: 1,
                requested_samples: 1,
                ..Default::default()
            },
        };
        if let Some((_, plan)) = shadow_selection {
            self.shadow_binding.bind_atlas(
                &gpu.device,
                &self.frame_layout,
                &self.frame_buffer,
                &self.lights_buffer,
                &self.shadow_comp_sampler,
                &self.shadow_buffer,
                &self.atmosphere_buffer,
                plan.atlas_size,
            );
        }
        let target = WorldTarget::from_stats(&stats);
        for batch in &self.batches {
            self.pipelines[target.slot()][batch.pipeline.index()].get_or_insert_with(|| {
                create_mesh3d_pipeline(
                    &gpu.device,
                    &self.shader,
                    &self.pipeline_layout,
                    batch.pipeline,
                    target,
                )
            });
        }
        let sky_pipeline = &mut self.sky_pipelines[target.slot()];
        if sky_enabled && sky_pipeline.is_none() {
            *sky_pipeline = Some(CompiledSkyPipeline3d::new(
                &gpu.device,
                &self.frame_buffer,
                &self.lights_buffer,
                &self.atmosphere_buffer,
                target,
            ));
        }

        let shadow_atlas_bytes = self.shadow_binding.resident_atlas_bytes();

        let sky_drawn = self.sky_active;

        Ok(Mesh3dFrameStats {
            active: true,
            report: extracted.report,
            render_order_rejected: extracted.report.render_order_rejected,
            shadow_caster_id,
            shadow_unplannable: self.warned_unplannable_shadows,
            capped_directional_lights,
            drawn_submeshes: drawn_main_submeshes,
            culled_submeshes,
            draw_calls,
            directional_lights,
            local_lights: packed_local_count,
            culled_local_lights,
            capped_local_lights,
            shadow_passes,
            shadow_caster_draws,
            shadow_pipelines_compiled: self.shadow_pipelines.is_some(),
            shadow_pipeline_variants_compiled: self
                .shadow_pipelines
                .as_ref()
                .map_or(0, CompiledShadowPipelines3d::compiled_variant_count),
            shadow_atlas_bytes,
            shadow_ubo_writes,
            sky_drawn,
            sky_pipeline_compiled: self.sky_pipelines.iter().any(Option::is_some),
            active_fog_density,
            atmosphere_ubo_writes,
            ..stats
        })
    }

    /// Encodes `RenderPhase::Opaque3d` (`Route A2`):
    /// 1. When directional shadows are active, encodes the single-sampled `Depth24Plus` shadow
    ///    atlas prepass (`1` or `2` texel-snapped square cascade viewports, `0` non-zero
    ///    `base_vertex` / `first_instance` draws).
    /// 2. Clears the entire `(W*D + 2) × (H*D + 2)` `SceneTarget` (clearing the `1 px` margin ring)
    ///    and `Depth24Plus` (`1.0`), restricts viewport & scissor to the inner `W*D × H*D` region
    ///    at offset `(1, 1)`, and records all main 3D instanced draws.
    pub fn encode_route_a2(&self, encoder: &mut wgpu::CommandEncoder, scene: &SceneTarget) -> u32 {
        let shadow_draws = self.encode_shadows(encoder);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("opaque_3d_route_a2_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: scene.color_view(),
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: f64::from(self.clear_color.r),
                        g: f64::from(self.clear_color.g),
                        b: f64::from(self.clear_color.b),
                        a: f64::from(self.clear_color.a),
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: scene.depth_view(),
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0),
                    store: wgpu::StoreOp::Discard,
                }),
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        let inner = scene.logical_size().max(UVec2::ONE);
        let m = SceneTarget::MARGIN;
        pass.set_viewport(m as f32, m as f32, inner.x as f32, inner.y as f32, 0.0, 1.0);
        pass.set_scissor_rect(m, m, inner.x, inner.y);

        shadow_draws + self.encode_world(&mut pass)
    }

    fn encode_shadows(&self, encoder: &mut wgpu::CommandEncoder) -> u32 {
        let stride = MeshInstanceGpu::STRIDE;
        let mut total_draws = 0u32;

        if self.active_shadow_cascades > 0
            && let (Some(atlas_view), Some(sp)) =
                (self.shadow_binding.atlas_view(), &self.shadow_pipelines)
        {
            let mut spass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("directional_shadow_3d_atlas_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: atlas_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            for ci in 0..self.active_shadow_cascades {
                let [vx, vy, vw, vh] = self.shadow_viewports[ci];
                spass.set_viewport(vx as f32, vy as f32, vw as f32, vh as f32, 0.0, 1.0);
                spass.set_scissor_rect(vx, vy, vw, vh);

                let mut bound_spipeline: Option<ShadowPipelineKey3d> = None;
                let mut bound_smaterial: Option<Option<u64>> = None;
                let mut bound_smesh: Option<u64> = None;

                for sbatch in &self.shadow_batches[ci] {
                    let Some(gpu_mesh) = self.cache.get_mesh(sbatch.mesh_id) else {
                        continue;
                    };
                    if bound_spipeline != Some(sbatch.pipeline) {
                        let Some(pipe) = (if sbatch.pipeline.alpha_mask {
                            sp.mask_pipelines[sbatch.pipeline.variant_index()].as_ref()
                        } else {
                            sp.opaque_pipelines[sbatch.pipeline.variant_index()].as_ref()
                        }) else {
                            continue;
                        };
                        spass.set_pipeline(pipe);
                        spass.set_bind_group(0, &sp.cascade_bgs[ci], &[]);
                        bound_spipeline = Some(sbatch.pipeline);
                        bound_smaterial = None;
                    }
                    if sbatch.pipeline.alpha_mask && bound_smaterial != Some(sbatch.material_id) {
                        let gpu_mat = self.cache.get_material(sbatch.material_id);
                        spass.set_bind_group(1, &gpu_mat.bind_group, &[]);
                        bound_smaterial = Some(sbatch.material_id);
                    }
                    if bound_smesh != Some(sbatch.mesh_id) {
                        spass.set_vertex_buffer(0, gpu_mesh.vertex_buffer.slice(..));
                        spass.set_index_buffer(
                            gpu_mesh.index_buffer.slice(..),
                            gpu_mesh.index_format,
                        );
                        bound_smesh = Some(sbatch.mesh_id);
                    }
                    let inst_start = u64::from(sbatch.instances.start) * stride;
                    let inst_end = u64::from(sbatch.instances.end) * stride;
                    spass.set_vertex_buffer(1, self.instance_buffer.slice(inst_start..inst_end));
                    spass.draw_indexed(
                        sbatch.first_index..(sbatch.first_index + sbatch.index_count),
                        0,
                        0..(sbatch.instances.end - sbatch.instances.start),
                    );
                    total_draws += 1;
                }
            }
        }

        total_draws
    }

    fn encode_world(&self, pass: &mut wgpu::RenderPass<'_>) -> u32 {
        // Alpha-tested and opaque meshes write depth before the sky. The sky
        // appears behind blended geometry, which is ordered back to front.
        let split = self.opaque_batch_count.min(self.batches.len());
        let mut draws = self.encode_batches(pass, &self.batches[..split]);
        if self.sky_active
            && let Some(sky) = &self.sky_pipelines[WorldTarget::from_stats(&self.stats).slot()]
        {
            pass.set_pipeline(&sky.pipeline);
            pass.set_bind_group(0, &sky.bind_group, &[]);
            pass.draw(0..3, 0..1);
            draws += 1;
        }
        draws + self.encode_batches(pass, &self.batches[split..])
    }

    fn encode_batches(&self, pass: &mut wgpu::RenderPass<'_>, batches: &[InstancedBatch3d]) -> u32 {
        let stride = MeshInstanceGpu::STRIDE;
        let mut total_draws = 0;
        let pipelines = &self.pipelines[WorldTarget::from_stats(&self.stats).slot()];
        let mut bound_pipeline: Option<PipelineKey3d> = None;
        let mut bound_material: Option<Option<u64>> = None;
        let mut bound_mesh: Option<u64> = None;
        for batch in batches {
            let Some(gpu_mesh) = self.cache.get_mesh(batch.mesh_id) else {
                continue;
            };
            if bound_pipeline != Some(batch.pipeline) {
                let index = batch.pipeline.index();
                // Every index in this frame was compiled in prepare_frame.
                let Some(pipeline) = &pipelines[index] else {
                    log::error!(
                        "mesh3d.pipeline: missing variant {index}. Prepare the frame before encoding."
                    );
                    continue;
                };
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, self.shadow_binding.frame_bind_group(), &[]);
                bound_pipeline = Some(batch.pipeline);
            }
            if bound_material != Some(batch.material_id) {
                let gpu_mat = self.cache.get_material(batch.material_id);
                pass.set_bind_group(1, &gpu_mat.bind_group, &[]);
                bound_material = Some(batch.material_id);
            }
            if bound_mesh != Some(batch.mesh_id) {
                pass.set_vertex_buffer(0, gpu_mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(gpu_mesh.index_buffer.slice(..), gpu_mesh.index_format);
                bound_mesh = Some(batch.mesh_id);
            }
            let inst_start = u64::from(batch.instances.start) * stride;
            let inst_end = u64::from(batch.instances.end) * stride;
            pass.set_vertex_buffer(1, self.instance_buffer.slice(inst_start..inst_end));
            // Strictly `base_vertex = 0` and `instances = 0..count` for universal WebGL2 support.
            pass.draw_indexed(
                batch.first_index..(batch.first_index + batch.index_count),
                0,
                0..(batch.instances.end - batch.instances.start),
            );
            total_draws += 1;
        }
        total_draws
    }
}

fn create_shadow_depth_texture(
    device: &wgpu::Device,
    size: UVec2,
    label: &str,
) -> (wgpu::Texture, wgpu::TextureView) {
    // ADR-0010 §4.3 hard invariant: `sample_count == 1` ALWAYS when `TEXTURE_BINDING` is present
    // (`sample_count > 1` + `TEXTURE_BINDING` triggers `glow 0.17` `panic!` on WebGL2).
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size.x.max(1),
            height: size.y.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth24Plus,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

#[allow(clippy::too_many_arguments)]
fn create_frame_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    frame_buffer: &wgpu::Buffer,
    lights_buffer: &wgpu::Buffer,
    shadow_view: &wgpu::TextureView,
    shadow_comp_sampler: &wgpu::Sampler,
    shadow_buffer: &wgpu::Buffer,
    atmosphere_buffer: &wgpu::Buffer,
    rebind_generation: Option<&mut u64>,
) -> wgpu::BindGroup {
    if let Some(gen_counter) = rebind_generation {
        *gen_counter = gen_counter.saturating_add(1);
    }
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mesh3d_frame_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: lights_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(shadow_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(shadow_comp_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: shadow_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: atmosphere_buffer.as_entire_binding(),
            },
        ],
    })
}

fn create_instance_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mesh3d_instance_buf"),
        size,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_shadow3d_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    key: ShadowPipelineKey3d,
    bias: wgpu::DepthBiasState,
) -> wgpu::RenderPipeline {
    let front_face = if key.mirrored_cw {
        wgpu::FrontFace::Cw
    } else {
        wgpu::FrontFace::Ccw
    };
    let cull_mode = if key.double_sided {
        None
    } else {
        Some(wgpu::Face::Back)
    };
    let (vs_entry, fs_entry) = if key.alpha_mask {
        ("vs_shadow_mask", "fs_shadow_mask")
    } else {
        ("vs_shadow_opaque", "fs_shadow_opaque")
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("mesh3d_directional_shadow_pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vs_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[
                Some(wgpu::VertexBufferLayout {
                    array_stride: Vertex3d::STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &VERTEX3D_ATTRIBUTES,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: MeshInstanceGpu::STRIDE,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &INSTANCE3D_ATTRIBUTES,
                }),
            ],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face,
            cull_mode,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth24Plus,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias,
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fs_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_mesh3d_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    key: PipelineKey3d,
    target: WorldTarget,
) -> wgpu::RenderPipeline {
    let front_face = if key.mirrored_cw {
        wgpu::FrontFace::Cw
    } else {
        wgpu::FrontFace::Ccw
    };
    let cull_mode = if key.double_sided {
        None
    } else {
        Some(wgpu::Face::Back)
    };
    let blend = if key.alpha_blend {
        Some(wgpu::BlendState::ALPHA_BLENDING)
    } else {
        None
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("mesh3d_surface_pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[
                Some(wgpu::VertexBufferLayout {
                    array_stride: Vertex3d::STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &VERTEX3D_ATTRIBUTES,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: MeshInstanceGpu::STRIDE,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &INSTANCE3D_ATTRIBUTES,
                }),
            ],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face,
            cull_mode,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: target.depth(),
            depth_write_enabled: Some(!key.alpha_blend),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: target.samples(),
            ..Default::default()
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: SceneTarget::COLOR_FORMAT,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use glam::Vec4;

    use super::*;

    #[test]
    fn limit_error_logs_on_resource_changes_and_retains_each_request() {
        let bytes = Mesh3dLimitError {
            resource: "instance_buffer_bytes",
            requested: Some(80),
            maximum: 64,
        };
        let overflow = Mesh3dLimitError {
            resource: "instances",
            requested: None,
            maximum: u64::from(u32::MAX),
        };
        let mut previous = None;
        for (error, report) in [
            (bytes, true),
            (bytes, false),
            (
                Mesh3dLimitError {
                    requested: Some(96),
                    ..bytes
                },
                false,
            ),
            (overflow, true),
            (overflow, false),
            (bytes, true),
        ] {
            let mut frame = Mesh3dFrameStats::default();
            assert_eq!(frame.record_limit_error(previous, error), report);
            assert_eq!(frame.limit_error, Some(error));
            previous = frame.limit_error;
        }
        let mut recovered = Mesh3dFrameStats::default();
        assert!(recovered.record_limit_error(None, bytes));
    }

    #[test]
    fn uniform_sizes_are_16_byte_webgl2_aligned() {
        assert_eq!(std::mem::size_of::<Frame3dUniform>(), 240);
        assert_eq!(
            std::mem::size_of::<Frame3dUniform>() % std::mem::size_of::<Vec4>(),
            0
        );
        assert_eq!(std::mem::size_of::<LocalLight3dUniform>(), 64);
        assert_eq!(
            std::mem::size_of::<LocalLight3dUniform>() % std::mem::size_of::<Vec4>(),
            0
        );
        assert_eq!(std::mem::size_of::<LightRig3dUniform>(), 2_256);
        assert!(
            std::mem::size_of::<LightRig3dUniform>() <= 16_384,
            "LightRig3dUniform must stay well within WebGL2 MAX_UNIFORM_BLOCK_SIZE (16,384 B)"
        );
        assert_eq!(
            std::mem::size_of::<LightRig3dUniform>() % std::mem::size_of::<Vec4>(),
            0
        );
        assert_eq!(std::mem::size_of::<Shadow3dUniform>(), 256);
        assert_eq!(
            std::mem::size_of::<Shadow3dUniform>() % std::mem::size_of::<Vec4>(),
            0
        );
        assert_eq!(std::mem::size_of::<ShadowCascadeUniform>(), 64);
        assert_eq!(
            std::mem::size_of::<ShadowCascadeUniform>() % std::mem::size_of::<Vec4>(),
            0
        );
        assert_eq!(std::mem::size_of::<Atmosphere3dUniform>(), 128);
        assert_eq!(
            std::mem::size_of::<Atmosphere3dUniform>() % std::mem::size_of::<Vec4>(),
            0
        );
        assert_eq!(VERTEX3D_ATTRIBUTES.len() + INSTANCE3D_ATTRIBUTES.len(), 13);
        let code_only: String = MESH3D_WGSL
            .lines()
            .map(|l| l.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!code_only.contains("textureSampleCompare("));
        assert!(!code_only.contains("texture_depth_2d_array"));
        assert!(code_only.contains("textureSampleCompareLevel("));
    }

    #[cfg(any(windows, target_os = "linux"))]
    #[test]
    fn mesh3d_and_shadow3d_shaders_are_valid_and_webgl2_glsl_es_300_translatable() {
        use wgpu::naga;
        let options = naga::back::glsl::Options {
            version: naga::back::glsl::Version::Embedded {
                version: 300,
                is_webgl: true,
            },
            ..naga::back::glsl::Options::default()
        };
        for (label, src, entries) in [
            (
                "MESH3D_WGSL",
                MESH3D_WGSL,
                &[
                    (naga::ShaderStage::Vertex, "vs_main"),
                    (naga::ShaderStage::Fragment, "fs_main"),
                ][..],
            ),
            (
                "SHADOW3D_WGSL",
                SHADOW3D_WGSL,
                &[
                    (naga::ShaderStage::Vertex, "vs_shadow_opaque"),
                    (naga::ShaderStage::Fragment, "fs_shadow_opaque"),
                    (naga::ShaderStage::Vertex, "vs_shadow_mask"),
                    (naga::ShaderStage::Fragment, "fs_shadow_mask"),
                ][..],
            ),
            (
                "OVERLAY_WGSL",
                crate::composite::OVERLAY_WGSL,
                &[
                    (naga::ShaderStage::Vertex, "vs_main"),
                    (naga::ShaderStage::Fragment, "fs_overlay"),
                ][..],
            ),
            (
                "NATIVE3D_WGSL",
                screen::NATIVE3D_WGSL,
                &[
                    (naga::ShaderStage::Vertex, "vs_fullscreen"),
                    (naga::ShaderStage::Fragment, "fs_background"),
                    (naga::ShaderStage::Fragment, "fs_resample"),
                ][..],
            ),
            (
                "SKY3D_WGSL",
                SKY3D_WGSL,
                &[
                    (naga::ShaderStage::Vertex, "vs_sky"),
                    (naga::ShaderStage::Fragment, "fs_sky"),
                ][..],
            ),
        ] {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{label} parse error: {}", e.emit_to_string(src)));
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label} validation error: {e:?}"));
            for &(stage, entry) in entries {
                let pipeline = naga::back::glsl::PipelineOptions {
                    shader_stage: stage,
                    entry_point: entry.to_owned(),
                    multiview: None,
                };
                let mut glsl = String::new();
                naga::back::glsl::Writer::new(
                    &mut glsl,
                    &module,
                    &info,
                    &options,
                    &pipeline,
                    naga::proc::BoundsCheckPolicies::default(),
                )
                .and_then(|mut w| w.write())
                .unwrap_or_else(|e| panic!("{label}:{entry} GLSL ES 300 failed: {e:?}"));
                assert!(glsl.starts_with("#version 300 es"), "{label}:{entry}");
                for (line_no, line) in glsl.lines().enumerate() {
                    if let Some(rest) = line.split("mix(").nth(1) {
                        assert!(
                            !rest.trim_start().starts_with("ivec")
                                && !rest.trim_start().starts_with("uvec"),
                            "{label}:{entry}: invalid WebGL2 integer vector mix on GLSL line {}: {line}",
                            line_no + 1
                        );
                    }
                    for forbidden in [
                        "findLSB(",
                        "findMSB(",
                        "bitCount(",
                        "bitfieldExtract(",
                        "bitfieldInsert(",
                    ] {
                        assert!(
                            !line.contains(forbidden),
                            "{label}:{entry}: forbidden WebGL2 GLSL ES 3.00 builtin `{forbidden}` on line {}: {line}",
                            line_no + 1
                        );
                    }
                }
            }
        }
    }
}
