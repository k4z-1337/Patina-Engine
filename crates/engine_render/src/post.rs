//! Native-resolution post stack (ADR-0006): `PostTarget`, the `PostView` uniform, and fused `PostResolve`.

use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::{Pod, Zeroable};
use engine_assets::AssetServer;
use glam::{IVec2, UVec2, Vec2};

use crate::bloom::BloomChain;
use crate::fog::FogState;
use crate::gpu::GpuContext;
use crate::lights::{LightInstance, LightsPass, light_instances};
use crate::look::{ActiveLook, ExtractedLight, ExtractedLook, FrameGlobals};
use crate::math::{SceneView, ViewportLayout};
use crate::renderer::ZoomFrame;
use crate::scene_cache::{PerSlot, SlotMask, SlotRef};
use crate::sprite_batch::{GpuTexture, upload_texture};

pub(crate) const POST_RESOLVE_WGSL: &str = concat!(
    include_str!("shaders/fullscreen.wgsl"),
    "\n",
    include_str!("shaders/post_common.wgsl"),
    "\n",
    include_str!("shaders/post_resolve.wgsl")
);

pub const FOG_OFF: u32 = 0;
pub const FOG_FLAT: u32 = 1;
pub const FOG_NOISE: u32 = 2;

/// Process-wide, so bind-group caches keyed on `(post, bloom, noise)` and `SceneTarget`
/// generations never collide (the renderer keeps one scene target per cached scene size).
pub(crate) static LOOK_GENERATION: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_generation() -> u64 {
    LOOK_GENERATION.fetch_add(1, Ordering::Relaxed)
}

/// Native-resolution intermediate: raw sRGB bytes, exactly the output size, no margin.
#[derive(Debug)]
pub struct PostTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: UVec2,
    generation: u64,
}

impl PostTarget {
    pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

    pub fn new(device: &wgpu::Device, size: UVec2) -> Self {
        let size = size.max(UVec2::ONE);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("post_target"),
            size: wgpu::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Self::FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            texture,
            view,
            size,
            generation: next_generation(),
        }
    }

    pub fn ensure_size(&mut self, device: &wgpu::Device, size: UVec2) -> bool {
        if size.max(UVec2::ONE) == self.size {
            return false;
        }
        *self = Self::new(device, size);
        true
    }

    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    pub fn size(&self) -> UVec2 {
        self.size
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }
}

/// `struct PostView` in `post_common.wgsl` (96 bytes, `std140`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PostViewUniform {
    pub surface_size: [f32; 2],   // 0
    pub px_per_logical: [f32; 2], // 8   dst_size / logical_size
    pub dst_origin: [i32; 2],     // 16
    pub dst_size: [i32; 2],       // 24
    pub shift: [i32; 2],          // 32  same value CompositeUniform gets
    pub texel_upscale: i32,       // 40  layout.texel_upscale() or 0 (fractional)
    pub zoom: f32,                // 44  camera.zoom * scene_density (SceneView::zoom)
    pub scene_origin: [f32; 2],   // 48  SceneView::target_origin_texels
    pub sub_texel_frac: [f32; 2], // 56  view.snap.frac
    pub scene_size: [f32; 2],     // 64  layout.scene_size()
    pub _pad: [f32; 2],           // 72
    pub globals: [f32; 4],        // 80  FrameGlobals::to_vec4
}

impl PostViewUniform {
    pub fn new(
        layout: &ViewportLayout,
        view: &SceneView,
        shift: IVec2,
        globals: &FrameGlobals,
    ) -> Self {
        Self {
            surface_size: layout.surface_size.as_vec2().to_array(),
            px_per_logical: (layout.dst_size.as_vec2()
                / layout.logical_size.max(UVec2::ONE).as_vec2())
            .to_array(),
            dst_origin: layout.dst_origin.to_array(),
            dst_size: layout.dst_size.as_ivec2().to_array(),
            shift: shift.to_array(),
            texel_upscale: layout.texel_upscale().unwrap_or(0) as i32,
            zoom: view.zoom as f32,
            scene_origin: view.target_origin_texels().as_vec2().to_array(),
            sub_texel_frac: view.snap.frac.clamp(Vec2::ZERO, Vec2::ONE).to_array(),
            scene_size: layout.scene_size().as_vec2().to_array(),
            _pad: [0.0; 2],
            globals: globals.to_vec4().to_array(),
        }
    }

    fn raw_scale(&self) -> Vec2 {
        (IVec2::from(self.dst_size).as_vec2() / Vec2::from(self.scene_size)).max(Vec2::splat(1e-4))
    }
}

#[doc(hidden)]
pub fn post_pixel_to_texel(u: &PostViewUniform, x: Vec2) -> Vec2 {
    let d = x - IVec2::from(u.dst_origin).as_vec2();
    if u.texel_upscale > 0 {
        (d + IVec2::from(u.shift).as_vec2()) / u.texel_upscale as f32 + Vec2::ONE
    } else {
        d / u.raw_scale() + Vec2::from(u.sub_texel_frac) + Vec2::ONE
    }
}

#[doc(hidden)]
pub fn post_scene_texel(u: &PostViewUniform, p: IVec2) -> Vec2 {
    post_pixel_to_texel(u, p.as_vec2() + 0.5)
}

#[doc(hidden)]
pub fn post_texel_to_pixel(u: &PostViewUniform, t: Vec2) -> Vec2 {
    let o = IVec2::from(u.dst_origin).as_vec2();
    if u.texel_upscale > 0 {
        (t - Vec2::ONE) * u.texel_upscale as f32 - IVec2::from(u.shift).as_vec2() + o
    } else {
        (t - Vec2::ONE - Vec2::from(u.sub_texel_frac)) * u.raw_scale() + o
    }
}

#[doc(hidden)]
pub fn post_texel_to_world(u: &PostViewUniform, t: Vec2) -> Vec2 {
    (Vec2::from(u.scene_origin) + t) / u.zoom
}

#[doc(hidden)]
pub fn post_world_to_texel(u: &PostViewUniform, w: Vec2) -> Vec2 {
    w * u.zoom - Vec2::from(u.scene_origin)
}

/// `[min, max)` of `aperture ∩ output`.
#[doc(hidden)]
pub fn post_visible_rect(u: &PostViewUniform) -> (IVec2, IVec2) {
    let o = IVec2::from(u.dst_origin);
    (
        o.max(IVec2::ZERO),
        (o + IVec2::from(u.dst_size)).min(Vec2::from(u.surface_size).as_ivec2()),
    )
}

#[doc(hidden)]
pub fn post_logical_px_from_edge(u: &PostViewUniform, p: IVec2) -> Option<f32> {
    let (lo, hi) = post_visible_rect(u);
    if p.cmplt(lo).any() || p.cmpge(hi).any() {
        return None;
    }
    let l = ((p - lo).min(hi - IVec2::ONE - p).as_vec2() / Vec2::from(u.px_per_logical)).floor();
    Some(l.x.min(l.y))
}

#[doc(hidden)]
pub fn vignette_alpha(edge_opacity: f32, width: f32, logical_px_from_edge: f32) -> f32 {
    edge_opacity * (1.0 - logical_px_from_edge / width.max(1.0)).max(0.0)
}

/// The vignette ramp width (`VignetteSettings::width`, logical px of the unzoomed layout) in
/// logical px of a frame drawn at composite scale `scale` instead of `base_scale`:
/// `max(width · S / S', 1)`, so the ramp keeps its on-screen width under a zoom step. The
/// identity (`max(width, 1)`) when the scales are equal.
#[doc(hidden)]
pub fn vignette_width_for_zoom(width: f32, base_scale: u32, scale: u32) -> f32 {
    if base_scale == scale || scale == 0 {
        return width.max(1.0);
    }
    (width * base_scale as f32 / scale as f32).max(1.0)
}

/// `[x, y, w, h]` of the overlap of two scissor rectangles (zero-sized when they do not meet).
pub(crate) fn intersect_scissor(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    let lo = |i: usize| a[i].max(b[i]);
    let hi = |i: usize| (a[i] + a[i + 2]).min(b[i] + b[i + 2]);
    let (x, y) = (lo(0), lo(1));
    [x, y, hi(0).saturating_sub(x), hi(1).saturating_sub(y)]
}

/// `ResolveParams` in `post_resolve.wgsl` (112 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PostResolveUniform {
    pub flags: [u32; 4],                  // 0
    pub bloom_l0: [f32; 4],               // 16
    pub bloom_params: [f32; 4],           // 32
    pub fog_color_opacity: [f32; 4],      // 48
    pub fog_params: [f32; 4],             // 64
    pub vignette_color_opacity: [f32; 4], // 80
    pub vignette_params: [f32; 4],        // 96
}

pub(crate) fn fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    layouts: &[Option<&wgpu::BindGroupLayout>],
    fragment: &str,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: layouts,
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_fullscreen"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fragment),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

pub(crate) fn fullscreen_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &'static str,
    target_view: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
    pipeline: &wgpu::RenderPipeline,
    bind_groups: &[&wgpu::BindGroup],
    scissor: Option<[u32; 4]>,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    for (i, bg) in bind_groups.iter().enumerate() {
        pass.set_bind_group(i as u32, *bg, &[]); // bounded by the pipeline's max_bind_groups
    }
    if let Some([x, y, w, h]) = scissor {
        pass.set_scissor_rect(x, y, w, h);
    }
    pass.draw(0..3, 0..1);
}

pub(crate) struct PostFrame<'a> {
    pub world2d: bool,
    #[cfg(feature = "mesh3d")]
    pub native_3d: bool,
    pub layout: &'a ViewportLayout,
    /// The unzoomed aperture, scale and bar clear while a zoom step is drawn.
    pub zoom: Option<&'a ZoomFrame>,
    pub slot: SlotRef,
    pub srgb_output: bool,
    pub output_format: wgpu::TextureFormat,
    pub view: &'a SceneView,
    pub shift: IVec2,
    pub scene_target_size: UVec2,
    pub look: &'a ExtractedLook,
    pub active: &'a ActiveLook,
    pub lights: &'a [ExtractedLight],
    pub assets: &'a AssetServer,
}

// Match the actual uniform flags so a new resolve effect defaults to the full shader.
// Forced targets include debug captures and custom effects.
fn raw_lights_resolve(
    world2d: bool,
    lights: u32,
    forced: bool,
    format: wgpu::TextureFormat,
    flags: [u32; 4],
) -> bool {
    world2d
        && lights > 0
        && !forced
        && matches!(
            format,
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
        )
        && flags == [0; 4]
}

/// What the last `prepare` decided (read by `LookPasses` for `LookFrameStats`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PostFrameState {
    raw_lights: bool,
    pub in_use: bool,
    pub lights: u32,
    pub bloom_levels: u32,
    pub scissor: [u32; 4],
    pub passes: u32,
    /// Resolve binding index for a scene slot or the fifth, native output slot.
    pub slot: usize,
    /// While a zoom step is drawn: the resolve's scissor (the unzoomed aperture) and clear
    /// (the bar colour). `None`: clear to black, no scissor.
    pub zoom_resolve: Option<([u32; 4], wgpu::Color)>,
}

#[derive(Debug)]
struct PostCore {
    target: PostTarget,
    post_view_buffer: wgpu::Buffer,
    post_view_bgl: wgpu::BindGroupLayout,
    post_view_bg: wgpu::BindGroup,
    resolve_shader: wgpu::ShaderModule,
    resolve_bgl: wgpu::BindGroupLayout,
    resolve_buffer: wgpu::Buffer,
    resolve_pipelines: Vec<(wgpu::TextureFormat, bool, wgpu::RenderPipeline)>,
    /// Each scene slot can cache its own resolve binding. Native frames share a
    /// fifth slot at output size across zoom steps. Keys track post target, bloom
    /// and noise generations. `PostStack::prepare` drops bindings that still read
    /// a replaced post target or noise texture in any slot.
    resolve_bgs: PerSlot<((u64, u64, u64), wgpu::BindGroup)>,
    resolve_allocations: u64,
    linear: wgpu::Sampler,
    dummy: GpuTexture,
}

impl PostCore {
    fn new(gpu: &GpuContext, initial_size: UVec2) -> Self {
        let device = &gpu.device;
        let target = PostTarget::new(device, initial_size);
        let post_view_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("post_view_uniform"),
            size: std::mem::size_of::<PostViewUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let post_view_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post_view_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(96),
                },
                count: None,
            }],
        });
        let post_view_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post_view_bg"),
            layout: &post_view_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: post_view_buffer.as_entire_binding(),
            }],
        });
        let resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post_resolve_shader"),
            source: wgpu::ShaderSource::Wgsl(POST_RESOLVE_WGSL.into()),
        });
        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post_resolve_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(96),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(112),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("post_resolve_uniform"),
            size: std::mem::size_of::<PostResolveUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("bloom_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let dummy = upload_texture(
            gpu,
            "post_dummy_1x1",
            UVec2::ONE,
            wgpu::TextureFormat::Rgba8Unorm,
            &[0, 0, 0, 255],
        )
        .expect("1x1 dummy texture must fit");
        Self {
            target,
            post_view_buffer,
            post_view_bgl,
            post_view_bg,
            resolve_shader,
            resolve_bgl,
            resolve_buffer,
            resolve_pipelines: Vec::new(),
            resolve_bgs: PerSlot::default(),
            resolve_allocations: 0,
            linear,
            dummy,
        }
    }

    fn ensure_resolve_pipeline(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        raw_lights: bool,
    ) {
        if self.resolve_pipeline(format, raw_lights).is_some() {
            return;
        }
        let pipe = fullscreen_pipeline(
            device,
            "post_resolve_pipeline",
            &self.resolve_shader,
            &[Some(&self.resolve_bgl)],
            if raw_lights {
                "fs_post_resolve_raw"
            } else {
                "fs_post_resolve"
            },
            format,
            None,
        );
        self.resolve_pipelines.push((format, raw_lights, pipe));
    }

    fn resolve_pipeline(
        &self,
        format: wgpu::TextureFormat,
        raw_lights: bool,
    ) -> Option<&wgpu::RenderPipeline> {
        self.resolve_pipelines
            .iter()
            .find(|(f, raw, _)| *f == format && *raw == raw_lights)
            .map(|(_, _, p)| p)
    }
}

impl PostStack {
    pub(crate) fn prepare(&mut self, gpu: &GpuContext, f: &PostFrame<'_>) -> bool {
        let s = &f.look.settings;
        let density = f.layout.scene_density.max(1);
        let has_lights = if f.active.lights {
            light_instances(
                f.lights,
                s.lights.intensity,
                f.view,
                &mut self.light_scratch,
            );
            !self.light_scratch.is_empty()
        } else {
            self.light_scratch.clear();
            false
        };
        let (bloom, fog, vignette) = (f.active.bloom, f.active.fog, f.active.vignette);
        let wanted = has_lights || bloom || fog || vignette || f.active.force_post_target;

        let u_view = PostViewUniform::new(f.layout, f.view, f.shift, &f.look.globals);
        #[cfg(feature = "mesh3d")]
        let overlay_view = u_view;
        #[cfg(feature = "mesh3d")]
        let (u_view, density) = if f.native_3d {
            let Some(scissor) = native::post_aperture(f.layout, f.zoom) else {
                self.frame = PostFrameState::default();
                return false;
            };
            (native::PostView3d::new(u_view, scissor, f.zoom).uniform, 1)
        } else {
            (u_view, density)
        };
        let (vis_lo, vis_hi) = post_visible_rect(&u_view);
        let empty_vis = vis_lo.x >= vis_hi.x || vis_lo.y >= vis_hi.y;
        let oversize = f.layout.surface_size.max_element() > gpu.max_texture_dimension();
        if oversize && !self.warned_oversize {
            log::warn!(
                "engine_render: surface {}x{} exceeds max texture dimension {}; post stack skipped",
                f.layout.surface_size.x,
                f.layout.surface_size.y,
                gpu.max_texture_dimension()
            );
            self.warned_oversize = true;
        }
        if !wanted || empty_vis || oversize {
            self.frame = PostFrameState::default();
            return false;
        }

        let core = self
            .core
            .get_or_insert_with(|| PostCore::new(gpu, f.layout.surface_size));
        core.target.ensure_size(&gpu.device, f.layout.surface_size);
        gpu.queue
            .write_buffer(&core.post_view_buffer, 0, bytemuck::bytes_of(&u_view));

        #[cfg(feature = "mesh3d")]
        {
            // Native frames keep the post target active even without bloom.
            if let Some(chain) = self.bloom.as_mut() {
                chain.retain_source(core.target.generation());
            }
            self.native_3d = f.native_3d;
            if f.native_3d && has_lights {
                self.overlay
                    .get_or_insert_with(|| native::OverlayView::new(gpu, &core.post_view_bgl))
                    .upload(gpu, &overlay_view);
            }
        }

        let n_lights = if has_lights {
            self.lights
                .get_or_insert_with(|| LightsPass::new(gpu, &core.post_view_bgl))
                .upload(gpu, &self.light_scratch)
        } else {
            0
        };

        let (l0, anchor, bloom_levels) = if bloom {
            self.bloom
                .get_or_insert_with(|| BloomChain::new(gpu))
                .prepare(
                    gpu,
                    &s.bloom,
                    f.slot,
                    f.scene_target_size,
                    density,
                    f.view.target_origin_texels(),
                    &core.target,
                    &core.post_view_buffer,
                    &core.linear,
                    #[cfg(feature = "mesh3d")]
                    f.native_3d,
                )
        } else {
            (UVec2::ZERO, IVec2::ZERO, 0)
        };

        let has_noise = fog && self.fog.noise_view(gpu, &s.fog, f.assets).is_some();
        let noise_size = self.fog.noise_size().unwrap_or(UVec2::ONE);
        self.fog.advance(
            &s.fog,
            noise_size,
            f.look.globals.delta,
            f.look.reduced_motion,
        );

        let (fc, vc) = (s.fog.color, s.vignette.color);
        // The ramp keeps its on-screen width under a zoom step (logical px scale by S / S').
        let vignette_width = match f.zoom {
            #[cfg(feature = "mesh3d")]
            Some(_) if f.native_3d => s.vignette.width.max(1.0),
            Some(z) => vignette_width_for_zoom(s.vignette.width, z.base_scale, f.layout.scale),
            None => s.vignette.width.max(1.0),
        };
        let off = self.fog.snapped_offset(f.view.zoom);
        let u_res = PostResolveUniform {
            flags: [
                u32::from(f.srgb_output),
                u32::from(bloom),
                if !fog {
                    FOG_OFF
                } else if has_noise {
                    FOG_NOISE
                } else {
                    FOG_FLAT
                },
                u32::from(vignette),
            ],
            bloom_l0: [l0.x as f32, l0.y as f32, anchor.x as f32, anchor.y as f32],
            bloom_params: [density as f32, s.bloom.intensity, 0.0, 0.0],
            fog_color_opacity: [fc.r, fc.g, fc.b, s.fog.opacity.clamp(0.0, 1.0)],
            fog_params: [
                off.x,
                off.y,
                s.fog.noise_world_px.max(1.0 / f.view.zoom.max(1) as f32),
                0.0,
            ],
            vignette_color_opacity: [vc.r, vc.g, vc.b, s.vignette.edge_opacity.clamp(0.0, 1.0)],
            vignette_params: [vignette_width, 0.0, 0.0, 0.0],
        };
        gpu.queue
            .write_buffer(&core.resolve_buffer, 0, bytemuck::bytes_of(&u_res));

        let raw_lights = raw_lights_resolve(
            f.world2d,
            n_lights,
            f.active.force_post_target,
            f.output_format,
            u_res.flags,
        );
        core.ensure_resolve_pipeline(&gpu.device, f.output_format, raw_lights);
        let bloom_gen = if bloom {
            self.bloom.as_ref().map_or(0, BloomChain::generation)
        } else {
            0
        };
        let noise_gen = if has_noise {
            self.fog.noise_generation()
        } else {
            0
        };
        let bg_key = (core.target.generation(), bloom_gen, noise_gen);
        // The post target and the fog noise are shared by every slot. Once one of them is
        // replaced (a surface resize that keeps the scene size, a new noise image), the other
        // slots' resolve bind groups would keep the old texture alive until those slots are
        // drawn again, so they are dropped now (and rebuilt on their next frame).
        core.resolve_bgs
            .retain(|((target, _, noise), _)| *target == bg_key.0 && *noise == bg_key.2);
        if core
            .resolve_bgs
            .get(f.slot.index)
            .is_none_or(|(k, _)| *k != bg_key)
        {
            let bloom_view = if bloom {
                self.bloom
                    .as_ref()
                    .and_then(BloomChain::level0_view)
                    .unwrap_or(&core.dummy.view)
            } else {
                &core.dummy.view
            };
            let fog_view = if has_noise {
                self.fog.cached_view().unwrap_or(&core.dummy.view)
            } else {
                &core.dummy.view
            };
            let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("post_resolve_bg"),
                layout: &core.resolve_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: core.post_view_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: core.resolve_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(core.target.view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(bloom_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(fog_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&core.linear),
                    },
                ],
            });
            core.resolve_bgs.set(f.slot.index, (bg_key, bg));
            core.resolve_allocations += 1;
        }

        // Visible edges are clipped to the surface and have non-negative extents.
        let visible = [
            vis_lo.x as u32,
            vis_lo.y as u32,
            (vis_hi.x - vis_lo.x) as u32,
            (vis_hi.y - vis_lo.y) as u32,
        ];
        // Under a zoom step nothing is drawn outside the unzoomed aperture: those pixels keep
        // the bar colour of the composite and resolve clears.
        let scissor = match f.zoom {
            Some(z) => intersect_scissor(visible, z.base_scissor),
            None => visible,
        };
        let passes = u32::from(n_lights > 0) + if bloom { 2 * bloom_levels - 1 } else { 0 } + 1;
        self.frame = PostFrameState {
            raw_lights,
            in_use: true,
            lights: n_lights,
            bloom_levels,
            scissor,
            passes,
            slot: f.slot.index,
            zoom_resolve: f.zoom.map(|z| (z.base_scissor, z.bar_clear)),
        };
        true
    }

    /// Drops the bloom chains and resolve bind groups of the evicted scene-cache slots.
    pub(crate) fn evict_slots(&mut self, mask: SlotMask) {
        if let Some(bloom) = self.bloom.as_mut() {
            bloom.evict_slots(mask);
        }
        if let Some(core) = self.core.as_mut() {
            core.resolve_bgs.evict(mask);
        }
    }

    /// Slot-keyed resources created so far (bloom chains and resolve bind groups).
    pub(crate) fn allocations(&self) -> u64 {
        self.bloom.as_ref().map_or(0, BloomChain::allocations)
            + self.core.as_ref().map_or(0, |c| c.resolve_allocations)
    }

    pub(crate) fn encode_lights(&self, encoder: &mut wgpu::CommandEncoder) -> u32 {
        if self.frame.lights == 0 || self.frame.scissor[2] == 0 || self.frame.scissor[3] == 0 {
            return 0;
        }
        let (Some(core), Some(lights)) = (&self.core, &self.lights) else {
            return 0;
        };
        #[cfg(feature = "mesh3d")]
        if self.native_3d
            && let Some(overlay) = &self.overlay
        {
            return lights.encode(
                encoder,
                core.target.view(),
                &overlay.bind_group,
                self.frame.scissor,
            );
        }
        lights.encode(
            encoder,
            core.target.view(),
            &core.post_view_bg,
            self.frame.scissor,
        )
    }

    pub(crate) fn encode_bloom(&self, encoder: &mut wgpu::CommandEncoder) -> u32 {
        if self.frame.bloom_levels == 0 {
            return 0;
        }
        let Some(bloom) = &self.bloom else {
            return 0;
        };
        bloom.encode(encoder)
    }

    pub(crate) fn encode_resolve(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        output: &wgpu::TextureView,
        format: wgpu::TextureFormat,
    ) -> u32 {
        if !self.frame.in_use {
            return 0;
        }
        let Some(core) = &self.core else {
            return 0;
        };
        let (Some(pipe), Some((_, bg))) = (
            core.resolve_pipeline(format, self.frame.raw_lights),
            core.resolve_bgs.get(self.frame.slot),
        ) else {
            return 0;
        };
        // Unzoomed: every pixel is written (bars pass through from the post target). Under a
        // zoom step the bars outside the unzoomed aperture come from the clear.
        let (clear, scissor) = match self.frame.zoom_resolve {
            Some((scissor, clear)) => (clear, Some(scissor)),
            None => (wgpu::Color::BLACK, None),
        };
        fullscreen_pass(
            encoder,
            "post_resolve_pass",
            output,
            wgpu::LoadOp::Clear(clear),
            pipe,
            &[bg],
            scissor,
        );
        1
    }

    pub(crate) fn frame(&self) -> &PostFrameState {
        &self.frame
    }

    pub(crate) fn target(&self) -> Option<&PostTarget> {
        self.core.as_ref().map(|c| &c.target)
    }

    pub(crate) fn target_view(&self) -> Option<&wgpu::TextureView> {
        self.core.as_ref().map(|c| c.target.view())
    }

    pub(crate) fn bloom_level0(&self) -> Option<&wgpu::Texture> {
        self.bloom.as_ref().and_then(BloomChain::level0_texture)
    }

    /// Bytes of the post target and the bloom chains held now.
    #[cfg(feature = "mesh3d")]
    pub(crate) fn target_bytes(&self) -> u64 {
        self.target()
            .map_or(0, |t| crate::gpu::texture_bytes(t.texture()))
            + self.bloom.as_ref().map_or(0, BloomChain::target_bytes)
    }

    pub(crate) fn invalidate_image(&mut self, id: u64) {
        self.fog.invalidate_image(id);
    }
}

#[derive(Debug, Default)]
pub(crate) struct PostStack {
    core: Option<PostCore>,
    lights: Option<LightsPass>,
    bloom: Option<BloomChain>,
    fog: FogState,
    light_scratch: Vec<LightInstance>,
    frame: PostFrameState,
    warned_oversize: bool,
    #[cfg(feature = "mesh3d")]
    overlay: Option<native::OverlayView>,
    #[cfg(feature = "mesh3d")]
    native_3d: bool,
}

#[cfg(feature = "mesh3d")]
mod native;

#[cfg(test)]
mod tests {
    use engine_core::{ScalingMode, ViewportConfig};

    use super::*;
    use crate::math::{composite_sharp_bilinear_sample, composite_source_texel, sub_pixel_shift};

    #[test]
    fn post_view_uniform_matches_wgsl_layout() {
        assert_eq!(std::mem::size_of::<PostViewUniform>(), 96);
        assert_eq!(std::mem::offset_of!(PostViewUniform, surface_size), 0);
        assert_eq!(std::mem::offset_of!(PostViewUniform, px_per_logical), 8);
        assert_eq!(std::mem::offset_of!(PostViewUniform, dst_origin), 16);
        assert_eq!(std::mem::offset_of!(PostViewUniform, dst_size), 24);
        assert_eq!(std::mem::offset_of!(PostViewUniform, shift), 32);
        assert_eq!(std::mem::offset_of!(PostViewUniform, texel_upscale), 40);
        assert_eq!(std::mem::offset_of!(PostViewUniform, zoom), 44);
        assert_eq!(std::mem::offset_of!(PostViewUniform, scene_origin), 48);
        assert_eq!(std::mem::offset_of!(PostViewUniform, sub_texel_frac), 56);
        assert_eq!(std::mem::offset_of!(PostViewUniform, scene_size), 64);
        assert_eq!(std::mem::offset_of!(PostViewUniform, globals), 80);
    }

    #[test]
    fn raw_lights_resolve_is_limited_to_plain_2d_lights() {
        use wgpu::TextureFormat::{
            Bgra8Unorm, Bgra8UnormSrgb, Rgba8Unorm, Rgba8UnormSrgb, Rgba16Float,
        };
        for format in [Rgba8Unorm, Bgra8Unorm] {
            assert!(raw_lights_resolve(true, 1, false, format, [0; 4]));
            assert!(!raw_lights_resolve(false, 1, false, format, [0; 4]));
            assert!(!raw_lights_resolve(true, 0, false, format, [0; 4]));
            assert!(!raw_lights_resolve(true, 1, true, format, [0; 4]));
            for flag in 0..4 {
                let mut flags = [0; 4];
                flags[flag] = 1;
                assert!(!raw_lights_resolve(true, 1, false, format, flags));
            }
        }
        for format in [Rgba8UnormSrgb, Bgra8UnormSrgb, Rgba16Float] {
            assert!(!raw_lights_resolve(true, 1, false, format, [0; 4]));
        }
    }

    #[test]
    fn post_resolve_uniform_matches_wgsl_layout() {
        assert_eq!(std::mem::size_of::<PostResolveUniform>(), 112);
        assert_eq!(std::mem::offset_of!(PostResolveUniform, flags), 0);
        assert_eq!(std::mem::offset_of!(PostResolveUniform, bloom_l0), 16);
        assert_eq!(std::mem::offset_of!(PostResolveUniform, bloom_params), 32);
        assert_eq!(
            std::mem::offset_of!(PostResolveUniform, fog_color_opacity),
            48
        );
        assert_eq!(std::mem::offset_of!(PostResolveUniform, fog_params), 64);
        assert_eq!(
            std::mem::offset_of!(PostResolveUniform, vignette_color_opacity),
            80
        );
        assert_eq!(
            std::mem::offset_of!(PostResolveUniform, vignette_params),
            96
        );
    }

    fn sweep_coords(limit: i32) -> Vec<i32> {
        let mut xs: Vec<i32> = (0..24.min(limit))
            .chain((limit - 24).max(0)..limit)
            .chain((0..limit).step_by(7))
            .collect();
        xs.sort_unstable();
        xs.dedup();
        xs
    }

    #[test]
    fn post_scene_texel_floors_to_the_composite_texel() {
        let int_cases = [
            (
                ViewportConfig {
                    internal_size: UVec2::new(640, 360),
                    scaling_mode: ScalingMode::Letterbox,
                    ..ViewportConfig::default()
                },
                UVec2::new(1930, 1090),
                Vec2::new(320.5, 180.25),
            ),
            (
                ViewportConfig {
                    internal_size: UVec2::new(640, 360),
                    scaling_mode: ScalingMode::Letterbox,
                    ..ViewportConfig::default()
                },
                UVec2::new(1930, 1090),
                Vec2::new(320.0, 180.0),
            ),
            (
                ViewportConfig {
                    internal_size: UVec2::new(640, 360),
                    scaling_mode: ScalingMode::Expand,
                    min_view_size: Some(UVec2::new(568, 320)),
                    max_view_size: Some(UVec2::new(880, 400)),
                    ..ViewportConfig::default()
                },
                UVec2::new(1930, 1090),
                Vec2::new(320.5, 180.25),
            ),
            (
                ViewportConfig {
                    internal_size: UVec2::new(640, 360),
                    scaling_mode: ScalingMode::Letterbox,
                    scene_density: 2,
                    ..ViewportConfig::default()
                },
                UVec2::new(3840, 2160),
                Vec2::new(320.25, 180.5),
            ),
        ];

        for (cfg, surf, cam) in int_cases {
            let layout = ViewportLayout::compute(&cfg, surf);
            let density = layout.scene_density.max(1);
            let view = SceneView::new(cam, density, layout.scene_size());
            let shift = layout
                .texel_upscale()
                .map_or(IVec2::ZERO, |ts| sub_pixel_shift(view.snap.frac, ts));
            let u = PostViewUniform::new(&layout, &view, shift, &FrameGlobals::default());
            for y in sweep_coords(surf.y as i32) {
                for x in sweep_coords(surf.x as i32) {
                    let p = IVec2::new(x, y);
                    let edge = post_logical_px_from_edge(&u, p);
                    let comp = composite_source_texel(&layout, shift, p);
                    assert_eq!(edge.is_some(), comp.is_some(), "bar mismatch at {p:?}");
                    if edge.is_some() {
                        assert_eq!(
                            Some(post_scene_texel(&u, p).floor().as_ivec2()),
                            comp,
                            "texel mismatch at {p:?}"
                        );
                    }
                }
            }
        }

        // Fractional 960x540: matches nearest tap of `composite_sharp_bilinear_sample`.
        let frac_cfg = ViewportConfig {
            internal_size: UVec2::new(640, 360),
            scaling_mode: ScalingMode::Expand,
            min_view_size: Some(UVec2::new(568, 320)),
            max_view_size: Some(UVec2::new(880, 400)),
            sharp_upscale_below_scale: Some(2),
            ..ViewportConfig::default()
        };
        let surf = UVec2::new(960, 540);
        let layout = ViewportLayout::compute(&frac_cfg, surf);
        assert!(layout.is_fractional_upscale());
        let view = SceneView::new(Vec2::new(320.25, 180.5), 1, layout.scene_size());
        let u = PostViewUniform::new(&layout, &view, IVec2::ZERO, &FrameGlobals::default());
        let max_t = layout.scene_target_size().as_ivec2() - IVec2::ONE;
        for y in sweep_coords(surf.y as i32) {
            for x in sweep_coords(surf.x as i32) {
                let p = IVec2::new(x, y);
                let (t0, t1, f_sharp) =
                    composite_sharp_bilinear_sample(&layout, view.snap.frac, p).unwrap();
                let nearest = IVec2::new(
                    if f_sharp.x < 0.5 { t0.x } else { t1.x },
                    if f_sharp.y < 0.5 { t0.y } else { t1.y },
                );
                let got = post_scene_texel(&u, p)
                    .floor()
                    .as_ivec2()
                    .clamp(IVec2::ONE, max_t);
                assert_eq!(got, nearest, "fractional 960x540 at {p:?}");
            }
        }
    }

    #[test]
    fn post_texel_pixel_round_trip() {
        for (cfg, surf) in [
            (
                ViewportConfig {
                    internal_size: UVec2::new(640, 360),
                    scaling_mode: ScalingMode::Letterbox,
                    ..ViewportConfig::default()
                },
                UVec2::new(1930, 1090),
            ),
            (
                ViewportConfig {
                    internal_size: UVec2::new(640, 360),
                    scaling_mode: ScalingMode::Expand,
                    sharp_upscale_below_scale: Some(2),
                    ..ViewportConfig::default()
                },
                UVec2::new(960, 540),
            ),
        ] {
            let layout = ViewportLayout::compute(&cfg, surf);
            let view = SceneView::new(Vec2::new(320.5, 180.25), 1, layout.scene_size());
            let shift = layout
                .texel_upscale()
                .map_or(IVec2::ZERO, |ts| sub_pixel_shift(view.snap.frac, ts));
            let u = PostViewUniform::new(&layout, &view, shift, &FrameGlobals::default());
            for i in 0..40 {
                let x = Vec2::new(20.0 + i as f32 * 13.7, 15.0 + i as f32 * 9.3);
                let rt = post_texel_to_pixel(&u, post_pixel_to_texel(&u, x));
                assert!((rt - x).length() < 1e-3, "rt={rt:?} vs {x:?}");
                let w = Vec2::new(-50.0 + i as f32 * 7.1, 12.0 + i as f32 * 5.9);
                let rw = post_texel_to_world(&u, post_world_to_texel(&u, w));
                assert!((rw - w).length() < 1e-3, "rw={rw:?} vs {w:?}");
            }
        }
    }

    #[test]
    fn visible_rect_and_logical_edge_distance() {
        let cfg = ViewportConfig {
            internal_size: UVec2::new(640, 360),
            scaling_mode: ScalingMode::Letterbox,
            ..ViewportConfig::default()
        };
        let layout = ViewportLayout::compute(&cfg, UVec2::new(1930, 1090));
        let view = SceneView::new(Vec2::new(320.0, 180.0), 1, layout.scene_size());
        let u = PostViewUniform::new(&layout, &view, IVec2::ZERO, &FrameGlobals::default());
        assert_eq!(
            post_visible_rect(&u),
            (IVec2::new(5, 5), IVec2::new(1925, 1085))
        );
        assert_eq!(post_logical_px_from_edge(&u, IVec2::new(5, 500)), Some(0.0));
        assert_eq!(post_logical_px_from_edge(&u, IVec2::new(7, 500)), Some(0.0));
        assert_eq!(post_logical_px_from_edge(&u, IVec2::new(8, 500)), Some(1.0));
        assert_eq!(post_logical_px_from_edge(&u, IVec2::new(4, 500)), None);

        let exp_cfg = ViewportConfig {
            scaling_mode: ScalingMode::Expand,
            ..cfg.clone()
        };
        let exp_layout = ViewportLayout::compute(&exp_cfg, UVec2::new(1930, 1090));
        let exp_view = SceneView::new(Vec2::new(320.0, 180.0), 1, exp_layout.scene_size());
        let exp_u = PostViewUniform::new(
            &exp_layout,
            &exp_view,
            IVec2::ZERO,
            &FrameGlobals::default(),
        );
        assert_eq!(
            post_logical_px_from_edge(&exp_u, IVec2::new(0, 0)),
            Some(0.0)
        );

        let frac_cfg = ViewportConfig {
            scaling_mode: ScalingMode::Expand,
            min_view_size: Some(UVec2::new(568, 320)),
            max_view_size: Some(UVec2::new(880, 400)),
            sharp_upscale_below_scale: Some(2),
            ..cfg
        };
        let frac_layout = ViewportLayout::compute(&frac_cfg, UVec2::new(960, 540));
        let frac_view = SceneView::new(Vec2::new(320.0, 180.0), 1, frac_layout.scene_size());
        let frac_u = PostViewUniform::new(
            &frac_layout,
            &frac_view,
            IVec2::ZERO,
            &FrameGlobals::default(),
        );
        assert_eq!(
            post_logical_px_from_edge(&frac_u, IVec2::new(2, 270)),
            Some(1.0)
        );
    }

    #[test]
    fn scissor_intersection() {
        assert_eq!(
            intersect_scissor([0, 50, 1600, 801], [0, 50, 1600, 800]),
            [0, 50, 1600, 800]
        );
        assert_eq!(
            intersect_scissor([10, 10, 5, 5], [12, 0, 100, 12]),
            [12, 10, 3, 2]
        );
        assert_eq!(intersect_scissor([0, 0, 5, 5], [6, 6, 2, 2])[2..], [0, 0]);
    }

    /// Under a zoom step the vignette width scales by `S / S'` (it is given in logical px):
    /// along the middle row and column of every zoomed layout of the D 1 / D 2 tables, the ramp
    /// ends within `S'` px of the unzoomed ramp end and the per-pixel alpha differs by at most
    /// one zoomed logical step (`opacity / width'`). The shader floors the edge distance in
    /// whole logical px, which is what both sides use here.
    #[test]
    fn vignette_keeps_its_on_screen_width_under_zoom() {
        let cfg = |density| ViewportConfig {
            internal_size: UVec2::new(640, 360),
            scaling_mode: ScalingMode::Expand,
            min_view_size: Some(UVec2::new(568, 320)),
            max_view_size: Some(UVec2::new(880, 400)),
            sharp_upscale_below_scale: Some(2),
            scene_density: density,
            ..ViewportConfig::default()
        };
        assert_eq!(vignette_width_for_zoom(40.0, 3, 3), 40.0);
        assert_eq!(vignette_width_for_zoom(40.0, 3, 4), 30.0);
        assert_eq!(vignette_width_for_zoom(0.5, 3, 4), 1.0);
        let (opacity, width) = (42.0 / 255.0, 40.0);
        let mut checked = 0;
        for (w, h) in [(1600, 900), (1920, 1080), (2560, 1440), (3840, 2160)] {
            for density in [1u32, 2] {
                let l = ViewportLayout::compute(&cfg(density), UVec2::new(w, h));
                let uniform = |layout: &ViewportLayout| {
                    let view =
                        SceneView::new(Vec2::new(500.25, 300.5), density, layout.scene_size());
                    let shift = layout
                        .texel_upscale()
                        .map_or(IVec2::ZERO, |ts| sub_pixel_shift(view.snap.frac, ts));
                    PostViewUniform::new(layout, &view, shift, &FrameGlobals::default())
                };
                let u0 = uniform(&l);
                for k in 1..=l.zoom_scales(1.6).count() as u32 {
                    let z = l.zoomed(k);
                    let u1 = uniform(&z);
                    let width1 = vignette_width_for_zoom(width, l.scale, z.scale);
                    let step = opacity / width1;
                    let (lo, hi) = l.visible_rect();
                    let mid = (lo + hi) / 2;
                    for axis in 0..2 {
                        let alpha = |u: &PostViewUniform, wv: f32, t: i32| {
                            let mut p = mid;
                            p[axis] = t;
                            post_logical_px_from_edge(u, p).map(|e| vignette_alpha(opacity, wv, e))
                        };
                        let (mut end0, mut end1) = (None, None);
                        for t in lo[axis]..mid[axis] {
                            let a0 = alpha(&u0, width, t).expect("inside the aperture");
                            let a1 = alpha(&u1, width1, t).expect("inside the zoomed aperture");
                            assert!(
                                (a1 - a0).abs() <= step + 1e-6,
                                "{w}x{h} D {density} S' {} axis {axis} px {t}: {a0} vs {a1}",
                                z.scale
                            );
                            if a0 == 0.0 && end0.is_none() {
                                end0 = Some(t);
                            }
                            if a1 == 0.0 && end1.is_none() {
                                end1 = Some(t);
                            }
                            checked += 1;
                        }
                        let (e0, e1) = (end0.unwrap(), end1.unwrap());
                        assert!(
                            (e1 - e0).abs() <= z.scale as i32,
                            "{w}x{h} D {density} S' {} axis {axis}: ramp ends {e0} vs {e1}",
                            z.scale
                        );
                    }
                }
            }
        }
        assert!(checked > 5000, "{checked}");
    }

    #[test]
    fn vignette_matches_reference_ring() {
        for i in 0..=60 {
            let actual = vignette_alpha(42.0 / 255.0, 40.0, i as f32);
            let ref_ring = if i >= 40 {
                0.0
            } else {
                let outer = (70.0 * (1.0 - i as f32 / 40.0)).floor();
                (outer * 0.6).floor() / 255.0
            };
            assert!(
                (actual - ref_ring).abs() <= 1.5 / 255.0,
                "i={i}: actual={actual}, ref={ref_ring}"
            );
        }
    }
}
