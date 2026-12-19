//! `CompositeUpscale`: integer nearest upscale of the [`SceneTarget`] to the output
//! (window surface or an external texture), with the sub-pixel shift and sRGB-aware output.

use bytemuck::{Pod, Zeroable};
use engine_core::{Color, ViewportConfig};
use glam::{IVec2, UVec2};

use crate::math::ViewportLayout;
use crate::scene_cache::SCENE_SLOTS;
use crate::scene_target::SceneTarget;

/// Uniform block of `composite.wgsl` (64 bytes, std140-compatible).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct CompositeUniform {
    /// Output size in physical pixels.
    pub surface_size: [f32; 2],
    /// Sub-texel camera remainder `frac` in `[0, 1)` for fractional sharp-bilinear upscale.
    pub sub_texel_frac: [f32; 2],
    /// Aperture origin (may be negative).
    pub dst_origin: [i32; 2],
    /// Aperture size in physical pixels (`W*S × H*S` for integer upscale, or fitted aspect size).
    pub dst_size: [i32; 2],
    /// Sub-pixel shift `round(frac * S)`.
    pub shift: [i32; 2],
    /// Integer scale `S`.
    pub scale: i32,
    /// `1` when the output format is sRGB (shader pre-linearises), else `0`.
    pub srgb_output: u32,
    /// Bar colour in raw sRGB.
    pub bar_color: [f32; 4],
}

impl CompositeUniform {
    /// Builds the uniform for `layout`, `shift`, the output format's sRGB-ness and `bar_color`.
    pub fn new(layout: &ViewportLayout, shift: IVec2, srgb_output: bool, bar_color: Color) -> Self {
        Self {
            surface_size: layout.surface_size.as_vec2().to_array(),
            sub_texel_frac: [0.0; 2],
            dst_origin: layout.dst_origin.to_array(),
            dst_size: layout.dst_size.as_ivec2().to_array(),
            shift: shift.to_array(),
            scale: layout.texel_upscale().unwrap_or(0) as i32,
            srgb_output: u32::from(srgb_output),
            bar_color: bar_color.to_array(),
        }
    }

    /// Sets the continuous sub-texel camera remainder `frac` (`[0, 1)`) for fractional upscale.
    pub fn with_sub_texel_frac(mut self, frac: glam::Vec2) -> Self {
        self.sub_texel_frac = frac.clamp(glam::Vec2::ZERO, glam::Vec2::ONE).to_array();
        self
    }
}

/// Integer layout and colour handling for one composite output, derived from the **output's**
/// size and format (never from the window when rendering to an external texture).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutputPlan {
    /// Integer placement of the scene inside the output.
    pub layout: ViewportLayout,
    /// Whether the composite must pre-linearise (output format is `*Srgb`).
    pub srgb_output: bool,
}

impl OutputPlan {
    /// Plans a composite into an output of `size` pixels and `format`, keeping the
    /// `(W+2)×(H+2)` scene target within `max_texture_dimension`.
    pub fn new(
        config: &ViewportConfig,
        size: UVec2,
        format: wgpu::TextureFormat,
        max_texture_dimension: u32,
    ) -> Self {
        Self {
            layout: ViewportLayout::compute_clamped(config, size, max_texture_dimension),
            srgb_output: format.is_srgb(),
        }
    }

    /// Clear value for the output pass: the bar colour, linearised for sRGB outputs so the
    /// hardware encode writes the exact bytes.
    pub fn clear_color(&self, bar: Color) -> wgpu::Color {
        let [r, g, b, a] = if self.srgb_output {
            bar.to_linear_f64()
        } else {
            [bar.r, bar.g, bar.b, bar.a].map(f64::from)
        };
        wgpu::Color { r, g, b, a }
    }
}

/// Where [`CompositePass::encode`] draws: rectangles `[x, y, width, height]` in output pixels.
///
/// Inside the region a draw may touch (the whole output, or the scissor of
/// [`CompositePass::set_scissor`]), `bars` covers every pixel outside the aperture and
/// `aperture` every pixel inside it, each exactly once. A pixel is inside the aperture when
/// `pixel - dst_origin` lies in `[0, dst_size)`, the test the single shader made per pixel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CompositeDraws {
    /// Up to four rectangles around the aperture, drawn in the bar colour.
    pub(crate) bars: Vec<[u32; 4]>,
    /// The aperture's visible part, if any.
    pub(crate) aperture: Option<[u32; 4]>,
    /// The aperture uses integer nearest (`dst_size == logical_size * scale` for a positive
    /// `scale`, as the shader tested it), else sharp-bilinear.
    pub(crate) integer: bool,
}

impl CompositeDraws {
    /// Plans the draws for `uniform` over a scene texture of `scene_size` (margin included)
    /// into an output of `target` pixels, restricted to `scissor` when set.
    pub(crate) fn plan(
        uniform: &CompositeUniform,
        scene_size: UVec2,
        target: UVec2,
        scissor: Option<[u32; 4]>,
    ) -> Self {
        let (tw, th) = (i64::from(target.x), i64::from(target.y));
        // Rectangles are half-open `[x0, y0, x1, y1]` in i64, so no sum can overflow.
        let region = match scissor {
            Some([x, y, w, h]) => {
                let (x, y) = (i64::from(x), i64::from(y));
                [
                    x.min(tw),
                    y.min(th),
                    (x + i64::from(w)).min(tw),
                    (y + i64::from(h)).min(th),
                ]
            }
            None => [0, 0, tw, th],
        };
        let [ox, oy] = uniform.dst_origin.map(i64::from);
        let [dw, dh] = uniform.dst_size.map(i64::from);
        let inside = [
            ox.max(region[0]),
            oy.max(region[1]),
            (ox + dw).min(region[2]),
            (oy + dh).min(region[3]),
        ];
        let empty = |r: &[i64; 4]| r[0] >= r[2] || r[1] >= r[3];
        let rect = |r: [i64; 4]| {
            // Every bound lies in `[0, target]`, so it fits `u32`.
            let u = |v: i64| u32::try_from(v).expect("clamped to the target");
            [u(r[0]), u(r[1]), u(r[2] - r[0]), u(r[3] - r[1])]
        };
        let mut bars = Vec::new();
        let aperture = if empty(&region) {
            None
        } else if empty(&inside) {
            bars.push(rect(region));
            None
        } else {
            let [x0, y0, x1, y1] = inside;
            for r in [
                [region[0], region[1], region[2], y0],
                [region[0], y1, region[2], region[3]],
                [region[0], y0, x0, y1],
                [x1, y0, region[2], y1],
            ] {
                if !empty(&r) {
                    bars.push(rect(r));
                }
            }
            Some(rect(inside))
        };
        // The shader's test: `scale > 0 && dst_size == logical_size * scale`, where
        // `logical_size = max(textureDimensions(scene) - 2, 1)` in i32 (wrapping, as WGSL does).
        let dims = scene_size.as_ivec2();
        let logical = (dims - IVec2::splat(2)).max(IVec2::ONE);
        let scale = uniform.scale;
        let integer = scale > 0
            && uniform.dst_size == [logical.x.wrapping_mul(scale), logical.y.wrapping_mul(scale)];
        Self {
            bars,
            aperture,
            integer,
        }
    }
}

/// One cached bind group: the scene generation it reads, the bind group and its last use.
#[derive(Debug)]
struct SceneBinding {
    generation: u64,
    bind_group: wgpu::BindGroup,
    last_used: u64,
}

/// Pipelines and bindings for one output format.
/// [`prepare`](Self::prepare) retains only the last scene generation. The renderer
/// instead caches up to four bindings, evicted with their scene-cache slots.
#[derive(Debug)]
pub struct CompositePass {
    format: wgpu::TextureFormat,
    bars: wgpu::RenderPipeline,
    integer: wgpu::RenderPipeline,
    sharp: wgpu::RenderPipeline,
    #[cfg(feature = "mesh3d")]
    overlay: Option<wgpu::RenderPipeline>,
    bind_group_layout: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    bindings: Vec<SceneBinding>,
    current: Option<usize>,
    clock: u64,
    clear: wgpu::Color,
    scissor: Option<[u32; 4]>,
    uniform: CompositeUniform,
    scene_size: UVec2,
    allocations: u64,
}

impl CompositePass {
    /// Creates the pass for outputs of `format` (`Bgra8*`/`Rgba8*`, sRGB or not).
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("composite_upscale_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/composite.wgsl").into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("composite_upscale_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<CompositeUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("composite_upscale_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = |label, entry_point| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry_point),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let bars = pipeline("composite_bars_pipeline", "fs_bars");
        let integer = pipeline("composite_integer_pipeline", "fs_integer");
        let sharp = pipeline("composite_sharp_pipeline", "fs_sharp");
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("composite_upscale_uniform"),
            size: std::mem::size_of::<CompositeUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            format,
            bars,
            integer,
            sharp,
            #[cfg(feature = "mesh3d")]
            overlay: None,
            bind_group_layout,
            uniform_buffer,
            bindings: Vec::with_capacity(SCENE_SLOTS),
            current: None,
            clock: 0,
            clear: wgpu::Color::BLACK,
            scissor: None,
            uniform: CompositeUniform::zeroed(),
            scene_size: UVec2::ZERO,
            allocations: 0,
        }
    }

    /// Output format this pass renders to.
    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// Uploads the uniform and binds `scene`: the bind group of the last `prepare` is reused
    /// when `scene` is the same target (same generation) and replaced otherwise, so the
    /// previous target's texture is freed.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &SceneTarget,
        uniform: &CompositeUniform,
        clear: wgpu::Color,
    ) {
        let generation = scene.generation();
        self.retain_scenes(|g| g == generation);
        self.prepare_cached(device, queue, scene, uniform, clear);
    }

    /// [`prepare`](Self::prepare) for the renderer's scene cache: a scene target seen before
    /// (same generation) reuses its bind group, a new one gets a bind group (replacing the
    /// least recently used when four are kept). The renderer drops the bind groups of evicted
    /// cache slots with [`retain_scenes`](Self::retain_scenes).
    pub(crate) fn prepare_cached(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &SceneTarget,
        uniform: &CompositeUniform,
        clear: wgpu::Color,
    ) {
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(uniform));
        self.uniform = *uniform;
        self.scene_size = scene.size();
        self.clear = clear;
        self.clock += 1;
        let generation = scene.generation();
        let index = match self
            .bindings
            .iter()
            .position(|b| b.generation == generation)
        {
            Some(i) => i,
            None => {
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("composite_upscale_bg"),
                    layout: &self.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.uniform_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(scene.color_view()),
                        },
                    ],
                });
                self.allocations += 1;
                let binding = SceneBinding {
                    generation,
                    bind_group,
                    last_used: 0,
                };
                if self.bindings.len() < SCENE_SLOTS {
                    self.bindings.push(binding);
                    self.bindings.len() - 1
                } else {
                    let lru = (0..self.bindings.len())
                        .min_by_key(|&i| self.bindings[i].last_used)
                        .unwrap_or(0);
                    self.bindings[lru] = binding;
                    lru
                }
            }
        };
        self.bindings[index].last_used = self.clock;
        self.current = Some(index);
    }

    /// Restricts the draw of the next [`encode`](Self::encode)s to the rectangle
    /// `[x, y, width, height]` of the output; the pass clear still covers the whole output.
    /// `None` (the default) draws every pixel. The renderer sets the unzoomed aperture while it
    /// draws a zoom step, so the zoomed aperture's overflow band keeps the bar-coloured clear.
    pub fn set_scissor(&mut self, scissor: Option<[u32; 4]>) {
        self.scissor = scissor;
    }

    /// Drops the bind groups of scene targets for which `keep(generation)` is false (the
    /// renderer's evicted cache slots), so their textures are freed.
    pub(crate) fn retain_scenes(&mut self, keep: impl Fn(u64) -> bool) {
        let current = self
            .current
            .and_then(|i| self.bindings.get(i))
            .map(|b| b.generation);
        self.bindings.retain(|b| keep(b.generation));
        self.current = current.and_then(|g| self.bindings.iter().position(|b| b.generation == g));
    }

    /// Bind groups created so far.
    pub(crate) fn allocations(&self) -> u64 {
        self.allocations
    }

    /// Records the upscale into `output`: the pass clear, then the bars and the aperture as
    /// separate scissored draws (see [`CompositeDraws`]), within the scissor of
    /// [`set_scissor`](Self::set_scissor). Returns the draws recorded; `0` before `prepare`.
    ///
    /// `output` must be the size the uniform was planned for (`surface_size`), as the
    /// renderer's always is: the shader maps output pixels through `surface_size`.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, output: &wgpu::TextureView) -> u32 {
        let Some(bind_group) = self
            .current
            .and_then(|i| self.bindings.get(i))
            .map(|b| &b.bind_group)
        else {
            return 0;
        };
        let texture = output.texture();
        let target = UVec2::new(texture.width(), texture.height());
        let draws = CompositeDraws::plan(&self.uniform, self.scene_size, target, self.scissor);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("composite_upscale_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(self.clear),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, bind_group, &[]);
        let mut count = 0;
        if !draws.bars.is_empty() {
            pass.set_pipeline(&self.bars);
            for [x, y, w, h] in draws.bars {
                pass.set_scissor_rect(x, y, w, h);
                pass.draw(0..3, 0..1);
                count += 1;
            }
        }
        if let Some([x, y, w, h]) = draws.aperture {
            pass.set_pipeline(if draws.integer {
                &self.integer
            } else {
                &self.sharp
            });
            pass.set_scissor_rect(x, y, w, h);
            pass.draw(0..3, 0..1);
            count += 1;
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::ScalingMode;

    #[test]
    fn uniform_matches_wgsl_layout() {
        assert_eq!(std::mem::size_of::<CompositeUniform>(), 64);
        assert_eq!(std::mem::offset_of!(CompositeUniform, dst_origin), 16);
        assert_eq!(std::mem::offset_of!(CompositeUniform, shift), 32);
        assert_eq!(std::mem::offset_of!(CompositeUniform, scale), 40);
        assert_eq!(std::mem::offset_of!(CompositeUniform, srgb_output), 44);
        assert_eq!(std::mem::offset_of!(CompositeUniform, bar_color), 48);
    }

    #[test]
    fn output_plan_follows_target_size_and_format() {
        let cfg = ViewportConfig {
            internal_size: UVec2::new(640, 360),
            scaling_mode: ScalingMode::Letterbox,
            ..ViewportConfig::default()
        };
        // Editor viewport: an Rgba8UnormSrgb texture of 2600x1500 -> scale 4, sRGB path on.
        let editor = OutputPlan::new(
            &cfg,
            UVec2::new(2600, 1500),
            wgpu::TextureFormat::Rgba8UnormSrgb,
            8192,
        );
        assert_eq!(editor.layout.surface_size, UVec2::new(2600, 1500));
        assert_eq!(editor.layout.scale, 4);
        assert_eq!(editor.layout.dst_origin, IVec2::new(20, 30));
        assert!(editor.srgb_output);

        // A small external panel in a big window: the scale comes from the panel (1).
        let panel = OutputPlan::new(
            &cfg,
            UVec2::new(700, 400),
            wgpu::TextureFormat::Bgra8Unorm,
            8192,
        );
        assert_eq!(panel.layout.scale, 1);
        assert!(!panel.srgb_output);

        for (format, srgb) in [
            (wgpu::TextureFormat::Rgba8Unorm, false),
            (wgpu::TextureFormat::Bgra8Unorm, false),
            (wgpu::TextureFormat::Rgba8UnormSrgb, true),
            (wgpu::TextureFormat::Bgra8UnormSrgb, true),
        ] {
            assert_eq!(
                OutputPlan::new(&cfg, UVec2::new(3840, 2160), format, 8192).srgb_output,
                srgb
            );
        }

        // Clear colour is linearised only for sRGB outputs.
        let bar = Color::from_rgba8(128, 64, 0, 255);
        let raw = panel.clear_color(bar);
        assert!((raw.r - 128.0 / 255.0).abs() < 1e-6);
        let lin = editor.clear_color(bar);
        assert!((lin.r - Color::srgb_channel_to_linear(128.0 / 255.0)).abs() < 1e-9);

        let u = CompositeUniform::new(&editor.layout, IVec2::new(1, 2), editor.srgb_output, bar);
        assert_eq!(u.surface_size, [2600.0, 1500.0]);
        assert_eq!(u.dst_size, [2560, 1440]);
        assert_eq!((u.scale, u.srgb_output, u.shift), (4, 1, [1, 2]));
    }

    fn uniform(origin: [i32; 2], size: [i32; 2], scale: i32) -> CompositeUniform {
        CompositeUniform {
            dst_origin: origin,
            dst_size: size,
            scale,
            ..CompositeUniform::zeroed()
        }
    }

    #[test]
    fn draws_split_bars_from_the_aperture_and_pick_the_shaders_path() {
        // 1930x1090 at x3 of 640x360 (scene 642x362): 5 px bars on every side, integer path.
        let u = uniform([5, 5], [1920, 1080], 3);
        let d = CompositeDraws::plan(&u, UVec2::new(642, 362), UVec2::new(1930, 1090), None);
        assert_eq!(d.aperture, Some([5, 5, 1920, 1080]));
        assert_eq!(
            d.bars,
            vec![
                [0, 0, 1930, 5],
                [0, 1085, 1930, 5],
                [0, 5, 5, 1080],
                [1925, 5, 5, 1080]
            ]
        );
        assert!(d.integer);
        // An exact fit has no bars.
        let fit = CompositeDraws::plan(
            &uniform([0, 0], [1920, 1080], 3),
            UVec2::new(642, 362),
            UVec2::new(1920, 1080),
            None,
        );
        assert_eq!(
            (fit.bars.len(), fit.aperture),
            (0, Some([0, 0, 1920, 1080]))
        );
        // A size that is not logical * scale, or no integer scale, takes sharp-bilinear.
        for u in [
            uniform([0, 0], [960, 540], 1),
            uniform([0, 0], [1280, 720], 0),
        ] {
            assert!(
                !CompositeDraws::plan(&u, UVec2::new(642, 362), UVec2::new(960, 540), None).integer
            );
        }
        // An aperture larger than the output (negative origin) covers all of it.
        let over = CompositeDraws::plan(
            &uniform([-3, -2], [1280, 720], 2),
            UVec2::new(642, 362),
            UVec2::new(1200, 700),
            None,
        );
        assert_eq!(
            (over.bars.len(), over.aperture),
            (0, Some([0, 0, 1200, 700]))
        );
        assert!(over.integer);
        // An empty aperture leaves only the bars; a scissor outside the output draws nothing.
        let none = CompositeDraws::plan(
            &uniform([4, 4], [0, 9], 1),
            UVec2::new(4, 4),
            UVec2::new(8, 8),
            None,
        );
        assert_eq!((none.bars, none.aperture), (vec![[0, 0, 8, 8]], None));
        let off = CompositeDraws::plan(
            &u,
            UVec2::new(642, 362),
            UVec2::new(1930, 1090),
            Some([2000, 0, 5, 5]),
        );
        assert_eq!((off.bars.len(), off.aperture), (0, None));
    }

    /// Every pixel the old single draw shaded (the scissored output) is drawn exactly once,
    /// by the aperture draw exactly where the old shader's bounds test held, else by a bar.
    #[test]
    fn draws_cover_each_scissored_pixel_once_with_the_old_bounds_test() {
        let target = UVec2::new(11, 7);
        let scissors = [
            None,
            Some([0, 0, 11, 7]),
            Some([2, 1, 5, 4]),
            Some([0, 3, 30, 30]),
            Some([9, 5, 0, 2]),
        ];
        let mut cases = 0u32;
        for scissor in scissors {
            for ox in -4..=12 {
                for oy in -3..=8 {
                    for (w, h) in [(0, 3), (3, 0), (1, 1), (4, 2), (11, 7), (20, 15), (-2, 3)] {
                        let u = uniform([ox, oy], [w, h], 1);
                        let d = CompositeDraws::plan(&u, UVec2::new(6, 4), target, scissor);
                        let covers = |r: &[u32; 4], x: u32, y: u32| {
                            x >= r[0] && y >= r[1] && x - r[0] < r[2] && y - r[1] < r[3]
                        };
                        for y in 0..target.y {
                            for x in 0..target.x {
                                let shaded = scissor.is_none_or(|s| covers(&s, x, y));
                                let (dx, dy) = (x as i32 - ox, y as i32 - oy);
                                let inside = dx >= 0 && dy >= 0 && dx < w && dy < h;
                                let in_aperture = d.aperture.is_some_and(|a| covers(&a, x, y));
                                let bar_hits = d.bars.iter().filter(|b| covers(b, x, y)).count();
                                assert_eq!(
                                    (in_aperture, bar_hits),
                                    (shaded && inside, usize::from(shaded && !inside)),
                                    "pixel ({x}, {y}) origin ({ox}, {oy}) size ({w}, {h}) scissor {scissor:?}"
                                );
                            }
                        }
                        assert!(d.bars.len() <= 4);
                        cases += 1;
                    }
                }
            }
        }
        assert_eq!(cases, 5 * 17 * 12 * 7);
    }
}

#[cfg(feature = "mesh3d")]
mod overlay;

#[cfg(feature = "mesh3d")]
pub(crate) const OVERLAY_WGSL: &str = concat!(
    include_str!("shaders/composite.wgsl"),
    "\n",
    include_str!("composite/overlay.wgsl")
);
