//! The composite draws bars, integer and sharp-bilinear apertures as separate scissored
//! draws. These tests compare every output byte against the single shader they replaced,
//! kept byte for byte in `fixtures/composite_before_split.wgsl`.
//!
//! Ignored by default because CI may have no GPU. Run with:
//! `ENGINE_GPU_TESTS=1 cargo test -p engine_render --test gpu_composite_split`
#![cfg(not(target_family = "wasm"))]

use engine_core::Color;
use engine_render::{CompositePass, CompositeUniform, GpuContext, SceneTarget, read_texture_rgba8};
use glam::UVec2;

mod common;

const FORMATS: [wgpu::TextureFormat; 4] = [
    wgpu::TextureFormat::Rgba8Unorm,
    wgpu::TextureFormat::Bgra8Unorm,
    wgpu::TextureFormat::Rgba8UnormSrgb,
    wgpu::TextureFormat::Bgra8UnormSrgb,
];

/// Writes a distinct colour to every scene texel, margin included.
fn fill_scene(gpu: &GpuContext, scene: &SceneTarget) {
    let shader = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene_pattern"),
            source: wgpu::ShaderSource::Wgsl(
                "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
                    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
                    return vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
                }
                @fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
                    let q = vec2<u32>(p.xy);
                    let r = (q.x * 37u + q.y * 11u) & 255u;
                    let g = ((q.x * 5u) ^ (q.y * 13u)) & 255u;
                    let b = (q.x + q.y * 3u + 101u) & 255u;
                    return vec4<f32>(vec3<f32>(f32(r), f32(g), f32(b)) / 255.0, 1.0);
                }"
                .into(),
            ),
        });
    let pipeline = gpu
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scene_pattern"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(SceneTarget::COLOR_FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: scene.color_view(),
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    gpu.queue.submit(std::iter::once(encoder.finish()));
}

fn output_texture(gpu: &GpuContext, size: UVec2, format: wgpu::TextureFormat) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("composite_output"),
        size: wgpu::Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// The composite before the split: one fullscreen draw of `fs_main`, scissored when asked.
struct Reference {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
}

impl Reference {
    fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("composite_before_split"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("fixtures/composite_before_split.wgsl").into(),
                ),
            });
        let layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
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
        let pipeline_layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let pipeline = gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("composite_before_split"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                multiview_mask: None,
                cache: None,
            });
        let uniform = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: std::mem::size_of::<CompositeUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            layout,
            uniform,
        }
    }

    /// Records and submits the old composite into `output`.
    fn render(
        &self,
        gpu: &GpuContext,
        scene: &SceneTarget,
        uniform: &CompositeUniform,
        clear: wgpu::Color,
        scissor: Option<[u32; 4]>,
        output: &wgpu::TextureView,
    ) {
        gpu.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(uniform));
        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(scene.color_view()),
                },
            ],
        });
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        if let Some([x, y, w, h]) = scissor {
            pass.set_scissor_rect(x, y, w, h);
        }
        pass.draw(0..3, 0..1);
        drop(pass);
        gpu.queue.submit(std::iter::once(encoder.finish()));
    }
}

struct Case {
    label: &'static str,
    output: UVec2,
    origin: [i32; 2],
    size: [i32; 2],
    scale: i32,
    shift: [i32; 2],
    frac: [f32; 2],
    scissor: Option<[u32; 4]>,
}

/// A 16x10 scene (an 18x12 texture with its margin) through every path, edge and scissor.
fn cases() -> Vec<Case> {
    let case = |label, output: [u32; 2], origin, size, scale| Case {
        label,
        output: UVec2::from(output),
        origin,
        size,
        scale,
        shift: [0, 0],
        frac: [0.0, 0.0],
        scissor: None,
    };
    let mut cases = vec![
        case(
            "integer x3, bars on every side",
            [53, 37],
            [2, 3],
            [48, 30],
            3,
        ),
        case("integer x2, exact fit", [32, 20], [0, 0], [32, 20], 2),
        case(
            "integer x3, aperture past every edge",
            [40, 24],
            [-5, -4],
            [48, 30],
            3,
        ),
        case(
            "integer x1, aperture past the right and bottom",
            [20, 13],
            [6, 5],
            [16, 10],
            1,
        ),
        case(
            "sharp 1.5x, bars left and right",
            [30, 15],
            [3, 0],
            [24, 15],
            1,
        ),
        case(
            "sharp 1.25x, no integer scale",
            [20, 13],
            [0, 0],
            [20, 12],
            0,
        ),
        case(
            "sharp, aperture past the left edge",
            [21, 14],
            [-4, 1],
            [24, 13],
            1,
        ),
        case("empty aperture: bars only", [17, 9], [3, 3], [0, 6], 1),
        case(
            "aperture beside the output: bars only",
            [17, 9],
            [40, 2],
            [16, 10],
            1,
        ),
    ];
    let mut shifted = case("integer x3, shifted, bars", [53, 37], [2, 3], [48, 30], 3);
    shifted.shift = [1, 2];
    cases.push(shifted);
    let mut frac = case("sharp 1.5x, sub-texel frac", [30, 15], [3, 0], [24, 15], 1);
    frac.frac = [0.5, 0.75];
    cases.push(frac);
    let mut frac_x = case("sharp, frac in x only", [30, 17], [0, 1], [27, 15], 1);
    frac_x.frac = [0.25, 0.0];
    cases.push(frac_x);
    for (label, scissor) in [
        (
            "integer x3, scissor across bars and aperture",
            [10, 1, 30, 20],
        ),
        ("integer x3, scissor inside a bar", [0, 0, 2, 37]),
        ("integer x3, scissor inside the aperture", [20, 10, 5, 5]),
        ("integer x3, scissor past the output", [40, 30, 100, 100]),
        ("integer x3, empty scissor", [7, 7, 0, 3]),
    ] {
        let mut c = case(label, [53, 37], [2, 3], [48, 30], 3);
        c.scissor = Some(scissor);
        cases.push(c);
    }
    let mut sharp_scissor = case(
        "sharp 1.5x, scissor across the bar edge",
        [30, 15],
        [3, 0],
        [24, 15],
        1,
    );
    sharp_scissor.scissor = Some([1, 2, 10, 9]);
    cases.push(sharp_scissor);
    cases
}

fn bar_colors() -> Vec<Color> {
    let mut colors = vec![
        Color::from_rgba8(10, 20, 30, 255),
        // A translucent bar colour: both draw the bars with alpha 1.
        Color::from_rgba8(200, 100, 50, 128),
    ];
    // Every sRGB level once in some channel, so the sRGB formats' encode is covered.
    for level in (0u8..=255).step_by(5) {
        colors.push(Color::from_rgba8(
            level,
            255 - level,
            level.wrapping_mul(7),
            255,
        ));
    }
    colors
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn split_composite_matches_the_single_shader_byte_for_byte() {
    let gpu = common::gpu();
    let scene = SceneTarget::new(&gpu.device, UVec2::new(16, 10));
    assert_eq!(scene.size(), UVec2::new(18, 12));
    fill_scene(&gpu, &scene);
    let mut compared = 0u32;
    for format in FORMATS {
        let reference = Reference::new(&gpu, format);
        let mut pass = CompositePass::new(&gpu.device, format);
        for case in cases() {
            for (i, bar) in bar_colors().into_iter().enumerate() {
                // The bar colour matters only where bars are drawn; sweep it on one case.
                if i > 1 && case.label != "integer x3, bars on every side" {
                    continue;
                }
                let srgb = format.is_srgb();
                let uniform = CompositeUniform {
                    surface_size: case.output.as_vec2().to_array(),
                    sub_texel_frac: case.frac,
                    dst_origin: case.origin,
                    dst_size: case.size,
                    shift: case.shift,
                    scale: case.scale,
                    srgb_output: u32::from(srgb),
                    bar_color: bar.to_array(),
                };
                let clear = wgpu::Color {
                    r: 0.9,
                    g: 0.1,
                    b: 0.5,
                    a: 0.25,
                };
                let expected = output_texture(&gpu, case.output, format);
                let actual = output_texture(&gpu, case.output, format);
                reference.render(
                    &gpu,
                    &scene,
                    &uniform,
                    clear,
                    case.scissor.map(|[x, y, w, h]| {
                        // The old draw needed a scissor inside the output; clamp it the same way.
                        let (x, y) = (x.min(case.output.x), y.min(case.output.y));
                        [x, y, w.min(case.output.x - x), h.min(case.output.y - y)]
                    }),
                    &expected.create_view(&Default::default()),
                );
                pass.prepare(&gpu.device, &gpu.queue, &scene, &uniform, clear);
                pass.set_scissor(case.scissor);
                let mut encoder = gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                let draws = pass.encode(&mut encoder, &actual.create_view(&Default::default()));
                assert!(draws <= 5, "{}: {draws} draws", case.label);
                gpu.queue.submit(std::iter::once(encoder.finish()));
                let want = read_texture_rgba8(&gpu, &expected).unwrap();
                let got = read_texture_rgba8(&gpu, &actual).unwrap();
                let width = case.output.x as usize;
                for (n, (g, w)) in got.chunks(4).zip(want.chunks(4)).enumerate() {
                    assert_eq!(
                        g,
                        w,
                        "{format:?} {} bar {bar:?}: pixel ({}, {})",
                        case.label,
                        n % width,
                        n / width
                    );
                }
                assert_eq!(got.len(), want.len());
                compared += 1;
            }
        }
    }
    // One case sweeps every bar colour; the rest use the first two.
    let per_format = bar_colors().len() + 2 * (cases().len() - 1);
    assert_eq!(compared, 4 * u32::try_from(per_format).unwrap());
}
