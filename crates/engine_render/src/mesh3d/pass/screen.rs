//! Native camera background fill and scaled colour resolve. Both use the shared
//! fullscreen triangle in a viewport matching the physical aperture.

use crate::post::PostTarget;

pub(super) const NATIVE3D_WGSL: &str = concat!(
    include_str!("../../shaders/fullscreen.wgsl"),
    "\n",
    include_str!("screen.wgsl")
);

pub(super) enum Draw {
    Background { samples: u32 },
    Resample,
}

pub(super) struct ScreenPass {
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    last: Option<[f32; 4]>,
    sampler: Option<wgpu::Sampler>,
}

impl ScreenPass {
    pub(super) fn new(device: &wgpu::Device, draw: Draw) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mesh3d_native_screen"),
            source: wgpu::ShaderSource::Wgsl(NATIVE3D_WGSL.into()),
        });
        let (entry_point, count, depth_stencil, sampler) = match draw {
            Draw::Background { samples } => (
                "fs_background",
                samples,
                Some(wgpu::DepthStencilState {
                    format: super::NATIVE_DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                None,
            ),
            Draw::Resample => (
                "fs_resample",
                1,
                None,
                Some(device.create_sampler(&wgpu::SamplerDescriptor {
                    label: Some("mesh3d_resample_linear"),
                    min_filter: wgpu::FilterMode::Linear,
                    mag_filter: wgpu::FilterMode::Linear,
                    ..Default::default()
                })),
            ),
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(entry_point),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_fullscreen"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil,
            multisample: wgpu::MultisampleState {
                count,
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                targets: &[Some(PostTarget::FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mesh3d_native_screen_params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            uniform,
            last: None,
            sampler,
        }
    }

    /// The caller keeps this binding with its source, so a resize releases the old image.
    pub(super) fn bind(
        &self,
        device: &wgpu::Device,
        source: Option<&wgpu::TextureView>,
    ) -> wgpu::BindGroup {
        let uniform = wgpu::BindGroupEntry {
            binding: 0,
            resource: self.uniform.as_entire_binding(),
        };
        let mut entries = vec![uniform];
        if let (Some(view), Some(sampler)) = (source, self.sampler.as_ref()) {
            entries.extend([
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ]);
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mesh3d_native_screen_binding"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        })
    }

    pub(super) fn prepare(&mut self, queue: &wgpu::Queue, params: [f32; 4]) {
        if self.last != Some(params) {
            queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&params));
            self.last = Some(params);
        }
    }

    pub(super) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, group: &wgpu::BindGroup) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
    }
}
