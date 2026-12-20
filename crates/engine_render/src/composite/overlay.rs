//! Composite the World2d pixel canvas onto an already resolved native frame.
//! The ordinary composite always writes opaque bars. This pass only touches
//! the visible aperture and preserves the destination under transparent texels.

use super::{CompositeDraws, CompositePass, OVERLAY_WGSL};
use crate::post::{PostTarget, fullscreen_pass};

impl CompositePass {
    /// Reuse the ordinary composite's scene bindings, view uniform and LRU.
    /// Only a native camera with a visible overlay needs this extra pipeline.
    pub(crate) fn prepare_overlay(&mut self, device: &wgpu::Device) {
        if self.overlay.is_some() {
            return;
        }
        debug_assert_eq!(self.format, PostTarget::FORMAT);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("native_overlay"),
            source: wgpu::ShaderSource::Wgsl(OVERLAY_WGSL.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("native_overlay_layout"),
            bind_group_layouts: &[Some(&self.bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("native_overlay_pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_overlay"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: PostTarget::FORMAT,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        self.overlay = Some(pipeline);
    }

    pub(crate) fn encode_overlay(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &PostTarget,
        aperture: [u32; 4],
    ) -> u32 {
        let (Some(pipeline), Some(binding)) = (
            &self.overlay,
            self.current.and_then(|i| self.bindings.get(i)),
        ) else {
            return 0;
        };
        // Apply the same half-open aperture as the regular composite, bounded
        // by the actual target and the unzoomed 3D camera's scissor.
        let Some(scissor) = CompositeDraws::plan(
            &self.uniform,
            self.scene_size,
            target.size(),
            Some(aperture),
        )
        .aperture
        else {
            return 0;
        };
        fullscreen_pass(
            encoder,
            "native_overlay",
            target.view(),
            wgpu::LoadOp::Load,
            pipeline,
            &[&binding.bind_group],
            Some(scissor),
        );
        1
    }
}
