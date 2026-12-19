//! Output-pixel post processing for a frame owned by a native 3D camera.

use super::{GpuContext, IVec2, PostViewUniform, ViewportLayout, ZoomFrame, intersect_scissor};

/// Keep the zoomed overlay, native grade and post effects inside the original
/// aperture. Zoom rounding can otherwise expose part of the letterbox bars.
pub(super) fn post_aperture(layout: &ViewportLayout, zoom: Option<&ZoomFrame>) -> Option<[u32; 4]> {
    let visible = layout.visible_scissor()?;
    let region = zoom.map_or(visible, |z| intersect_scissor(visible, z.base_scissor));
    (region[2] > 0 && region[3] > 0).then_some(region)
}

/// Use the existing post ABI with an identity map between output and bloom texels.
/// The aperture still controls the bars and the logical vignette ramp. Neither the
/// 2D camera nor its scene density enters the native bloom grid.
pub(super) struct PostView3d {
    pub(super) uniform: PostViewUniform,
}

impl PostView3d {
    /// The aperture is clipped to the actual output by post_aperture. Use
    /// the base scale for vignette even if the 2D overlay is zoomed.
    pub(super) fn new(view: PostViewUniform, scissor: [u32; 4], zoom: Option<&ZoomFrame>) -> Self {
        // ViewportLayout::visible_scissor clipped each edge to i32::MAX.
        let [x, y, w, h] = scissor.map(|v| i32::try_from(v).expect("clipped viewport extent"));
        // The unzoomed integer scale fits in a device texture edge.
        let px_per_logical = zoom.map_or(view.px_per_logical, |z| [z.base_scale as f32; 2]);
        Self {
            uniform: PostViewUniform {
                px_per_logical,
                dst_origin: [x, y],
                dst_size: [w, h],
                // Cancel both the origin and the 1-texel SceneTarget margin.
                shift: (IVec2::new(x, y) - IVec2::ONE).to_array(),
                texel_upscale: 1,
                zoom: 1.0,
                scene_origin: [0.; 2],
                sub_texel_frac: [0.; 2],
                scene_size: view.surface_size,
                ..view
            },
        }
    }
}

/// Only explicit LightGlow halos on an overlay need the original 2D transform.
/// Give them a distinct buffer so both views can be used in one command buffer.
#[derive(Debug)]
pub(super) struct OverlayView {
    buffer: wgpu::Buffer,
    pub(super) bind_group: wgpu::BindGroup,
}

impl OverlayView {
    pub(super) fn new(gpu: &GpuContext, layout: &wgpu::BindGroupLayout) -> Self {
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("post_overlay_view"),
            size: 96, // PostViewUniform, checked against the WGSL layout in post.rs
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post_overlay_view_bg"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        Self { buffer, bind_group }
    }

    pub(super) fn upload(&self, gpu: &GpuContext, view: &PostViewUniform) {
        gpu.queue
            .write_buffer(&self.buffer, 0, bytemuck::bytes_of(view));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        composite::{CompositeDraws, CompositeUniform},
        look::FrameGlobals,
        math::SceneView,
        post::{
            post_logical_px_from_edge, post_scene_texel, post_texel_to_pixel, post_visible_rect,
        },
    };
    use engine_core::Color;
    use glam::{UVec2, Vec2};

    fn check_grid(
        layout: &ViewportLayout,
        zoom: Option<&ZoomFrame>,
        expected: [u32; 4],
    ) -> PostViewUniform {
        let view = SceneView::new(Vec2::new(-12.125, 9.375), 4, layout.scene_size());
        let shift = IVec2::ONE;
        let overlay = PostViewUniform::new(layout, &view, shift, &FrameGlobals::default());
        let scissor = post_aperture(layout, zoom).unwrap();
        assert_eq!(scissor, expected);
        let native = PostView3d::new(overlay, scissor, zoom).uniform;
        assert_eq!(native.scene_size, layout.surface_size.as_vec2().to_array());
        assert_eq!(native.zoom, 1.);
        let [x, y, w, h] = expected.map(|v| i32::try_from(v).unwrap());
        let lo = IVec2::new(x, y);
        let hi = lo + IVec2::new(w, h);
        assert_eq!(post_visible_rect(&native), (lo, hi));
        for p in [lo, (lo + hi) / 2, hi - IVec2::ONE] {
            let centre = p.as_vec2() + 0.5;
            assert_eq!(post_scene_texel(&native, p), centre);
            assert_eq!(post_texel_to_pixel(&native, centre), centre);
            assert_ne!(post_scene_texel(&overlay, p), centre);
        }

        let composite = CompositeUniform::new(layout, shift, false, Color::TRANSPARENT);
        let draws = CompositeDraws::plan(
            &composite,
            layout.scene_target_size(),
            layout.surface_size,
            Some(scissor),
        );
        assert_eq!(draws.aperture, Some(expected));
        assert!(draws.bars.is_empty());
        native
    }

    #[test]
    fn native_bloom_and_grade_exclude_even_the_zoom_overflow_band() {
        let base = ViewportLayout {
            surface_size: UVec2::new(331, 193),
            logical_size: UVec2::new(80, 45),
            scale: 4,
            scene_density: 2,
            dst_origin: IVec2::new(5, 6),
            dst_size: UVec2::new(320, 180),
        };
        let aperture = [5, 6, 320, 180];
        let zoom = ZoomFrame {
            base_scissor: aperture,
            base_scale: 4,
            bar_clear: wgpu::Color::WHITE,
        };
        let zoomed = base.zoomed(1);
        assert_eq!(zoomed.visible_scissor(), Some([3, 6, 324, 180]));
        let before = check_grid(&base, None, aperture);
        let after = check_grid(&zoomed, Some(&zoom), aperture);
        assert_eq!(
            before, after,
            "2D zoom must leave the native grid unchanged"
        );
        assert_eq!(post_logical_px_from_edge(&after, IVec2::new(4, 50)), None);
        assert_eq!(
            post_logical_px_from_edge(&after, IVec2::new(9, 50)),
            Some(1.)
        );
        assert_eq!(post_logical_px_from_edge(&after, IVec2::new(325, 50)), None);
    }

    #[test]
    fn cropped_fractional_overlay_leaves_one_bloom_sample_per_output_pixel() {
        let mut layout = ViewportLayout {
            surface_size: UVec2::new(157, 101),
            logical_size: UVec2::new(320, 180),
            scale: 1,
            scene_density: 1,
            dst_origin: IVec2::new(-3, 5),
            dst_size: UVec2::new(163, 91),
        };
        assert!(layout.texel_upscale().is_none());
        check_grid(&layout, None, [0, 5, 157, 91]);
        layout.dst_origin.x = 157;
        assert_eq!(post_aperture(&layout, None), None);
    }
}
