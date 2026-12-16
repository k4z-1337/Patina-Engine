use super::*;
use engine_render::{GpuContext, read_texture_rgba8};

fn adapter() -> Option<GpuContext> {
    let expected = std::env::var("PATINA_EXPECT_GPU_BACKEND").ok();
    let Ok(gpu) = GpuContext::new_headless_blocking(&Default::default()) else {
        assert!(
            expected.is_none(),
            "required adapter unavailable: {expected:?}"
        );
        eprintln!("skipped: no GPU adapter");
        return None;
    };
    let info = gpu.adapter.get_info();
    eprintln!("grid: {:?} {}", info.backend, info.name);
    if let Some(expected) = expected {
        assert_eq!(format!("{:?}", info.backend).to_lowercase(), expected);
    }
    Some(gpu)
}

fn shot(gpu: &GpuContext, renderer: &mut WgpuViewportRenderer, studio: &StudioState) -> Vec<u8> {
    let (texture, scene, render_view, egui_view) =
        create_viewport_texture_and_views(&gpu.device, 640, 360);
    let target = ViewportRenderTarget {
        texture,
        scene,
        render_view,
        egui_view,
        egui_texture_id: egui::TextureId::default(),
        width: 640,
        height: 360,
    };
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, studio, None);
    gpu.queue.submit([encoder.finish()]);
    read_texture_rgba8(gpu, &target.texture).unwrap()
}

fn map() -> StudioState {
    let mut studio = StudioState::new_with_sample();
    studio.doc.entities.clear();
    for layer in &mut studio.doc.tile_layers {
        layer.chunks.clear();
    }
    studio.camera.zoom_index = 1;
    studio.camera.show_camera_frame = false;
    studio
}

#[test]
fn grid_outer_edge_at_last_signed_tile_is_clipped() {
    let Some(gpu) = adapter() else {
        return;
    };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let mut studio = map();
    for cell in [IVec2::new(i32::MAX, 0), IVec2::new(0, i32::MAX)] {
        studio
            .paint_specific_tile_at("Ground", cell, 1, None)
            .unwrap();
        assert_eq!(studio.painted_map_tile_bounds(), (cell, cell));
        let clipped = shot(&gpu, &mut renderer, &studio);
        studio.camera.show_grid = false;
        assert!(clipped == shot(&gpu, &mut renderer, &studio));
        studio.camera.show_grid = true;
        studio
            .paint_specific_tile_at("Ground", cell, 0, None)
            .unwrap();
    }
}

#[test]
fn grid_work_is_bounded_by_the_view_and_follows_the_camera() {
    let Some(gpu) = adapter() else {
        return;
    };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    for iso in [false, true] {
        let mut studio = map();
        if iso {
            studio.execute_command_action(crate::CommandAction::ToggleProjection);
        }
        let mut reference = None;
        let mut counts = Vec::new();
        // Both paint markers are always off screen. Even the old loop emits
        // at most 193 x 193 cells here. No large allocation is needed.
        for (center, span) in [(0, 32), (0, 96), (96, 32)] {
            studio.doc.layer_mut("Ground").unwrap().chunks.clear();
            for n in [center - span, center + span] {
                studio
                    .paint_specific_tile_at("Ground", IVec2::splat(n), 1, None)
                    .unwrap();
            }
            studio.camera.center_world = studio
                .camera
                .logical_to_view(Vec2::splat(center as f32 * 32.), 32.);
            studio.camera.show_grid = false;
            let off = shot(&gpu, &mut renderer, &studio);
            let baseline = renderer.instances.len();
            studio.camera.show_grid = true;
            let on = shot(&gpu, &mut renderer, &studio);
            assert!(off != on, "missing grid at {center} (iso {iso})");
            assert!(
                reference.get_or_insert_with(|| on.clone()) == &on,
                "grid drift at {center} span {span} (iso {iso})"
            );
            counts.push(renderer.instances.len() - baseline);
        }
        // Inverse diamond corners at 1x reach ±680 world pixels, rounded
        // out to 22 tiles plus two guard cells. Flat uses 27 + 19 lines.
        let expected = if iso { 49 * 49 } else { 27 + 19 };
        assert_eq!(counts, [expected; 3], "iso {iso}");
    }
}
