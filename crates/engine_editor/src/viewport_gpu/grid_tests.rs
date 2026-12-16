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
    *studio.camera_zoom_index_mut() = 1;
    *studio.camera_show_frame_mut() = false;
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
        *studio.camera_show_grid_mut() = false;
        assert!(clipped == shot(&gpu, &mut renderer, &studio));
        *studio.camera_show_grid_mut() = true;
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
            studio
                .set_camera_center(Vec2::splat(center as f32 * 32.))
                .unwrap();
            *studio.camera_show_grid_mut() = false;
            let off = shot(&gpu, &mut renderer, &studio);
            let baseline = renderer.instances.len();
            assert!(renderer.instances.iter().all(|q| q.shape_flags[2] == 0.0));
            *studio.camera_show_grid_mut() = true;
            let on = shot(&gpu, &mut renderer, &studio);
            assert!(off != on, "missing grid at {center} (iso {iso})");
            assert!(
                reference.get_or_insert_with(|| on.clone()) == &on,
                "grid drift at {center} span {span} (iso {iso})"
            );
            for quad in &renderer.instances {
                let flat_line = !iso && quad.tint == srgb_u8_to_linear([24, 52, 28, 48]);
                assert_eq!(quad.shape_flags[2], if flat_line { 1. } else { 0. });
            }
            counts.push(renderer.instances.len() - baseline);
        }
        // Inverse diamond corners at 1x reach ±680 world pixels, rounded
        // out to 22 tiles plus two guard cells. Flat uses 27 + 19 lines.
        let expected = if iso { 49 * 49 } else { 27 + 19 };
        assert_eq!(counts, [expected; 3], "iso {iso}");
    }
}

#[test]
fn flat_grid_draws_both_edges_of_the_final_column_and_row() {
    let Some(gpu) = adapter() else { return };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    for (tile, left, top) in [
        (IVec2::new(i32::MAX, 0), 288, 180),
        (IVec2::new(0, i32::MAX), 320, 148),
        (IVec2::new(i32::MIN, 0), 320, 180),
        (IVec2::new(0, i32::MIN), 320, 180),
    ] {
        let mut studio = map();
        studio
            .paint_specific_tile_at("Ground", tile, 1, None)
            .unwrap();
        // At 2^31 the nearest f32 to MAX is one past the tile. The camera
        // therefore falls on its right or bottom edge, not its start.
        studio.set_camera_center(tile.as_vec2() * 32.).unwrap();
        *studio.camera_show_grid_mut() = false;
        let off = shot(&gpu, &mut renderer, &studio);
        *studio.camera_show_grid_mut() = true;
        let on = shot(&gpu, &mut renderer, &studio);
        for (x, y) in [
            (left + 16, top),
            (left + 16, top + 32),
            (left, top + 16),
            (left + 32, top + 16),
        ] {
            let i: usize = (y * 640 + x) * 4;
            assert_ne!(&off[i..i + 4], &on[i..i + 4], "{tile:?} edge at ({x},{y})");
        }
    }
}

#[test]
fn singleton_wang_anchors_survive_both_signed_limits() {
    let Some(gpu) = adapter() else { return };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    for n in [i32::MIN, i32::MAX] {
        let mut studio = map();
        let tile = IVec2::splat(n);
        studio
            .paint_specific_tile_at("Ground", tile, 3, None)
            .unwrap();
        // Include the offscreen singleton and then frame it to exercise both subtractions.
        let _ = shot(&gpu, &mut renderer, &studio);
        studio.set_camera_center(tile.as_vec2() * 32.).unwrap();
        let _ = shot(&gpu, &mut renderer, &studio);
        let uv = AtlasUv::from_rect(engine_scene::starter::path_variant_rect(
            PATH_WANG_BY_CORNERS[8],
        ));
        assert_eq!(
            renderer
                .instances
                .iter()
                .filter(|q| q.uv_min == uv.min && q.uv_max == uv.max)
                .count(),
            1
        );
    }
}

#[test]
fn wang_neighbors_never_wrap_across_the_map() {
    let max = i32::MAX;
    assert_eq!(wang_mask(max, max, |_| true), 8);
    assert_eq!(wang_mask(max, 0, |_| true), 10);
    assert_eq!(wang_mask(0, max, |_| true), 12);
    assert_eq!(wang_mask(i32::MIN, i32::MIN, |_| true), 15);
}
