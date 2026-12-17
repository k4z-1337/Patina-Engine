//! Real viewport pipeline and texture readback. Force a backend with PATINA_EXPECT_GPU_BACKEND.
use super::*;
use engine_render::{GpuContext, read_texture_rgba8};
use serde_json::json;

const ISO: GridProjection = GridProjection::Isometric2to1;

fn scene() -> StudioState {
    let mut studio = StudioState::new_with_sample();
    studio.new_blank_scene("Diamond frame", 32);
    studio
        .set_scene_property("game_projection", Some(json!("isometric_2_to_1")))
        .unwrap();
    studio
}

fn shot(gpu: &GpuContext, renderer: &mut WgpuViewportRenderer, studio: &StudioState) -> Vec<u8> {
    let frame = renderer.render_game_frame_to_texture(&gpu.device, &gpu.queue, studio, 320, 180);
    read_texture_rgba8(gpu, &frame).unwrap()
}

fn quadrant(x: i32, y: i32) -> [u8; 4] {
    match (x % 32 >= 16, y % 32 >= 16) {
        (false, false) => [255, 0, 0, 255],
        (true, false) => [0, 255, 0, 255],
        (false, true) => [0, 0, 255, 255],
        (true, true) => [255, 255, 0, 255],
    }
}

#[test]
fn every_projected_texel_matches_the_inverse_grid_in_edit_and_play() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let dir = tempfile::tempdir().unwrap();
    let mut png = png::Encoder::new(
        std::fs::File::create(dir.path().join("checker.png")).unwrap(),
        32,
        32,
    );
    png.set_color(png::ColorType::Rgba);
    png.set_depth(png::BitDepth::Eight);
    let mut writer = png.write_header().unwrap();
    let pixels: Vec<_> = (0..32)
        .flat_map(|y| (0..32).flat_map(move |x| quadrant(x, y)))
        .collect();
    writer.write_image_data(&pixels).unwrap();
    writer.finish().unwrap();

    let mut studio = scene();
    studio.delete_selected_entity().unwrap();
    studio.files.project_root = Some(dir.path().into());
    studio.scene_path = dir.path().join("map.scene.json");
    studio.active_layer = "Ground".into();
    // Imported layer with a sub-cell shift, more than a full viewport from
    // the corresponding logical cells of an unshifted layer.
    let offset = IVec2::new(1789, -837);
    studio.doc.layer_mut("Ground").unwrap().px_offset = offset.to_array();
    studio.set_layer_tileset("checker.png").unwrap();
    let first = IVec2::new(227, -144);
    for step in [IVec2::ZERO, IVec2::X, IVec2::Y, IVec2::ONE] {
        let cell = first + step;
        let center = (cell * 32 + offset + IVec2::splat(16)).as_vec2();
        assert_eq!(studio.world_to_tile(center), cell);
        studio
            .paint_specific_tile_at("Ground", cell, 1, None)
            .unwrap();
    }
    let center = ((first + IVec2::ONE) * 32 + offset).as_vec2();
    assert_eq!(game_frame_center(&studio), ISO.to_view(center));
    let edit = shot(&gpu, &mut renderer, &studio);
    let mut covered = 0;
    for (i, pixel) in edit.chunks_exact(4).enumerate() {
        let i = i32::try_from(i).unwrap();
        let (x, y) = (i % 320 - 160, i / 320 - 90);
        // Inverse-project the pixel centre (x + 0.5, y + 0.5), translate
        // to the first cell and floor, independently of the production code.
        let (u, v) = (x + 2 * y + 33, 2 * y - x + 32);
        if (0..64).contains(&u) && (0..64).contains(&v) {
            assert_eq!(pixel, quadrant(u, v), "sample ({x},{y}) from ({u},{v})");
            covered += 1;
        } else {
            assert_eq!(pixel, &edit[..4], "spill at ({x},{y})");
        }
    }
    assert_eq!(covered, 1024);
    studio.set_projection(GridProjection::Orthogonal).unwrap();
    assert!(edit == shot(&gpu, &mut renderer, &studio));
    studio.start_play().unwrap();
    studio.step_play(0.05, Vec2::X);
    assert!(edit == shot(&gpu, &mut renderer, &studio));
}

#[test]
fn picking_and_pixels_agree_on_projected_feet_and_explicit_layers() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let mut studio = scene();
    studio.snap_to_grid = false;
    let player = studio.selected_entity.unwrap();
    studio
        .set_entity_property(
            player,
            "sample.player_spawn",
            "tint",
            json!([1., 0., 0., 1.]),
            None,
        )
        .unwrap();
    // The villager uses the same sprite. A move that increases logical Y
    // decreases screen Y here, so sorting on logical Y would reverse both.
    let back = Vec2::new(-6., 2.);
    let npc = studio.place_prefab_at("npc.villager", back).unwrap();
    let chest = ISO.to_logical(Vec2::new(0., -18.));
    let red_pixels = |frame: &[u8]| {
        frame
            .chunks_exact(4)
            .filter(|p| p[0] > 0 && p[1] == 0 && p[2] == 0)
            .count()
    };
    let behind = shot(&gpu, &mut renderer, &studio);
    assert_eq!(studio.pick_entity_at(chest), Some(player));
    assert!(red_pixels(&behind) > 100);
    studio.move_entity_to(npc, -back, None).unwrap();
    let front = shot(&gpu, &mut renderer, &studio);
    assert_eq!(studio.pick_entity_at(chest), Some(npc));
    assert!(red_pixels(&front) < red_pixels(&behind) / 2);
    studio
        .set_entity_property(player, "engine.render_layer", "layer", json!(10), None)
        .unwrap();
    let above = shot(&gpu, &mut renderer, &studio);
    assert_eq!(studio.pick_entity_at(chest), Some(player));
    assert_eq!(red_pixels(&above), red_pixels(&behind));
    studio.start_play().unwrap();
    assert!(above == shot(&gpu, &mut renderer, &studio));
    assert_eq!(studio.pick_entity_at(chest), Some(player));
}
