//! Real viewport pipeline and texture readback. Force a backend with PATINA_EXPECT_GPU_BACKEND.
mod hitboxes;
mod particles;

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

fn effect(
    studio: &mut StudioState,
    position: [f32; 2],
    component: &str,
    values: Value,
) -> engine_scene::SceneEntityId {
    let id = studio.doc.next_placement_id().unwrap();
    engine_scene::command_bus::SceneEdit::SpawnEntity {
        position: position.into(),
        name: None,
        prefab: None,
        components: std::collections::BTreeMap::from([(component.to_owned(), values)]),
    }
    .execute(
        &mut studio.undo,
        &mut studio.doc,
        &studio.registry,
        &studio.prefabs,
        None,
    )
    .unwrap();
    id
}

#[test]
fn translucent_tint_blends_in_game_bytes_in_edit_and_play() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let mut studio = scene();
    let player = studio.selected_entity.unwrap();
    let tint = |studio: &mut StudioState, rgba: [f32; 4]| {
        studio
            .set_entity_property(player, "sample.player_spawn", "tint", json!(rgba), None)
            .unwrap();
    };
    tint(&mut studio, [1.; 4]);
    let full = shot(&gpu, &mut renderer, &studio);
    assert_eq!(&full[..4], &[26, 22, 38, 255]);
    let rgba = [0.5, 0.75, 1., 0.5];
    tint(&mut studio, rgba);
    let half = shot(&gpu, &mut renderer, &studio);
    // An opaque texel in the torso, 28 pixels above the projected foot.
    let start = 4 * (62 * 320 + 160);
    assert_ne!(&full[start..start + 4], &full[..4]);
    for c in 0..3 {
        let source = f32::from(full[start + c]) * rgba[c];
        let expected = (source + f32::from(full[c])) * 0.5;
        assert!(
            (f32::from(half[start + c]) - expected).abs() < 1.1,
            "channel {c}: expected {expected}, got {}",
            half[start + c]
        );
    }
    assert_eq!(half[start + 3], 255);
    studio.start_play().unwrap();
    assert!(half == shot(&gpu, &mut renderer, &studio));
}

#[test]
fn projected_lamp_follows_live_visibility_intensity_and_position() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let mut studio = scene();
    let plain = shot(&gpu, &mut renderer, &studio);
    let lamp = effect(
        &mut studio,
        [64., -32.],
        "engine.point_light2d",
        json!({"color":[1.,0.,0.,1.], "radius":16., "intensity":1.}),
    );
    let lit = shot(&gpu, &mut renderer, &studio);
    // Player foot P(16,16)=(0,8). Lamp P(64,-32)=(48,8).
    let red = |frame: &[u8], x: usize| frame[(90 * 320 + x) * 4];
    assert!(red(&lit, 208) > red(&plain, 208));
    assert_eq!(red(&lit, 112), red(&plain, 112));
    studio.start_play().unwrap();
    assert!(lit == shot(&gpu, &mut renderer, &studio));
    studio
        .set_entity_property(lamp, "engine.visibility", "visible", json!(false), None)
        .unwrap();
    assert!(plain == shot(&gpu, &mut renderer, &studio));
    studio
        .set_entity_property(lamp, "engine.visibility", "visible", json!(true), None)
        .unwrap();
    studio
        .set_entity_property(lamp, "engine.point_light2d", "intensity", json!(0.), None)
        .unwrap();
    assert!(plain == shot(&gpu, &mut renderer, &studio));
    studio
        .set_entity_property(lamp, "engine.point_light2d", "intensity", json!(1.), None)
        .unwrap();
    studio
        .set_entity_property(lamp, "engine.transform", "xy", json!([-32., 64.]), None)
        .unwrap();
    let moved = shot(&gpu, &mut renderer, &studio);
    assert_eq!(red(&moved, 208), red(&plain, 208));
    assert_eq!(red(&moved, 112), red(&lit, 208));
    studio.stop_play();
    assert!(lit == shot(&gpu, &mut renderer, &studio));
}

fn quadrant(x: i32, y: i32) -> [u8; 4] {
    match (x % 32 >= 16, y % 32 >= 16) {
        (false, false) => [255, 0, 0, 255],
        (true, false) => [0, 255, 0, 255],
        (false, true) => [0, 0, 255, 255],
        (true, true) => [255, 255, 0, 255],
    }
}

fn write_checker(path: PathBuf) {
    let mut png = png::Encoder::new(std::fs::File::create(path).unwrap(), 32, 32);
    png.set_color(png::ColorType::Rgba);
    png.set_depth(png::BitDepth::Eight);
    let mut writer = png.write_header().unwrap();
    let pixels: Vec<_> = (0..32)
        .flat_map(|y| (0..32).flat_map(move |x| quadrant(x, y)))
        .collect();
    writer.write_image_data(&pixels).unwrap();
    writer.finish().unwrap();
}

fn painted_checker(root: &Path, projection: GridProjection) -> StudioState {
    let mut studio = StudioState::new_with_sample();
    studio.new_blank_scene("Layer visibility", 32);
    if projection == ISO {
        studio
            .set_scene_property("game_projection", Some(json!("isometric_2_to_1")))
            .unwrap();
    }
    studio.files.project_root = Some(root.into());
    studio.scene_path = root.join("map.scene.json");
    studio.active_layer = "Ground".into();
    studio.set_layer_tileset("checker.png").unwrap();
    studio
        .paint_specific_tile_at("Ground", IVec2::new(2, 0), 1, None)
        .unwrap();
    studio.set_camera_center(Vec2::new(80., 16.)).unwrap();
    *studio.camera_zoom_index_mut() = 1;
    *studio.camera_show_frame_mut() = false;
    *studio.camera_show_grid_mut() = false;
    studio
}

#[test]
fn layer_eyes_change_edit_but_not_clean_game_or_play() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let dir = tempfile::tempdir().unwrap();
    write_checker(dir.path().join("checker.png"));
    let has_red = |frame: &[u8]| frame.as_chunks::<4>().0.contains(&quadrant(0, 0));
    for projection in [GridProjection::Orthogonal, ISO] {
        let mut studio = painted_checker(dir.path(), projection);
        let ground = engine_scene::viewport::layers::layer_index(&studio.doc, "Ground").unwrap();
        let hide = |studio: &mut StudioState, hidden: bool| {
            let set = engine_scene::viewport::LayerSet::default().with(ground, hidden);
            studio
                .apply_viewport(
                    &[engine_scene::viewport::ViewportOp::Studio {
                        controls: engine_scene::viewport::studio::StudioPatch {
                            hidden_layers: set,
                            ..Default::default()
                        },
                    }],
                    studio.view_revision(),
                    false,
                )
                .unwrap();
        };
        let game = shot(&gpu, &mut renderer, &studio);
        assert!(has_red(&game));
        assert!(has_red(&grid_tests::shot(&gpu, &mut renderer, &studio)));
        hide(&mut studio, true);
        assert!(!has_red(&grid_tests::shot(&gpu, &mut renderer, &studio)));
        assert!(
            game == shot(&gpu, &mut renderer, &studio),
            "{projection:?} clean Game"
        );
        studio.start_play().unwrap();
        assert!(studio.controls().hidden_layers.contains(ground));
        assert!(
            has_red(&grid_tests::shot(&gpu, &mut renderer, &studio)),
            "{projection:?} Play"
        );
        assert!(has_red(&shot(&gpu, &mut renderer, &studio)));
        studio.stop_play();

        // An authored hidden layer stays out of the game even with the Edit eye on.
        studio.doc.layer_mut("Ground").unwrap().visible = false;
        hide(&mut studio, false);
        assert!(!has_red(&shot(&gpu, &mut renderer, &studio)));
        studio.start_play().unwrap();
        assert!(!has_red(&grid_tests::shot(&gpu, &mut renderer, &studio)));
    }
}

/// Layers sharing a name share the first one's eye, as the Layers panel shows one state for
/// every row with that name and every edit resolves the name to the first.
#[test]
fn a_layer_eye_hides_every_layer_with_its_name() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let dir = tempfile::tempdir().unwrap();
    write_checker(dir.path().join("checker.png"));
    let has_red = |frame: &[u8]| frame.as_chunks::<4>().0.contains(&quadrant(0, 0));
    let mut studio = painted_checker(dir.path(), GridProjection::Orthogonal);
    let mut twin = studio.doc.layer("Ground").unwrap().clone();
    twin.name = "Trees".into();
    studio.doc.tile_layers.push(twin.clone());
    studio.doc.tile_layers.push(twin);
    let at = |name| engine_scene::viewport::layers::layer_index(&studio.doc, name).unwrap();
    let (ground, trees) = (at("Ground"), at("Trees"));
    let hide = |studio: &mut StudioState, indices: &[u32]| {
        let set = indices
            .iter()
            .try_fold(engine_scene::viewport::LayerSet::default(), |set, &i| {
                set.with(i, true)
            });
        studio
            .apply_viewport(
                &[engine_scene::viewport::ViewportOp::Studio {
                    controls: engine_scene::viewport::studio::StudioPatch {
                        hidden_layers: set,
                        ..Default::default()
                    },
                }],
                studio.view_revision(),
                false,
            )
            .unwrap();
    };
    hide(&mut studio, &[ground]);
    assert!(has_red(&grid_tests::shot(&gpu, &mut renderer, &studio)));
    hide(&mut studio, &[ground, trees]);
    assert!(
        !has_red(&grid_tests::shot(&gpu, &mut renderer, &studio)),
        "the second Trees layer follows the first's eye"
    );
}

#[test]
fn collision_feedback_survives_an_opaque_imported_layer() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let dir = tempfile::tempdir().unwrap();
    write_checker(dir.path().join("checker.png"));
    for projection in [GridProjection::Orthogonal, ISO] {
        let mut studio = painted_checker(dir.path(), projection);
        studio.delete_selected_entity().unwrap();
        studio.doc.layer_mut("Ground").unwrap().name = "Canopy".into();
        studio.execute_command_action(crate::CommandAction::SelectLayerCollision);
        let game = shot(&gpu, &mut renderer, &studio);
        let before = grid_tests::shot(&gpu, &mut renderer, &studio);
        assert!(before.as_chunks::<4>().0.contains(&quadrant(0, 0)));
        studio
            .paint_specific_tile_at("Collision", IVec2::new(2, 0), 1, None)
            .unwrap();
        let after = grid_tests::shot(&gpu, &mut renderer, &studio);
        let changed = before
            .as_chunks::<4>()
            .0
            .iter()
            .zip(after.as_chunks::<4>().0)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            changed,
            if projection == ISO { 256 } else { 1024 },
            "{projection:?}"
        );
        assert!(game == shot(&gpu, &mut renderer, &studio));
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
    write_checker(dir.path().join("checker.png"));

    // A 32px grid repeats one image. A 16px grid addresses each quadrant
    // as a separate atlas cell. Both use a 32px scene grid.
    for side in [32_i32, 16] {
        let mut studio = scene();
        studio.delete_selected_entity().unwrap();
        studio.files.project_root = Some(dir.path().into());
        studio.scene_path = dir.path().join("map.scene.json");
        studio.active_layer = "Ground".into();
        // Imported layer with a sub-cell shift, more than a full viewport from
        // the corresponding logical cells of an unshifted layer.
        let offset = IVec2::new(1789, -837);
        let ground = studio.doc.layer_mut("Ground").unwrap();
        ground.px_offset = offset.to_array();
        ground.int_grid_size = (side != 32).then(|| u32::try_from(side).unwrap());
        studio.set_layer_tileset("checker.png").unwrap();
        let first = IVec2::new(227, -144);
        for step in [IVec2::ZERO, IVec2::X, IVec2::Y, IVec2::ONE] {
            let cell = first + step;
            let center = (cell * side + offset + IVec2::splat(side / 2)).as_vec2();
            let tile = if side == 16 {
                1 + step.x + 2 * step.y
            } else {
                1
            };
            assert_eq!(studio.world_to_tile(center), Some(cell));
            studio
                .paint_specific_tile_at("Ground", cell, tile, None)
                .unwrap();
        }
        let center = ((first + IVec2::ONE) * side + offset).as_vec2();
        assert_eq!(game_frame_center(&studio), ISO.to_view(center));
        let edit = shot(&gpu, &mut renderer, &studio);
        let mut covered = 0;
        for (i, pixel) in edit.as_chunks::<4>().0.iter().enumerate() {
            let i = i32::try_from(i).unwrap();
            let (x, y) = (i % 320 - 160, i / 320 - 90);
            // Inverse-project the pixel centre (x + 0.5, y + 0.5), translate
            // to the first cell and floor, independently of the production code.
            let (u, v) = (x + 2 * y + 1 + side, 2 * y - x + side);
            if (0..2 * side).contains(&u) && (0..2 * side).contains(&v) {
                assert_eq!(*pixel, quadrant(u, v), "sample ({x},{y}) from ({u},{v})");
                covered += 1;
            } else {
                assert_eq!(pixel, &edit[..4], "spill at ({x},{y})");
            }
        }
        assert_eq!(covered, side * side);
        studio.set_projection(GridProjection::Orthogonal).unwrap();
        assert!(edit == shot(&gpu, &mut renderer, &studio));
        studio.start_play().unwrap();
        studio.step_play(0.05, Vec2::X);
        assert!(edit == shot(&gpu, &mut renderer, &studio));
    }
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
            .as_chunks::<4>()
            .0
            .iter()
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

fn imported_scene() -> (tempfile::TempDir, StudioState) {
    let dir = tempfile::tempdir().unwrap();
    write_checker(dir.path().join("checker.png"));
    let recipe = json!({
        "version":1,"id":"flags","name":"Flags",
        "sources":[{"id":"flag","path":"checker.png"}],
        "layout":{"kind":"images"},
        "clips":[{"id":"default","name":"Wave","frames":[
            {"frame":"flag","pivot":[8,24]},
            {"frame":"flag","pivot":[24,8]}
        ]}]
    });
    std::fs::write(dir.path().join("flags.sprite.json"), recipe.to_string()).unwrap();
    let mut studio = scene();
    studio.delete_selected_entity().unwrap();
    studio.files.project_root = Some(dir.path().into());
    studio.scene_path = dir.path().join("map.scene.json");
    (dir, studio)
}

fn place_flag(studio: &mut StudioState, pos: Vec2) -> engine_scene::SceneEntityId {
    let root = studio.files.project_root.as_deref().unwrap();
    let sprite = engine_scene::sprite_source::SpriteSource {
        source: "flags.sprite.json".into(),
        ..Default::default()
    };
    let actor = studio.doc.next_placement_id().unwrap();
    engine_sprite::project::place_sprite(root, pos.to_array(), sprite)
        .unwrap()
        .execute(
            &mut studio.undo,
            &mut studio.doc,
            &studio.registry,
            &studio.prefabs,
            None,
        )
        .unwrap();
    actor
}

#[test]
fn edit_and_play_follow_the_first_drivable_imported_sprite() {
    let first = Vec2::new(-240., 96.);
    let second = Vec2::new(216., -80.);
    for (settings, second_kinematic, drives_first) in [
        (json!({"id":"a","kind":"fixed"}), false, false),
        (json!({"id":"a","kind":"dynamic"}), true, false),
        (json!({"id":"a"}), false, false),
        (json!({"id":"a","kind":"kinematic"}), false, true),
    ] {
        let (_dir, mut studio) = imported_scene();
        let a = place_flag(&mut studio, first);
        let b = place_flag(&mut studio, second);
        let body = engine_scene::dynamics::BODY;
        studio
            .set_entity_property(a, body, "settings", settings, None)
            .unwrap();
        if second_kinematic {
            studio
                .set_entity_property(
                    b,
                    body,
                    "settings",
                    json!({"id":"b","kind":"kinematic"}),
                    None,
                )
                .unwrap();
        }
        let (id, origin) = if drives_first {
            (a, first)
        } else {
            (b, second)
        };
        let center = ISO.to_view(origin);
        assert_eq!(game_frame_center(&studio), center);
        let source = studio.doc.clone();
        studio.start_play().unwrap();
        assert_eq!(game_frame_center(&studio), center);
        studio.step_play(0.05, Vec2::X);
        let pie = studio.pie.as_ref().unwrap();
        assert_eq!(
            pie.session.map.ecs_to_scene.get(&pie.player_entity),
            Some(&id)
        );
        let pos = pie
            .session
            .world()
            .get::<&Transform>(pie.player_entity)
            .unwrap()
            .xy();
        let moved = ISO.to_view(pos) - center;
        let followed = game_frame_center(&studio) - center;
        assert!(moved.x > 0. && moved.y.abs() < 0.001, "{moved:?}");
        assert!(followed.x > 0. && followed.y.abs() < 0.001, "{followed:?}");
        studio.stop_play();
        assert_eq!(source, studio.doc);
    }
}

#[test]
fn disabled_masks_still_honor_draw_sprite_for_color_and_picking() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    for imported in [false, true] {
        let (_dir, mut studio) = imported_scene();
        let (actor, probe) = if imported {
            (place_flag(&mut studio, Vec2::ZERO), Vec2::new(4., -4.))
        } else {
            (
                studio.place_prefab_at("player.spawn", Vec2::ZERO).unwrap(),
                Vec2::new(0., -20.),
            )
        };
        let logical = ISO.to_logical(probe);
        let shown = shot(&gpu, &mut renderer, &studio);
        assert!(
            shown
                .as_chunks::<4>()
                .0
                .iter()
                .any(|pixel| pixel != &shown[..4])
        );
        assert_eq!(studio.pick_entity_at(logical), Some(actor));
        let mask = "engine.sprite_mask";
        studio
            .set_entity_property(actor, mask, "enabled", json!(false), None)
            .unwrap();
        let hidden = shot(&gpu, &mut renderer, &studio);
        assert!(
            hidden
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| pixel == &hidden[..4])
        );
        assert_eq!(studio.pick_entity_at(logical), None);
        studio.start_play().unwrap();
        assert!(hidden == shot(&gpu, &mut renderer, &studio));
        assert_eq!(studio.pick_entity_at(logical), None);
        studio
            .set_entity_property(actor, mask, "draw_sprite", json!(true), None)
            .unwrap();
        assert!(shown == shot(&gpu, &mut renderer, &studio));
        assert_eq!(studio.pick_entity_at(logical), Some(actor));
        studio.stop_play();
        assert!(hidden == shot(&gpu, &mut renderer, &studio));
    }
}

#[test]
fn imported_sprite_visual_and_hit_follow_rotated_scaled_clip_pivots() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let (_dir, mut studio) = imported_scene();
    let pos = Vec2::new(-240., 96.);
    let actor = place_flag(&mut studio, pos);
    studio
        .set_entity_property(actor, "engine.transform", "rotation_deg", json!(90.), None)
        .unwrap();
    studio
        .set_entity_property(actor, "engine.transform", "scale_xy", json!([2., 1.]), None)
        .unwrap();
    let mut check = |studio: &StudioState, pivot: IVec2| {
        let center = ISO.to_view(pos);
        assert_eq!(game_frame_center(studio), center);
        let pixels = shot(&gpu, &mut renderer, studio);
        // Rotation takes (2 * (u - px), v - py) to (py - v, 2 * (u - px)).
        for (i, pixel) in pixels.as_chunks::<4>().0.iter().enumerate() {
            let i = i32::try_from(i).unwrap();
            let (x, y) = (i % 320 - 160, i / 320 - 90);
            let (u, v) = (pivot.x + y.div_euclid(2), pivot.y - 1 - x);
            if (0..32).contains(&u) && (0..32).contains(&v) {
                assert_eq!(*pixel, quadrant(u, v), "{pivot:?} at ({x},{y})");
            } else {
                assert_eq!(pixel, &pixels[..4], "{pivot:?} spill at ({x},{y})");
            }
        }
        for (probe, expected) in [
            (Vec2::new(20., 32.), pivot.x == 8),
            (Vec2::new(-20., -32.), pivot.x == 24),
        ] {
            assert_eq!(
                studio.pick_entity_at(ISO.to_logical(center + probe)),
                expected.then_some(actor)
            );
        }
    };
    check(&studio, IVec2::new(8, 24));
    studio.start_play().unwrap();
    check(&studio, IVec2::new(8, 24));
    for _ in 0..3 {
        studio.step_play(0.05, Vec2::ZERO);
    }
    check(&studio, IVec2::new(24, 8));
    studio.step_play(0.05, Vec2::X);
    let play = studio.pie.as_ref().unwrap();
    let moved = play
        .session
        .world()
        .get::<&Transform>(play.player_entity)
        .unwrap()
        .xy();
    let delta = ISO.to_view(moved - pos);
    assert!(delta.x > 0. && delta.y.abs() < 0.001, "{delta:?}");
}

#[test]
fn bounds_and_collision_follow_view_commands_without_changing_handles_picks_or_game_pixels() {
    use crate::CommandAction;
    use engine_scene::viewport::ViewportOp;
    use engine_scene::viewport::studio::{StudioPatch, Zoom};

    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    for projection in [ISO, GridProjection::Orthogonal] {
        let mut studio = StudioState::new_with_sample();
        studio.new_blank_scene("Viewport overlays", 32);
        if projection == ISO {
            studio
                .set_scene_property("game_projection", Some(json!("isometric_2_to_1")))
                .unwrap();
        }
        studio
            .paint_specific_tile_at("Collision", IVec2::new(3, 0), 1, None)
            .unwrap();
        studio.set_workspace(StudioPatch {
            zoom: Some(Zoom::Full),
            grid: Some(false),
            camera_frame: Some(false),
            ..Default::default()
        });
        let foot = engine_scene::starter::game_foot_offset(projection, 32.);
        studio.set_camera_center(foot).unwrap();
        assert_eq!(studio.camera().projection, projection);
        let chest = projection.to_logical(projection.to_view(foot) - Vec2::Y * 28.);
        let actor = studio.selected_entity.unwrap();
        assert_eq!(studio.pick_entity_at(chest), Some(actor));
        let game = shot(&gpu, &mut renderer, &studio);
        let edit = grid_tests::shot(&gpu, &mut renderer, &studio);
        studio.execute_command_action(CommandAction::ToggleBounds);
        let plain = grid_tests::shot(&gpu, &mut renderer, &studio);
        assert!(plain != edit, "{projection:?} brush outline");
        assert_eq!(studio.pick_entity_at(chest), Some(actor));

        studio.execute_command_action(CommandAction::SelectTool(StudioTool::Move));
        let handles = grid_tests::shot(&gpu, &mut renderer, &studio);
        studio.execute_command_action(CommandAction::ToggleBounds);
        let outlined = grid_tests::shot(&gpu, &mut renderer, &studio);
        assert!(handles != outlined, "{projection:?} move outline");
        // Both axes extend from the foot at the centre of this 640 × 360 texture.
        for pixel in [180 * 640 + 328, 188 * 640 + 320] {
            let axis = handles.as_chunks::<4>().0[pixel];
            assert_ne!(axis, plain.as_chunks::<4>().0[pixel]);
            assert_eq!(axis, outlined.as_chunks::<4>().0[pixel]);
        }

        studio.execute_command_action(CommandAction::ToggleCollisionOverlay);
        let overlay = grid_tests::shot(&gpu, &mut renderer, &studio);
        assert!(overlay != outlined, "{projection:?} collision");
        assert!(game == shot(&gpu, &mut renderer, &studio));
        studio
            .apply_viewport(&[ViewportOp::Undo {}], studio.view_revision(), false)
            .unwrap();
        assert!(outlined == grid_tests::shot(&gpu, &mut renderer, &studio));
        studio.execute_command_action(CommandAction::SelectLayerCollision);
        assert!(overlay == grid_tests::shot(&gpu, &mut renderer, &studio));
    }
}

#[test]
fn shifted_fine_collision_grid_matches_painted_pixels_in_both_views() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let cell = IVec2::new(-177, 119);
    let offset = IVec2::new(5, 7);
    let center = (cell * 16 + offset + IVec2::splat(8)).as_vec2();
    for projection in [ISO, GridProjection::Orthogonal] {
        let mut studio = scene();
        studio.delete_selected_entity().unwrap();
        let collision = studio.doc.layer_mut("Collision").unwrap();
        collision.int_grid_size = Some(16);
        collision.px_offset = offset.to_array();
        studio.active_layer = "Collision".into();
        studio.active_tool = StudioTool::Brush;
        studio.selected_tile_id = 1;
        studio.set_projection(projection).unwrap();
        studio.set_camera_center(center).unwrap();
        *studio.camera_zoom_index_mut() = 1;
        *studio.camera_show_frame_mut() = false;
        *studio.camera_show_grid_mut() = false;
        let game = shot(&gpu, &mut renderer, &studio);
        let empty = grid_tests::shot(&gpu, &mut renderer, &studio);
        studio.cursor_tile = studio.world_to_tile(center).unwrap();
        assert_eq!(studio.cursor_tile, cell);
        assert_eq!(studio.cursor_cell_center(), center);
        studio.apply_keyboard_map_action().unwrap();
        let painted = grid_tests::shot(&gpu, &mut renderer, &studio);
        assert!(
            game == shot(&gpu, &mut renderer, &studio),
            "collision leaked into Game"
        );
        let mut count = 0;
        for (i, (a, b)) in painted
            .as_chunks::<4>()
            .0
            .iter()
            .zip(empty.as_chunks::<4>().0.iter())
            .enumerate()
        {
            let i = i32::try_from(i).unwrap();
            let (x, y) = (i % 640 - 320, i / 640 - 180);
            let (u, v) = if projection == ISO {
                (x + 2 * y + 9, 2 * y - x + 8)
            } else {
                (x + 8, y + 8)
            };
            let inside = (0..16).contains(&u) && (0..16).contains(&v);
            assert_eq!(a != b, inside, "{projection:?} overlay at ({x}, {y})");
            count += i32::from(inside);
        }
        assert_eq!(count, if projection == ISO { 64 } else { 256 });
    }
}
