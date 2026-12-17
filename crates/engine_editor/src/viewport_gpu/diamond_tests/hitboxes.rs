//! Real saved import rules through the same edits as sprite_import_edit.
use super::*;
use engine_ecs::physics2d::{Character2d, ColliderId, ColliderParts2d};
use engine_sprite::project::{Edit, Hitbox, HitboxScope, SpriteDocument};

fn rule(sprite: &mut SpriteDocument, rect: [i32; 4], sensor: bool) {
    let edit = Edit::SetHitboxes {
        scope: HitboxScope::Clip,
        key: "default".into(),
        rectangles: Some(vec![Hitbox {
            id: 7,
            rect,
            sensor,
        }]),
    };
    sprite.edit(sprite.revision(), edit, false, None).unwrap();
    sprite.save(sprite.revision()).unwrap();
}

fn flag(sensor: bool) -> (tempfile::TempDir, StudioState) {
    let dir = tempfile::tempdir().unwrap();
    let mut png = png::Encoder::new(
        std::fs::File::create(dir.path().join("flags.png")).unwrap(),
        32,
        64,
    );
    png.set_color(png::ColorType::Rgba);
    png.set_depth(png::BitDepth::Eight);
    let mut writer = png.write_header().unwrap();
    writer
        .write_image_data(&[222, 47, 99, 255].repeat(32 * 64))
        .unwrap();
    writer.finish().unwrap();
    let mut sprite = SpriteDocument::open(dir.path(), "flags.sprite.json").unwrap();
    let definition = json!({
        "version":1,"id":"flags","name":"Flags",
        "sources":[{"id":"flag","path":"flags.png"}],
        "layout":{"kind":"images"},
        "clips":[{"id":"default","name":"Wave","frames":[
            {"frame":"flag","pivot":[16,56]}
        ]}]
    });
    sprite
        .edit(0, Edit::Replace { definition }, false, None)
        .unwrap();
    rule(&mut sprite, [8, 48, 16, 16], sensor);
    let mut studio = scene();
    studio.files.project_root = Some(dir.path().into());
    studio.scene_path = dir.path().join("map.scene.json");
    (dir, studio)
}

fn walk(studio: &mut StudioState, dt: f32, frames: u32, axis: Vec2) -> Vec2 {
    for _ in 0..frames {
        studio.step_play(dt, axis);
    }
    let pie = studio.pie.as_ref().unwrap();
    pie.session
        .world()
        .get::<&Transform>(pie.player_entity)
        .unwrap()
        .xy()
}

#[test]
fn imported_tall_prop_blocks_the_starter_at_its_foot_on_every_fixed_tick() {
    let (_dir, mut studio) = flag(false);
    let obstacle = place_flag(&mut studio, Vec2::new(64., 16.));
    let source = studio.doc.clone();
    for (dt, frames) in [(1. / 60., 48), (0.05, 16)] {
        studio.start_play().unwrap();
        let pos = walk(&mut studio, dt, frames, ISO.to_view(Vec2::X).normalize());
        // Pip's right edge is x + 24. The flag's left edge is 64 - 8.
        assert_eq!(pos, Vec2::new(32., 0.));
        let pie = studio.pie.as_ref().unwrap();
        let entity = pie.session.map.scene_to_ecs[&obstacle];
        let player = pie
            .session
            .world()
            .get::<&Character2d>(pie.player_entity)
            .unwrap();
        assert!(
            player
                .movement
                .contacts
                .contains(&Some(ColliderId::Part { entity, part: 7 }))
        );
        drop(player);
        studio.stop_play();
        assert_eq!(studio.doc, source);
    }
}

#[test]
fn solid_sprite_hitboxes_drive_against_painted_walls_but_sensors_do_not() {
    for sensor in [false, true] {
        let (_dir, mut studio) = flag(sensor);
        studio.delete_selected_entity().unwrap();
        place_flag(&mut studio, Vec2::ZERO);
        for y in -4..=0 {
            studio
                .paint_specific_tile_at("Collision", IVec2::new(1, y), 1, None)
                .unwrap();
        }
        for axis in [ISO.to_view(Vec2::X).normalize(), Vec2::X] {
            studio.start_play().unwrap();
            let pos = walk(&mut studio, 0.05, 16, axis);
            if sensor {
                assert!(
                    pos.x > 48.,
                    "sensor unexpectedly blocked the player at {pos:?}"
                );
            } else {
                assert_eq!(pos.x, 24., "8px from the wall");
            }
            if axis == Vec2::X {
                assert!(
                    pos.y < -48.,
                    "screen-right should slide up the wall: {pos:?}"
                );
            } else {
                assert_eq!(pos.y, 0.);
            }
            studio.stop_play();
        }
    }
}

#[test]
fn fixed_sprite_frame_drives_shape_color_and_pick_together() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let (dir, mut studio) = imported_scene();
    let mut sprite = SpriteDocument::open(dir.path(), "flags.sprite.json").unwrap();
    let mut definition = sprite.definition().unwrap();
    // 24ms snaps to one fixed tick. A wall-clock animation would select
    // different frames on several of the steps below.
    for frame in definition["clips"][0]["frames"].as_array_mut().unwrap() {
        frame["duration_ms"] = json!(24);
    }
    sprite
        .edit(0, Edit::Replace { definition }, false, None)
        .unwrap();
    rule(&mut sprite, [8, 8, 16, 16], false);
    let actor = place_flag(&mut studio, Vec2::ZERO);
    studio.start_play().unwrap();
    let mut seen = [false; 2];
    for _ in 0..8 {
        studio.step_play(1. / 60., Vec2::ZERO);
        let pie = studio.pie.as_ref().unwrap();
        let entity = pie.session.map.scene_to_ecs[&actor];
        let bounds = pie
            .session
            .world()
            .get::<&ColliderParts2d>(entity)
            .unwrap()
            .solid_bounds()
            .unwrap();
        let frame = pie.sprite_frames()[&actor];
        seen[frame] = true;
        let first = frame == 0;
        let min = if first {
            Vec2::new(0., -16.)
        } else {
            Vec2::new(-16., 0.)
        };
        assert_eq!(bounds.min().as_vec2(), min);
        // Of the two pivots (8,24) and (24,8), only the first covers (19,-19).
        let target = ISO.to_logical(Vec2::new(19., -19.));
        assert_eq!(studio.pick_entity_at(target), first.then_some(actor));
        let pixels = shot(&gpu, &mut renderer, &studio);
        let start = 4 * (71 * 320 + 179);
        assert_eq!(pixels[start..start + 4] != pixels[..4], first);
    }
    assert_eq!(seen, [true, true]);
}

/// Same two screen-right runs as the native and browser PNG collision proof.
/// The small map clamps the camera to (0, 0), independent of the follower.
#[test]
fn arrow_right_stops_at_the_exported_corner_and_keeps_the_tall_flags_upright() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let atlas = StudioAtlasData::build();
    let mut renderer = WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &atlas);
    let flag_color = [222, 47, 99, 255];
    for starter in [false, true] {
        let (_dir, mut studio) = flag(false);
        if starter {
            place_flag(&mut studio, Vec2::new(64., -16.));
            place_flag(&mut studio, Vec2::new(48., -32.));
        } else {
            studio.delete_selected_entity().unwrap();
            place_flag(&mut studio, Vec2::ZERO);
            for (x, y) in [(1, 0), (1, -1), (1, -2), (0, -2)] {
                studio
                    .paint_specific_tile_at("Collision", IVec2::new(x, y), 1, None)
                    .unwrap();
            }
        }
        for y in -2..=1 {
            for x in -2..=1 {
                studio
                    .paint_specific_tile_at("Ground", IVec2::new(x, y), 1, None)
                    .unwrap();
            }
        }
        studio.start_play().unwrap();
        let expected = if starter {
            Vec2::new(32., -32.)
        } else {
            Vec2::new(24., -24.)
        };
        assert_eq!(walk(&mut studio, 0.05, 16, Vec2::X), expected);
        assert_eq!(game_frame_center(&studio), Vec2::ZERO);
        let shot = shot(&gpu, &mut renderer, &studio);
        let pixels = shot.as_chunks::<4>().0;
        if starter {
            // At (192,98) the explorer overlaps the rear flag, and the
            // foreground flag covers the explorer below screen y = 46.
            let player = atlas.rgba.as_chunks::<4>().0;
            let row = usize::try_from(ATLAS_W).unwrap();
            for y in 38..110 {
                for x in 184..216 {
                    let pixel = pixels[y * 320 + x];
                    if x < 208 && y < 46 {
                        let actor = player[(96 + y - 32) * row + x - 177];
                        if actor[3] == 255 {
                            assert_eq!(pixel, actor, "explorer ({x},{y})");
                            continue;
                        }
                        if actor[3] != 0 {
                            continue;
                        }
                    }
                    assert_eq!(pixel, flag_color, "flag ({x},{y})");
                }
            }
        } else {
            for y in 34..98 {
                assert!(
                    pixels[y * 320 + 168..y * 320 + 200]
                        .iter()
                        .all(|&p| p == flag_color),
                    "flag row {y}"
                );
            }
        }
    }
}

#[test]
fn temporary_source_and_transform_changes_replace_the_live_shape_only() {
    let (_dir, mut studio) = flag(false);
    let obstacle = place_flag(&mut studio, Vec2::new(64., 16.));
    let original = studio.doc.clone();
    let source = engine_scene::sprite_source::COMPONENT;
    let extent = |studio: &mut StudioState| {
        studio.step_play(1. / 60., Vec2::ZERO);
        let pie = studio.pie.as_ref().unwrap();
        let id = pie.session.map.scene_to_ecs[&obstacle];
        pie.session
            .world()
            .get::<&ColliderParts2d>(id)
            .ok()?
            .solid_bounds()
            .map(|shape| shape.max().as_vec2())
    };
    studio.start_play().unwrap();
    assert_eq!(extent(&mut studio), Some(Vec2::splat(8.)));
    studio
        .set_entity_property(
            obstacle,
            "engine.transform",
            "scale_xy",
            json!([2., 0.5]),
            None,
        )
        .unwrap();
    let scaled = Some(Vec2::new(16., 4.));
    assert_eq!(extent(&mut studio), scaled);
    assert!(
        studio
            .set_entity_property(
                obstacle,
                source,
                "source",
                json!("absent.sprite.json"),
                None
            )
            .is_err()
    );
    assert_eq!(
        studio.resolve_effective_components(obstacle).unwrap()[source]["source"],
        "flags.sprite.json"
    );
    assert_eq!(extent(&mut studio), scaled);
    studio
        .set_entity_property(obstacle, source, "source", json!(""), None)
        .unwrap();
    assert_eq!(extent(&mut studio), None);
    studio
        .set_entity_property(obstacle, source, "source", json!("flags.sprite.json"), None)
        .unwrap();
    assert_eq!(extent(&mut studio), scaled);
    studio.stop_play();
    assert_eq!(studio.doc, original);
    studio.start_play().unwrap();
    assert_eq!(extent(&mut studio), Some(Vec2::splat(8.)));
}
