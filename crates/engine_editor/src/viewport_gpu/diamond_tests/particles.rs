//! Game frame readbacks, with a deterministic source and no camera motion.
use super::*;
use engine_core::{ParticleBlendMode, ParticleEmitterConfig2d};
use engine_scene::particles::COMPONENT;

fn burst(color: [f32; 4]) -> ParticleEmitterConfig2d {
    ParticleEmitterConfig2d {
        interval_ticks: 0,
        initial_burst: 1,
        lifetime_min_ticks: 120,
        lifetime_max_ticks: 120,
        offset: [32., -16.],
        height_offset: 12.,
        position_spread: [0.; 2],
        height_velocity: 0.,
        velocity_spread: [0.; 2],
        height_velocity_spread: 0.,
        height_acceleration: 0.,
        wind_response: 0.,
        size_start: [32.; 2],
        size_mid: [32.; 2],
        size_end: [32.; 2],
        color_start: color,
        color_mid: color,
        color_end: color,
        ..Default::default()
    }
}

#[test]
fn projected_bursts_keep_layer_order_blend_and_birth_position() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let mut studio = scene();
    let plain = shot(&gpu, &mut renderer, &studio);
    // Create the front emitter first. Green adds over red, preserving both
    // the red and destination alpha. Drawing in scene-ID order loses green.
    let front = ParticleEmitterConfig2d {
        blend: ParticleBlendMode::Additive,
        layer: 5,
        ..burst([0., 1., 0., 0.5])
    };
    let back = burst([1., 0., 0., 1.]);
    let emitter = effect(&mut studio, [32., -16.], COMPONENT, json!(front));
    effect(&mut studio, [32., -16.], COMPONENT, json!(back));
    // P(64,-32) = (48,8). Subtract the 12px height and the camera at
    // (0,8), so the 32 × 32 quad is centred at screen (208,78).
    let check = |frame: &[u8]| {
        for (i, (pixel, background)) in frame
            .as_chunks::<4>()
            .0
            .iter()
            .zip(plain.as_chunks::<4>().0.iter())
            .enumerate()
        {
            let (x, y) = (i % 320, i / 320);
            if (192..224).contains(&x) && (62..94).contains(&y) {
                assert_eq!([pixel[0], pixel[2], pixel[3]], [255, 0, 255], "({x},{y})");
                assert!(pixel[1].abs_diff(128) <= 1, "({x},{y}) {pixel:?}");
            } else {
                assert_eq!(pixel, background, "spill at ({x},{y})");
            }
        }
    };
    check(&shot(&gpu, &mut renderer, &studio));
    studio.start_play().unwrap();
    assert!(
        plain == shot(&gpu, &mut renderer, &studio),
        "no births before the first tick"
    );
    studio.step_play(0.05, Vec2::ZERO);
    check(&shot(&gpu, &mut renderer, &studio));
    studio
        .set_entity_property(emitter, "engine.transform", "xy", json!([-64., 64.]), None)
        .unwrap();
    studio.step_play(0.05, Vec2::ZERO);
    check(&shot(&gpu, &mut renderer, &studio));
    for _ in 0..22 {
        studio.step_play(0.1, Vec2::ZERO);
    }
    assert!(
        plain == shot(&gpu, &mut renderer, &studio),
        "both bursts expired"
    );
}

#[test]
fn textured_burst_without_a_character_uses_the_project_image_and_full_pool() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let mut studio = scene();
    studio.delete_selected_entity().unwrap();
    let dir = tempfile::tempdir().unwrap();
    studio.files.project_root = Some(dir.path().into());
    studio.scene_path = dir.path().join("scenes/main.scene.json");
    write_checker(dir.path().join("checker.png"));
    let config = ParticleEmitterConfig2d {
        image: "checker.png".to_owned(),
        // Above the static preview limit, below the game's live budget.
        initial_burst: 67,
        ..burst([1.; 4])
    };
    let emitter = effect(&mut studio, [0.; 2], COMPONENT, json!(config));
    let edit = shot(&gpu, &mut renderer, &studio);
    // A scenery-only map follows the first transform, with no actor offset.
    // P(32,-16) - 12px height places the centre at screen (184,82).
    for (i, pixel) in edit.as_chunks::<4>().0.iter().enumerate() {
        let i = i32::try_from(i).unwrap();
        let (x, y) = (i % 320 - 168, i / 320 - 66);
        if (0..32).contains(&x) && (0..32).contains(&y) {
            assert_eq!(*pixel, quadrant(x, y), "source ({x},{y})");
        } else {
            assert_eq!(pixel, &edit[..4], "spill at ({x},{y})");
        }
    }
    studio.start_play().unwrap();
    studio.step_play(0.05, Vec2::ZERO);
    assert!(edit == shot(&gpu, &mut renderer, &studio));
    assert_eq!(renderer.instances.len(), 67);
    let refused = studio
        .set_entity_property(emitter, COMPONENT, "image", json!("lost.png"), None)
        .unwrap_err();
    assert!(refused.to_string().contains("lost.png"));
    studio.step_play(0.05, Vec2::ZERO);
    assert!(edit == shot(&gpu, &mut renderer, &studio));
    assert_eq!(renderer.instances.len(), 67);
}

#[test]
fn missing_or_malformed_particle_image_refuses_play_without_editing_the_scene() {
    let mut studio = scene();
    let dir = tempfile::tempdir().unwrap();
    studio.files.project_root = Some(dir.path().into());
    let config = ParticleEmitterConfig2d {
        image: "missing.png".to_owned(),
        ..burst([1.; 4])
    };
    effect(&mut studio, [0.; 2], COMPONENT, json!(config));
    let original = studio.doc.clone();
    let revision = studio.undo.revision();
    for malformed in [false, true] {
        if malformed {
            std::fs::write(dir.path().join("missing.png"), b"not a PNG").unwrap();
        }
        let refusal = studio.start_play().unwrap_err().to_string();
        assert!(
            refusal.contains("missing.png") && refusal.contains(COMPONENT),
            "{refusal}"
        );
        assert!(studio.pie.is_none());
        assert_eq!(studio.doc, original);
        assert_eq!(studio.undo.revision(), revision);
    }
}

#[test]
fn terrain_sits_between_depth_layers_and_below_all_particles() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let mut studio = scene();
    let dir = tempfile::tempdir().unwrap();
    studio.files.project_root = Some(dir.path().into());
    studio.scene_path = dir.path().join("map.scene.json");
    write_checker(dir.path().join("checker.png"));
    let player = studio.selected_entity.unwrap();
    let edit = |studio: &mut StudioState, component: &str, field: &str, value: Value| {
        studio
            .set_entity_property(player, component, field, value, None)
            .unwrap();
    };
    edit(
        &mut studio,
        "sample.player_spawn",
        "tint",
        json!([1., 0., 0., 1.]),
    );
    // Symmetric bounds keep the camera centred on the player's foot.
    // Cell (-2,-2) covers the torso, 32px higher on screen.
    for i in [-2, 2] {
        studio
            .paint_specific_tile_at("Ground", IVec2::splat(i), 1, None)
            .unwrap();
    }
    assert_eq!(game_frame_center(&studio), Vec2::new(0., 8.));
    let sample = |frame: &[u8], x: usize| -> [u8; 4] {
        let start = 4 * (58 * 320 + x);
        frame[start..start + 4].try_into().unwrap()
    };
    let actor = sample(&shot(&gpu, &mut renderer, &studio), 160);
    edit(&mut studio, "engine.visibility", "visible", json!(false));
    let ground = sample(&shot(&gpu, &mut renderer, &studio), 160);
    assert_ne!(actor, ground);
    edit(&mut studio, "engine.visibility", "visible", json!(true));
    edit(&mut studio, "engine.render_layer", "layer", json!(-20));
    assert_eq!(sample(&shot(&gpu, &mut renderer, &studio), 160), ground);

    // The behind-ground player, the painted tiles and the particle all
    // share a single atlas. A run spanning all three would redraw the
    // player after the floor. The particle's layer only orders particles.
    let overlay = ParticleEmitterConfig2d {
        size_start: [4.; 2],
        size_mid: [4.; 2],
        size_end: [4.; 2],
        layer: i16::MIN,
        ..burst([0., 1., 1., 1.])
    };
    effect(&mut studio, [-48., -16.], COMPONENT, json!(overlay));
    let marker = [0, 255, 255, 255];
    let frame = shot(&gpu, &mut renderer, &studio);
    assert_eq!(sample(&frame, 160), ground);
    assert_eq!(sample(&frame, 168), marker);

    // A distinct Decor atlas draws over Ground and under ordinary actors.
    // Give the player the same layer as the floor, then lower its elevation.
    studio.active_layer = "Decor".into();
    studio.set_layer_tileset("checker.png").unwrap();
    studio
        .paint_specific_tile_at("Decor", IVec2::splat(-2), 1, None)
        .unwrap();
    let decor = quadrant(17, 16);
    assert_ne!(decor, ground);
    edit(
        &mut studio,
        "engine.render_layer",
        "layer",
        json!(engine_core::RenderLayer::GROUND.0),
    );
    assert_eq!(sample(&shot(&gpu, &mut renderer, &studio), 160), actor);
    edit(&mut studio, "engine.ysort", "elevation", json!(-1.));
    let frame = shot(&gpu, &mut renderer, &studio);
    assert_eq!(sample(&frame, 160), decor);
    assert_eq!(sample(&frame, 168), marker);
    // Restore the player by its outer group layer, then put it behind
    // again with another actor in front of the decorated map.
    edit(&mut studio, "engine.sorting_group", "layer", json!(0));
    assert_eq!(sample(&shot(&gpu, &mut renderer, &studio), 160), actor);
    edit(&mut studio, "engine.sorting_group", "layer", json!(-20));
    studio
        .place_prefab_at("npc.villager", Vec2::new(64., -64.))
        .unwrap();
    let frame = shot(&gpu, &mut renderer, &studio);
    assert_eq!(sample(&frame, 160), decor);
    assert_ne!(sample(&frame, 224), sample(&frame, 0));
    studio.start_play().unwrap();
    studio.step_play(0.05, Vec2::ZERO);
    let play = shot(&gpu, &mut renderer, &studio);
    assert_eq!(sample(&play, 160), decor);
    assert_eq!(sample(&play, 168), marker);
}
