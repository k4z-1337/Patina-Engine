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
        for (i, (pixel, background)) in frame.chunks_exact(4).zip(plain.chunks_exact(4)).enumerate()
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
    for (i, pixel) in edit.chunks_exact(4).enumerate() {
        let i = i32::try_from(i).unwrap();
        let (x, y) = (i % 320 - 168, i / 320 - 66);
        if (0..32).contains(&x) && (0..32).contains(&y) {
            assert_eq!(pixel, quadrant(x, y), "source ({x},{y})");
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
