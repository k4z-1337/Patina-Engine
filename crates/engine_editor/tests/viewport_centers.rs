#![cfg(not(target_family = "wasm"))]

use engine_editor::{
    CommandAction, GridProjection, StudioState,
    viewport_gpu::{StudioAtlasData, WgpuViewportRenderer},
};
use engine_render::{GpuContext, read_texture_rgba8};
use glam::{IVec2, Vec2};

#[test]
fn clean_play_frame_keeps_the_follow_center_when_the_editor_switches_projection() {
    let expected = std::env::var("PATINA_EXPECT_GPU_BACKEND").ok();
    let Ok(gpu) = GpuContext::new_headless_blocking(&Default::default()) else {
        assert!(
            expected.is_none(),
            "required adapter unavailable: {expected:?}"
        );
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let info = gpu.adapter.get_info();
    eprintln!("clean Play frame: {:?} {}", info.backend, info.name);
    if let Some(backend) = expected {
        assert_eq!(format!("{:?}", info.backend).to_lowercase(), backend);
    }
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let mut frame = |studio: &StudioState| {
        let texture =
            renderer.render_game_frame_to_texture(&gpu.device, &gpu.queue, studio, 640, 360);
        read_texture_rgba8(&gpu, &texture).unwrap()
    };

    let mut studio = StudioState::new_with_sample();
    // Extend the meadow so the camera can follow the player on both axes.
    studio
        .paint_specific_tile_at("Ground", IVec2::new(28, 18), 1, None)
        .unwrap();
    studio.start_play().unwrap();
    let spawn = studio.camera().center_world;
    studio.step_play(0.05, Vec2::X);
    let follow = studio.camera().center_world;
    assert!(follow.x > spawn.x && follow.x > 0.0 && follow.y > 0.0 && follow.x != follow.y);
    let flat = frame(&studio);
    assert_eq!(flat.len(), 640 * 360 * 4);
    let (pixels, _) = flat.as_chunks::<4>();
    assert!(pixels.iter().any(|pixel| pixel[..3] != flat[..3]));

    // Compare the same Play tick. Only the editor's view changes.
    studio.execute_command_action(CommandAction::ToggleProjection);
    assert_eq!(studio.camera().projection, GridProjection::Isometric2to1);
    assert_ne!(studio.camera().center_world, follow);
    let diamond = frame(&studio);
    assert_eq!(diamond.len(), flat.len());
    let changed = pixels
        .iter()
        .zip(diamond.as_chunks::<4>().0)
        .filter(|(before, after)| before != after)
        .count();
    assert_eq!(changed, 0, "clean Play frame changed at {follow:?}");
}
