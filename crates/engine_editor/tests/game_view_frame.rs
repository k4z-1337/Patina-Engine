#![cfg(not(target_family = "wasm"))]
//! Studio's `640 × 360` game frame shows the exported game's `320 × 180` view at `2×`, as the
//! player upscales its scene: every pixel equals the `320 × 180` frame's pixel at half its
//! coordinates, in Edit and in Play, with a sprite straddling the frame's edge so a culling
//! window that did not follow the zoom would drop it from one frame only.

use engine_core::Transform;
use engine_editor::{
    StudioState,
    state::GAME_VIEW_PX,
    viewport_gpu::{StudioAtlasData, WgpuViewportRenderer, game_frame_zoom},
};
use engine_render::{GpuContext, read_texture_rgba8};
use glam::{UVec2, Vec2, Vec3};

/// Checks `big` (`2W × 2H`) is `small` (`W × H`) upscaled `2×` nearest, pixel for pixel.
fn assert_upscaled(small: &[u8], big: &[u8], label: &str) {
    let (w, h) = (GAME_VIEW_PX.x, GAME_VIEW_PX.y);
    assert_eq!(small.len(), usize::try_from(w * h * 4).unwrap(), "{label}");
    assert_eq!(big.len(), small.len() * 4, "{label}");
    let mut differ = 0u32;
    let mut first = None;
    for y in 0..h * 2 {
        for x in 0..w * 2 {
            let b = usize::try_from((y * w * 2 + x) * 4).unwrap();
            let s = usize::try_from(((y / 2) * w + x / 2) * 4).unwrap();
            if big[b..b + 4] != small[s..s + 4] {
                differ += 1;
                first.get_or_insert((x, y));
            }
        }
    }
    assert_eq!(
        differ, 0,
        "{label}: {differ} pixels differ, first at {first:?}"
    );
}

/// How many pixels of `a` and `b` (`W × H`) differ in columns `x0..`.
fn changed_from_column(a: &[u8], b: &[u8], x0: u32) -> u32 {
    let w = GAME_VIEW_PX.x;
    let mut n = 0;
    for y in 0..GAME_VIEW_PX.y {
        for x in x0..w {
            let i = usize::try_from((y * w + x) * 4).unwrap();
            n += u32::from(a[i..i + 4] != b[i..i + 4]);
        }
    }
    n
}

#[test]
fn the_640_by_360_game_frame_is_the_games_320_by_180_view_at_2x() {
    assert_eq!(game_frame_zoom(UVec2::new(640, 360)), 2);
    assert_eq!(game_frame_zoom(GAME_VIEW_PX), 1);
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
    eprintln!("game view frame: {:?} {}", info.backend, info.name);
    if let Some(backend) = expected {
        assert_eq!(format!("{:?}", info.backend).to_lowercase(), backend);
    }
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let mut frames = |studio: &StudioState| {
        let mut grab = |size: UVec2| {
            let texture = renderer.render_game_frame_to_texture(
                &gpu.device,
                &gpu.queue,
                studio,
                size.x,
                size.y,
            );
            read_texture_rgba8(&gpu, &texture).unwrap()
        };
        (grab(GAME_VIEW_PX), grab(GAME_VIEW_PX * 2))
    };

    // Edit: Meadowbrook's game camera centre, a whole world pixel.
    let mut studio = StudioState::new_with_sample();
    let edit_centre = studio.clamped_game_camera_center();
    assert_eq!(edit_centre, edit_centre.round());
    let (small, big) = frames(&studio);
    let (pixels, _) = small.as_chunks::<4>();
    assert!(
        pixels.iter().any(|p| *p != pixels[0]),
        "the edit frame is blank"
    );
    assert_upscaled(&small, &big, "edit");

    // Play, at a whole-pixel centre, with the player straddling the view's right edge: half its
    // tile in the view and half in the 2-tile culling margin beyond it.
    studio.start_play().unwrap();
    let centre = Vec2::new(16.0, 0.0);
    studio.set_camera_center(centre).unwrap();
    let (before, _) = frames(&studio);
    let ts = f32::from(u16::try_from(studio.doc.tile_size).unwrap());
    let pie = studio.pie.as_mut().unwrap();
    let player = pie.player_entity;
    let edge = centre + GAME_VIEW_PX.as_vec2() * 0.5;
    pie.session
        .world_mut()
        .get::<&mut Transform>(player)
        .unwrap()
        .position = Vec3::new(edge.x - ts * 0.5, centre.y - ts * 0.5, 0.0);
    let (small, big) = frames(&studio);
    let strip = GAME_VIEW_PX.x - u32::from(u16::try_from(studio.doc.tile_size).unwrap()) / 2;
    assert!(
        changed_from_column(&before, &small, strip) > 0,
        "the player straddling the right edge is not drawn"
    );
    assert_upscaled(&small, &big, "play");
}
