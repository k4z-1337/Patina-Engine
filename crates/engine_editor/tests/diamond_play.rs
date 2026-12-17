#![cfg(not(target_family = "wasm"))]
//! The map grid and actors stay logical when the screen basis changes.
use engine_core::Transform;
use engine_editor::{GridProjection, StudioState};
use engine_scene::viewport::ViewportOp;
use glam::{IVec2, Vec2};
use serde_json::json;

const DIAMOND: GridProjection = GridProjection::Isometric2to1;

fn scene() -> StudioState {
    let mut studio = StudioState::new_with_sample();
    studio.new_blank_scene("Diamond walk", 32);
    studio
        .set_scene_property("game_projection", Some(json!("isometric_2_to_1")))
        .unwrap();
    studio
}

fn player(studio: &StudioState) -> Vec2 {
    let play = studio.pie.as_ref().unwrap();
    play.session
        .world()
        .get::<&Transform>(play.player_entity)
        .unwrap()
        .xy()
}

#[test]
fn pristine_view_tracks_the_scene_then_an_explicit_override_keeps_its_own_history() {
    let mut studio = scene();
    let target = Vec2::new(160., -64.);
    studio.set_camera_center(target).unwrap();
    assert_eq!(studio.camera().center_world, Vec2::new(112., 24.));
    assert_eq!(studio.view_revision(), 0);
    studio.undo().unwrap();
    assert_eq!(studio.camera().center_world, target);
    studio.redo().unwrap();
    assert_eq!(studio.camera().projection, DIAMOND);
    let scene_revision = studio.undo.revision();
    studio.set_projection(GridProjection::Orthogonal).unwrap();
    assert_eq!(studio.undo.revision(), scene_revision);
    studio.start_play().unwrap();
    studio.step_play(0.05, Vec2::X);
    let pos = player(&studio);
    assert!(pos.x > 0. && (pos.x + pos.y).abs() < 0.001);
    studio.stop_play();
    assert_eq!(studio.camera().center_world, target);
    assert_eq!(studio.view_revision(), 1);
    studio
        .apply_viewport(&[ViewportOp::Undo {}], 1, false)
        .unwrap();
    assert_eq!(studio.camera().center_world, DIAMOND.to_view(target));
    assert_eq!(studio.undo.revision(), scene_revision);
}

#[test]
fn projected_input_moves_with_the_screen_and_the_camera_follows_the_actor() {
    for axis in [Vec2::X, -Vec2::Y, Vec2::new(-0.3, 0.4)] {
        let mut studio = scene();
        let spawn = studio.selected_entity.unwrap();
        let source = studio.doc.clone();
        studio.start_play().unwrap();
        let initial = studio.camera().center_world;
        assert_eq!(initial, Vec2::new(0., 8.));
        for _ in 0..12 {
            studio.step_play(0.05, axis);
        }
        let pos = player(&studio);
        let moved = DIAMOND.to_view(pos);
        assert!(moved.dot(axis) > 0. && moved.perp_dot(axis).abs() < 0.001);
        let follow = studio.camera().center_world - initial;
        assert!(follow.dot(axis) > 0. && follow.perp_dot(axis).abs() < 0.001);
        let chest = DIAMOND.to_view(pos + Vec2::splat(16.)) - Vec2::Y * 12.;
        assert_eq!(
            studio.pick_entity_at(DIAMOND.to_logical(chest)),
            Some(spawn)
        );
        studio.stop_play();
        assert_eq!(source, studio.doc);
    }
}

#[test]
fn swept_starter_foot_slides_down_a_logical_wall_and_honors_walkable_tiles() {
    let mut studio = scene();
    for y in -5..=0 {
        studio
            .paint_specific_tile_at("Collision", IVec2::new(1, y), 1, None)
            .unwrap();
    }
    studio
        .paint_specific_tile_at("Collision", IVec2::new(0, -1), 2, None)
        .unwrap();
    studio.start_play().unwrap();
    for _ in 0..10 {
        studio.step_play(0.05, Vec2::X);
    }
    let pos = player(&studio);
    // A 16px-wide foot box centred on x+16 reaches the wall at x = 8.
    assert!((pos.x - 8.).abs() < 0.1, "{pos:?}");
    assert!(pos.y < -32., "{pos:?}");
}

#[test]
fn distant_pointer_round_trip_paints_and_hits_an_upright_actor_above_the_cell() {
    let mut studio = scene();
    let cell = IVec2::new(-247, 183);
    let pos = cell.as_vec2() * 32.;
    let actor = studio.place_prefab_at("npc.villager", pos).unwrap();
    studio.set_camera_center(pos).unwrap();
    let size = Vec2::new(800., 600.);
    let logical = pos + Vec2::splat(16.);
    let px = studio.camera().world_to_screen(logical, size, 32.);
    let at = studio.camera().screen_to_world(px, size, 32.);
    assert_eq!(studio.world_to_tile(at), cell);
    studio
        .paint_tile_at(studio.world_to_tile(at), None)
        .unwrap();
    assert_eq!(
        studio.doc.layer("Ground").unwrap().get_tile(cell),
        studio.selected_tile_id
    );
    let high = px - Vec2::Y * (24. * studio.camera().effective_px_scale());
    let hit = studio.camera().screen_to_world(high, size, 32.);
    assert_ne!(studio.world_to_tile(hit), cell);
    assert_eq!(studio.pick_entity_at(hit), Some(actor));
}
