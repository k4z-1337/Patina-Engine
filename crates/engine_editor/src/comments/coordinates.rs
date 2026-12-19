use super::*;
use std::path::Path;

// Meadowbrook's guide starts at (-160, 32). Its feet are half a tile right
// and one tile down. Only the editor viewport projects that point.
const FOOT: Vec2 = Vec2::new(-144., 64.);
const DIAMOND_FOOT: Vec2 = Vec2::new(-104., -20.);

fn paused(data: &Path) -> (StudioState, StudioComments) {
    let mut studio = StudioState::new_with_sample();
    studio.execute_command_action(crate::CommandAction::ToggleProjection);
    studio.start_play().unwrap();
    studio.pin_store_root = Some(data.to_owned());
    let mut dock = StudioComments::default();
    studio.advance_play(0.05, Vec2::ZERO, false);
    dock.toggle(&mut studio);
    assert_eq!(
        studio.camera().projection,
        crate::GridProjection::Isometric2to1
    );
    assert_eq!(StudioComments::point(&studio).unwrap(), FOOT);
    (studio, dock)
}

#[test]
fn isometric_play_pin_keeps_the_flat_frame_and_jumps_to_the_projected_foot() {
    let data = tempfile::tempdir().unwrap();
    let (mut studio, mut dock) = paused(data.path());
    let guide = studio.selected_entity.unwrap();
    // Pan off the guide. Logical (-192, 96) projects to (-144, -24).
    studio.set_camera_center(Vec2::new(-192., 96.)).unwrap();
    assert_eq!(studio.camera().center_world, Vec2::new(-144., -24.));
    dock.note = "Guide at the crossing".into();
    dock.save(&mut studio, &RgbaImage::solid(640, 360, [30, 80, 50, 255]))
        .unwrap();
    dock.load_entries(&studio).unwrap();
    let comment = &dock.entries[0].comment;
    assert_eq!(comment.camera.position, [-192., 96.]);
    // The foot is (48, -32) world pixels off the centre; the frame shows the game's view at 2x.
    assert_eq!(comment.camera.viewport_logical_size, [320, 180]);
    assert_eq!(comment.camera.viewport_surface_size, [640, 360]);
    assert_eq!(comment.camera.viewport_scale, 2);
    assert_eq!(comment.pin.window_physical_px, [416., 116.]);
    assert_eq!(comment.pin.window_logical_px, [416., 116.]);
    assert_eq!(comment.pin.plane_xy, Some(FOOT.to_array()));
    assert_eq!(comment.pin.foot_contact_xy, Some(FOOT.to_array()));
    assert_eq!(comment.pin.world_xyh, Some([-144., 64., 0.]));
    assert_eq!(comment.pin.tile_coord, Some([-5, 2]));
    studio.select_entity(None, false);
    StudioComments::jump(&mut studio, comment).unwrap();
    assert_eq!(studio.selected_entity, Some(guide));
    assert_eq!(studio.camera_center(), FOOT);
    assert_eq!(studio.camera().center_world, DIAMOND_FOOT);
}

#[test]
fn isometric_play_frame_target_centers_the_projected_foot() {
    let data = tempfile::tempdir().unwrap();
    let (mut studio, mut dock) = paused(data.path());
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut frame = |events| {
        let mut output = ctx.run_ui(
            egui::RawInput {
                events,
                ..Default::default()
            },
            |ui| {
                dock.draw(ui, &mut studio);
            },
        );
        output.textures_delta.clear();
        output
    };
    let tree = frame(vec![]).platform_output.accesskit_update.unwrap();
    let bounds = tree
        .nodes
        .iter()
        .find(|(_, node)| node.label() == Some("Frame target"))
        .unwrap()
        .1
        .bounds()
        .unwrap();
    // AccessKit widens egui's screen coordinates to f64.
    #[allow(clippy::cast_possible_truncation)]
    let pos = egui::pos2(
        ((bounds.x0 + bounds.x1) / 2.) as f32,
        ((bounds.y0 + bounds.y1) / 2.) as f32,
    );
    let press = |pressed| egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    let _ = frame(vec![egui::Event::PointerMoved(pos), press(true)]);
    let _ = frame(vec![press(false)]);
    assert_eq!(studio.camera_center(), FOOT);
    assert_eq!(studio.camera().center_world, DIAMOND_FOOT);
}

#[test]
fn shake_is_a_pixel_offset_in_the_flat_game_frame() {
    let data = tempfile::tempdir().unwrap();
    let (mut studio, mut dock) = paused(data.path());
    let shake = Vec2::new(3., -5.);
    studio.pie.as_mut().unwrap().camera_shake = shake;
    studio.set_camera_center(FOOT).unwrap();
    assert_eq!(studio.camera().center_world, DIAMOND_FOOT + shake);
    dock.note = "During a shake".into();
    dock.save(&mut studio, &RgbaImage::solid(640, 360, [30, 80, 50, 255]))
        .unwrap();
    let pin = &dock.entries[0].comment;
    assert_eq!(pin.camera.position, (FOOT + shake).to_array());
    // The shake (3, -5) world pixels is (6, -10) frame pixels at 2x.
    assert_eq!(pin.pin.window_physical_px, [314., 190.]);
}

#[test]
fn toggling_projection_mid_shake_preserves_the_clean_frame_and_pin() {
    let data = tempfile::tempdir().unwrap();
    let (mut studio, mut dock) = paused(data.path());
    let shake = Vec2::new(3., -5.);
    studio.pie.as_mut().unwrap().camera_shake = shake;
    studio.set_camera_center(FOOT).unwrap();
    assert_eq!(studio.camera().center_world, DIAMOND_FOOT + shake);
    for expected in [FOOT, DIAMOND_FOOT] {
        studio.execute_command_action(crate::CommandAction::ToggleProjection);
        assert_eq!(
            crate::viewport_gpu::game_frame_center(&studio),
            FOOT + shake
        );
        assert_eq!(studio.camera().center_world, expected + shake);
        dock.note = "Projection during shake".into();
        dock.save(&mut studio, &RgbaImage::solid(640, 360, [30, 80, 50, 255]))
            .unwrap();
        let pin = &dock.entries[0].comment;
        assert_eq!(pin.camera.position, (FOOT + shake).to_array());
        assert_eq!(pin.pin.window_physical_px, [314., 190.]);
    }
}

#[test]
fn saved_diamond_game_pins_stay_logical_while_a_flat_view_is_overridden() {
    let data = tempfile::tempdir().unwrap();
    let mut studio = StudioState::new_with_sample();
    studio
        .set_scene_property(
            "game_projection",
            Some(serde_json::json!("isometric_2_to_1")),
        )
        .unwrap();
    studio
        .set_projection(crate::GridProjection::Orthogonal)
        .unwrap();
    studio.start_play().unwrap();
    studio.pin_store_root = Some(data.path().to_owned());
    let mut dock = StudioComments::default();
    studio.advance_play(0.05, Vec2::ZERO, false);
    dock.toggle(&mut studio);
    let foot = Vec2::new(-144., 48.);
    assert_eq!(StudioComments::point(&studio).unwrap(), foot);
    let shake = Vec2::new(3., -5.);
    studio.pie.as_mut().unwrap().camera_shake = shake;
    studio.set_camera_center(Vec2::new(-192., 96.)).unwrap();
    dock.note = "Guide on a diamond map".into();
    dock.save(&mut studio, &RgbaImage::solid(640, 360, [30, 80, 50, 255]))
        .unwrap();
    let comment = &dock.entries[0].comment;
    // Feet project to (-96,-24). The game camera projects to (-144,-24)
    // before adding screen shake, regardless of the flat editor camera.
    assert_eq!(comment.camera.position, [-141., -29.]);
    assert_eq!(comment.pin.window_physical_px, [410., 190.]);
    assert_eq!(comment.pin.foot_contact_xy, Some(foot.to_array()));
    assert_eq!(comment.pin.tile_coord, Some([-5, 1]));
    StudioComments::jump(&mut studio, comment).unwrap();
    assert_eq!(studio.camera_center(), foot);
    assert_eq!(studio.camera().center_world, foot + shake);
}
