use engine_editor::{CommandAction, GridProjection, StudioState};
use glam::Vec2;

#[test]
fn repeated_projection_changes_preserve_the_exact_logical_center() {
    let mut studio = StudioState::new_with_sample();
    let logical = Vec2::new(10_000_000., 0.25);
    studio.set_camera_center(logical).unwrap();
    let revision = studio.undo.revision();
    for pair in 0..4 {
        studio.execute_command_action(CommandAction::ToggleProjection);
        assert_eq!(studio.view_revision(), 2 * pair + 1);
        assert_eq!(studio.camera().projection, GridProjection::Isometric2to1);
        studio.execute_command_action(CommandAction::ToggleProjection);
        assert_eq!(studio.view_revision(), 2 * pair + 2);
        assert_eq!(studio.camera().projection, GridProjection::Orthogonal);
        assert_eq!(studio.camera().center_world, logical);
    }
    assert_eq!(studio.undo.revision(), revision);
}

#[test]
fn changing_a_detached_camera_cannot_change_the_map_view() {
    let mut studio = StudioState::new_with_sample();
    let center = Vec2::new(96., -32.);
    studio.set_camera_center(center).unwrap();
    let mut detached = studio.camera().clone();
    detached.projection = GridProjection::Isometric2to1;
    detached.center_world = Vec2::ZERO;
    assert_ne!(detached.projection, studio.camera().projection);
    assert_ne!(detached.center_world, studio.camera().center_world);
    assert_eq!(studio.view_revision(), 0);
    assert_eq!(studio.camera().projection, GridProjection::Orthogonal);
    assert_eq!(studio.camera().center_world, center);
}

#[test]
fn nonfinite_centers_leave_the_projected_and_logical_centers_unchanged() {
    let mut studio = StudioState::new_with_sample();
    let center = Vec2::new(96., -32.);
    studio.set_camera_center(center).unwrap();
    studio.execute_command_action(CommandAction::ToggleProjection);
    let revision = studio.undo.revision();
    for invalid in [
        Vec2::new(f32::NAN, 1.),
        Vec2::new(1., f32::INFINITY),
        Vec2::splat(f32::NEG_INFINITY),
    ] {
        assert!(studio.set_camera_center(invalid).is_err());
        assert_eq!(studio.view_revision(), 1);
        assert_eq!(studio.undo.revision(), revision);
        assert_eq!(studio.camera().projection, GridProjection::Isometric2to1);
        assert_eq!(studio.camera().center_world, Vec2::new(64., 16.));
    }
    studio.execute_command_action(CommandAction::ToggleProjection);
    assert_eq!(studio.camera().center_world, center);
}

#[test]
fn stop_projects_the_saved_authoring_center_in_the_current_view() {
    let mut studio = StudioState::new_with_sample();
    studio.set_camera_center(Vec2::new(96., -32.)).unwrap();
    studio.start_play().unwrap();
    studio.step_play(0.05, Vec2::X);
    studio.execute_command_action(CommandAction::ToggleProjection);
    studio.stop_play();
    assert_eq!(studio.camera().projection, GridProjection::Isometric2to1);
    assert_eq!(studio.camera().center_world, Vec2::new(64., 16.));
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn discard_reverts_map_edits_but_keeps_the_same_view_and_projection_history() {
    use engine_scene::viewport::ViewportOp;

    let project = tempfile::tempdir().unwrap();
    let mut studio = StudioState::new_with_sample();
    studio
        .bootstrap_and_open_sample_project(project.path())
        .unwrap();
    // A script tab lets us close the only map tab while its map stays in the viewport.
    studio.open_project_file("behaviors/guide.pscript");
    studio.open_project_file("scenes/meadowbrook.scene.json");
    let map = studio.files.active_tab;
    let saved = studio.doc.clone();
    let path = studio.scene_path.clone();
    studio
        .set_projection(GridProjection::Isometric2to1)
        .unwrap();
    let center = Vec2::new(96., -32.);
    studio.set_camera_center(center).unwrap();
    let mut view = studio.view_status().unwrap();
    assert!(view.can_undo);
    assert!(view.studio_controls.as_ref().unwrap().active_tab);
    studio
        .paint_specific_tile_at("Ground", glam::IVec2::new(42, -9), 4, None)
        .unwrap();
    assert!(studio.undo.is_dirty());
    studio.request_close_tab(map);
    assert_eq!(studio.files.pending_close_dirty_tab, Some(map));
    studio.force_discard_and_close_tab(map);

    assert_eq!(studio.files.open_tabs.len(), 1);
    assert_eq!(studio.scene_path, path);
    assert_eq!(studio.doc, saved);
    assert!(!studio.undo.is_dirty());
    assert_eq!(studio.view_revision(), view.revision);
    view.studio_controls.as_mut().unwrap().active_tab = false;
    assert_eq!(studio.view_status().unwrap(), view);
    assert_eq!(studio.camera().projection, GridProjection::Isometric2to1);
    assert_eq!(studio.camera_center(), center);
    assert_eq!(studio.camera().center_world, Vec2::new(64., 16.));
    assert!(!studio.pending_fit_to_map);
    studio
        .apply_viewport(&[ViewportOp::Undo {}], view.revision, false)
        .unwrap();
    assert_eq!(studio.camera().projection, GridProjection::Orthogonal);
    assert_eq!(studio.camera().center_world, center);
    assert!(!studio.undo.is_dirty());
}
