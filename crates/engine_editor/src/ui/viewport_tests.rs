use super::place_browser_tests::Window;
use super::*;
use egui::{Event, Modifiers, PointerButton};

#[test]
fn shortcut_and_map_menu_share_view_history_and_preserve_scene_undo() {
    let mut studio = StudioState::new_with_sample();
    studio
        .paint_specific_tile_at("Ground", IVec2::new(-2, 1), 3, None)
        .unwrap();
    let scene_revision = studio.undo.revision();
    let mut window = Window::new(
        |ui, ctx, studio, state| {
            handle_global_shortcuts(ctx, studio, state, false);
            draw_title_menu_bar(ui, studio, state);
        },
        vec2(1600., 900.),
    );
    window.wait(&mut studio, 2);
    window.key(&mut studio, Key::I, Modifiers::NONE);
    assert_eq!(studio.camera().projection, GridProjection::Isometric2to1);
    assert_eq!(studio.view_revision(), 1);
    studio.pan_camera(Vec2::new(24., 4.));
    let old_zoom = studio.camera().zoom_index;
    studio.step_zoom(-1);
    let center = studio.camera_center();
    let zoom = studio.camera().zoom_index;

    assert_ne!(zoom, old_zoom);
    // Zoom is an explicit workspace command. Undo it separately from
    // projection and preserve the panned center through both inverses.
    for (label, expected, revision, index) in [
        ("Diamond isometric", GridProjection::Isometric2to1, 2, zoom),
        (
            "Undo view change",
            GridProjection::Isometric2to1,
            3,
            old_zoom,
        ),
        ("Undo view change", GridProjection::Orthogonal, 4, old_zoom),
        (
            "Redo view change",
            GridProjection::Isometric2to1,
            5,
            old_zoom,
        ),
        ("Redo view change", GridProjection::Isometric2to1, 6, zoom),
        ("Top down", GridProjection::Orthogonal, 7, zoom),
    ] {
        window.click(&mut studio, "Map");
        window.click(&mut studio, label);
        assert_eq!(studio.camera().projection, expected, "{label}");
        assert_eq!(studio.view_revision(), revision, "{label}");
        assert_eq!(studio.undo.revision(), scene_revision);
        assert_eq!(studio.camera_center(), center);
        assert_eq!(studio.camera().zoom_index, index);
    }
    // A disabled Redo must not issue a command against empty view history.
    window.click(&mut studio, "Map");
    window.click(&mut studio, "Redo view change");
    assert!(studio.last_error_banner.is_none());
    assert!(studio.undo().unwrap().is_some());
    assert_eq!(studio.view_revision(), 7);
    assert_eq!(studio.camera().projection, GridProjection::Orthogonal);
}

#[test]
fn map_game_projection_is_one_scene_edit_and_i_only_changes_the_view() {
    let mut studio = StudioState::new_with_sample();
    let initial = studio.doc.clone();
    let mut window = Window::new(
        |ui, ctx, studio, state| {
            handle_global_shortcuts(ctx, studio, state, false);
            draw_title_menu_bar(ui, studio, state);
        },
        vec2(1600., 900.),
    );
    window.wait(&mut studio, 2);
    window.click(&mut studio, "Map");
    window.click(&mut studio, "Game · Diamond isometric");
    assert_eq!(studio.game_projection(), GridProjection::Isometric2to1);
    assert_eq!(studio.camera().projection, GridProjection::Isometric2to1);
    assert_eq!(studio.view_revision(), 0);
    let authored = studio.doc.clone();
    window.key(&mut studio, Key::I, Modifiers::NONE);
    assert_eq!(studio.camera().projection, GridProjection::Orthogonal);
    assert_eq!(studio.doc, authored);
    studio.undo().unwrap();
    assert_eq!(studio.doc, initial);
    studio.redo().unwrap();
    assert_eq!(studio.doc, authored);
    assert_eq!(studio.camera().projection, GridProjection::Orthogonal);
    assert_eq!(studio.view_revision(), 1);
}

#[test]
fn compact_toolbar_surfaces_refusal_then_applies_explicit_target() {
    let mut studio = StudioState::new_with_sample();
    let mut window = Window::new(
        |ui, _, studio, state| workspace::view_controls(ui, studio, state, true),
        vec2(1000., 760.),
    );
    window.wait(&mut studio, 2);
    let gesture = studio.start_gesture();
    window.click(&mut studio, "More");
    window.click(&mut studio, "Diamond isometric");
    assert!(
        studio
            .last_error_banner
            .as_deref()
            .unwrap()
            .contains("view_gesture_active")
    );
    assert_eq!(studio.view_revision(), 0);
    studio.undo.end_gesture(gesture);
    for _ in 0..2 {
        window.click(&mut studio, "More");
        window.click(&mut studio, "Diamond isometric");
        assert_eq!(studio.camera().projection, GridProjection::Isometric2to1);
        assert_eq!(studio.view_revision(), 1);
    }
}

#[test]
fn isometric_drag_and_zoom_keep_picking_in_logical_pixels() {
    let mut studio = StudioState::new_with_sample();
    studio.pending_fit_to_map = false;
    studio.set_camera_center(Vec2::new(96., -32.)).unwrap();
    studio
        .set_projection(GridProjection::Isometric2to1)
        .unwrap();
    let mut window = Window::new(
        |ui, ctx, studio, state| {
            draw_central_workspace(ui, ctx, studio, state, egui::TextureId::default(), false);
        },
        vec2(1600., 900.),
    );
    window.wait(&mut studio, 2);
    let canvas = window.rect_where("canvas", |l, _, _| l.starts_with("Map viewport ("));
    let start = canvas.center();
    let end = start + vec2(16., -8.) * studio.camera().effective_px_scale();
    let drag = |pos, pressed| Event::PointerButton {
        pos,
        button: PointerButton::Middle,
        pressed,
        modifiers: Modifiers::NONE,
    };
    window.frame(&mut studio, vec![Event::PointerMoved(start)]);
    window.frame(&mut studio, vec![drag(start, true)]);
    window.frame(&mut studio, vec![Event::PointerMoved(end)]);
    window.frame(&mut studio, vec![drag(end, false)]);
    assert_eq!(studio.camera_center(), Vec2::new(96., 0.));
    let scale = studio.camera().effective_px_scale();
    studio.step_zoom(1);
    assert!(studio.camera().effective_px_scale() > scale);
    let size = Vec2::new(canvas.width(), canvas.height());
    let pick = size * 0.5 + Vec2::new(16., 8.) * studio.camera().effective_px_scale();
    assert_eq!(
        studio.camera().screen_to_world(pick, size, 32.),
        Vec2::new(128., 0.)
    );
    assert_eq!(studio.view_revision(), 2);
    studio
        .apply_viewport(&[engine_scene::viewport::ViewportOp::Undo {}], 2, false)
        .unwrap();
    assert_eq!(studio.camera().effective_px_scale(), scale);
    assert_eq!(studio.camera_center(), Vec2::new(96., 0.));
    assert_eq!(studio.camera().projection, GridProjection::Isometric2to1);
}

#[test]
fn first_layout_does_not_replace_an_explicit_focus_or_live_play_follow() {
    for projection in [GridProjection::Orthogonal, GridProjection::Isometric2to1] {
        for play in [true, false] {
            let mut studio = StudioState::new_with_sample();
            studio.set_projection(projection).unwrap();
            studio.pending_fit_to_map = true;
            if play {
                studio.start_play().unwrap();
                studio.step_play(0.05, Vec2::X);
            } else {
                studio.set_camera_center(Vec2::new(96., -32.)).unwrap();
            }
            let expected = studio.camera_center();
            let mut window = Window::new(
                |ui, ctx, studio, state| {
                    draw_central_workspace(
                        ui,
                        ctx,
                        studio,
                        state,
                        egui::TextureId::default(),
                        false,
                    );
                },
                vec2(1600., 900.),
            );
            window.wait(&mut studio, 2);
            assert_eq!(
                studio.camera_center(),
                expected,
                "{projection:?} play={play}"
            );
        }
    }
}

#[test]
fn reported_canvas_bounds_follow_the_displayed_rect_instead_of_the_render_cap() {
    let studio = StudioState::new_with_sample();
    let mut state = StudioUiInteraction::default();
    assert!(state.viewport_bounds(&studio).is_none());
    state.viewport_pixel_size = [4096, 64];
    state.viewport_rect = Some(egui::Rect::from_min_max(
        egui::pos2(10.6, 15.1),
        egui::pos2(5000.4, 58.6),
    ));
    assert_eq!(state.viewport_bounds(&studio), Some((11, 15, 4989, 44)));
    state.viewport_rect = Some(egui::Rect::NOTHING);
    assert!(state.viewport_bounds(&studio).is_none());
}
