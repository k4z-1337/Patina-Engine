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
fn scene_actions_and_stats_summary_fit_compact_and_wide_workspaces() {
    use engine_scene::viewport::DiagnosticsMode;

    for width in [800., 1280.] {
        let mut studio = StudioState::new_with_sample();
        let mut window = Window::new(
            |ui, _, s, state| {
                draw_studio_ui(
                    ui,
                    s,
                    state,
                    egui::TextureId::default(),
                    egui::TextureId::default(),
                    0.,
                );
            },
            vec2(width, 640.),
        );
        window.wait(&mut studio, 2);
        let create = window.rect_where("New", |label, _, _| label == "Create new scene");
        let open = window.rect_where("Open", |label, _, _| label == "Open scene file");
        assert!(
            open.left() - create.right() >= 12.,
            "{width}: {create:?} {open:?}"
        );
        assert!(create.y_range().intersects(open.y_range()));

        window.click(&mut studio, "Toggle performance panel");
        let summary = window.rect_where("Summary", |label, _, _| label == "Show summary");
        assert!(summary.height() >= 28. && summary.right() <= width);
        window.click(&mut studio, "Show summary");
        assert_eq!(
            studio.view_status().unwrap().diagnostics_mode,
            DiagnosticsMode::Summary
        );
    }
}

#[test]
fn view_menu_and_palette_use_the_same_undoable_workspace_commands() {
    use engine_scene::viewport::ViewportOp;

    let mut studio = StudioState::new_with_sample();
    let mut palette = StudioState::new_with_sample();
    let mut window = Window::new(
        |ui, _, studio, state| draw_title_menu_bar(ui, studio, state),
        vec2(1280., 800.),
    );
    window.wait(&mut studio, 2);
    let scene = studio.undo.revision();
    window.click(&mut studio, "View");
    window.click(&mut studio, "Simple Mode  (F4)");
    assert_eq!(studio.view_revision(), 0);

    let view = crate::state::GAME_VIEW_PX;
    let size = format!("{}×{}", view.x, view.y);
    let camera_frame = format!("{size} Game Camera Frame");
    let toggle = format!("Toggle {size} Camera Frame");
    assert!(STUDIO_COMMANDS.iter().any(|entry| {
        entry.action == CommandAction::ToggleCameraFrame && entry.label == toggle
    }));
    let mut previous = Vec::new();
    for (label, action) in [
        ("Advanced Dock Mode  (F4)", CommandAction::ToggleUiMode),
        ("Simple Mode  (F4)", CommandAction::ToggleUiMode),
        ("Focus Map View  (F11)", CommandAction::ToggleFocusView),
        ("Tile Grid  (H)", CommandAction::ToggleGrid),
        (
            "Collision Overlay  (C)",
            CommandAction::ToggleCollisionOverlay,
        ),
        ("Entity bounds", CommandAction::ToggleBounds),
        (camera_frame.as_str(), CommandAction::ToggleCameraFrame),
    ] {
        let before = studio.controls();
        previous.push(before);
        window.click(&mut studio, "View");
        window.click(&mut studio, label);
        window.key(&mut studio, Key::Escape, Modifiers::NONE);
        palette.execute_command_action(action);
        assert_ne!(studio.controls(), before, "{label}");
        assert_eq!(studio.controls(), palette.controls(), "{label}");
        assert_eq!(studio.view_revision(), palette.view_revision(), "{label}");
    }
    for expected in previous.into_iter().rev() {
        studio
            .apply_viewport(&[ViewportOp::Undo {}], studio.view_revision(), false)
            .unwrap();
        assert_eq!(studio.controls(), expected);
    }
    assert_eq!(studio.undo.revision(), scene);
}

#[test]
fn view_menu_and_collision_eye_refuse_a_live_gesture_without_changing_visibility() {
    let mut studio = StudioState::new_with_sample();
    let mut menu = Window::new(
        |ui, _, studio, state| draw_title_menu_bar(ui, studio, state),
        vec2(1280., 800.),
    );
    let mut layers = Window::new(
        |ui, _, studio, _| draw_contextual_layers_panel(ui, studio),
        vec2(420., 640.),
    );
    menu.wait(&mut studio, 2);
    layers.wait(&mut studio, 2);
    let before = studio.view_status().unwrap();
    let gesture = studio.start_gesture();
    menu.click(&mut studio, "View");
    menu.click(&mut studio, "Tile Grid  (H)");
    assert!(
        studio
            .last_error_banner
            .take()
            .unwrap()
            .contains("view_gesture_active")
    );
    assert_eq!(studio.view_status().unwrap(), before);
    layers.click(&mut studio, "Show Collision layer");
    assert!(
        studio
            .last_error_banner
            .as_deref()
            .unwrap()
            .contains("view_gesture_active")
    );
    assert_eq!(studio.view_status().unwrap(), before);
    studio.undo.end_gesture(gesture);

    layers.click(&mut studio, "Show Collision layer");
    assert!(studio.camera().show_collision);
    assert_eq!(studio.view_revision(), 1);
    studio.execute_command_action(CommandAction::ToggleCollisionOverlay);
    assert!(!studio.camera().show_collision);
    assert_eq!(studio.view_revision(), 2);
    // The Collision layer's eye is `collision`, never a bit of `hidden_layers`.
    assert!(studio.controls().hidden_layers.is_empty());
}

/// The Layers panel's lock and eye are view commands. Each click is one entry in this map's
/// view history, which Map > Undo view change walks back a press at a time.
#[test]
fn layers_panel_eye_and_lock_go_through_view_history() {
    let mut studio = StudioState::new_with_sample();
    let mut menu = Window::new(
        |ui, _, studio, state| draw_title_menu_bar(ui, studio, state),
        vec2(1600., 900.),
    );
    let mut layers = Window::new(
        |ui, _, studio, _| draw_contextual_layers_panel(ui, studio),
        vec2(420., 640.),
    );
    menu.wait(&mut studio, 2);
    layers.wait(&mut studio, 2);
    let at = |name| engine_scene::viewport::layers::layer_index(&studio.doc, name).unwrap();
    let (ground, decor) = (at("Ground"), at("Decor"));
    let none = engine_scene::viewport::LayerSet::default();
    let locked = none.with(ground, true).unwrap();
    let hidden = none.with(decor, true).unwrap();
    let flags = |studio: &StudioState| {
        let controls = studio.view_status().unwrap().studio_controls.unwrap();
        (controls.hidden_layers, controls.locked_layers)
    };
    let scene = studio.undo.revision();

    layers.click(&mut studio, "Lock Ground layer");
    assert_eq!(studio.view_revision(), 1, "the lock is a view command");
    assert_eq!(flags(&studio), (none, locked));
    layers.click(&mut studio, "Show Decor layer");
    assert_eq!(studio.view_revision(), 2, "the eye is a view command");
    assert_eq!(flags(&studio), (hidden, locked));
    assert!(
        studio
            .paint_specific_tile_at("Ground", IVec2::ZERO, 6, None)
            .is_err()
    );
    // Checked after each press, not only at the end.
    for (label, expected, revision) in [
        ("Undo view change", (none, locked), 3),
        ("Undo view change", (none, none), 4),
        ("Redo view change", (none, locked), 5),
        ("Redo view change", (hidden, locked), 6),
        ("Undo view change", (none, locked), 7),
    ] {
        menu.click(&mut studio, "Map");
        menu.click(&mut studio, label);
        assert_eq!(flags(&studio), expected, "{label} to revision {revision}");
        assert_eq!(studio.view_revision(), revision, "{label}");
        assert_eq!(studio.undo.revision(), scene, "{label}");
    }
    layers.wait(&mut studio, 1);
    layers.click(&mut studio, "Lock Ground layer");
    assert_eq!(flags(&studio), (none, none), "a second click unlocks");

    // A live gesture refuses both, and nothing changes.
    let before = studio.view_status().unwrap();
    let gesture = studio.start_gesture();
    for label in ["Lock Ground layer", "Show Decor layer"] {
        layers.click(&mut studio, label);
        assert!(
            studio
                .last_error_banner
                .take()
                .unwrap()
                .contains("view_gesture_active"),
            "{label}"
        );
        assert_eq!(studio.view_status().unwrap(), before, "{label}");
    }
    studio.undo.end_gesture(gesture);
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
fn tiny_canvas_hover_tracks_the_cell_in_a_narrow_view() {
    let mut studio = StudioState::new_with_sample();
    let mut window = Window::new(
        |ui, ctx, studio, state| {
            draw_central_workspace(ui, ctx, studio, state, egui::TextureId::default(), true);
        },
        vec2(220., 260.),
    );
    window.wait(&mut studio, 2);
    let canvas = window.rect_where("canvas", |l, _, _| l.starts_with("Map viewport ("));
    assert!(canvas.width() < 232. && canvas.height() > 80., "{canvas:?}");
    let start = studio.cursor_tile;
    let pos = canvas.center() + vec2(-80., 0.);
    assert!(canvas.contains(pos));
    window.frame(&mut studio, vec![Event::PointerMoved(pos)]);
    assert_ne!(studio.cursor_tile, start);
    assert!(!window.focused("patina_map_viewport_canvas"));
    assert!(!studio.has_any_unsaved_changes());
}

#[test]
fn tiny_canvas_keyboard_focus_still_moves_the_cursor_in_a_short_view() {
    let mut studio = StudioState::new_with_sample();
    let mut window = Window::new(
        |ui, ctx, studio, state| {
            handle_global_shortcuts(ctx, studio, state, false);
            if state.viewport_rect.is_none() {
                state.request_map_keyboard_focus = true;
            }
            draw_central_workspace(ui, ctx, studio, state, egui::TextureId::default(), true);
        },
        vec2(640., 72.),
    );
    window.wait(&mut studio, 2);
    let canvas = window.rect_where("canvas", |l, _, _| l.starts_with("Map viewport ("));
    assert!(canvas.width() > 232. && canvas.height() < 80., "{canvas:?}");
    assert!(window.focused("patina_map_viewport_canvas"));
    let start = studio.cursor_tile;
    window.key(&mut studio, Key::ArrowRight, Modifiers::NONE);
    assert_eq!(studio.cursor_tile, start + IVec2::X);
    assert!(!studio.has_any_unsaved_changes());
}

#[test]
fn tiny_canvas_keeps_the_focus_badge_and_shows_the_cell_label_at_an_exact_fit() {
    let studio = StudioState::new_with_sample();
    let state = StudioUiInteraction::new();
    let ctx = egui::Context::default();
    crate::theme::install_studio_fonts(&ctx);
    for (size, show_label) in [
        (vec2(231.75, 80.), false),
        (vec2(232., 79.75), false),
        (vec2(232., 80.), true),
        (vec2(640., 360.), true),
    ] {
        let rect = Rect::from_min_size(Pos2::new(16., 32.), size);
        let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
            draw_viewport_overlays(
                ui,
                rect,
                Vec2::new(size.x, size.y),
                1.,
                &studio,
                &state,
                true,
                false,
            );
        });
        output.textures_delta.clear();
        let shows = |prefix: &str| {
            output.shapes.iter().any(
                |s| matches!(&s.shape, egui::Shape::Text(t) if t.galley.text().starts_with(prefix)),
            )
        };
        assert!(shows("Map has keyboard focus"), "{size:?}");
        assert_eq!(shows("Cell "), show_label, "{size:?}");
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
fn view_gizmo_commands_drive_actual_egui_paths_and_undo_without_scene_edits() {
    use engine_scene::viewport::ViewportOp;

    // Isolate one component per map. With its overlay hidden the canvas
    // contains no paths, including those from other enabled gizmos.
    fn has_path(studio: &StudioState) -> bool {
        let ctx = egui::Context::default();
        let mut state = StudioUiInteraction::new();
        let size = vec2(640., 360.);
        let rect = Rect::from_min_size(Pos2::ZERO, size);
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(rect),
                ..Default::default()
            },
            |ui| state.draw_gizmos(ui, studio, rect, Vec2::new(size.x, size.y), 1.),
        );
        // This test reads shapes without submitting the font atlas to a renderer.
        output.textures_delta.clear();
        output
            .shapes
            .iter()
            .any(|s| matches!(&s.shape, egui::Shape::Path(_)))
    }

    for (label, component, field, default_on) in [
        ("Lighting gizmos", "engine.point_light2d", "radius", false),
        (
            "Physics gizmos",
            crate::physics_gizmos::RIGID_BODY_COMPONENT,
            "settings",
            true,
        ),
        (
            "Rig gizmos",
            engine_scene::rig2d::COMPONENT,
            "settings",
            true,
        ),
        (
            "Spline gizmos",
            engine_scene::spline_terrain::COMPONENT,
            "settings",
            true,
        ),
    ] {
        let mut studio = StudioState::new_with_sample();
        studio.new_blank_scene("Gizmo", 32);
        studio.set_camera_center(Vec2::ZERO).unwrap();
        let actor = studio.selected_entity.unwrap();
        let value = (studio.registry.get(component).unwrap().default_json)()[field].clone();
        studio
            .set_entity_property(actor, component, field, value, None)
            .unwrap();
        let doc = studio.doc.clone();
        let revision = studio.undo.revision();
        let before = studio.controls();
        assert_eq!(has_path(&studio), default_on, "{label}");

        let mut window = Window::new(
            |ui, _, studio, state| draw_title_menu_bar(ui, studio, state),
            vec2(1280., 800.),
        );
        window.wait(&mut studio, 2);
        window.click(&mut studio, "View");
        window.click(&mut studio, label);
        assert_eq!(has_path(&studio), !default_on, "{label}");
        assert_eq!(studio.view_revision(), 1);
        studio
            .apply_viewport(&[ViewportOp::Undo {}], 1, false)
            .unwrap();
        assert_eq!(studio.controls(), before);
        assert_eq!(has_path(&studio), default_on, "{label}");
        assert_eq!(studio.doc, doc);
        assert_eq!(studio.undo.revision(), revision);
    }
}

#[test]
fn inspector_reveals_lighting_only_after_success_and_the_reveal_undo_keeps_the_light() {
    use engine_scene::viewport::ViewportOp;

    let mut studio = StudioState::new_with_sample();
    studio.new_blank_scene("Light", 32);
    let id = studio.selected_entity.unwrap();
    let light = "engine.point_light2d";
    let before = studio.doc.clone();
    add_lighting_component(&mut studio, id, light, "radius", json!("invalid"));
    assert!(studio.last_error_banner.is_some());
    assert_eq!(studio.doc, before);
    assert!(!studio.controls().lighting_gizmos);
    assert_eq!(studio.view_revision(), 0);

    add_lighting_component(&mut studio, id, light, "radius", json!(54.));
    assert!(studio.last_error_banner.is_none());
    assert!(studio.controls().lighting_gizmos);
    let edited = studio.doc.clone();
    assert_ne!(edited, before);
    studio
        .apply_viewport(&[ViewportOp::Undo {}], 1, false)
        .unwrap();
    assert!(!studio.controls().lighting_gizmos);
    assert_eq!(studio.doc, edited);
    studio.undo().unwrap();
    assert_eq!(studio.doc, before);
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

/// A map left with unsaved edits is autosaved a minute of wall time later, though the idle
/// window drew only two frames in that minute and each frame's step is a fraction of a second.
#[test]
fn an_idle_window_autosaves_after_a_minute_of_wall_time() {
    let project = tempfile::tempdir().unwrap();
    let mut studio = StudioState::new_with_sample();
    studio
        .bootstrap_and_open_sample_project(project.path())
        .unwrap();
    studio
        .paint_specific_tile_at("Ground", IVec2::new(400, 300), 1, None)
        .unwrap();
    assert!(studio.undo.is_dirty());
    let copy = engine_scene::document::autosave_path_for(&studio.scene_path);
    let mut window = Window::new(
        |ui, _, s, state| {
            draw_studio_ui(
                ui,
                s,
                state,
                egui::TextureId::default(),
                egui::TextureId::default(),
                0.1,
            );
        },
        vec2(1280., 720.),
    );
    window.wait(&mut studio, 1);
    assert!(!copy.exists());
    studio.backdate_autosave_clock(std::time::Duration::from_secs(61));
    window.wait(&mut studio, 1);
    assert_eq!(
        engine_scene::document::recover_map(&studio.scene_path).unwrap(),
        studio.doc
    );
}

thread_local! {
    static HOVERED: std::cell::Cell<Option<Vec2>> = const { std::cell::Cell::new(None) };
}

/// The map's cells end at the `i32` range, but a view can be centred far past it (any finite
/// centre is valid, from a pan or MCP's view commands). Brush, Eraser and Fill there edit
/// nothing and say why: the point is not clamped to the grid's last cell or the keyboard cursor.
/// With the map focused too, the pointer stays where it is, for every tool.
#[test]
fn a_click_beyond_the_cell_grid_edits_nothing_and_says_why() {
    fn unfocused(
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        s: &mut StudioState,
        st: &mut StudioUiInteraction,
    ) {
        draw_central_workspace(ui, ctx, s, st, egui::TextureId::default(), false);
        HOVERED.with(|h| h.set(st.hovered_world_pos));
    }
    fn focused(
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        s: &mut StudioState,
        st: &mut StudioUiInteraction,
    ) {
        if st.viewport_rect.is_none() {
            st.request_map_keyboard_focus = true;
        }
        unfocused(ui, ctx, s, st);
    }
    for focus in [false, true] {
        for tool in [StudioTool::Brush, StudioTool::Eraser, StudioTool::Fill] {
            let mut studio = StudioState::new_with_sample();
            studio.pending_fit_to_map = false;
            studio.set_camera_center(Vec2::splat(1e30)).unwrap();
            studio.active_tool = tool;
            let doc = studio.doc.clone();
            let start = studio.cursor_tile;
            let mut window =
                Window::new(if focus { focused } else { unfocused }, vec2(1280., 800.));
            window.wait(&mut studio, 2);
            assert_eq!(window.focused("patina_map_viewport_canvas"), focus);
            let canvas = window.rect_where("canvas", |l, _, _| l.starts_with("Map viewport ("));
            let pos = canvas.center();
            let click = |pressed| Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            };
            window.frame(&mut studio, vec![Event::PointerMoved(pos)]);
            assert_eq!(studio.cursor_tile, start, "{tool:?}: the cursor stays");
            // The pointer's own point, never the keyboard cursor's cell.
            let hovered = HOVERED.with(std::cell::Cell::get).expect("hovered");
            assert_eq!(studio.world_to_tile(hovered), None, "{tool:?} {focus}");
            window.frame(&mut studio, vec![click(true)]);
            window.frame(&mut studio, vec![click(false)]);
            assert_eq!(studio.doc, doc, "{tool:?}: nothing is edited");
            assert!(!studio.undo.is_dirty(), "{tool:?}");
            let banner = studio.last_error_banner.clone().unwrap_or_default();
            assert!(
                banner.contains("beyond the map's cells"),
                "{tool:?}: {banner:?}"
            );
        }
    }
}

/// A drag released past the cells drops only a Ctrl+Brush stamp's corner, and says why. A
/// corner marked in the Tile stamp panel survives any other drag there.
#[test]
fn only_a_ctrl_brush_release_past_the_cells_drops_its_stamp_corner() {
    for (tool, held, dropped) in [
        (StudioTool::Eraser, Modifiers::NONE, false),
        (StudioTool::Fill, Modifiers::NONE, false),
        (StudioTool::Brush, Modifiers::NONE, false),
        (StudioTool::Brush, Modifiers::COMMAND, true),
    ] {
        let mut studio = StudioState::new_with_sample();
        studio.pending_fit_to_map = false;
        studio.set_camera_center(Vec2::splat(1e30)).unwrap();
        studio.active_tool = tool;
        studio.stamp_corner = Some(IVec2::new(2, 3));
        let mut window = Window::new(
            |ui, ctx, studio, state| {
                draw_central_workspace(ui, ctx, studio, state, egui::TextureId::default(), false);
            },
            vec2(1280., 800.),
        );
        window.wait(&mut studio, 2);
        let canvas = window.rect_where("canvas", |l, _, _| l.starts_with("Map viewport ("));
        let (from, to) = (canvas.center(), canvas.center() + vec2(60., 0.));
        let button = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: held,
        };
        window.frame(
            &mut studio,
            vec![
                Event::ModifiersChanged(held),
                Event::PointerMoved(from),
                button(from, true),
            ],
        );
        window.frame(&mut studio, vec![Event::PointerMoved(to)]);
        studio.last_error_banner = None;
        window.frame(&mut studio, vec![button(to, false)]);
        let what = format!("{tool:?} {held:?}");
        assert_eq!(studio.stamp_corner.is_none(), dropped, "{what}");
        let banner = studio.last_error_banner.clone().unwrap_or_default();
        assert_eq!(
            banner.contains("beyond the map's cells"),
            dropped,
            "{what}: {banner:?}"
        );
    }
}

/// A component whose `team` is creation-only and whose `rank` is editable.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn badge() -> engine_scene::ComponentDescriptor {
    use engine_scene::registry::{EditPolicy, FieldDetail};
    const TEAM: FieldSpec = FieldSpec {
        name: "team",
        label: "Team",
        kind: FieldKind::Int {
            min: None,
            max: None,
        },
        default_value: || json!(0),
        edit: EditPolicy::CreationOnly(FieldDetail::FieldCreationOnly),
        ..FieldSpec::BASE
    };
    static FIELDS: &[FieldSpec] = &[
        TEAM,
        FieldSpec {
            name: "rank",
            label: "Rank",
            edit: EditPolicy::Editable,
            ..TEAM
        },
    ];
    engine_scene::ComponentDescriptor {
        stable_id: "game.badge",
        display_name: "Badge",
        category: "Game",
        fields: FIELDS,
        default_json: || json!({"team": 0, "rank": 0}),
        apply_to_entity: |_, _, _| Ok(()),
        ..engine_scene::ComponentDescriptor::BASE
    }
}

/// Drags the number showing `value` sideways.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn drag_number(window: &mut Window, studio: &mut StudioState, value: &str) {
    let at = window
        .rect_where(value, |_, v, _| v == Some(value))
        .center();
    let press = |pos, pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    window.frame(studio, vec![Event::PointerMoved(at), press(at, true)]);
    let to = at + vec2(40.0, 0.0);
    window.frame(studio, vec![Event::PointerMoved(to)]);
    window.frame(studio, vec![press(to, false)]);
    window.wait(studio, 1);
}

/// The Inspector shows a creation-only field as set at creation: its number does not drag and
/// it has no Reset, while the component's other field keeps both. In Play a direct edit is
/// refused too, and the preview keeps its value.
#[cfg(not(target_family = "wasm"))]
#[test]
fn the_inspector_keeps_a_creation_only_field_read_only() {
    let mut studio = StudioState::new_with_sample();
    studio.new_blank_scene("Badge", 32);
    studio.registry.register(badge());
    let id = studio.selected_entity.unwrap();
    studio
        .doc
        .entities
        .get_mut(&id)
        .unwrap()
        .components
        .insert("game.badge".into(), json!({"team": 71, "rank": 35}));
    let mut window = Window::new(
        |ui, _, studio, state| {
            draw_inspector_panel(ui, studio, state, egui::TextureId::default());
        },
        vec2(420., 2400.),
    );
    window.wait(&mut studio, 2);
    // AccessKit gives a label's text as its value.
    let shown = |window: &Window, text: &str| {
        !window
            .rects_where(|l, v, _| l == text || v == Some(text))
            .is_empty()
    };
    assert!(shown(&window, "Team is set at creation"));
    assert!(!shown(&window, "Reset Team to default"));
    assert!(!shown(&window, "Rank is set at creation"));
    assert!(shown(&window, "Reset Rank to default"));
    let before = studio.doc.clone();
    drag_number(&mut window, &mut studio, "71");
    assert_eq!(studio.doc, before);
    drag_number(&mut window, &mut studio, "35");
    let badge = &studio.doc.entities[&id].components["game.badge"];
    assert_eq!(badge["team"], 71);
    assert_ne!(badge["rank"], 35, "the same drag edits an editable field");

    studio.start_play().unwrap();
    let refused = studio
        .set_entity_property(id, "game.badge", "team", json!(1), None)
        .unwrap_err();
    assert_eq!(
        refused.field_refusal().unwrap().detail.code(),
        "field_creation_only"
    );
    assert!(studio.pie.as_ref().unwrap().temp_overrides.is_empty());
    studio
        .set_entity_property(id, "game.badge", "rank", json!(1), None)
        .unwrap();
    studio.stop_play();
}

/// A component whose creation-only `team` is 0 to 9 and creation-only `weight` 0 to 1.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn bounded_badge() -> engine_scene::ComponentDescriptor {
    use engine_scene::registry::{EditPolicy, FieldDetail};
    const LOCKED: FieldSpec = FieldSpec {
        edit: EditPolicy::CreationOnly(FieldDetail::FieldCreationOnly),
        ..FieldSpec::BASE
    };
    static FIELDS: &[FieldSpec] = &[
        FieldSpec {
            name: "team",
            label: "Team",
            kind: FieldKind::Int {
                min: Some(0),
                max: Some(9),
            },
            default_value: || json!(0),
            ..LOCKED
        },
        FieldSpec {
            name: "weight",
            label: "Weight",
            kind: FieldKind::Float {
                min: Some(0.0),
                max: Some(1.0),
            },
            default_value: || json!(0.5),
            ..LOCKED
        },
    ];
    engine_scene::ComponentDescriptor {
        stable_id: "game.bounded",
        display_name: "Bounded",
        category: "Game",
        fields: FIELDS,
        default_json: || json!({"team": 0, "weight": 0.5}),
        apply_to_entity: |_, _, _| Ok(()),
        ..engine_scene::ComponentDescriptor::BASE
    }
}

/// Showing a creation-only field changes nothing and raises no error, though a slider clamps 99
/// to 9 and rounds 0.1234. An invalid value is repaired as a draft, by Apply, and is then fixed.
#[cfg(not(target_family = "wasm"))]
#[test]
fn the_inspector_repairs_an_invalid_creation_only_value_only_on_apply() {
    let mut studio = StudioState::new_with_sample();
    studio.new_blank_scene("Bounded", 32);
    studio.registry.register(bounded_badge());
    let id = studio.selected_entity.unwrap();
    studio
        .doc
        .entities
        .get_mut(&id)
        .unwrap()
        .components
        .insert("game.bounded".into(), json!({"team": 99, "weight": 0.1234}));
    let before = studio.doc.clone();
    let mut window = Window::new(
        |ui, _, studio, state| {
            draw_inspector_panel(ui, studio, state, egui::TextureId::default());
        },
        vec2(420., 2400.),
    );
    window.wait(&mut studio, 3);
    assert_eq!(studio.doc, before);
    assert!(studio.last_error_banner.is_none());
    window.replace_text(&mut studio, "99", "12");
    window.click(&mut studio, "Apply Team");
    assert_eq!(studio.doc, before, "still out of range");
    window.replace_text(&mut studio, "12", "7");
    assert_eq!(studio.doc, before, "a draft until applied");
    window.click(&mut studio, "Apply Team");
    let bounded = &studio.doc.entities[&id].components["game.bounded"];
    assert_eq!(*bounded, json!({"team": 7, "weight": 0.1234}));
    let at = window
        .rect_where("note", |_, v, _| v == Some("Team is set at creation"))
        .center();
    // A click while it is shown leaves no gesture, which would refuse the view controls.
    let press = |pressed| Event::PointerButton {
        pos: at,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    window.frame(&mut studio, vec![Event::PointerMoved(at)]);
    window.frame(&mut studio, vec![press(true)]);
    assert!(!studio.undo.has_live_gesture());
    window.frame(&mut studio, vec![press(false)]);
    // The value as stored, not as a slider would round it.
    window.rect_where("weight", |_, v, _| v == Some("0.1234"));
    studio.undo().unwrap();
    assert_eq!(studio.doc, before);
}

/// `game.wing`, whose `lift` only 3D documents use beside its `span`, and `game.beacon`, which
/// only 3D documents use.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn three_d_only() -> [engine_scene::ComponentDescriptor; 2] {
    use engine_scene::registry::Spaces;
    const SPAN: FieldSpec = FieldSpec {
        name: "span",
        label: "Span",
        kind: FieldKind::Int {
            min: None,
            max: None,
        },
        default_value: || json!(0),
        ..FieldSpec::BASE
    };
    static FIELDS: &[FieldSpec] = &[
        SPAN,
        FieldSpec {
            name: "lift",
            label: "Lift",
            ..SPAN
        },
    ];
    let wing = engine_scene::ComponentDescriptor {
        stable_id: "game.wing",
        display_name: "Wing",
        category: "Game",
        fields: FIELDS,
        default_json: || json!({"span": 0}),
        apply_to_entity: |_, _, _| Ok(()),
        field_spaces: &[("lift", Spaces::ThreeD)],
        ..engine_scene::ComponentDescriptor::BASE
    };
    let beacon = engine_scene::ComponentDescriptor {
        stable_id: "game.beacon",
        display_name: "Beacon",
        spaces: Spaces::ThreeD,
        field_spaces: &[],
        ..wing
    };
    [wing, beacon]
}

/// The Inspector of a 2D map offers no field only 3D documents use. It says why a stored one is
/// not used, and its Remove is the shared, undoable `component.remove`.
#[cfg(not(target_family = "wasm"))]
#[test]
fn the_inspector_hides_3d_only_fields_and_removes_a_stored_3d_only_component() {
    const WHY: &str =
        "Invalid edit of `game.beacon`: it is used only in 3d documents, and this one is 2d";
    const LIFT: &str =
        "Invalid value for `game.wing.lift`: it is used only in 3d documents, and this one is 2d";
    let mut studio = StudioState::new_with_sample();
    studio.new_blank_scene("Wing", 32);
    for desc in three_d_only() {
        studio.registry.register(desc);
    }
    let id = studio.selected_entity.unwrap();
    let store = |studio: &mut StudioState, component: &str, value: Value| {
        let own = &mut studio.doc.entities.get_mut(&id).unwrap().components;
        own.insert(component.to_owned(), value);
    };
    store(&mut studio, "game.wing", json!({"span": 71}));
    let mut window = Window::new(
        |ui, _, studio, state| {
            draw_inspector_panel(ui, studio, state, egui::TextureId::default());
        },
        vec2(420., 2400.),
    );
    window.wait(&mut studio, 2);
    let shown = |window: &Window, text: &str| {
        !window
            .rects_where(|l, v, _| l == text || v == Some(text))
            .is_empty()
    };
    assert!(shown(&window, "Span"));
    assert!(!shown(&window, "Lift"));
    assert!(!shown(&window, "Remove component"));

    store(&mut studio, "game.beacon", json!({"span": 5}));
    let before = studio.doc.clone();
    let listed = |studio: &StudioState| {
        let only_3d = |m: &str| m.contains("it is used only in 3d documents");
        studio.problems.iter().any(|p| only_3d(&p.message))
    };
    studio.refresh_validation();
    assert!(listed(&studio));
    window.wait(&mut studio, 2);
    assert!(shown(&window, WHY));
    assert_eq!(studio.doc, before, "showing it changes nothing");
    window.click(&mut studio, "Remove component");
    assert!(!listed(&studio), "Problems follows the repair");
    let own = &studio.doc.entities[&id].components;
    assert!(!own.contains_key("game.beacon") && own.contains_key("game.wing"));
    window.wait(&mut studio, 1);
    assert!(!shown(&window, WHY));
    studio.undo().unwrap();
    assert_eq!(studio.doc, before);

    // A stored field of the other space is explained too.
    studio
        .doc
        .entities
        .get_mut(&id)
        .unwrap()
        .components
        .remove("game.beacon");
    store(&mut studio, "game.wing", json!({"span": 71, "lift": 2}));
    window.wait(&mut studio, 2);
    assert!(shown(&window, LIFT));
    assert!(!shown(&window, "Lift"));
    assert!(shown(&window, "Remove component"));

    // So is one its prefab holds, beside the entity's own value, but that is removed there.
    studio.prefabs.register(
        engine_scene::PrefabDocument::new("game.wing", "Wing", "Game")
            .with_component("game.wing", json!({"lift": 2})),
    );
    studio.doc.entities.get_mut(&id).unwrap().prefab = Some("game.wing".into());
    store(&mut studio, "game.wing", json!({"span": 71}));
    window.wait(&mut studio, 2);
    assert!(shown(&window, LIFT));
    assert!(!shown(&window, "Remove component"));
}

/// One axis of a direction is what was typed, whatever the rest was, and typing it again
/// changes nothing.
#[test]
fn a_direction_keeps_the_edited_axis_and_length_1() {
    for (from, axis, to) in [
        ([1.0, 1.0, 0.0], 0, [1.0, 0.0, 0.0]),
        ([0.6, 0.8, 0.0], 1, [0.6, 0.8, 0.0]),
        ([0.0, 0.0, 0.0], 1, [0.0, 0.0, 1.0]),
        ([0.0, 0.0, 0.0], 0, [0.0, 1.0, 0.0]),
        ([0.0, -7.0, 0.0], 1, [0.0, -1.0, 0.0]),
        ([0.6, 0.0, -9.0], 0, [0.6, 0.0, -0.8]),
        (
            [-1.5e308, 1.5e308, 0.0],
            2,
            [-0.5_f64.sqrt(), 0.5_f64.sqrt(), 0.0],
        ),
    ] {
        let got = unit_direction(from, axis);
        for (g, w) in got.iter().zip(to) {
            assert!((g - w).abs() < 1e-12, "{from:?} on {axis}: {got:?}");
        }
        let again = unit_direction(got, axis);
        assert!(
            again.iter().zip(got).all(|(a, b)| (a - b).abs() < 1e-12),
            "{again:?}"
        );
    }
}

/// The Inspector offers a list for a field that takes a few integers, and three numbers for a
/// direction, each through the shared command, so each is one undo.
#[cfg(not(target_family = "wasm"))]
#[test]
fn the_inspector_edits_a_choice_of_integers_and_a_direction() {
    static FIELDS: &[FieldSpec] = &[
        FieldSpec {
            name: "samples",
            label: "Samples",
            kind: FieldKind::IntOneOf(&[1, 4]),
            default_value: || json!(1),
            ..FieldSpec::BASE
        },
        FieldSpec {
            name: "aim",
            label: "Aim",
            kind: FieldKind::UnitVec3,
            default_value: || json!([0.0, 1.0, 0.0]),
            ..FieldSpec::BASE
        },
    ];
    let mut studio = StudioState::new_with_sample();
    studio.new_blank_scene("Lamp", 32);
    studio.registry.register(engine_scene::ComponentDescriptor {
        stable_id: "game.lamp",
        display_name: "Lamp",
        category: "Game",
        fields: FIELDS,
        default_json: || json!({"samples": 1, "aim": [0.0, 1.0, 0.0]}),
        apply_to_entity: |_, _, _| Ok(()),
        ..engine_scene::ComponentDescriptor::BASE
    });
    let id = studio.selected_entity.unwrap();
    // Only the lamp, so that its X field is the only one.
    let record = studio.doc.entities.get_mut(&id).unwrap();
    record.prefab = None;
    record.components.clear();
    let start = json!({"samples": 1, "aim": [0.0, 1.0, 0.0]});
    record.components.insert("game.lamp".into(), start);
    let lamp = |studio: &StudioState| studio.doc.entities[&id].components["game.lamp"].clone();
    let mut window = Window::new(
        |ui, _, studio, state| {
            draw_inspector_panel(ui, studio, state, egui::TextureId::default());
            // As the whole window does: a gesture ends once no button is held.
            if ui.input(|i| !i.pointer.any_down())
                && let Some(gesture) = state.active_pointer_group.take()
            {
                studio.undo.end_gesture(gesture);
            }
        },
        vec2(420., 2400.),
    );
    window.wait(&mut studio, 3);
    let before = studio.doc.clone();
    let click = |window: &mut Window, studio: &mut StudioState, text: &str| {
        let at = window
            .rect_where(text, |l, v, _| l == text || v == Some(text))
            .center();
        window.click_at(studio, at, egui::PointerButton::Primary);
        window.wait(studio, 2);
    };
    click(&mut window, &mut studio, "1");
    click(&mut window, &mut studio, "4");
    assert_eq!(lamp(&studio)["samples"], 4);

    let at = window
        .rect_where("X", |l, v, _| {
            l.starts_with("X: ") || v.is_some_and(|v| v.starts_with("X: "))
        })
        .center();
    window.click_at(&mut studio, at, egui::PointerButton::Primary);
    window.key(&mut studio, egui::Key::A, egui::Modifiers::COMMAND);
    for key in ["0", ".", "6"] {
        window.type_text(&mut studio, key);
    }
    window.key(&mut studio, egui::Key::Enter, egui::Modifiers::NONE);
    window.wait(&mut studio, 2);
    let aim: [f64; 3] = serde_json::from_value(lamp(&studio)["aim"].clone()).unwrap();
    for (got, want) in aim.iter().zip([0.6, 0.8, 0.0]) {
        assert!((got - want).abs() < 1e-9, "{aim:?}");
    }
    let after = studio.doc.clone();
    while studio.undo().unwrap().is_some() {}
    assert_eq!(studio.doc.entities, before.entities);
    while studio.redo().unwrap().is_some() {}
    assert_eq!(studio.doc.entities, after.entities);

    // A damaged file can hold a value that is no direction: it is named and can be replaced.
    const BROKEN: &str = "This is not a direction. Enter a number to replace it.";
    let named = |window: &Window| {
        !window
            .rects_where(|l, v, _| l == BROKEN || v == Some(BROKEN))
            .is_empty()
    };
    assert!(!named(&window));
    let own = &mut studio.doc.entities.get_mut(&id).unwrap().components;
    own.get_mut("game.lamp").unwrap()["aim"] = json!([0.0, 0.0, 0.0]);
    let damaged = studio.doc.entities.clone();
    window.wait(&mut studio, 2);
    assert!(named(&window));
    assert_eq!(studio.doc.entities, damaged, "showing it changes nothing");
    click(&mut window, &mut studio, "Set to the default");
    assert_eq!(lamp(&studio)["aim"], json!([0.0, 1.0, 0.0]));
    assert!(!named(&window));
    studio.undo().unwrap();
    assert_eq!(studio.doc.entities, damaged);

    // Leaving a field unchanged writes nothing, though it shows fewer decimals than are stored.
    let third = (1.0_f64 / 3.0).sqrt();
    let put = |studio: &mut StudioState, aim: [f64; 3]| {
        let own = &mut studio.doc.entities.get_mut(&id).unwrap().components;
        own.insert("game.lamp".into(), json!({"samples": 1, "aim": aim}));
    };
    put(&mut studio, [third; 3]);
    window.wait(&mut studio, 2);
    let (kept, revision) = (studio.doc.clone(), studio.undo.revision());
    window.click_at(&mut studio, at, egui::PointerButton::Primary);
    window.key(&mut studio, egui::Key::Enter, egui::Modifiers::NONE);
    window.wait(&mut studio, 2);
    assert_eq!(studio.doc, kept);
    assert_eq!(studio.undo.revision(), revision);

    // A drag past 1 and back keeps the way the other two pointed.
    put(&mut studio, [0.6, 0.0, -0.8]);
    window.wait(&mut studio, 2);
    let button = |pos, pressed| egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    window.frame(&mut studio, vec![egui::Event::PointerMoved(at)]);
    window.frame(&mut studio, vec![button(at, true)]);
    let mut furthest = 0.0_f64;
    for x in (0..=10).chain((0..10).rev()) {
        let to = at + egui::vec2(x as f32 * 20.0, 0.0);
        window.frame(&mut studio, vec![egui::Event::PointerMoved(to)]);
        furthest = furthest.max(lamp(&studio)["aim"][0].as_f64().unwrap());
    }
    window.frame(&mut studio, vec![button(at, false)]);
    let aim: [f64; 3] = serde_json::from_value(lamp(&studio)["aim"].clone()).unwrap();
    assert_eq!(furthest, 1.0);
    assert!(aim[0] < 0.99 && aim[1] == 0.0 && aim[2] < 0.0, "{aim:?}");
}

/// The Inspector shows a rotation as yaw, pitch and roll in degrees. Typing one writes the
/// quaternion `component.set_euler_yxz_deg` writes, keeps the angles as typed at a pole, and undoes.
/// Showing one, or leaving a field unchanged, writes nothing. Another map's entity of the same
/// ID does not inherit the angles.
#[cfg(not(target_family = "wasm"))]
#[test]
fn the_inspector_edits_a_rotation_in_degrees() {
    use engine_scene::rotation::write_euler_yxz_deg;
    static FIELDS: &[FieldSpec] = &[FieldSpec {
        name: "heading",
        label: "Heading",
        kind: FieldKind::Quat,
        default_value: || json!([0.0, 0.0, 0.0, 1.0]),
        ..FieldSpec::BASE
    }];
    let mut studio = StudioState::new_with_sample();
    studio.new_blank_scene("Glide", 32);
    studio.registry.register(engine_scene::ComponentDescriptor {
        stable_id: "game.glider",
        display_name: "Glider",
        category: "Game",
        fields: FIELDS,
        default_json: || json!({"heading": [0.0, 0.0, 0.0, 1.0]}),
        apply_to_entity: |_, _, _| Ok(()),
        ..engine_scene::ComponentDescriptor::BASE
    });
    let id = studio.selected_entity.unwrap();
    let start = write_euler_yxz_deg([0.0, 0.0, 0.0, 1.0], [10.0, 20.0, 30.0]).unwrap();
    let own = &mut studio.doc.entities.get_mut(&id).unwrap().components;
    own.insert("game.glider".into(), json!({ "heading": start }));
    let heading = |studio: &StudioState| -> [f64; 4] {
        let own = &studio.doc.entities[&id].components;
        serde_json::from_value(own["game.glider"]["heading"].clone()).unwrap()
    };
    let turned = |angles| write_euler_yxz_deg([0.0, 0.0, 0.0, 1.0], angles).unwrap();
    // The same rotation, whichever sign is stored.
    let same = |q: [f64; 4], angles: [f64; 3]| {
        let dot: f64 = q.iter().zip(turned(angles)).map(|(a, b)| a * b).sum();
        assert!((dot.abs() - 1.0).abs() < 1e-6, "{q:?} is not {angles:?}");
    };
    let mut window = Window::new(
        |ui, _, studio, state| {
            draw_inspector_panel(ui, studio, state, egui::TextureId::default());
        },
        vec2(420., 2400.),
    );
    // The number in each degree field, in the order drawn.
    let shown = |window: &Window| -> [f64; 3] {
        ["Yaw: ", "Pitch: ", "Roll: "].map(|name| {
            let angle = std::cell::Cell::new(None);
            window.rect_where(name, |_, v, _| {
                let text = v.and_then(|v| v.strip_prefix(name)?.strip_suffix('°'));
                angle.set(text.map(|t| t.parse().unwrap()));
                text.is_some()
            });
            angle.get().unwrap()
        })
    };
    let near = |got: [f64; 3], want: [f64; 3]| {
        let off = got.iter().zip(want).any(|(g, w)| (g - w).abs() > 1e-3);
        assert!(!off, "{got:?}, not {want:?}");
    };
    // Types `to` a key at a time into the field `name`, then Enter.
    let set = |window: &mut Window, studio: &mut StudioState, name: &str, to: &str| {
        let at = window
            .rect_where(name, |l, _, _| l.starts_with(name))
            .center();
        window.click_at(studio, at, egui::PointerButton::Primary);
        window.key(studio, egui::Key::A, egui::Modifiers::COMMAND);
        for key in to.chars() {
            window.type_text(studio, &key.to_string());
        }
        window.key(studio, egui::Key::Enter, egui::Modifiers::NONE);
        window.wait(studio, 2);
    };
    let before = studio.doc.clone();
    window.wait(&mut studio, 3);
    near(shown(&window), [10.0, 20.0, 30.0]);
    assert_eq!(studio.doc, before, "showing it writes nothing");
    let at = window
        .rect_where("Yaw", |l, _, _| l.starts_with("Yaw: "))
        .center();
    window.click_at(&mut studio, at, egui::PointerButton::Primary);
    window.key(&mut studio, egui::Key::Enter, egui::Modifiers::NONE);
    window.wait(&mut studio, 2);
    assert_eq!(studio.doc, before, "leaving a field writes nothing");

    set(&mut window, &mut studio, "Pitch: ", "90");
    near(shown(&window), [10.0, 90.0, 30.0]);
    same(heading(&studio), [10.0, 90.0, 30.0]);
    set(&mut window, &mut studio, "Roll: ", "45");
    near(shown(&window), [10.0, 90.0, 45.0]);
    same(heading(&studio), [10.0, 90.0, 45.0]);
    while studio.doc != before {
        studio.undo().unwrap();
    }
    window.wait(&mut studio, 2);
    near(shown(&window), [10.0, 20.0, 30.0]);

    // More decimals than are shown stay as typed.
    set(&mut window, &mut studio, "Yaw: ", "89.999999");
    near(shown(&window), [90.0, 20.0, 30.0]);
    // Past a turn the angles stay as typed here, and are read afresh on another map.
    set(&mut window, &mut studio, "Yaw: ", "370");
    near(shown(&window), [370.0, 20.0, 30.0]);
    studio.scene_path = "scenes/other.scene.json".into();
    window.wait(&mut studio, 2);
    near(shown(&window), [10.0, 20.0, 30.0]);

    // A stored value that is not a rotation is named, and angles replace it, no turn too.
    let mut broken = studio.doc.clone();
    let own = &mut broken.entities.get_mut(&id).unwrap().components;
    own.insert(
        "game.glider".into(),
        json!({"heading": [0.0, 0.0, 0.0, 0.0]}),
    );
    let told = |window: &Window| {
        let why = |t: &str| t.starts_with("This is not a rotation.");
        !window
            .rects_where(|l, v, _| why(l) || v.is_some_and(why))
            .is_empty()
    };
    studio.doc = broken.clone();
    window.wait(&mut studio, 2);
    assert!(told(&window));
    assert_eq!(studio.doc, broken, "showing it writes nothing");
    set(&mut window, &mut studio, "Yaw: ", "90");
    assert_eq!(heading(&studio), turned([90.0, 0.0, 0.0]));
    assert!(!told(&window));
    studio.doc = broken;
    window.wait(&mut studio, 2);
    window.click(&mut studio, "Set to no turn");
    assert_eq!(heading(&studio), [0.0, 0.0, 0.0, 1.0]);
}

/// Typing a number inside a JSON field is one step to undo, and leaving one untouched is none.
#[cfg(not(target_family = "wasm"))]
#[test]
fn a_number_in_a_json_field_is_typed_as_one_undo_step() {
    static FIELDS: &[FieldSpec] = &[FieldSpec {
        name: "notes",
        label: "Notes",
        kind: FieldKind::Json,
        default_value: || json!({}),
        ..FieldSpec::BASE
    }];
    let mut studio = StudioState::new_with_sample();
    studio.new_blank_scene("Notes", 32);
    studio.registry.register(engine_scene::ComponentDescriptor {
        stable_id: "game.notes",
        display_name: "Notes card",
        category: "Game",
        fields: FIELDS,
        default_json: || json!({"notes": {}}),
        apply_to_entity: |_, _, _| Ok(()),
        ..engine_scene::ComponentDescriptor::BASE
    });
    let id = studio.selected_entity.unwrap();
    // Only this component, so that its numbers are the only ones.
    let record = studio.doc.entities.get_mut(&id).unwrap();
    record.prefab = None;
    record.components.clear();
    // A box shows neither the weight nor the serial exactly.
    let start = json!({"notes":
        {"count": 71, "serial": 9_007_199_254_740_993_i64, "weight": 4321.0987}});
    record.components.insert("game.notes".into(), start);
    let mut window = Window::new(
        |ui, ctx, studio, state| {
            draw_inspector_panel(ui, studio, state, egui::TextureId::default());
            // As the whole window does: gestures end with the focus or the button.
            settle_gestures(ctx, studio, state);
            if ui.input(|i| !i.pointer.any_down())
                && let Some(gesture) = state.active_pointer_group.take()
            {
                studio.undo.end_gesture(gesture);
            }
        },
        vec2(420., 2400.),
    );
    window.wait(&mut studio, 3);
    let (before, entries) = (studio.doc.clone(), studio.undo.undo_len());

    for shown in ["4321", "900719925474099"] {
        let number = window
            .rect_where(shown, |_, v, _| v.is_some_and(|v| v.starts_with(shown)))
            .center();
        window.click_at(&mut studio, number, PointerButton::Primary);
        window.key(&mut studio, Key::Enter, Modifiers::NONE);
        window.wait(&mut studio, 2);
        assert_eq!(studio.doc, before, "leaving a box writes nothing: {shown}");
    }
    assert_eq!(studio.undo.undo_len(), entries);

    let count = window
        .rect_where("count", |_, v, _| v == Some("71"))
        .center();
    window.click_at(&mut studio, count, PointerButton::Primary);
    window.key(&mut studio, Key::A, Modifiers::COMMAND);
    for key in ["5", "2", "8"] {
        window.type_text(&mut studio, key);
    }
    window.key(&mut studio, Key::Enter, Modifiers::NONE);
    window.wait(&mut studio, 2);
    let notes = &studio.doc.entities[&id].components["game.notes"]["notes"];
    assert_eq!(notes["count"], json!(528));
    assert_eq!(
        studio.undo.undo_len(),
        entries + 1,
        "one entry for the typing"
    );
    assert!(studio.undo().unwrap().is_some());
    assert_eq!(studio.doc, before);
}
