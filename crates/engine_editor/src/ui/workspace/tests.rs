//! Pointer input, typed view commands and the actual panels drawn by the shell.
use super::split_layout::window;
use crate::{state::StudioState, ui::place_browser_tests::Window};
use engine_scene::viewport::{
    DiagnosticsMode, ViewportOp,
    studio::{Drawer, StudioPatch},
};

const PROJECT: &str = "Show or hide project and scenes";
const INSPECTOR: &str = "Show or hide inspector";

fn apply(w: &mut Window, s: &mut StudioState, op: ViewportOp) {
    let revision = s.view_revision();
    let scene = s.undo.revision();
    let before = s.view_status().unwrap();
    let preview = s.apply_viewport(&[op], revision, true).unwrap();
    assert_eq!(s.view_status().unwrap(), before);
    let committed = s.apply_viewport(&[op], revision, false).unwrap();
    assert_eq!(committed.studio_controls, preview.studio_controls);
    assert_eq!(committed.diagnostics_mode, preview.diagnostics_mode);
    w.wait(s, 2);
    assert_eq!(s.view_revision(), revision.checked_add(1).unwrap());
    assert_eq!(s.controls(), committed.studio_controls.unwrap());
    assert_eq!(s.undo.revision(), scene);
}

fn docks(w: &Window, project: bool, properties: bool) {
    assert_eq!(w.shows("scenes"), project);
    assert_eq!(w.shows("properties"), properties);
    if project {
        w.rect_where("Project", |label, _, _| label == "Open project chooser");
    }
    if properties {
        w.rect_where("Inspector", |label, _, _| label == "Inspect");
    }
}

fn shortcut(w: &mut Window, s: &mut StudioState, key: egui::Key, chord: egui::Modifiers) {
    use egui::{Event, Modifiers};
    for pressed in [true, false] {
        let modifiers = if pressed { chord } else { Modifiers::NONE };
        w.frame(
            s,
            vec![
                Event::ModifiersChanged(modifiers),
                Event::Key {
                    key,
                    physical_key: None,
                    pressed,
                    repeat: false,
                    modifiers,
                },
            ],
        );
    }
}

#[test]
fn find_files_reveals_the_filter_and_only_displaces_competing_statistics() {
    use egui::{Key, Modifiers};
    let cases = [
        (800., false, true),
        (1180., true, true),
        (1440., false, false),
    ];
    for (width, split, narrow) in cases {
        let mut s = StudioState::new_with_sample();
        if split {
            s.open_project_file_beside_map("behaviors/guide.pscript");
        }
        let mut w = window(width);
        w.wait(&mut s, 2);
        s.apply_viewport(
            &[
                ViewportOp::Studio {
                    controls: StudioPatch {
                        focus: Some(true),
                        project: Some(false),
                        hierarchy: Some(true),
                        compact_properties: Some(true),
                        ..Default::default()
                    },
                },
                ViewportOp::SetDiagnostics {
                    mode: DiagnosticsMode::Panel,
                },
            ],
            s.view_revision(),
            false,
        )
        .unwrap();
        w.wait(&mut s, 2);
        assert!(!w.shows("files"));
        let before = s.controls();
        let revision = s.view_revision();
        let scene = s.undo.revision();
        shortcut(
            &mut w,
            &mut s,
            Key::F,
            Modifiers::COMMAND | Modifiers::SHIFT,
        );
        assert_eq!(s.view_revision(), revision.checked_add(1).unwrap());
        assert!(w.shows("files") && w.focused("patina_files_filter_input"));
        assert_eq!(w.shows("split_script"), split);
        assert_eq!(w.shows("diagnostics"), !narrow);
        let after = s.controls();
        assert!(after.project && !after.hierarchy && !after.focus);
        assert_eq!(after.compact_properties, !narrow);
        apply(&mut w, &mut s, ViewportOp::Undo {});
        assert_eq!(s.controls(), before);
        assert!(w.shows("diagnostics") && !w.shows("files"));
        apply(&mut w, &mut s, ViewportOp::Redo {});
        assert_eq!(s.controls(), after);
        assert!(w.shows("files"));
        assert_eq!(s.undo.revision(), scene);
    }
}

#[test]
fn files_palette_and_shortcuts_respect_view_refusal_and_actual_widget_focus() {
    use egui::{Event, Key, Modifiers};
    let mut s = StudioState::new_with_sample();
    let mut w = window(800.);
    w.wait(&mut s, 2);
    w.click(&mut s, "Scene hierarchy");
    shortcut(&mut w, &mut s, Key::P, Modifiers::COMMAND);
    w.frame(&mut s, vec![Event::Text("Project Files Tree".into())]);
    let before = s.controls();
    assert!(before.command_palette && before.hierarchy);
    let revision = s.view_revision();
    let drag = s.start_gesture();
    w.key(&mut s, Key::Enter, Modifiers::NONE);
    assert_eq!(s.view_revision(), revision);
    assert_eq!(s.controls(), before);
    assert_eq!(s.command_palette_query, "Project Files Tree");
    assert!(!s.files.request_tree_focus && !s.files.request_filter_focus);
    assert!(
        s.last_error_banner
            .as_deref()
            .unwrap()
            .contains("view_gesture_active")
    );
    s.undo.end_gesture(drag);

    w.click(&mut s, "[View]  Show / Focus Project Files Tree");
    assert_eq!(s.view_revision(), revision.checked_add(1).unwrap());
    assert!(!s.controls().command_palette && !s.controls().hierarchy);
    assert!(w.shows("files") && w.focused("patina_files_tree_keyboard_host"));
    apply(&mut w, &mut s, ViewportOp::Undo {});
    assert_eq!(s.controls(), before);
    apply(&mut w, &mut s, ViewportOp::Redo {});
    let revision = s.view_revision();
    w.click(&mut s, "Search files");
    assert!(w.focused("patina_files_filter_input"));
    assert_eq!(s.controls().files_focus, super::FileFocus::Search);
    assert_eq!(s.view_revision(), revision.checked_add(1).unwrap());
    shortcut(
        &mut w,
        &mut s,
        Key::E,
        Modifiers::COMMAND | Modifiers::SHIFT,
    );
    assert!(w.focused("patina_files_tree_keyboard_host"));
    assert_eq!(s.controls().files_focus, super::FileFocus::Tree);
    assert_eq!(s.view_revision(), revision.checked_add(2).unwrap());
    shortcut(
        &mut w,
        &mut s,
        Key::E,
        Modifiers::COMMAND | Modifiers::SHIFT,
    );
    assert_eq!(s.view_revision(), revision.checked_add(2).unwrap());
    apply(&mut w, &mut s, ViewportOp::Undo {});
    assert!(w.focused("patina_files_filter_input"));
}

#[test]
fn revealing_hidden_inspector_replaces_statistics_in_one_view_change() {
    for width in [800., 1024., 1440.] {
        let mut s = StudioState::new_with_sample();
        let mut w = window(width);
        w.wait(&mut s, 2);
        let scene = s.undo.revision();
        apply(
            &mut w,
            &mut s,
            ViewportOp::Studio {
                controls: StudioPatch {
                    properties: Some(false),
                    ..Default::default()
                },
            },
        );
        w.click(&mut s, "Toggle performance panel");
        let stats = s.view_status().unwrap();
        assert_eq!(stats.diagnostics_mode, DiagnosticsMode::Panel);
        assert!(w.shows("diagnostics"));
        docks(&w, width != 800., false);

        w.click(&mut s, INSPECTOR);
        let revealed = s.view_status().unwrap();
        assert_eq!(revealed.revision, stats.revision.checked_add(1).unwrap());
        assert_eq!(revealed.diagnostics_mode, DiagnosticsMode::Off);
        assert!(s.controls().properties);
        assert_eq!(s.controls().compact_properties, width == 800.);
        assert!(!w.shows("diagnostics"));
        docks(&w, width != 800., true);

        apply(&mut w, &mut s, ViewportOp::Undo {});
        assert_eq!(s.controls(), stats.studio_controls.unwrap());
        assert_eq!(
            s.view_status().unwrap().diagnostics_mode,
            DiagnosticsMode::Panel
        );
        assert!(w.shows("diagnostics"));
        docks(&w, width != 800., false);
        apply(&mut w, &mut s, ViewportOp::Redo {});
        assert_eq!(s.controls(), revealed.studio_controls.unwrap());
        assert!(!w.shows("diagnostics"));
        docks(&w, width != 800., true);
        assert_eq!(s.undo.revision(), scene);
    }
}

#[test]
fn compact_dock_choice_survives_wider_windows_without_rewriting_dock_requests() {
    let mut s = StudioState::new_with_sample();
    let mut narrow = window(800.);
    narrow.wait(&mut s, 2);
    docks(&narrow, true, false);
    for properties in [true, false] {
        apply(
            &mut narrow,
            &mut s,
            ViewportOp::Studio {
                controls: StudioPatch {
                    project: Some(true),
                    properties: Some(true),
                    compact_properties: Some(properties),
                    ..Default::default()
                },
            },
        );
        docks(&narrow, !properties, properties);
        let target = s.controls();
        let revision = s.view_revision();
        for width in [1024., 1440.] {
            let mut wide = window(width);
            wide.wait(&mut s, 2);
            docks(&wide, true, true);
            assert_eq!(s.controls(), target);
        }
        narrow.wait(&mut s, 2);
        docks(&narrow, !properties, properties);
        assert_eq!(s.view_revision(), revision);
    }
    narrow.click(&mut s, INSPECTOR);
    docks(&narrow, false, true);
    narrow.click(&mut s, PROJECT);
    docks(&narrow, true, false);
    assert!(!s.controls().compact_properties);
    assert!(s.controls().project && s.controls().properties);
    apply(&mut narrow, &mut s, ViewportOp::Undo {});
    docks(&narrow, false, true);
    apply(&mut narrow, &mut s, ViewportOp::Redo {});
    docks(&narrow, true, false);
}

#[test]
fn sharing_menu_can_be_reopened_by_view_history_without_granting_access() {
    let project = tempfile::tempdir().unwrap();
    let mut s = StudioState::new_with_sample();
    s.bootstrap_and_open_sample_project(project.path()).unwrap();
    let mut w = window(800.);
    w.wait(&mut s, 2);
    let menu = |w: &Window, s: &StudioState, open: bool| {
        assert_eq!(w.shows("mcp"), open);
        assert_eq!(s.controls().mcp, open);
        assert!(s.sharing_status().is_none());
        if open {
            w.rect_where("Share scene", |label, _, _| label == "Share scene");
        }
    };
    w.click(&mut s, "MCP off");
    w.wait(&mut s, 2);
    menu(&w, &s, true);
    apply(&mut w, &mut s, ViewportOp::Undo {});
    menu(&w, &s, false);
    apply(&mut w, &mut s, ViewportOp::Redo {});
    menu(&w, &s, true);
    w.key(&mut s, egui::Key::Escape, egui::Modifiers::NONE);
    menu(&w, &s, false);
}

#[test]
fn status_and_drawer_buttons_share_the_typed_view_history() {
    let mut s = StudioState::new_with_sample();
    let mut w = window(1024.);
    w.wait(&mut s, 2);
    w.click(&mut s, "Console");
    assert_eq!(s.controls().drawer, Drawer::Console);
    assert!(w.shows("console"));
    w.click(&mut s, "Undo history");
    assert_eq!(s.controls().drawer, Drawer::History);
    assert!(w.shows("undo_history"));
    apply(&mut w, &mut s, ViewportOp::Undo {});
    assert!(w.shows("console"));
    apply(
        &mut w,
        &mut s,
        ViewportOp::Studio {
            controls: StudioPatch {
                drawer: Some(Drawer::Comments),
                ..Default::default()
            },
        },
    );
    assert!(w.shows("comments"));
    w.click(&mut s, "Close bottom panel (F4)");
    assert_eq!(s.controls().drawer, Drawer::Closed);
    assert!(!w.shows("drawer"));
    apply(&mut w, &mut s, ViewportOp::Undo {});
    assert!(w.shows("comments"));
}

#[test]
fn comments_menu_reveals_the_drawer_and_preserves_the_active_script_draft_through_undo() {
    let mut s = StudioState::new_with_sample();
    let script = "behaviors/guide.pscript";
    s.open_project_file(script);
    let source = format!("{}\n# draft\n", s.scripts.active_doc().unwrap().source);
    s.update_active_script_source(source.clone());
    let tab = s.files.active_tab;
    let history = s.document_history_counts();
    let scene = s.undo.revision();
    let mut w = window(1280.);
    w.wait(&mut s, 2);
    assert!(w.shows("script"));
    apply(
        &mut w,
        &mut s,
        ViewportOp::Studio {
            controls: StudioPatch {
                focus: Some(true),
                ..Default::default()
            },
        },
    );
    let before = s.view_status().unwrap();
    let open = ViewportOp::Studio {
        controls: StudioPatch {
            drawer: Some(Drawer::Comments),
            focus: Some(false),
            ..Default::default()
        },
    };
    let preview = s.apply_viewport(&[open], s.view_revision(), true).unwrap();
    assert_eq!(s.view_status().unwrap(), before);
    w.click(&mut s, "View");
    w.click(&mut s, "Comments (#DBG)");
    w.wait(&mut s, 2);
    assert_eq!(s.controls(), preview.studio_controls.unwrap());
    assert_eq!(s.view_revision(), before.revision.checked_add(1).unwrap());
    assert!(w.shows("script") && w.shows("comments"));
    assert!(!s.controls().focus);
    apply(&mut w, &mut s, ViewportOp::Undo {});
    assert_eq!(s.controls(), before.studio_controls.unwrap());
    assert!(w.shows("script") && !w.shows("drawer"));
    apply(&mut w, &mut s, ViewportOp::Redo {});
    assert!(w.shows("script") && w.shows("comments"));
    assert_eq!(s.files.active_tab, tab);
    assert_eq!(s.scripts.active_doc().unwrap().source, source);
    assert!(s.is_project_path_dirty(script));
    assert_eq!(s.document_history_counts(), history);
    assert_eq!(s.undo.revision(), scene);
}

#[test]
fn a_brush_stroke_updates_the_canvas_label_and_saved_state_in_its_own_frame() {
    use egui::{Event, Modifiers, PointerButton};

    let mut s = StudioState::new_with_sample();
    let mut w = window(1280.);
    w.wait(&mut s, 3);
    assert!(!s.has_any_unsaved_changes());
    let map = w.rect_where("map", |label, _, _| label.starts_with("Map viewport ("));
    let pos = map.center() + egui::vec2(-80., -80.);
    let initial = s.cursor_tile;
    let button = |pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    w.frame(&mut s, vec![Event::PointerMoved(pos), button(true)]);
    let cell = s.cursor_tile;
    assert_ne!(initial, cell);
    let location = format!("cell {}, {} on ", cell.x, cell.y);
    w.rect_where("canvas cursor", |label, _, _| {
        label.starts_with("Map viewport (") && label.contains(&location)
    });
    let coordinates = format!("x {}   y {}", cell.x, cell.y);
    w.rect_where("status coordinates", |label, value, _| {
        value.unwrap_or(label) == coordinates
    });
    w.rect_where("unchanged", |label, value, _| {
        value.unwrap_or(label) == "Saved"
    });
    // Paint a different valid tile so this exercises a real edit whichever
    // sample cell the current map size happens to put under the cursor.
    let layer = s
        .doc
        .tile_layers
        .iter()
        .find(|layer| layer.name == s.active_layer)
        .unwrap();
    s.selected_tile_id = if layer.get_tile(cell) == 3 { 1 } else { 3 };
    w.frame(&mut s, vec![button(false)]);
    assert!(s.has_any_unsaved_changes());
    w.rect_where("dirty on release", |label, value, _| {
        value.unwrap_or(label) == "Unsaved"
    });
}

#[test]
fn focus_and_palette_shortcuts_share_view_history_with_the_host() {
    use egui::{Key, Modifiers};

    let mut s = StudioState::new_with_sample();
    let mut w = window(1440.);
    w.wait(&mut s, 2);
    let scene = s.undo.revision();
    w.key(&mut s, Key::F11, Modifiers::NONE);
    assert!(s.controls().focus);
    let focused = s.view_revision();
    w.key(&mut s, Key::Escape, Modifiers::NONE);
    assert!(!s.controls().focus);
    let stale = s
        .apply_viewport(&[ViewportOp::Undo {}], focused, false)
        .unwrap_err();
    assert_eq!(stale.code, "view_revision_conflict");
    apply(&mut w, &mut s, ViewportOp::Undo {});
    assert!(s.controls().focus);
    apply(&mut w, &mut s, ViewportOp::Redo {});
    assert!(!s.controls().focus);

    shortcut(&mut w, &mut s, Key::P, Modifiers::COMMAND);
    assert!(s.controls().command_palette && w.shows("command_palette"));
    let open = s.view_revision();
    let gesture = s.start_gesture();
    w.key(&mut s, Key::Escape, Modifiers::NONE);
    assert!(s.controls().command_palette && w.shows("command_palette"));
    assert_eq!(s.view_revision(), open);
    assert!(
        s.last_error_banner
            .as_deref()
            .unwrap()
            .contains("view_gesture_active")
    );
    s.undo.end_gesture(gesture);
    w.key(&mut s, Key::Escape, Modifiers::NONE);
    assert!(!s.controls().command_palette && !w.shows("command_palette"));
    apply(&mut w, &mut s, ViewportOp::Undo {});
    assert!(s.controls().command_palette && w.shows("command_palette"));
    w.click(&mut s, "Cancel (Esc)");
    assert!(!s.controls().command_palette && !w.shows("command_palette"));
    assert_eq!(s.undo.revision(), scene);

    let view = s.lend_view(s.undo.origin(), None).unwrap();
    assert_eq!(view.history.audit().len(), 8);
    assert!(
        view.history
            .audit()
            .all(|entry| entry.actor.as_deref() == Some(engine_scene::actor::STUDIO))
    );
}

fn statistics_window(width: f32, height: f32) -> (Window, StudioState) {
    use engine_debug::studio_stats::{Adapter, Cpu, Frames, Gpu, Render, Resolution, Snapshot};

    let mut studio = StudioState::new_with_sample();
    studio.set_diagnostics(DiagnosticsMode::Panel).unwrap();
    studio.publish_display(
        Snapshot {
            version: 1,
            frame_id: 42,
            captured_unix_ms: 1_800_000_000_000,
            scene: studio.doc.name.clone(),
            playing: false,
            adapter: Adapter {
                name: "Fixture adapter".into(),
                backend: "Vulkan".into(),
                driver: None,
                driver_info: None,
            },
            resolution: Resolution {
                window_px: [800, 540],
                viewport_px: Some([142, 109]),
            },
            frame: Frames {
                samples: 20,
                fps: Some(125.),
                last_ms: Some(8.),
                p95_ms: Some(12.5),
                ..Default::default()
            },
            cpu: Cpu {
                frame_ms: Some(6.25),
                ui_ms: Some(2.75),
                acquire_ms: Some(0.125),
                encode_submit_ms: Some(1.75),
                ..Default::default()
            },
            gpu: Gpu {
                frame_id: Some(40),
                viewport_ms: Some(0.75),
                ui_ms: Some(0.0004),
            },
            render: Render {
                viewport_draw_calls: Some(7),
                viewport_instances: Some(81),
            },
            world: Default::default(),
            network: Default::default(),
            memory: Default::default(),
        },
        &crate::ui::StudioUiInteraction::new(),
    );
    let mut window = Window::new(
        |ui, _, studio, state| {
            crate::ui::draw_studio_ui(
                ui,
                studio,
                state,
                egui::TextureId::default(),
                egui::TextureId::default(),
                0.,
            );
        },
        egui::vec2(width, height),
    );
    window.wait(&mut studio, 3);
    (window, studio)
}

#[test]
fn statistics_panel_shows_the_completed_frame_and_delayed_gpu_source() {
    let (w, studio) = statistics_window(1280., 1600.);
    let log = studio.current_stats().unwrap().log_text();
    for (key, value) in [
        ("FPS", "125.0"),
        ("Last ms", "8.000"),
        ("p95 ms", "12.500"),
        ("Redraw to present ms", "6.250"),
        ("Update and UI ms", "2.750"),
        ("Acquire ms", "0.125"),
        ("Encode and submit ms", "1.750"),
        ("Source frame", "40"),
        ("Viewport ms", "0.750"),
        ("Interface ms", "<0.001"),
        ("Draw calls", "7"),
        ("Instances", "81"),
    ] {
        let bounds = |text: &str| w.rect_where(text, |label, v, _| v.unwrap_or(label) == text);
        let (title, reading) = (bounds(key), bounds(value));
        assert!(
            title.right() <= reading.left() && reading.right() <= 1280.,
            "{key} {value}"
        );
        assert!(
            reading.center().y >= title.top() && reading.center().y <= title.bottom(),
            "{key} {value}"
        );
        assert!(log.lines().any(|line| line == format!("{key} = {value}")));
    }
}

fn wheel(w: &mut Window, s: &mut StudioState, point: egui::Pos2, amount: f32) {
    use egui::{Event, Modifiers, MouseWheelSource, MouseWheelUnit, TouchPhase, vec2};
    w.frame(
        s,
        vec![
            Event::PointerMoved(point),
            Event::MouseWheel {
                unit: MouseWheelUnit::Point,
                phase: TouchPhase::Move,
                source: MouseWheelSource::Unknown,
                delta: vec2(0., amount),
                modifiers: Modifiers::NONE,
            },
        ],
    );
    w.wait(s, 8);
}

#[test]
fn zoomed_statistics_preserve_scroll_play_and_the_map() {
    use egui::pos2;
    const TOGGLE: &str = "Toggle performance panel";
    for zoom in [2_f32, 3.] {
        let (width, height) = (800. / zoom, 540. / zoom);
        let (mut w, mut s) = statistics_window(width, height);
        assert!(w.shows("diagnostics") && w.shows("map"));
        assert!(!w.shows("scenes") && !w.shows("properties"));
        let map = w.rect_where("map", |label, _, _| label.starts_with("Map viewport ("));
        assert!(map.width() >= 96. && map.height() >= 44., "{zoom}x {map:?}");
        let mut previous = 0.;
        for key in [
            PROJECT,
            "More actions",
            "Play scene (F5)",
            TOGGLE,
            "MCP off",
        ] {
            let rect = w.rect_where(key, |label, _, _| label == key);
            assert!(
                rect.left() >= previous
                    && rect.right() <= width + 0.5
                    && rect.bottom() <= map.top(),
                "{key} {rect:?} at {zoom}x"
            );
            previous = rect.right();
        }
        let mut previous = map.right();
        for key in ["Export log", "Show summary", "Close statistics"] {
            let rect = w.rect_where(key, |label, _, _| label == key);
            assert!(
                rect.left() >= previous
                    && rect.right() <= width + 0.5
                    && rect.bottom() < map.bottom(),
                "{key} {rect:?} at {zoom}x"
            );
            previous = rect.right();
        }
        let point = pos2(width - 50., map.bottom() - 9.);
        wheel(&mut w, &mut s, point, -4096.);
        let last = w.rect_where("last reading", |label, v, _| {
            v.unwrap_or(label) == "142 x 109"
        });
        assert!(
            last.left() >= map.right() && last.bottom() <= map.bottom() + 1.,
            "{last:?} {map:?}"
        );
        w.click(&mut s, "Show summary");
        assert_eq!(super::mode(&s), DiagnosticsMode::Summary);
        w.click(&mut s, TOGGLE);
        w.click(&mut s, "Close statistics");
        assert_eq!(super::mode(&s), DiagnosticsMode::Off);
        w.click(&mut s, TOGGLE);
        w.click(&mut s, "Play scene (F5)");
        assert!(s.pie.is_some() && w.shows("diagnostics"));
        w.click(&mut s, "Stop preview (Escape)");
        assert!(s.pie.is_none());
        w.click(&mut s, PROJECT);
        assert!(w.shows("scenes") && !w.shows("diagnostics"));
    }
}

#[test]
fn zoomed_statistics_restore_the_advanced_drawer_and_keep_document_tabs_reachable() {
    for zoom in [2_f32, 3.] {
        let (mut w, mut s) = statistics_window(800. / zoom, 540. / zoom);
        s.open_project_file("behaviors/guide.pscript");
        let draft = format!("{}\n# draft\n", s.scripts.active_doc().unwrap().source);
        s.update_active_script_source(draft.clone());
        s.activate_open_tab(0);
        apply(
            &mut w,
            &mut s,
            ViewportOp::Studio {
                controls: StudioPatch {
                    drawer: Some(Drawer::Console),
                    ..Default::default()
                },
            },
        );
        let revision = s.view_revision();
        assert_eq!(s.controls().drawer, Drawer::Console);
        assert!(w.shows("diagnostics") && w.shows("map"));
        assert!(!w.shows("drawer") && !w.shows("console"));
        let map = w.rect_where("map", |label, _, _| label.starts_with("Map viewport ("));
        assert!(map.width() >= 96. && map.height() >= 44., "{zoom}x {map:?}");
        if zoom > 2. {
            assert!(!w.shows("tabs"));
            w.click(&mut s, "More actions");
            w.wait(&mut s, 2);
            assert!(w.shows("tabs"));
            w.key(&mut s, egui::Key::Escape, egui::Modifiers::NONE);
            w.wait(&mut s, 2);
            assert!(!w.shows("tabs"));
        } else {
            assert!(w.shows("tabs"));
        }
        let mut wide = window(1280.);
        wide.wait(&mut s, 3);
        assert!(wide.shows("tabs") && wide.shows("drawer") && wide.shows("console"));
        assert!(wide.shows("diagnostics") && wide.shows("map"));
        assert_eq!(s.view_revision(), revision);
        w.wait(&mut s, 2);
        w.click(&mut s, "Close statistics");
        assert!(w.shows("drawer") && w.shows("console") && !w.shows("diagnostics"));
        assert_eq!(s.controls().drawer, Drawer::Console);
        assert_eq!(s.scripts.active_doc().unwrap().source, draft);
    }
}

#[test]
fn zoomed_statistics_yield_to_paused_comments_until_resume() {
    for zoom in [2_f32, 3.] {
        let (width, height) = (800. / zoom, 540. / zoom);
        let (mut w, mut s) = statistics_window(width, height);
        w.click(&mut s, "Play scene (F5)");
        w.key(&mut s, egui::Key::F9, egui::Modifiers::NONE);
        w.wait(&mut s, 2);
        assert!(s.comment_paused() && s.pie.is_some());
        assert!(w.shows("comments") && w.shows("drawer") && !w.shows("diagnostics"));
        assert_eq!(super::mode(&s), DiagnosticsMode::Panel);
        let map = w.rect_where("map", |label, _, _| label.starts_with("Map viewport ("));
        let resume = w.rect_where("Resume", |label, _, _| label == "Resume (F9)");
        assert!(map.width() >= 96. && map.height() >= 44., "{zoom}x {map:?}");
        assert!(
            resume.left() >= map.right()
                && resume.right() <= width
                && resume.bottom() <= map.bottom(),
            "{zoom}x {map:?} {resume:?}"
        );
        w.click(&mut s, "Resume (F9)");
        w.wait(&mut s, 2);
        assert!(!s.comment_paused() && s.pie.is_some());
        assert!(w.shows("diagnostics") && !w.shows("drawer") && !w.shows("comments"));
        w.click(&mut s, "Stop preview (Escape)");
        assert!(s.pie.is_none());
    }
}

#[test]
fn zoomed_statistics_can_return_to_a_scrollable_scene_navigator() {
    let (mut w, mut s) = statistics_window(800. / 3., 180.);
    w.click(&mut s, PROJECT);
    w.wait(&mut s, 3);
    assert!(w.shows("scenes") && w.shows("files") && !w.shows("diagnostics"));
    let map = w.rect_where("map", |label, _, _| label.starts_with("Map viewport ("));
    let scene = |w: &Window| {
        w.rect_where("active scene", |label, _, _| {
            label.starts_with("Open scene ") && label.contains(", active")
        })
    };
    let before = scene(&w);
    let center = egui::pos2(before.center().x, map.center().y);
    wheel(&mut w, &mut s, center, center.y - before.center().y);
    let after = scene(&w);
    assert!(
        after.top() >= map.top() && after.bottom() <= map.bottom() && after.right() <= map.left(),
        "scene {before:?} to {after:?} dock height {map:?}"
    );
    w.click(&mut s, PROJECT);
    assert!(!w.shows("scenes"));
}

#[test]
fn zoomed_statistics_allow_opening_a_held_script_from_folded_tabs() {
    use egui::{Event, Modifiers, PointerButton};
    let (mut w, mut s) = statistics_window(800. / 3., 180.);
    s.open_project_file("behaviors/guide.pscript");
    let draft = format!("{}\n# held draft\n", s.scripts.active_doc().unwrap().source);
    s.update_active_script_source(draft.clone());
    s.activate_open_tab(0);
    w.wait(&mut s, 2);
    w.click(&mut s, "More actions");
    w.wait(&mut s, 2);
    assert!(w.shows("tabs"));
    w.click(&mut s, "2");
    w.wait(&mut s, 2);
    let script = w.rect_where("held script", |label, _, _| {
        label.contains("(behaviors/guide.pscript)") && label.contains(", Unsaved")
    });
    let pos = script.center();
    let pointer = |pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    w.frame(&mut s, vec![Event::PointerMoved(pos), pointer(true)]);
    w.frame(&mut s, vec![pointer(false)]);
    w.wait(&mut s, 2);
    assert_eq!(s.files.active_tab, 1);
    assert!(w.shows("script"));
    assert_eq!(s.scripts.active_doc().unwrap().source, draft);
}
