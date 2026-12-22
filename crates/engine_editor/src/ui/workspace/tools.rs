//! One action strip. Keep the hit area and accessibility name when text collapses.
use super::*;

pub(super) fn button(
    ui: &mut Ui,
    theme: StudioTheme,
    icon: Glyph,
    visible: &str,
    label: &str,
    active: bool,
) -> egui::Response {
    let p = palette_for(theme);
    let play = matches!(icon, Glyph::Play | Glyph::Stop);
    let font = FontId::proportional(13.5);
    let text_w = if visible.is_empty() {
        0.
    } else {
        ui.painter()
            .layout_no_wrap(visible.to_owned(), font.clone(), p.text_primary)
            .size()
            .x
            + 9.
    };
    let width = 32. + text_w + if play && !visible.is_empty() { 14. } else { 0. };
    let (rect, _) = ui.allocate_exact_size(vec2(width, 31.), Sense::hover());
    let id = if play {
        Id::unique("patina_primary_play_stop_btn")
    } else {
        ui.scope_id().with(label)
    };
    let response = ui.interact(rect, id, Sense::click());
    response.widget_info(|| WidgetInfo::labeled(Role::Button, response.enabled(), label));
    let (ink, bg) = if !response.enabled() {
        (p.text_disabled, Color32::TRANSPARENT)
    } else if play {
        (
            p.text_on_copper,
            if response.hovered() {
                p.copper_text
            } else {
                p.copper
            },
        )
    } else if active {
        (p.accent_text, p.bg_selected)
    } else if response.hovered() {
        (p.text_primary, p.bg_hover)
    } else {
        (
            if visible.is_empty() {
                p.text_secondary
            } else {
                p.text_primary
            },
            Color32::TRANSPARENT,
        )
    };
    let glyph_x = if visible.is_empty() {
        rect.center().x
    } else {
        rect.left() + 16. + if play { 6. } else { 0. }
    };
    let glyph = Pos2::new(glyph_x, rect.center().y);
    let painter = ui.painter();
    painter.rect_filled(rect, 5., bg);
    icons::draw(
        painter,
        Rect::from_center_size(glyph, vec2(18., 18.)),
        icon,
        ink,
    );
    if !visible.is_empty() {
        painter.text(
            glyph + vec2(14., 0.),
            Align2::LEFT_CENTER,
            visible,
            font,
            ink,
        );
    }
    paint_focus_ring(ui, &response, theme);
    response.on_hover_text(label)
}

fn divider(ui: &mut Ui, theme: StudioTheme) {
    let (r, _) = ui.allocate_exact_size(vec2(12., 20.), Sense::hover());
    ui.painter().line_segment(
        [r.center_top(), r.center_bottom()],
        Stroke::new(1., palette_for(theme).border_default),
    );
}

pub(super) fn map_tools(
    ui: &mut Ui,
    s: &mut StudioState,
    state: &mut StudioUiInteraction,
    compact: bool,
) {
    if s.view_3d_active() {
        for (tool, icon) in [
            (StudioTool::Select, Glyph::Select),
            (StudioTool::Move, Glyph::Move),
            (StudioTool::Rotate, Glyph::Rotate),
            (StudioTool::Scale, Glyph::Scale),
        ] {
            let active = s.active_tool == tool;
            let name = if compact && !active { "" } else { tool.label() };
            let label = format!("{} tool ({})", tool.label(), tool.shortcut());
            if button(ui, s.theme, icon, name, &label, active).clicked() {
                s.set_workspace(StudioPatch {
                    tool: Some(tool.into()),
                    view_3d: Some(true),
                    context: Some(SimpleTab::Inspector.into()),
                    properties: Some(true),
                    ..Default::default()
                });
            }
        }
        let frame_name = match s.gizmo_space {
            engine_scene::viewport::studio::GizmoSpace::Local => "Local",
            engine_scene::viewport::studio::GizmoSpace::World => "World",
        };
        if button(
            ui,
            s.theme,
            Glyph::Focus,
            if compact { "" } else { frame_name },
            "Switch 3D gizmo frame Local / World (X)",
            s.gizmo_space == engine_scene::viewport::studio::GizmoSpace::Local,
        )
        .clicked()
        {
            s.execute_command_action(CommandAction::ToggleGizmoSpace);
        }
        let m7_summary = crate::renderer3d_ui::renderer3d_summary_badge(
            &s.renderer_3d(),
            s.renderer_3d_status(),
        );
        let m7_tip = format!("3D Renderer (M7) controls — {m7_summary}");
        if button(
            ui,
            s.theme,
            Glyph::Settings,
            if compact { "" } else { "Render" },
            &m7_tip,
            state.renderer3d_ui.open,
        )
        .clicked()
        {
            state.renderer3d_ui.open = !state.renderer3d_ui.open;
        }
        if engine_scene::viewport::gizmo3d::document_space(&s.doc)
            != engine_scene::document::Space::ThreeD
            && button(
                ui,
                s.theme,
                Glyph::Grid,
                if compact { "" } else { "2D" },
                "Return to 2D map viewport",
                false,
            )
            .clicked()
        {
            s.execute_command_action(CommandAction::ToggleView3d);
        }
        return;
    }

    for (tool, icon) in [
        (StudioTool::Select, Glyph::Select),
        (StudioTool::Move, Glyph::Move),
        (StudioTool::Brush, Glyph::Brush),
        (StudioTool::Eraser, Glyph::Eraser),
        (StudioTool::Fill, Glyph::Fill),
    ] {
        let active = s.active_tool == tool;
        let name = if compact && !active { "" } else { tool.label() };
        let label = format!("{} tool ({})", tool.label(), tool.shortcut());
        if button(ui, s.theme, icon, name, &label, active).clicked() {
            let tab = match tool {
                StudioTool::Brush | StudioTool::Eraser | StudioTool::Fill => SimpleTab::Tiles,
                StudioTool::Move | StudioTool::Rotate | StudioTool::Scale | StudioTool::Select => {
                    SimpleTab::Inspector
                }
            };
            s.set_workspace(StudioPatch {
                tool: Some(tool.into()),
                context: Some(tab.into()),
                properties: Some(true),
                ..Default::default()
            });
        }
    }
}

pub(super) fn reveal(s: &mut StudioState, controls: StudioPatch, dismiss_stats: bool) -> bool {
    let ops = [
        ViewportOp::Studio { controls },
        ViewportOp::SetDiagnostics {
            mode: DiagnosticsMode::Off,
        },
    ];
    let batch = if dismiss_stats { &ops[..] } else { &ops[..1] };
    if let Err(error) = s.apply_viewport(batch, s.view_revision(), false) {
        s.last_error_banner = Some(error.to_string());
        return false;
    }
    true
}

fn document_actions(
    ui: &mut Ui,
    s: &mut StudioState,
    state: &mut StudioUiInteraction,
    surface: &Surface,
    width: f32,
) {
    let theme = s.theme;
    if width >= 800. || surface.tools.is_none() {
        divider(ui, theme);
        if button(ui, theme, Glyph::Save, "", "Save all (Ctrl+Alt+S)", false).clicked() {
            s.execute_command_action(CommandAction::SaveAll);
        }
        let (undos, redos) = s.document_history_counts();
        for (icon, label, action, enabled) in [
            (Glyph::Undo, "Undo (Ctrl+Z)", CommandAction::Undo, undos > 0),
            (
                Glyph::Redo,
                "Redo (Ctrl+Shift+Z)",
                CommandAction::Redo,
                redos > 0,
            ),
        ] {
            if ui
                .add_enabled_ui(enabled, |ui| button(ui, theme, icon, "", label, false))
                .inner
                .clicked()
            {
                s.execute_command_action(action);
            }
        }
        divider(ui, theme);
    }
    if let Some(tools) = surface.tools {
        tools(ui, s, state, width < 1070.);
    }
}

fn inspector_button(ui: &mut Ui, s: &mut StudioState, surface: &Surface, narrow: bool) {
    let current = mode(s);
    let theme = s.theme;
    let inspector_visible = !s.focus_map_view
        && current != DiagnosticsMode::Panel
        && !s.workspace.hide_inspector
        && (!narrow || s.workspace.compact_inspector);
    if s.pie.is_none()
        && surface.context.is_some()
        && button(
            ui,
            theme,
            Glyph::PanelRight,
            "",
            "Show or hide inspector",
            inspector_visible,
        )
        .clicked()
    {
        let controls = StudioPatch {
            focus: Some(false),
            properties: Some(narrow || !inspector_visible),
            compact_properties: narrow.then_some(!inspector_visible),
            ..Default::default()
        };
        reveal(s, controls, current == DiagnosticsMode::Panel);
    }
}

const COMPACT_ACTIONS: f32 = 620.;

pub(super) fn tabs_in_actions(root: &Ui, s: &StudioState) -> bool {
    // At 3× zoom the 34-point tab strip would leave only 22 points of canvas.
    root.available_width() < COMPACT_ACTIONS
        && root.available_height() < 130.
        && !s.focus_map_view
        && s.pie.is_none()
        && s.files.open_tabs.len() > 1
}

pub(super) fn strip(
    root: &mut Ui,
    s: &mut StudioState,
    state: &mut StudioUiInteraction,
    surface: &Surface,
    narrow: bool,
) {
    let p = palette_for(s.theme);
    let width = root.available_width();
    let theme = s.theme;
    let tiny = width < 810.;
    let condensed = width < COMPACT_ACTIONS;
    let folded_tabs = tabs_in_actions(root, s);
    let minimal = width < 310.;
    Panel::top("workspace_actions")
        .exact_size(if condensed { 33. } else { 48. })
        .frame(Frame::NONE.fill(p.bg_panel).inner_margin(if condensed {
            Margin::symmetric(4, 1)
        } else {
            Margin::symmetric(12, 7)
        }))
        .show(root, |ui| {
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = if condensed { 1. } else { 3. };
                if s.pie.is_none() {
                    let script = !surface.project_panel;
                    let project_visible = !script
                        && !s.focus_map_view
                        && !s.workspace.hide_navigation
                        && (!narrow
                            || (!s.workspace.compact_inspector
                                && mode(s) != DiagnosticsMode::Panel));
                    if button(
                        ui,
                        theme,
                        Glyph::PanelLeft,
                        if width >= 1220. { "Project" } else { "" },
                        if script {
                            "Show project files (Ctrl+Shift+E)"
                        } else {
                            "Show or hide project and scenes"
                        },
                        project_visible,
                    )
                    .clicked()
                    {
                        if script {
                            focus_files(ui.ctx(), s, CommandAction::ToggleProjectFiles);
                        } else {
                            let controls = StudioPatch {
                                focus: Some(false),
                                project: Some(!project_visible),
                                compact_properties: narrow.then_some(false),
                                ..Default::default()
                            };
                            reveal(s, controls, narrow && mode(s) == DiagnosticsMode::Panel);
                        }
                    }
                    if condensed {
                        let more = button(ui, theme, Glyph::More, "", "More actions", false);
                        // Open documents uses egui's shared popup slot. Keep the
                        // parent visible while that child list takes the slot.
                        let id = more.id.with("folded_tabs");
                        let mut open = ui.data(|d| d.get_temp::<bool>(id).unwrap_or_default());
                        let tab = s.files.active_tab;
                        let mut popup = egui::Popup::menu(&more);
                        if folded_tabs {
                            if more.clicked() {
                                open = !open;
                            }
                            popup = popup
                                .open_bool(&mut open)
                                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
                        }
                        popup.show(|ui| {
                            ui.set_width(234.);
                            if folded_tabs {
                                state.visible_panels.push("tabs");
                                ui.allocate_ui(vec2(234., 34.), |ui| {
                                    crate::files_ui::draw_document_tab_bar(ui, s, state, true);
                                });
                            }
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing.x = 2.;
                                document_actions(ui, s, state, surface, width);
                            });
                            if width < 500. {
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing.x = 2.;
                                    if minimal {
                                        inspector_button(ui, s, surface, narrow);
                                    }
                                    navigation::drawer_buttons(
                                        ui,
                                        s,
                                        surface.supports_drawer,
                                        false,
                                    );
                                });
                                if s.has_autosave_recovery() {
                                    ui.label(
                                        RichText::new("Recovery copy available").color(p.warning),
                                    );
                                }
                            }
                        });
                        ui.data_mut(|d| {
                            d.insert_temp(id, folded_tabs && open && tab == s.files.active_tab);
                        });
                    } else {
                        document_actions(ui, s, state, surface, width);
                    }
                } else if !minimal {
                    ui.add_space(6.);
                    ui.label(semibold("Playing", 14.).color(p.accent_text));
                    if !narrow {
                        ui.label(
                            RichText::new("WASD to walk    E to interact    Esc to stop")
                                .size(13.)
                                .color(p.text_secondary),
                        );
                    }
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    mcp::draw(ui, s, state);
                    if !condensed {
                        divider(ui, theme);
                    }
                    let current = mode(s);
                    if button(
                        ui,
                        theme,
                        Glyph::Stats,
                        if tiny { "" } else { "Stats" },
                        "Toggle performance panel",
                        current == DiagnosticsMode::Panel,
                    )
                    .clicked()
                    {
                        set_mode(
                            s,
                            if current == DiagnosticsMode::Panel {
                                DiagnosticsMode::Off
                            } else {
                                DiagnosticsMode::Panel
                            },
                        );
                    }
                    if !minimal {
                        inspector_button(ui, s, surface, narrow);
                    }
                    if !condensed {
                        divider(ui, theme);
                    }
                    let playing = s.pie.is_some();
                    let (glyph, label, help) = if playing {
                        (Glyph::Stop, "Stop", "Stop preview (Escape)")
                    } else {
                        (Glyph::Play, "Play", "Play scene (F5)")
                    };
                    let refused = (!playing).then(|| s.no_game_reason()).flatten();
                    let play = ui.add_enabled_ui(refused.is_none(), |ui| {
                        button(
                            ui,
                            theme,
                            glyph,
                            if condensed { "" } else { label },
                            help,
                            playing,
                        )
                    });
                    if play
                        .inner
                        .on_disabled_hover_text(refused.unwrap_or_default())
                        .clicked()
                    {
                        if playing {
                            s.execute_command_action(CommandAction::TogglePlayStop);
                        } else {
                            start_play_saving_focus(ui.ctx(), s, state);
                        }
                    }
                    // Left of Play, in the gap the tools leave, so no other control moves.
                    // Where it does not fit, Help opens the checklist.
                    if ui.available_width() >= crate::ui::first_steps::CHIP_WIDTH + 12. {
                        ui.add_space(6.);
                        crate::ui::first_steps::chip(ui, s);
                    }
                });
            });
        });
}

pub(in crate::ui) fn view_controls(
    ui: &mut Ui,
    s: &mut StudioState,
    state: &mut StudioUiInteraction,
    compact: bool,
) {
    let p = palette_for(s.theme);
    let width = ui.available_width();
    // Preserve the canvas in a short, zoomed window. The title menus and
    // action strip still give access to the same view commands.
    if ui.available_height() < 100. || width < 100. {
        if mode(s) == DiagnosticsMode::Summary {
            state.visible_panels.push("diagnostics");
            diagnostics::summary(ui, s.current_stats());
        }
        return;
    }
    let mut inline_summary = false;
    Panel::top("viewport_tools")
        .exact_size(39.)
        .frame(
            Frame::NONE
                .fill(p.bg_app)
                .inner_margin(Margin::symmetric(8, 3)),
        )
        .show(ui, |ui| {
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = 2.;
                if width > 310. && s.pie.is_none() {
                    if button(
                        ui,
                        s.theme,
                        Glyph::Grid,
                        if width >= 630. { "Grid" } else { "" },
                        if s.view_3d_active() {
                            "Ground grid (H)"
                        } else {
                            "Tile grid (H)"
                        },
                        s.camera().show_grid,
                    )
                    .clicked()
                    {
                        s.execute_command_action(CommandAction::ToggleGrid);
                    }
                    if width >= 475. {
                        let snap = ui.selectable_label(s.snap_to_grid, "Snap");
                        if snap.on_hover_text("Snap to grid (Alt+S)").clicked() {
                            s.execute_command_action(CommandAction::ToggleSnapToGrid);
                        }
                    }
                }
                let space = document_space(&s.doc);
                let projection = match s.camera().projection {
                    _ if space == Space::ThreeD => "3D view",
                    GridProjection::Orthogonal => "Top down",
                    GridProjection::Isometric2to1 => "Isometric",
                };
                if width >= 620. {
                    let (bounds, _) = ui.allocate_exact_size(vec2(18., 18.), Sense::hover());
                    icons::draw(ui.painter(), bounds, Glyph::Settings, p.text_secondary);
                }
                ui.menu_button(
                    if compact || width < 520. {
                        "More"
                    } else {
                        projection
                    },
                    |ui| {
                        ui.set_min_width(220.);
                        draw_projection_menu(ui, s);
                        ui.separator();
                        if space == Space::TwoD {
                            if ui
                                .selectable_label(s.view_3d_active(), "3D gizmo viewport")
                                .clicked()
                            {
                                s.execute_command_action(CommandAction::ToggleView3d);
                                ui.close();
                            }
                            ui.separator();
                        }
                        for (label, active, action) in [
                            (
                                if space == Space::ThreeD {
                                    "Ground grid"
                                } else {
                                    "Tile grid"
                                },
                                s.camera().show_grid,
                                CommandAction::ToggleGrid,
                            ),
                            (
                                "Snap to grid",
                                s.snap_to_grid,
                                CommandAction::ToggleSnapToGrid,
                            ),
                            (
                                "Collision",
                                s.camera().show_collision,
                                CommandAction::ToggleCollisionOverlay,
                            ),
                            (
                                "Entity bounds",
                                s.camera().show_bounds,
                                CommandAction::ToggleBounds,
                            ),
                            (
                                "Camera frame",
                                s.camera().show_camera_frame,
                                CommandAction::ToggleCameraFrame,
                            ),
                        ] {
                            if action.needs_2d_map() && space == Space::ThreeD {
                                continue;
                            }
                            if ui.selectable_label(active, label).clicked() {
                                s.execute_command_action(action);
                            }
                        }
                        ui.separator();
                        for (label, m) in [
                            ("Show frame rate", DiagnosticsMode::Summary),
                            ("Full statistics", DiagnosticsMode::Panel),
                            ("Hide statistics", DiagnosticsMode::Off),
                        ] {
                            if ui.selectable_label(mode(s) == m, label).clicked() {
                                set_mode(s, m);
                                ui.close();
                            }
                        }
                    },
                );
                // Keep four 32pt controls, a zoom percentage and gaps at the end.
                // The summary's wrapping layout can use all the remaining space.
                let spare = ui.available_width() - 202.;
                if mode(s) == DiagnosticsMode::Summary && spare >= 392. {
                    state.visible_panels.push("diagnostics");
                    inline_summary = true;
                    ui.allocate_ui_with_layout(
                        vec2(spare, 31.),
                        Layout::left_to_right(Align::Center),
                        |ui| {
                            ui.spacing_mut().interact_size.y = 20.;
                            diagnostics::summary(ui, s.current_stats());
                        },
                    );
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if button(
                        ui,
                        s.theme,
                        Glyph::Focus,
                        "",
                        "Focus viewport (F11)",
                        s.focus_map_view,
                    )
                    .clicked()
                    {
                        s.execute_command_action(CommandAction::ToggleFocusView);
                    }
                    if width > 220.
                        && button(ui, s.theme, Glyph::Fit, "", "Fit map in view (Home)", false)
                            .clicked()
                    {
                        s.execute_command_action(CommandAction::ResetCameraView);
                    }
                    if width > 290. {
                        if button(ui, s.theme, Glyph::ZoomIn, "", "Zoom in", false).clicked() {
                            s.step_zoom(1);
                        }
                        ui.label(
                            RichText::new(if s.view_3d_active() {
                                format!("{:.1} m", s.rig_3d().distance_m)
                            } else {
                                format!("{:.0}%", s.camera().scale() * 100.)
                            })
                            .monospace()
                            .size(12.5)
                            .color(p.text_secondary),
                        );
                        if button(ui, s.theme, Glyph::ZoomOut, "", "Zoom out", false).clicked() {
                            s.step_zoom(-1);
                        }
                    }
                });
            });
        });
    if mode(s) == DiagnosticsMode::Summary && !inline_summary {
        state.visible_panels.push("diagnostics");
        Panel::top("viewport_cadence")
            .frame(Frame::NONE.fill(p.bg_app).inner_margin(7))
            .show(ui, |ui| diagnostics::summary(ui, s.current_stats()));
    }
}

#[cfg(test)]
mod responsive_toolbar {
    use super::*;
    use crate::ui::place_browser_tests::Window;

    fn bounds(window: &Window, text: &str) -> Rect {
        window.rect_where(text, |label, value, _| label == text || value == Some(text))
    }

    #[test]
    fn compact_inspector_survives_stats_and_script_files_still_opens() {
        let mut s = StudioState::new_with_sample();
        s.files.project_name = "Studio project with a very long title".repeat(6);
        s.open_project_file("behaviors/guide.pscript");
        s.activate_open_tab(0);
        let project = "Show or hide project and scenes";
        let inspector = "Show or hide inspector";
        let stats = "Toggle performance panel";
        for width in [800., 810., 1024., 1070., 1220.] {
            let mut window = Window::new(
                |ui, _, s, state| {
                    crate::ui::draw_studio_ui(
                        ui,
                        s,
                        state,
                        egui::TextureId::default(),
                        egui::TextureId::default(),
                        0.,
                    );
                },
                vec2(width, 540.),
            );
            window.wait(&mut s, 2);
            let mut previous = 0.;
            for label in [
                project,
                "Save all (Ctrl+Alt+S)",
                "Select tool (V)",
                "Fill tool (G)",
                "Play scene (F5)",
                inspector,
                stats,
                "MCP off",
            ] {
                let r = bounds(&window, label);
                assert!(
                    r.left() >= previous && r.right() <= width,
                    "{label} at {width}: {r:?} after {previous}"
                );
                previous = r.right();
            }
            let actions = bounds(&window, project);
            let minimize = bounds(&window, "Minimize");
            let title = window.rect_where("project title", |label, value, _| {
                label.starts_with(&s.files.project_name)
                    || value.is_some_and(|v| v.starts_with(&s.files.project_name))
            });
            assert!(title.right() <= minimize.left() && minimize.bottom() <= actions.top());
            assert!(actions.bottom() <= bounds(&window, "Close tab guide.pscript").top());
            if width == 800. {
                window.click(&mut s, inspector);
                bounds(&window, "Inspect");
                window.click(&mut s, stats);
                bounds(&window, "Close statistics");
                window.click(&mut s, inspector);
                bounds(&window, "Inspect");
                window.click(&mut s, project);
                bounds(&window, "Open project chooser");
                s.activate_open_tab(1);
                window.wait(&mut s, 2);
                window.click(&mut s, "Show project files (Ctrl+Shift+E)");
                assert_eq!(s.files.rail_mode, crate::project_files::LeftRailMode::Files);
                assert_eq!(s.scripts.surface, WorkspaceSurface::Script);
                s.activate_open_tab(0);
            }
        }
    }

    #[test]
    fn frame_summary_stays_clear_of_zoom_and_focus() {
        use engine_debug::studio_stats::{Adapter, Frames, Resolution, Snapshot};
        let mut s = StudioState::new_with_sample();
        s.set_diagnostics(DiagnosticsMode::Summary).unwrap();
        s.publish_display(
            Snapshot {
                version: 1,
                frame_id: 5,
                captured_unix_ms: 0,
                scene: s.doc.name.clone(),
                playing: false,
                adapter: Adapter {
                    name: "Fixture".into(),
                    driver: None,
                    driver_info: None,
                    backend: "Fixture".into(),
                },
                resolution: Resolution {
                    window_px: [1280, 720],
                    viewport_px: None,
                },
                frame: Frames {
                    samples: 4,
                    fps: Some(120.),
                    last_ms: Some(1012.5),
                    p95_ms: Some(1012.5),
                    ..Default::default()
                },
                cpu: Default::default(),
                gpu: Default::default(),
                memory: Default::default(),
                render: Default::default(),
                world: Default::default(),
                network: Default::default(),
            },
            &StudioUiInteraction::new(),
        );
        for width in [700., 980.] {
            let mut viewport = Window::new(
                |ui, ctx, s, state| {
                    if ctx.cumulative_pass_nr() == 0 {
                        apply_studio_theme(ctx, s.theme);
                    }
                    view_controls(ui, s, state, false);
                },
                vec2(width, 240.),
            );
            viewport.wait(&mut s, 2);
            let time = bounds(&viewport, "p95 1012.50 ms");
            let zoom = bounds(&viewport, "Zoom out");
            let focus = bounds(&viewport, "Focus viewport (F11)");
            assert!(
                time.top() >= zoom.bottom() || time.right() <= zoom.left(),
                "{width}: {time:?} {zoom:?}"
            );
            assert!(zoom.right() <= focus.left() && focus.right() <= width);
        }
    }
}
