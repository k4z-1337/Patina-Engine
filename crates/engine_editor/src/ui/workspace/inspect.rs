use super::tools::button;
use super::*;

pub(super) fn metrics(
    ui: &mut Ui,
    s: &mut StudioState,
    _state: &mut StudioUiInteraction,
    _atlas: egui::TextureId,
) {
    let theme = s.theme;
    let p = palette_for(theme);
    let compact = ui.available_width() < 270. || ui.available_height() < 140.;
    let mut requested = None;
    let mut controls = |ui: &mut Ui| {
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if button(ui, theme, Glyph::Close, "", "Close statistics", false).clicked() {
                requested = Some(DiagnosticsMode::Off);
            }
            let summary = if compact {
                button(ui, theme, Glyph::Stats, "", "Show summary", false)
            } else {
                let summary = ui.add(egui::Button::new("Show summary").min_size(vec2(0., 28.)));
                paint_focus_ring(ui, &summary, theme);
                summary.on_hover_text("FPS, last frame time and p95")
            };
            if summary.clicked() {
                requested = Some(DiagnosticsMode::Summary);
            }
        });
    };
    if !compact {
        ui.horizontal(|ui| {
            ui.label(semibold("Performance", 16.).color(p.text_primary));
            controls(ui);
        });
        ui.separator();
    }
    diagnostics::panel(
        ui,
        s.current_stats(),
        s.undo.origin(),
        s.files.project_root.as_deref(),
        compact,
        controls,
    );
    if let Some(mode) = requested {
        set_mode(s, mode);
    }
}

pub(super) fn context(
    ui: &mut Ui,
    s: &mut StudioState,
    state: &mut StudioUiInteraction,
    atlas: egui::TextureId,
) {
    let compact = ui.available_width() < 292.;
    let space = document_space(&s.doc);
    let shown = s.shown_context();
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 1.;
        for (tab, icon, label) in [
            (SimpleTab::Tiles, Glyph::Grid, "Tiles"),
            (SimpleTab::Place, Glyph::Plus, "Place"),
            (SimpleTab::Inspector, Glyph::Inspect, "Inspect"),
        ] {
            if tab == SimpleTab::Tiles && space == Space::ThreeD {
                continue;
            }
            if button(ui, s.theme, icon, label, label, shown == tab).clicked() {
                s.set_workspace(StudioPatch {
                    context: Some(tab.into()),
                    ..Default::default()
                });
            }
        }
    });
    ui.separator();
    let (id, show_layers) = match shown {
        SimpleTab::Tiles => ("tiles", true),
        SimpleTab::Place => ("place", space == Space::TwoD),
        SimpleTab::Inspector => ("inspector", false),
    };
    state.visible_panels.push(id);
    ScrollArea::vertical()
        .id_salt((id, s.undo.origin()))
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            match shown {
                SimpleTab::Tiles => draw_tiles_tab_content(ui, s, state, atlas, compact),
                SimpleTab::Place => draw_prefab_browser(ui, s, state, atlas),
                SimpleTab::Inspector => draw_inspector_panel(ui, s, state, atlas),
            }
            if show_layers {
                state.visible_panels.push("layers");
                ui.add_space(6.);
                ui.separator();
                draw_contextual_layers_panel(ui, s);
            }
        });
}

pub(super) fn drawer(
    ui: &mut Ui,
    s: &mut StudioState,
    state: &mut StudioUiInteraction,
    atlas: egui::TextureId,
) {
    // Place Close first so it stays in reach when the tabs overflow a narrow
    // drawer beside the Project dock. The tabs scroll in the remaining width.
    ui.horizontal(|ui| {
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if button(
                ui,
                s.theme,
                Glyph::Close,
                "",
                "Close bottom panel (F4)",
                false,
            )
            .clicked()
            {
                s.execute_command_action(CommandAction::ToggleUiMode);
            }
            ScrollArea::horizontal()
                .id_salt("drawer_tabs")
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                        drawer_tabs(ui, s)
                    })
                });
        });
    });
    ui.separator();
    let shown = s.shown_drawer();
    state.visible_panels.push(match shown {
        BottomTab::TilePalette => "tile_palette",
        BottomTab::Problems => "problems",
        BottomTab::UndoHistory => "undo_history",
        BottomTab::Console => "console",
        BottomTab::Comments => "comments",
    });
    ScrollArea::vertical()
        .id_salt("workspace_output")
        .auto_shrink([false, false])
        .show(ui, |ui| match shown {
            BottomTab::TilePalette => draw_tile_palette_horizontal(ui, s, atlas),
            BottomTab::Problems => draw_problems_panel(ui, s),
            BottomTab::UndoHistory => draw_undo_history_panel(ui, s),
            BottomTab::Console => draw_console_panel(ui, s),
            BottomTab::Comments => state.comments.draw(ui, s),
        });
}

fn drawer_tabs(ui: &mut Ui, s: &mut StudioState) {
    let comments_only = s.pie.is_some() || !surfaces::active(s).supports_drawer;
    for (tab, label) in [
        (BottomTab::Problems, "Problems"),
        (BottomTab::Console, "Console"),
        (BottomTab::UndoHistory, "Undo history"),
        (BottomTab::Comments, "Comments"),
        (BottomTab::TilePalette, "Tile palette"),
    ] {
        if comments_only && tab != BottomTab::Comments
            || tab == BottomTab::TilePalette && document_space(&s.doc) == Space::ThreeD
        {
            continue;
        }
        if ui
            .selectable_label(s.shown_drawer() == tab, label)
            .clicked()
        {
            if tab == BottomTab::Comments {
                crate::comments::open_dock(s);
            } else {
                s.set_workspace(StudioPatch {
                    drawer: Some(tab.into()),
                    ..Default::default()
                });
            }
        }
    }
}
