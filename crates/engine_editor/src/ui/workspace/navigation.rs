use super::tools::button;
use super::*;

pub(super) fn project(
    ui: &mut Ui,
    s: &mut StudioState,
    state: &mut StudioUiInteraction,
    _atlas: egui::TextureId,
) {
    let p = palette_for(s.theme);
    // Scenes stay in view during file searches, focus navigation and hierarchy changes.
    ui.horizontal(|ui| {
        let (icon, _) = ui.allocate_exact_size(vec2(18., 18.), Sense::hover());
        icons::draw(ui.painter(), icon, Glyph::Project, p.text_secondary);
        let name = if s.files.project_root.is_some() {
            s.files.project_name.as_str()
        } else {
            "Current session"
        };
        let space = (ui.available_width() - 40.).max(45.);
        ui.allocate_ui_with_layout(
            vec2(space, 26.),
            Layout::left_to_right(Align::Center),
            |ui| {
                ui.add(egui::Label::new(semibold(name, 14.).color(p.text_primary)).truncate())
                    .on_hover_text(name);
            },
        );
        if button(ui, s.theme, Glyph::More, "", "Open project chooser", false).clicked() {
            s.execute_command_action(CommandAction::OpenStartScreen);
        }
    });
    ui.separator();
    scenes::draw(ui, s, state, state.compact);
    ui.add_space(4.);
    ui.separator();
    let ctx = ui.ctx().clone();
    if s.files.request_filter_focus || s.files.request_tree_focus {
        s.workspace.hierarchy = false;
    }
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 2.;
        if button(
            ui,
            s.theme,
            Glyph::Files,
            "Files",
            "Project files",
            !s.workspace.hierarchy,
        )
        .clicked()
        {
            s.set_workspace(StudioPatch {
                hierarchy: Some(false),
                ..Default::default()
            });
        }
        if button(
            ui,
            s.theme,
            Glyph::Layers,
            "Objects",
            "Scene hierarchy",
            s.workspace.hierarchy,
        )
        .clicked()
        {
            s.set_workspace(StudioPatch {
                hierarchy: Some(true),
                ..Default::default()
            });
        }
        if ui.available_width() > 35.
            && button(ui, s.theme, Glyph::Search, "", "Search files", false).clicked()
        {
            s.execute_command_action(CommandAction::FindProjectFile);
            s.set_workspace(StudioPatch {
                hierarchy: Some(false),
                ..Default::default()
            });
        }
    });
    ui.add_space(3.);
    if s.workspace.hierarchy {
        state.visible_panels.push("hierarchy");
        ScrollArea::vertical()
            .id_salt("scene_objects")
            .auto_shrink([false, false])
            .show(ui, |ui| draw_entity_hierarchy(ui, s));
    } else {
        state.visible_panels.push("files");
        crate::files_ui::draw_files_panel_contents(ui, &ctx, s, state);
    }
}

pub(in crate::ui) fn identity(ui: &mut Ui, s: &StudioState) {
    let p = palette_for(s.theme);
    let dirty = s.has_any_unsaved_changes();
    let ink = if dirty {
        p.copper_text
    } else {
        p.text_secondary
    };
    let (mark, _) = ui.allocate_exact_size(vec2(10., 14.), Sense::hover());
    if dirty {
        ui.painter().circle_filled(mark.center(), 3.5, ink);
    } else {
        ui.painter()
            .circle_stroke(mark.center(), 3.5, Stroke::new(1., ink));
    }
    ui.label(
        RichText::new(if dirty { "Unsaved" } else { "Saved" })
            .size(12.5)
            .color(ink),
    );
    if let Some(shared) = s.sharing_status() {
        ui.label(RichText::new("Shared").size(12.5).color(p.accent_text))
            .on_hover_text(shared.map);
    }
}

pub(super) fn status(root: &mut Ui, s: &mut StudioState, drawer: bool) -> StatusBar {
    let p = palette_for(s.theme);
    let wide = root.available_width() >= 1100.;
    Panel::bottom("workspace_status")
        .exact_size(36.)
        .frame(
            Frame::NONE
                .fill(p.bg_app)
                .inner_margin(Margin::symmetric(12, 2)),
        )
        .show(root, |ui| {
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = 5.;
                // A stable width keeps the drawer buttons fixed when the scene changes.
                let width = if s.sharing_status().is_some() {
                    132.
                } else {
                    74.
                };
                let (slot, _) =
                    ui.allocate_exact_size(vec2(width, ui.available_height()), Sense::hover());
                let identity =
                    ui.new_child(egui::UiBuilder::new().max_rect(slot).layout(*ui.layout()));
                if s.has_autosave_recovery() {
                    ui.label(
                        RichText::new("Recovery copy available")
                            .size(12.5)
                            .color(p.warning),
                    );
                }
                ui.add_space(12.);
                if drawer && !s.focus_map_view && s.pie.is_none() {
                    for (icon, title, tab) in [
                        (Glyph::Warning, "Problems", BottomTab::Problems),
                        (Glyph::Console, "Console", BottomTab::Console),
                        (Glyph::History, "History", BottomTab::UndoHistory),
                    ] {
                        let show = s.ui_mode == UiMode::Advanced && s.bottom_tab == tab;
                        let caption = if tab == BottomTab::Problems {
                            format!("Problems  {}", s.problems.len())
                        } else if wide {
                            title.to_owned()
                        } else {
                            String::new()
                        };
                        if button(ui, s.theme, icon, &caption, title, show).clicked() {
                            s.set_workspace(StudioPatch {
                                drawer: Some(if show { Drawer::Closed } else { tab.into() }),
                                ..Default::default()
                            });
                        }
                    }
                }
                let details = ui
                    .with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if button(
                            ui,
                            s.theme,
                            Glyph::Help,
                            "",
                            "Keyboard and controls (F1)",
                            false,
                        )
                        .clicked()
                        {
                            s.execute_command_action(CommandAction::ShowControlsHelp);
                        }
                        ui.new_child(
                            egui::UiBuilder::new()
                                .max_rect(ui.available_rect_before_wrap())
                                .layout(*ui.layout()),
                        )
                    })
                    .inner;
                StatusBar { identity, details }
            })
            .inner
        })
        .inner
}

/// Reserve layout before the canvas, then read the committed document and cursor
/// after all gestures. A click can paint and finish its stroke in a single frame.
pub(in crate::ui) struct StatusBar {
    identity: Ui,
    details: Ui,
}

impl StatusBar {
    pub(in crate::ui) fn finish(mut self, s: &StudioState, state: &StudioUiInteraction) {
        identity(&mut self.identity, s);
        let ui = &mut self.details;
        let p = palette_for(s.theme);
        if let Some(error) = &s.last_error_banner {
            ui.add(egui::Label::new(RichText::new(error).color(p.error).size(12.5)).truncate())
                .on_hover_text(error);
        } else if !s.focus_map_view && s.pie.is_none() && s.scripts.surface == WorkspaceSurface::Map
        {
            let cell = state
                .hovered_world_pos
                .map(|pos| s.world_to_tile(pos))
                .unwrap_or(s.cursor_tile);
            ui.label(
                RichText::new(format!("x {}   y {}", cell.x, cell.y))
                    .monospace()
                    .size(12.)
                    .color(p.text_secondary),
            );
            ui.separator();
            ui.add(
                egui::Label::new(
                    RichText::new(&s.active_layer)
                        .size(12.5)
                        .color(p.text_secondary),
                )
                .truncate(),
            );
        }
    }
}
