use super::tools::button;
use super::*;

pub(super) fn project(
    ui: &mut Ui,
    s: &mut StudioState,
    state: &mut StudioUiInteraction,
    _atlas: egui::TextureId,
) {
    // Below this height one scene, the Files filter, their headers and a few
    // tree rows cannot fit. The navigator would overflow its dock, clipping rows
    // and extending the dock's edge into the status bar.
    const NAVIGATOR_HEIGHT: f32 = 410.;
    if ui.available_height() < NAVIGATOR_HEIGHT {
        // Scroll the entire navigator instead. Bound the two nested scrolling lists.
        ScrollArea::vertical()
            .id_salt("short_project")
            .min_scrolled_height(1.)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_height(NAVIGATOR_HEIGHT);
                project_contents(ui, s, state);
            });
    } else {
        project_contents(ui, s, state);
    }
}

fn project_contents(ui: &mut Ui, s: &mut StudioState, state: &mut StudioUiInteraction) {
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
    // Keep the switcher, file actions, filter, summary and tree rows in reach.
    // Files is the main navigator, so a long scene list scrolls within at most
    // 40% of the column instead of taking all but the Files minimum.
    // Both views keep the same switcher position.
    const BROWSER_HEIGHT: f32 = 200.;
    let below = BROWSER_HEIGHT.max(ui.available_height() * 0.6);
    scenes::draw(ui, s, state, state.compact, below);
    ui.add_space(4.);
    ui.separator();
    let ctx = ui.ctx().clone();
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
            focus_files(&ctx, s, CommandAction::FindProjectFile);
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

pub(super) fn drawer_buttons(ui: &mut Ui, s: &mut StudioState, drawer: bool, wide: bool) {
    if drawer && !s.focus_map_view && s.pie.is_none() {
        for (icon, title, tab) in [
            (Glyph::Warning, "Problems", BottomTab::Problems),
            (Glyph::Console, "Console", BottomTab::Console),
            (Glyph::History, "History", BottomTab::UndoHistory),
        ] {
            let show = s.ui_mode == UiMode::Advanced && s.shown_drawer() == tab;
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
}

pub(super) fn status(root: &mut Ui, s: &mut StudioState, drawer: bool) -> StatusBar {
    let p = palette_for(s.theme);
    let wide = root.available_width() >= 1100.;
    let compact = root.available_width() < 500.;
    Panel::bottom("workspace_status")
        .exact_size(if compact { 19. } else { 36. })
        .frame(Frame::NONE.fill(p.bg_app).inner_margin(if compact {
            Margin::symmetric(4, 0)
        } else {
            Margin::symmetric(12, 2)
        }))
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
                if compact {
                    // The title and action menus still expose Help and drawer commands.
                    // Retain the current dirty, sharing and error indicators.
                    let details = ui.new_child(
                        egui::UiBuilder::new()
                            .max_rect(ui.available_rect_before_wrap())
                            .layout(Layout::right_to_left(Align::Center)),
                    );
                    return StatusBar { identity, details };
                }
                if s.has_autosave_recovery() {
                    ui.label(
                        RichText::new("Recovery copy available")
                            .size(12.5)
                            .color(p.warning),
                    );
                }
                ui.add_space(12.);
                drawer_buttons(ui, s, drawer, wide);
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
        } else if ui.available_width() >= 145.
            && !s.focus_map_view
            && s.pie.is_none()
            && s.scripts.surface == WorkspaceSurface::Map
            && document_space(&s.doc) == Space::TwoD
        {
            let cell = match state.hovered_world_pos {
                Some(pos) => s.world_to_tile(pos),
                None => Some(s.cursor_tile),
            };
            let at = cell.map_or_else(
                || "beyond the grid".to_owned(),
                |cell| format!("x {}   y {}", cell.x, cell.y),
            );
            ui.label(
                RichText::new(at)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::place_browser_tests::Window;

    fn chord(w: &mut Window, s: &mut StudioState, key: egui::Key) {
        use egui::{Event, Modifiers};
        for pressed in [true, false] {
            let modifiers = if pressed {
                Modifiers::COMMAND | Modifiers::SHIFT
            } else {
                Modifiers::NONE
            };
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
    fn many_scenes_leave_files_and_objects_reachable_beside_the_drawer() {
        let project = tempfile::tempdir().unwrap();
        let mut base = StudioState::new_with_sample();
        base.bootstrap_and_open_sample_project(project.path())
            .unwrap();
        for chapter in 1..=16 {
            base.save_scene_to(
                &project
                    .path()
                    .join(format!("scenes/chapter-{chapter:02}.scene.json")),
            )
            .unwrap();
        }
        // A compact and a wide window, each with the minimum tree rows visible.
        for (size, min_rows) in [(vec2(800., 640.), 4), (vec2(1440., 900.), 8)] {
            let mut s = StudioState::new_with_sample();
            s.open_project_directory(project.path()).unwrap();
            assert!(
                s.files
                    .entries
                    .values()
                    .filter(|e| e.kind == crate::ProjectItemKind::MapScene)
                    .count()
                    >= 17
            );
            s.set_workspace(StudioPatch {
                project: Some(true),
                compact_properties: Some(false),
                hierarchy: Some(false),
                drawer: Some(Drawer::Console),
                ..Default::default()
            });
            let mut w = Window::new(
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
                size,
            );
            w.wait(&mut s, 5);
            assert!(w.shows("drawer") && w.shows("scenes") && w.shows("files"));
            let filter = w.rect_where("search", |name, _, _| name == "Filter project files");
            let active = w.rect_where("current map", |name, _, _| {
                name.starts_with("Open scene ") && name.contains(", active")
            });
            let switcher = w.rect_where("objects", |name, _, _| name == "Scene hierarchy");
            assert!(active.bottom() <= switcher.top(), "{active:?} {switcher:?}");
            // Files runs down to the status bar beside the drawer, never above
            // it, so the drawer cannot shorten the tree or clip a row there.
            let tab = w.rect_where("drawer tab", |name, _, _| name == "Undo history");
            let close = w.rect_where("drawer close", |name, _, _| {
                name == "Close bottom panel (F4)"
            });
            assert!(tab.left() >= filter.right(), "{tab:?} {filter:?}");
            assert!(close.right() <= size.x && close.top() <= tab.bottom());
            let floor = size.y - 36.;
            let column = |r: &egui::Rect| r.right() <= tab.left() && r.bottom() <= floor;
            let rows =
                w.rects_where(|name, _, _| name.starts_with("chapter-") && name.contains(" ("));
            let shown = rows
                .iter()
                .filter(|r| column(r) && r.top() >= filter.bottom())
                .count();
            assert!(
                rows.iter().any(|r| column(r) && r.top() >= tab.top()),
                "no Files row beside the drawer: {rows:?}"
            );
            assert!(shown >= min_rows, "only {shown} Files rows fit: {rows:?}");
            // Pointer: switch views and reach the filter.
            w.click(&mut s, "Scene hierarchy");
            assert!(w.shows("hierarchy"));
            w.click(&mut s, "Project files");
            assert!(w.shows("files"));
            w.click(&mut s, "Filter project files");
            assert!(w.focused("patina_files_filter_input"));
            // Keyboard: return to the tree and find files again.
            chord(&mut w, &mut s, egui::Key::E);
            assert!(w.focused("patina_files_tree_keyboard_host"));
            chord(&mut w, &mut s, egui::Key::F);
            assert!(w.focused("patina_files_filter_input"));
            assert!(w.shows("drawer") && w.shows("files"));
        }
    }
}
