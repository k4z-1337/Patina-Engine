//! `egui 0.37` + `AccessKit` UI for the **Patina Studio** `Files` explorer, left activity rail,
//! persistent Document Tab Bar, overflow menu, side-by-side `Map + Script` split, and Missing/Library
//! asset inspector cards (`T-35`, `docs/design/studio-project-files.md`, `docs/studio-design/explorer-*.png`).

use egui::accesskit::Role;
use egui::{
    Align, Color32, CornerRadius, Frame, Id, Key, Layout, Margin, Panel, Pos2, Rect, RichText,
    ScrollArea, Sense, Stroke, StrokeKind, TextEdit, Ui, WidgetInfo, vec2,
};

use crate::project_files::{
    LeftRailMode, OpenTabKind, PendingFileDialog, ProjectItemKind, VisibleTreeRow,
};
use crate::script_workspace::WorkspaceSurface;
use crate::state::{StudioModal, StudioState};
use crate::theme::{
    StudioIcon, draw_studio_icon, paint_focus_ring, paint_studio_icon_in, palette_for, semibold,
};
use crate::ui::StudioUiInteraction;
use crate::viewport_gpu::atlas_uvs;

fn icon_for_item(kind: ProjectItemKind) -> StudioIcon {
    match kind {
        ProjectItemKind::Folder => StudioIcon::Folder,
        ProjectItemKind::MapScene => StudioIcon::Map,
        ProjectItemKind::Script => StudioIcon::Script,
        ProjectItemKind::Sprite => StudioIcon::Image,
        ProjectItemKind::Sound => StudioIcon::Sound,
        ProjectItemKind::Prefab => StudioIcon::Prefab,
        ProjectItemKind::EditableLibrary => StudioIcon::Book,
        ProjectItemKind::InstalledLibrary => StudioIcon::Lock,
    }
}

/// Draws the `52 px` left activity rail (`Map`, `Files`, `Search`, and bottom `Help`) in Simple & Compact modes.
pub fn draw_left_activity_rail(
    root_ui: &mut Ui,
    studio: &mut StudioState,
    ui_state: &StudioUiInteraction,
) {
    let p = palette_for(studio.theme);
    let any_dirty = studio.has_any_unsaved_changes();
    let frame = Frame::NONE
        .fill(p.bg_app)
        .inner_margin(Margin::symmetric(4, 8))
        .stroke(Stroke::new(1.0, p.border_subtle));

    Panel::left("patina_activity_rail")
        .exact_size(54.0)
        .frame(frame)
        .show(root_ui, |ui| {
            ui.vertical_centered(|ui| {
                ui.spacing_mut().item_spacing.y = 6.0;

                // 1. Map button
                let map_active = studio.files.rail_mode == LeftRailMode::MapTools
                    && studio.scripts.surface == WorkspaceSurface::Map;
                if rail_button(
                    ui,
                    studio.theme,
                    ui_state.icon_tex_id,
                    StudioIcon::Map,
                    "Map",
                    "Map tools panel (Tiles, Place, Inspector)",
                    map_active,
                    false,
                ) {
                    studio.files.rail_mode = LeftRailMode::MapTools;
                    studio.scripts.surface = WorkspaceSurface::Map;
                }

                // 2. Files button (with dirty indicator dot when any project file has unsaved changes!)
                let files_active = studio.files.rail_mode == LeftRailMode::Files;
                if rail_button(
                    ui,
                    studio.theme,
                    ui_state.icon_tex_id,
                    StudioIcon::Folder,
                    "Files",
                    if any_dirty {
                        "Project Files explorer (has unsaved changes)"
                    } else {
                        "Project Files explorer"
                    },
                    files_active,
                    any_dirty,
                ) {
                    studio.files.rail_mode = LeftRailMode::Files;
                    studio.files.request_tree_focus = true;
                }

                // 3. Search button (`Ctrl+Shift+F` filter in Files)
                if rail_button(
                    ui,
                    studio.theme,
                    ui_state.icon_tex_id,
                    StudioIcon::Search,
                    "Search",
                    "Filter project files (Ctrl+Shift+F)",
                    false,
                    false,
                ) {
                    studio.files.rail_mode = LeftRailMode::Files;
                    studio.files.request_filter_focus = true;
                }

                // Bottom Help button (`F1`)
                ui.with_layout(Layout::bottom_up(Align::Center), |ui| {
                    if rail_button(
                        ui,
                        studio.theme,
                        ui_state.icon_tex_id,
                        StudioIcon::Help,
                        "Help",
                        "Help & Controls (F1)",
                        false,
                        false,
                    ) {
                        if studio.scripts.surface == WorkspaceSurface::Script {
                            let compact = ui.ctx().content_rect().width() < 1180.0;
                            crate::script_ui::toggle_help(ui.ctx(), studio, compact);
                        } else {
                            studio.open_modal(StudioModal::ControlsHelp);
                        }
                    }
                });
            });
        });
}

#[expect(clippy::too_many_arguments)]
fn rail_button(
    ui: &mut Ui,
    theme: crate::state::StudioTheme,
    icon_tex: Option<egui::TextureId>,
    icon: StudioIcon,
    label: &str,
    a11y_label: &str,
    active: bool,
    dirty_dot: bool,
) -> bool {
    let p = palette_for(theme);
    let (rect, resp) = ui.allocate_exact_size(vec2(44.0, 44.0), Sense::click());
    resp.widget_info(|| WidgetInfo::selected(Role::Tab, true, active, a11y_label));

    let fill = if active {
        p.bg_selected
    } else if resp.hovered() {
        p.bg_hover
    } else {
        Color32::TRANSPARENT
    };
    ui.painter().rect_filled(rect, CornerRadius::same(8), fill);
    if active {
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(8),
            Stroke::new(1.0, p.accent),
            StrokeKind::Inside,
        );
    }

    let fg = if active {
        p.accent_text
    } else if resp.hovered() {
        p.text_primary
    } else {
        p.text_secondary
    };
    let icon_rect = Rect::from_center_size(
        Pos2::new(rect.center().x, rect.min.y + 14.0),
        vec2(18.0, 18.0),
    );
    paint_studio_icon_in(ui, icon_tex, icon_rect, icon, 18.0, fg);

    if dirty_dot {
        ui.painter()
            .circle_filled(Pos2::new(rect.max.x - 9.0, rect.min.y + 8.0), 3.2, p.copper);
    }

    ui.painter().text(
        Pos2::new(rect.center().x, rect.max.y - 9.0),
        egui::Align2::CENTER_CENTER,
        label,
        egui::FontId::proportional(10.5),
        fg,
    );
    paint_focus_ring(ui, &resp, theme);
    resp.on_hover_text(a11y_label).clicked()
}

/// The Rename card's name box.
fn rename_input_id() -> Id {
    Id::unique("patina_files_rename_input")
}

/// The Move card's folder box.
fn move_input_id() -> Id {
    Id::unique("patina_files_move_input")
}

/// Opens a Rename or Move card. Its box starts as a fresh session's first card's does: egui
/// keeps one box state per id, undo history included, so without this Ctrl+Z in it could bring
/// back text typed in an earlier card, for the same or another file or in a project opened
/// before. (Trash cards have no box and are opened directly.)
fn open_file_dialog(ctx: &egui::Context, studio: &mut StudioState, dialog: PendingFileDialog) {
    let input = match dialog {
        PendingFileDialog::Rename { .. } => Some(rename_input_id()),
        PendingFileDialog::Move { .. } => Some(move_input_id()),
        PendingFileDialog::ConfirmTrash { .. } => None,
    };
    if let Some(id) = input {
        ctx.data_mut(|d| d.remove::<egui::text_edit::TextEditState>(id));
    }
    studio.files.pending_file_dialog = Some(dialog);
}

/// Renders the `Files` project tree panel (`Filter`, summary badges, keyboard tree navigation, context menus).
pub fn draw_files_panel_contents(
    ui: &mut Ui,
    ctx: &egui::Context,
    studio: &mut StudioState,
    ui_state: &StudioUiInteraction,
) {
    let p = palette_for(studio.theme);
    let icon_tex = ui_state.icon_tex_id;

    // 1. Header (`Files <Project>` + `+` new script + `↺` undo file action)
    ui.horizontal(|ui| {
        ui.label(semibold("Files", 13.5).color(p.text_primary));
        ui.label(
            RichText::new(&studio.files.project_name)
                .size(12.5)
                .color(p.text_tertiary),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let new_btn = ui.small_button("+ Script");
            new_btn.widget_info(|| {
                WidgetInfo::labeled(Role::Button, true, "Create new Patina Script in project")
            });
            paint_focus_ring(ui, &new_btn, studio.theme);
            if new_btn
                .on_hover_text("Create a new `.pscript` behavior from template")
                .clicked()
            {
                let mut idx = studio.scripts.drafts.documents.len() + 1;
                while studio
                    .files
                    .entries
                    .contains_key(&format!("behaviors/behavior_{idx}.pscript"))
                {
                    idx += 1;
                }
                let rel = format!("behaviors/behavior_{idx}.pscript");
                let _ = studio.create_project_script(&rel);
            }
            if !studio.files.file_undo_stack.is_empty() {
                let undo_f_btn = ui.small_button("↺ Undo");
                undo_f_btn.widget_info(|| {
                    WidgetInfo::labeled(Role::Button, true, "Undo last file explorer action")
                });
                paint_focus_ring(ui, &undo_f_btn, studio.theme);
                if undo_f_btn
                    .on_hover_text("Undo last Create / Rename / Move / Trash action in Files")
                    .clicked()
                {
                    // A refused undo explains itself in the banner and the log.
                    if let Err(error) = studio.undo_file_operation() {
                        studio.log(crate::state::LogLevel::Warn, error.to_string());
                    }
                }
            }
        });
    });

    ui.add_space(4.0);

    // 2. Search / Filter box (`Ctrl+Shift+F`; clearing restores pre-filter expansion & selection!)
    let mut filter_buf = studio.files.filter_query.clone();
    let filter_was_empty = filter_buf.is_empty();
    ui.horizontal(|ui| {
        let f_id = Id::unique("patina_files_filter_input");
        let resp = ui.add(
            TextEdit::singleline(&mut filter_buf)
                .id(f_id)
                .hint_text("Filter files  (Ctrl+Shift+F)")
                .desired_width(if filter_was_empty {
                    ui.available_width()
                } else {
                    (ui.available_width() - 28.0).max(80.0)
                }),
        );
        resp.widget_info(|| WidgetInfo::labeled(Role::Search, true, "Filter project files"));
        if studio.files.request_filter_focus {
            studio.files.request_filter_focus = false;
            resp.request_focus();
        }
        if resp.changed() {
            studio.files.set_filter(filter_buf.clone());
        }
        if !filter_buf.is_empty() && ui.small_button("×").on_hover_text("Clear filter").clicked() {
            studio.files.set_filter(String::new());
        }
    });

    // 3. Build visible rows with live dirty & problem counts!
    let visible_rows = studio.build_project_tree_rows();
    let unsaved_total = visible_rows
        .iter()
        .filter(|r| r.folder_expanded.is_none() && r.is_unsaved)
        .count();
    let problem_total: usize = visible_rows
        .iter()
        .filter(|r| r.folder_expanded.is_none())
        .map(|r| r.error_count + r.warning_count)
        .sum();
    let missing_total = studio
        .files
        .entries
        .values()
        .filter(|e| e.is_missing)
        .count();

    ui.add_space(3.0);
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(format!("Unsaved {unsaved_total}"))
                .size(11.5)
                .color(if unsaved_total > 0 {
                    p.copper_text
                } else {
                    p.text_tertiary
                }),
        );
        ui.label(RichText::new("·").size(11.5).color(p.text_disabled));
        ui.label(
            RichText::new(format!("Problems {problem_total}"))
                .size(11.5)
                .color(if problem_total > 0 {
                    p.error
                } else {
                    p.text_tertiary
                }),
        );
        if missing_total > 0 {
            ui.label(RichText::new("·").size(11.5).color(p.text_disabled));
            ui.label(
                RichText::new(format!("Missing {missing_total}"))
                    .size(11.5)
                    .color(p.error),
            );
        }
    });

    ui.separator();

    // 4. Keyboard-navigable Tree container (`ArrowUp/Down`, `ArrowLeft/Right`, `Home/End`, `Enter`, `Ctrl+Enter`)
    let tree_focus_id = Id::unique("patina_files_tree_keyboard_host");
    // Reserve a focusable interaction stop FIRST and lock arrow keys to tree navigation (`Tab` stays unlocked!).
    let (host_rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 2.0), Sense::hover());
    let host_resp = ui.interact(host_rect, tree_focus_id, Sense::focusable_noninteractive());
    let tree_layer_id = ui.layer_id();
    if studio.files.request_tree_focus {
        studio.files.request_tree_focus = false;
        host_resp.request_focus();
        ctx.request_repaint();
    }
    ctx.memory_mut(|m| {
        m.interested_in_focus(tree_focus_id, tree_layer_id);
        m.set_focus_lock_filter(
            tree_focus_id,
            egui::EventFilter {
                tab: false,
                horizontal_arrows: true,
                vertical_arrows: true,
                escape: false,
            },
        );
    });
    host_resp.widget_info(|| {
        WidgetInfo::labeled(
            Role::Tree,
            true,
            "Project Files tree (Arrow keys to navigate, Enter to open)",
        )
    });

    let filter_has_focus =
        ctx.memory(|m| m.focused() == Some(Id::unique("patina_files_filter_input")));
    let tree_has_focus =
        host_resp.has_focus() || ctx.memory(|m| m.focused() == Some(tree_focus_id));

    let mut pending_open_path: Option<String> = None;
    let mut pending_open_beside: Option<String> = None;
    let mut pending_place_prefab: Option<String> = None;

    if tree_has_focus && !filter_has_focus && studio.modal.is_none() && !studio.command_palette_open
    {
        let (down, up, left, right, home, end_k, enter, ctrl_enter) = ctx.input(|i| {
            (
                i.key_pressed(Key::ArrowDown),
                i.key_pressed(Key::ArrowUp),
                i.key_pressed(Key::ArrowLeft),
                i.key_pressed(Key::ArrowRight),
                i.key_pressed(Key::Home),
                i.key_pressed(Key::End),
                !i.modifiers.command && i.key_pressed(Key::Enter),
                i.modifiers.command && i.key_pressed(Key::Enter),
            )
        });
        if down {
            studio.files.move_selection(&visible_rows, 1);
        } else if up {
            studio.files.move_selection(&visible_rows, -1);
        } else if left {
            studio.files.set_selected_expanded(&visible_rows, false);
        } else if right {
            studio.files.set_selected_expanded(&visible_rows, true);
        } else if home {
            studio.files.jump_selection_endpoint(&visible_rows, false);
        } else if end_k {
            studio.files.jump_selection_endpoint(&visible_rows, true);
        } else if ctrl_enter {
            if let Some(sel_k) = &studio.files.selected_row_key
                && let Some(r) = visible_rows.iter().find(|r| &r.key == sel_k)
                && let Some(ref pref) = r.placeable_prefab
            {
                pending_place_prefab = Some(pref.clone());
            }
        } else if enter
            && let Some(sel_k) = studio.files.selected_row_key.clone()
            && let Some(r) = visible_rows.iter().find(|r| r.key == sel_k)
        {
            if let Some(exp) = r.folder_expanded {
                studio.files.set_selected_expanded(&visible_rows, !exp);
            } else {
                pending_open_path = Some(r.target_path.clone());
            }
        } else if ctx.input(|i| i.key_pressed(Key::F2))
            && let Some(sel_k) = studio.files.selected_row_key.clone()
            && let Some(r) = visible_rows.iter().find(|r| r.key == sel_k)
            && r.folder_expanded.is_none()
            && r.kind != ProjectItemKind::InstalledLibrary
        {
            open_file_dialog(
                ctx,
                studio,
                PendingFileDialog::Rename {
                    old_rel: r.target_path.clone(),
                    new_name: r.label.clone(),
                },
            );
        } else if ctx.input(|i| i.key_pressed(Key::Delete))
            && let Some(sel_k) = studio.files.selected_row_key.clone()
            && let Some(r) = visible_rows.iter().find(|r| r.key == sel_k)
            && r.folder_expanded.is_none()
            && r.kind != ProjectItemKind::InstalledLibrary
        {
            let deps = studio.dependents_of_project_file(&r.target_path);
            studio.files.pending_file_dialog = Some(PendingFileDialog::ConfirmTrash {
                rel_path: r.target_path.clone(),
                dependents: deps,
            });
        }
    }

    // Inline Rename / Move / Trash preflight card when active
    if let Some(dlg) = studio.files.pending_file_dialog.clone() {
        Frame::NONE
            .fill(p.bg_raised)
            .corner_radius(CornerRadius::same(7))
            .stroke(Stroke::new(1.0, p.accent))
            .inner_margin(Margin::symmetric(8, 6))
            .show(ui, |ui| match dlg {
                PendingFileDialog::Rename {
                    old_rel,
                    mut new_name,
                } => {
                    ui.label(semibold("Rename project file", 12.0).color(p.text_primary));
                    let deps = studio.dependents_of_project_file(&old_rel);
                    if !deps.is_empty() {
                        ui.label(
                            RichText::new(format!("Updates {} reference(s)", deps.len()))
                                .size(11.0)
                                .color(p.accent_text),
                        );
                    }
                    let te = ui.add(
                        TextEdit::singleline(&mut new_name)
                            .id(rename_input_id())
                            .desired_width(f32::INFINITY),
                    );
                    if te.changed() {
                        studio.files.pending_file_dialog = Some(PendingFileDialog::Rename {
                            old_rel: old_rel.clone(),
                            new_name: new_name.clone(),
                        });
                    }
                    ui.horizontal(|ui| {
                        let confirm = ui.small_button("Rename").clicked()
                            || (te.has_focus() && ctx.input(|i| i.key_pressed(Key::Enter)));
                        if confirm && studio.rename_project_file(&old_rel, &new_name).is_ok() {
                            studio.files.pending_file_dialog = None;
                        }
                        if ui.small_button("Cancel").clicked() {
                            studio.files.pending_file_dialog = None;
                        }
                    });
                }
                PendingFileDialog::Move {
                    old_rel,
                    mut target_dir,
                } => {
                    ui.label(semibold("Move to folder", 12.0).color(p.text_primary));
                    let te = ui.add(
                        TextEdit::singleline(&mut target_dir)
                            .id(move_input_id())
                            .hint_text("e.g. behaviors/north")
                            .desired_width(f32::INFINITY),
                    );
                    if te.changed() {
                        studio.files.pending_file_dialog = Some(PendingFileDialog::Move {
                            old_rel: old_rel.clone(),
                            target_dir: target_dir.clone(),
                        });
                    }
                    ui.horizontal(|ui| {
                        let confirm = ui.small_button("Move").clicked()
                            || (te.has_focus() && ctx.input(|i| i.key_pressed(Key::Enter)));
                        if confirm && studio.move_project_file(&old_rel, &target_dir).is_ok() {
                            studio.files.pending_file_dialog = None;
                        }
                        if ui.small_button("Cancel").clicked() {
                            studio.files.pending_file_dialog = None;
                        }
                    });
                }
                PendingFileDialog::ConfirmTrash {
                    rel_path,
                    dependents,
                } => {
                    ui.label(
                        semibold(format!("Move `{rel_path}` to Trash?"), 12.0).color(p.warning),
                    );
                    if !dependents.is_empty() {
                        ui.label(
                            RichText::new(format!("Referenced by: {}", dependents.join(", ")))
                                .size(11.0)
                                .color(p.error),
                        );
                    }
                    ui.horizontal(|ui| {
                        if ui
                            .small_button(RichText::new("Move to Trash").color(p.error))
                            .clicked()
                            && studio.trash_project_file(&rel_path).is_ok()
                        {
                            studio.files.pending_file_dialog = None;
                        }
                        if ui.small_button("Cancel").clicked() {
                            studio.files.pending_file_dialog = None;
                        }
                    });
                }
            });
        ui.add_space(4.0);
    }

    ScrollArea::vertical()
        .id_salt("patina_project_files_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            for row in &visible_rows {
                draw_tree_row(
                    ui,
                    ctx,
                    studio,
                    icon_tex,
                    row,
                    tree_focus_id,
                    &mut pending_open_path,
                    &mut pending_open_beside,
                    &mut pending_place_prefab,
                );
            }

            ui.add_space(8.0);
            ui.label(
                RichText::new(
                    "Installed libraries are pinned and read-only. Select a prefab + Ctrl+Enter to place on map.",
                )
                .size(11.0)
                .color(p.text_tertiary),
            );
        });

    if let Some(prefab_id) = pending_place_prefab {
        let ts = studio.doc.tile_size.max(1) as f32;
        let pos = glam::Vec2::new(
            studio.cursor_tile.x as f32 * ts + ts * 0.5,
            studio.cursor_tile.y as f32 * ts + ts * 0.5,
        );
        let _ = studio.place_prefab_at(&prefab_id, pos);
        studio.scripts.surface = WorkspaceSurface::Map;
    }
    if let Some(beside_path) = pending_open_beside {
        studio.open_project_file_beside_map(&beside_path);
    } else if let Some(path) = pending_open_path {
        studio.open_project_file(&path);
    }
}

#[expect(clippy::too_many_arguments)]
fn draw_tree_row(
    ui: &mut Ui,
    ctx: &egui::Context,
    studio: &mut StudioState,
    icon_tex: Option<egui::TextureId>,
    row: &VisibleTreeRow,
    tree_focus_id: Id,
    pending_open: &mut Option<String>,
    pending_open_beside: &mut Option<String>,
    pending_place: &mut Option<String>,
) {
    let p = palette_for(studio.theme);
    let selected = studio.files.selected_row_key.as_deref() == Some(&row.key);

    // Build rich accessible screen-reader description including type, Unsaved, Problems, and Missing!
    let mut a11y_parts = vec![format!("{} ({})", row.label, row.kind.type_label())];
    if row.is_unsaved {
        a11y_parts.push("Unsaved".to_owned());
    }
    if row.error_count + row.warning_count > 0 {
        a11y_parts.push(format!("{} problems", row.error_count + row.warning_count));
    }
    if row.is_missing {
        a11y_parts.push("Missing".to_owned());
    }
    if let Some(ref ver) = row.library_version {
        a11y_parts.push(format!("Pinned v{ver} read-only"));
    }
    let a11y_desc = a11y_parts.join(", ");

    let row_h = 26.0;
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), row_h), Sense::click());
    resp.widget_info(|| WidgetInfo::selected(Role::TreeItem, true, selected, &a11y_desc));

    if selected || resp.hovered() {
        ui.painter().rect_filled(
            rect,
            CornerRadius::same(5),
            if selected { p.bg_selected } else { p.bg_hover },
        );
    }
    if selected {
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(5),
            Stroke::new(1.0, p.accent),
            StrokeKind::Inside,
        );
    }

    let indent = (row.depth as f32) * 14.0 + 6.0;
    let mut x = rect.min.x + indent;
    let cy = rect.center().y;

    if let Some(expanded) = row.folder_expanded {
        let chev = if expanded {
            StudioIcon::Chevron
        } else {
            StudioIcon::ChevronRight
        };
        let c_rect = Rect::from_center_size(Pos2::new(x + 7.0, cy), vec2(13.0, 13.0));
        paint_studio_icon_in(ui, icon_tex, c_rect, chev, 13.0, p.text_tertiary);
        x += 16.0;
    } else {
        x += 6.0;
    }

    let icon_col = if row.is_missing {
        p.error
    } else {
        match row.kind {
            ProjectItemKind::Folder => p.text_secondary,
            ProjectItemKind::MapScene => p.accent_text,
            ProjectItemKind::Script => p.copper_text,
            ProjectItemKind::Sprite => p.info,
            ProjectItemKind::Sound => p.accent_text,
            ProjectItemKind::Prefab => p.success,
            ProjectItemKind::EditableLibrary => p.accent_text,
            ProjectItemKind::InstalledLibrary => p.text_tertiary,
        }
    };
    let ic_rect = Rect::from_center_size(Pos2::new(x + 8.0, cy), vec2(16.0, 16.0));
    paint_studio_icon_in(
        ui,
        icon_tex,
        ic_rect,
        icon_for_item(row.kind),
        16.0,
        icon_col,
    );
    x += 22.0;

    // Right-side textual & visual markers (`Missing`, `N err`, `•` unsaved, version badge, or child count)
    // Drawn BEFORE the row label so `rx` clips long filenames cleanly!
    let mut rx = rect.max.x - 6.0;
    if row.is_missing {
        let tag = "Missing";
        let galley =
            ui.painter()
                .layout_no_wrap(tag.to_owned(), egui::FontId::proportional(10.5), p.error);
        let bw = galley.size().x + 8.0;
        let brect = Rect::from_min_max(Pos2::new(rx - bw, cy - 8.0), Pos2::new(rx, cy + 8.0));
        ui.painter().rect_filled(
            brect,
            CornerRadius::same(4),
            Color32::from_rgba_unmultiplied(p.error.r(), p.error.g(), p.error.b(), 36),
        );
        ui.painter().galley(
            Pos2::new(brect.min.x + 4.0, cy - galley.size().y * 0.5),
            galley,
            p.error,
        );
        rx -= bw + 5.0;
    } else if let Some(ref ver) = row.library_version {
        let tag = format!("v{ver}");
        let galley =
            ui.painter()
                .layout_no_wrap(tag, egui::FontId::monospace(10.5), p.text_tertiary);
        let bw = galley.size().x + 8.0;
        let brect = Rect::from_min_max(Pos2::new(rx - bw, cy - 8.0), Pos2::new(rx, cy + 8.0));
        ui.painter()
            .rect_filled(brect, CornerRadius::same(4), p.bg_raised);
        ui.painter().galley(
            Pos2::new(brect.min.x + 4.0, cy - galley.size().y * 0.5),
            galley,
            p.text_tertiary,
        );
        rx -= bw + 5.0;
    } else if row.kind == ProjectItemKind::EditableLibrary {
        let galley = ui.painter().layout_no_wrap(
            "Project".to_owned(),
            egui::FontId::proportional(10.5),
            p.accent_text,
        );
        let bw = galley.size().x + 8.0;
        let brect = Rect::from_min_max(Pos2::new(rx - bw, cy - 8.0), Pos2::new(rx, cy + 8.0));
        ui.painter()
            .rect_filled(brect, CornerRadius::same(4), p.bg_selected);
        ui.painter().galley(
            Pos2::new(brect.min.x + 4.0, cy - galley.size().y * 0.5),
            galley,
            p.accent_text,
        );
        rx -= bw + 5.0;
    }

    if row.error_count > 0 {
        let tag = format!("! {}", row.error_count);
        let galley = ui
            .painter()
            .layout_no_wrap(tag, egui::FontId::proportional(11.0), p.error);
        let bw = galley.size().x + 6.0;
        ui.painter().galley(
            Pos2::new(rx - bw, cy - galley.size().y * 0.5),
            galley,
            p.error,
        );
        rx -= bw + 4.0;
    } else if row.warning_count > 0 {
        let tag = format!("• {}", row.warning_count);
        let galley = ui
            .painter()
            .layout_no_wrap(tag, egui::FontId::proportional(11.0), p.warning);
        let bw = galley.size().x + 6.0;
        ui.painter().galley(
            Pos2::new(rx - bw, cy - galley.size().y * 0.5),
            galley,
            p.warning,
        );
        rx -= bw + 4.0;
    }

    if row.is_unsaved {
        ui.painter()
            .circle_filled(Pos2::new(rx - 4.0, cy), 3.4, p.copper);
        rx -= 12.0;
    }

    if row.folder_expanded.is_some() {
        ui.painter().text(
            Pos2::new(rx, cy),
            egui::Align2::RIGHT_CENTER,
            row.child_count.to_string(),
            egui::FontId::proportional(11.0),
            p.text_tertiary,
        );
        rx -= 16.0;
    }

    let lbl_col = if row.is_missing {
        p.error
    } else if selected {
        p.text_primary
    } else if row.folder_expanded.is_some() {
        p.text_secondary
    } else {
        p.text_primary
    };
    let label_clip = Rect::from_min_max(
        Pos2::new(x, rect.min.y),
        Pos2::new((rx - 6.0).max(x + 24.0), rect.max.y),
    );
    ui.painter().with_clip_rect(label_clip).text(
        Pos2::new(x, cy),
        egui::Align2::LEFT_CENTER,
        &row.label,
        egui::FontId::proportional(13.0),
        lbl_col,
    );

    if resp.clicked() {
        studio.files.selected_row_key = Some(row.key.clone());
        ctx.memory_mut(|m| m.request_focus(tree_focus_id));
        if let Some(exp) = row.folder_expanded {
            if exp {
                studio.files.expanded_folders.remove(&row.target_path);
            } else {
                studio
                    .files
                    .expanded_folders
                    .insert(row.target_path.clone());
            }
        }
    }
    if resp.double_clicked() && row.folder_expanded.is_none() {
        studio.files.selected_row_key = Some(row.key.clone());
        *pending_open = Some(row.target_path.clone());
    }

    // Context menu exposing keyboard & drag equivalents (`Open`, `Open beside Map`, `Place on map...`)
    resp.context_menu(|ui| {
        if row.folder_expanded.is_none() {
            if ui.button("Open  (Enter)").clicked() {
                *pending_open = Some(row.target_path.clone());
                ui.close();
            }
            if row.kind == ProjectItemKind::Script && ui.button("Open beside Map").clicked() {
                *pending_open_beside = Some(row.target_path.clone());
                ui.close();
            }
            if let Some(ref pref) = row.placeable_prefab
                && ui.button("Place on map...  (Ctrl+Enter)").clicked()
            {
                *pending_place = Some(pref.clone());
                ui.close();
            }
            ui.separator();
            if row.kind != ProjectItemKind::InstalledLibrary {
                if ui.button("Rename…  (F2)").clicked() {
                    open_file_dialog(
                        ctx,
                        studio,
                        PendingFileDialog::Rename {
                            old_rel: row.target_path.clone(),
                            new_name: row.label.clone(),
                        },
                    );
                    ui.close();
                }
                if ui.button("Move to folder…").clicked() {
                    let cur_dir = row
                        .target_path
                        .rsplit_once('/')
                        .map_or("behaviors", |(d, _)| d)
                        .to_owned();
                    open_file_dialog(
                        ctx,
                        studio,
                        PendingFileDialog::Move {
                            old_rel: row.target_path.clone(),
                            target_dir: cur_dir,
                        },
                    );
                    ui.close();
                }
                if ui
                    .button(RichText::new("Move to Trash…  (Delete)").color(p.error))
                    .clicked()
                {
                    let deps = studio.dependents_of_project_file(&row.target_path);
                    studio.files.pending_file_dialog = Some(PendingFileDialog::ConfirmTrash {
                        rel_path: row.target_path.clone(),
                        dependents: deps,
                    });
                    ui.close();
                }
                ui.separator();
            }
            if ui.button("Copy relative path").clicked() {
                ui.ctx().copy_text(row.target_path.clone());
                ui.close();
            }
        }
    });
}

/// Draws the persistent Document Tab Bar (`[ map.scene • × ] [ guide.pscript • × ] ... [ Open files N ]`)
/// right above the central editing canvas!
pub fn draw_document_tab_bar(
    root_ui: &mut Ui,
    studio: &mut StudioState,
    ui_state: &StudioUiInteraction,
    compact_width: bool,
) {
    if studio.pie.is_some() {
        return;
    }
    let p = palette_for(studio.theme);
    let icon_tex = ui_state.icon_tex_id;
    let titles = studio.files.disambiguated_tab_titles();
    let tab_frame = Frame::NONE
        .fill(p.bg_app)
        .inner_margin(Margin::symmetric(8, 3))
        .stroke(Stroke::new(1.0, p.border_subtle));

    let mut activate_idx: Option<usize> = None;
    let mut close_idx: Option<usize> = None;

    Panel::top("patina_document_tabs_bar")
        .exact_size(34.0)
        .frame(tab_frame)
        .show(root_ui, |ui| {
            ui.horizontal_centered(|ui| {
                let max_visible_tabs = if compact_width { 2 } else { 5 };
                for (idx, (tab, title)) in studio
                    .files
                    .open_tabs
                    .iter()
                    .zip(titles.iter())
                    .enumerate()
                    .take(max_visible_tabs)
                {
                    let is_active = studio.files.active_tab == idx;
                    let rel = tab.canonical_path();
                    let dirty = studio.is_project_path_dirty(rel);
                    let (errs, _) = studio.diagnostics_for_project_path(rel);
                    let icon = match tab {
                        OpenTabKind::MapScene { .. } => StudioIcon::Map,
                        OpenTabKind::Script { .. } => StudioIcon::Script,
                        OpenTabKind::AssetPreview { kind, .. } => icon_for_item(*kind),
                    };

                    Frame::NONE
                        .fill(if is_active { p.bg_panel } else { p.bg_raised })
                        .corner_radius(CornerRadius::same(6))
                        .stroke(Stroke::new(
                            1.0,
                            if is_active { p.accent } else { p.border_subtle },
                        ))
                        .inner_margin(Margin::symmetric(8, 3))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 5.0;
                                draw_studio_icon(
                                    ui,
                                    icon_tex,
                                    icon,
                                    14.0,
                                    if is_active {
                                        p.accent_text
                                    } else {
                                        p.text_secondary
                                    },
                                );
                                let a11y_tab = format!(
                                    "{title} ({rel}){}{}",
                                    if dirty { ", Unsaved" } else { "" },
                                    if errs > 0 {
                                        format!(", {errs} errors")
                                    } else {
                                        String::new()
                                    }
                                );
                                let lbl_resp = ui.add(
                                    egui::Label::new(RichText::new(title).size(12.5).color(
                                        if is_active {
                                            p.text_primary
                                        } else {
                                            p.text_secondary
                                        },
                                    ))
                                    .sense(Sense::click()),
                                );
                                lbl_resp.widget_info(|| {
                                    WidgetInfo::selected(Role::Tab, true, is_active, &a11y_tab)
                                });
                                if lbl_resp.on_hover_text(&a11y_tab).clicked() {
                                    activate_idx = Some(idx);
                                }

                                if dirty {
                                    let (dr, _) =
                                        ui.allocate_exact_size(vec2(7.0, 7.0), Sense::hover());
                                    ui.painter().circle_filled(dr.center(), 3.2, p.copper);
                                }
                                if errs > 0 {
                                    ui.label(
                                        RichText::new(format!("!{errs}"))
                                            .size(11.0)
                                            .strong()
                                            .color(p.error),
                                    );
                                }

                                // Allow closing non-primary tabs (always keep at least 1 map tab open)
                                if studio.files.open_tabs.len() > 1 {
                                    let x_btn = ui.add(
                                        egui::Button::new(
                                            RichText::new("×").size(12.0).color(p.text_tertiary),
                                        )
                                        .frame(false),
                                    );
                                    x_btn.widget_info(|| {
                                        WidgetInfo::labeled(
                                            Role::Button,
                                            true,
                                            format!("Close tab {title}"),
                                        )
                                    });
                                    if x_btn.clicked() {
                                        close_idx = Some(idx);
                                    }
                                }
                            });
                        });
                }

                // Right-aligned Split (`Map + Script`) toggle + Overflow `Open files N` menu!
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let open_cnt = studio.files.open_tabs.len();
                    let menu_title = if compact_width {
                        format!("More ({open_cnt})")
                    } else {
                        format!("Open files {open_cnt}")
                    };
                    ui.menu_button(RichText::new(menu_title).size(12.0), |ui| {
                        ui.set_min_width(260.0);
                        for (idx, (tab, title)) in
                            studio.files.open_tabs.iter().zip(titles.iter()).enumerate()
                        {
                            let rel = tab.canonical_path();
                            let dirty = studio.is_project_path_dirty(rel);
                            let entry_txt = if dirty {
                                format!("{title}  —  {rel}  (Unsaved)")
                            } else {
                                format!("{title}  —  {rel}")
                            };
                            if ui
                                .selectable_label(studio.files.active_tab == idx, entry_txt)
                                .clicked()
                            {
                                activate_idx = Some(idx);
                                ui.close();
                            }
                        }
                    });

                    let has_script_open = studio
                        .files
                        .open_tabs
                        .iter()
                        .any(|t| matches!(t, OpenTabKind::Script { .. }));
                    if has_script_open && !compact_width {
                        let split_lbl = if studio.files.split_script_beside_map {
                            "Split: Map + Script (On)"
                        } else {
                            "Split: Map + Script"
                        };
                        let split_btn =
                            ui.selectable_label(studio.files.split_script_beside_map, split_lbl);
                        split_btn.widget_info(|| {
                            WidgetInfo::selected(
                                Role::CheckBox,
                                true,
                                studio.files.split_script_beside_map,
                                "Show Map and Patina Script side by side",
                            )
                        });
                        if split_btn
                            .on_hover_text("Edit Map and `.pscript` side by side")
                            .clicked()
                        {
                            studio.files.split_script_beside_map =
                                !studio.files.split_script_beside_map;
                            if studio.files.split_script_beside_map {
                                studio.scripts.surface = WorkspaceSurface::Map;
                            }
                        }
                    }
                });
            });
        });

    if let Some(idx) = activate_idx {
        studio.activate_open_tab(idx);
    }
    if let Some(idx) = close_idx {
        studio.request_close_tab(idx);
    }
}

/// Renders the side-by-side `.pscript` editor pane on the right half when `split_script_beside_map` is enabled!
pub fn draw_side_by_side_script_pane(
    root_ui: &mut Ui,
    studio: &mut StudioState,
    ui_state: &StudioUiInteraction,
) {
    let p = palette_for(studio.theme);
    let active_script = studio
        .scripts
        .active_script
        .clone()
        .unwrap_or_else(|| "behaviors/guide.pscript".to_owned());
    let short_name = active_script
        .rsplit('/')
        .next()
        .unwrap_or(&active_script)
        .to_owned();
    let err_cnt = studio.scripts.active_doc().map_or(0, |d| d.error_count());

    let pane_frame = Frame::NONE
        .fill(p.bg_panel)
        .inner_margin(Margin::symmetric(12, 8))
        .stroke(Stroke::new(1.0, p.border_subtle));

    Panel::right("patina_side_by_side_script_pane")
        .default_size(520.0)
        .min_size(360.0)
        .max_size(760.0)
        .resizable(true)
        .frame(pane_frame)
        .show(root_ui, |ui| {
            // Compact script header (`guide.pscript` + `[Cards | Text]` + `Open Full` + `Close split`)
            ui.horizontal(|ui| {
                draw_studio_icon(ui, ui_state.icon_tex_id, StudioIcon::Script, 16.0, p.copper);
                ui.label(semibold(&short_name, 14.0).color(p.text_primary));
                if err_cnt > 0 {
                    ui.label(
                        RichText::new(format!("! {err_cnt} error"))
                            .size(12.0)
                            .strong()
                            .color(p.error),
                    );
                }

                ui.separator();
                for (vm, lbl) in [
                    (crate::script_workspace::ScriptViewMode::Cards, "Cards"),
                    (crate::script_workspace::ScriptViewMode::Text, "</> Text"),
                ] {
                    if ui
                        .selectable_label(studio.scripts.view_mode == vm, lbl)
                        .clicked()
                    {
                        studio.scripts.view_mode = vm;
                    }
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .small_button("×")
                        .on_hover_text("Close side-by-side split (keeps tab open)")
                        .clicked()
                    {
                        studio.files.split_script_beside_map = false;
                    }
                    if ui
                        .small_button("Full view")
                        .on_hover_text("Open full Script Workspace")
                        .clicked()
                    {
                        studio.files.split_script_beside_map = false;
                        studio.scripts.surface = WorkspaceSurface::Script;
                    }
                });
            });
            ui.separator();

            // Inline Cards or Text view sharing the exact same `ScriptDocument` buffer & undo!
            if let Some(doc_snap) = studio.scripts.active_doc().cloned() {
                match studio.scripts.view_mode {
                    crate::script_workspace::ScriptViewMode::Cards => {
                        let mut edit_say: Option<(engine_script::Span, String)> = None;
                        let mut jump_span: Option<engine_script::Span> = None;
                        let boxes = crate::script_ui::split_cards_line_boxes_id();
                        crate::script_ui::start_line_boxes_for(ui.ctx(), boxes, &doc_snap);
                        ScrollArea::vertical().show(ui, |ui| {
                            for grp in &doc_snap.cards {
                                Frame::NONE
                                    .fill(p.bg_raised)
                                    .corner_radius(CornerRadius::same(8))
                                    .stroke(Stroke::new(1.0, p.accent))
                                    .inner_margin(Margin::symmetric(10, 8))
                                    .show(ui, |ui| {
                                        ui.label(semibold(&grp.title, 13.0).color(p.accent_text));
                                        for c in &grp.cards {
                                            draw_compact_card_recursive(
                                                ui,
                                                c,
                                                &mut edit_say,
                                                &mut jump_span,
                                            );
                                        }
                                    });
                                ui.add_space(6.0);
                            }
                        });
                        if let Some((sp, txt)) = edit_say {
                            studio.edit_active_script_card_say(sp, &txt);
                            crate::script_ui::script_box_made(
                                ui.ctx(),
                                boxes,
                                studio.scripts.active_doc(),
                            );
                        }
                        if let Some(sp) = jump_span {
                            studio.scripts.reveal_span_in_text_editor(sp);
                        }
                    }
                    crate::script_workspace::ScriptViewMode::Text => {
                        let mut buf = doc_snap.source.clone();
                        let pending_reveal = studio.scripts.reveal_span_in_text.take();
                        ScrollArea::vertical().show(ui, |ui| {
                            let box_id = crate::script_ui::split_script_text_box_id();
                            crate::script_ui::start_script_box_for(ui.ctx(), box_id, &doc_snap);
                            let mut te_out = TextEdit::multiline(&mut buf)
                                .id(box_id)
                                .font(egui::FontId::monospace(13.5))
                                .code_editor()
                                .desired_rows(20)
                                .desired_width(f32::INFINITY)
                                .show(ui);
                            if let Some(span) = pending_reveal {
                                let lo =
                                    crate::script_ui::byte_to_char_index(&buf, span.range().start);
                                let hi = crate::script_ui::byte_to_char_index(
                                    &buf,
                                    span.range().end.max(span.range().start),
                                );
                                let range = egui::text::CCursorRange::two(
                                    egui::text::CCursor::new(lo),
                                    egui::text::CCursor::new(hi),
                                );
                                te_out.state.cursor.set_char_range(Some(range));
                                te_out.state.store(ui.ctx(), te_out.response.id);
                                te_out.response.request_focus();
                                let start_rect = te_out
                                    .galley
                                    .pos_from_cursor(egui::text::CCursor::new(lo))
                                    .translate(te_out.galley_pos.to_vec2());
                                ui.scroll_to_rect(
                                    start_rect.expand2(vec2(0.0, 24.0)),
                                    Some(Align::Center),
                                );
                            }
                            if te_out.response.changed() {
                                studio.update_active_script_source(buf);
                                crate::script_ui::script_box_made(
                                    ui.ctx(),
                                    box_id,
                                    studio.scripts.active_doc(),
                                );
                            }
                            if let Some(diag) = doc_snap.compile.diagnostics.first() {
                                ui.add_space(6.0);
                                ui.colored_label(
                                    crate::script_ui::diagnostic_style(diag.severity, p).1,
                                    format!(
                                        "! {} (line {}): {}",
                                        diag.title, diag.span.line, diag.message
                                    ),
                                );
                                if let Some(ref qf) = diag.quick_fix
                                    && ui.button(&qf.title).clicked()
                                {
                                    studio.apply_selected_script_quick_fix();
                                }
                            }
                        });
                    }
                }
            }
        });
}

fn draw_compact_card_recursive(
    ui: &mut Ui,
    card: &engine_script::ScriptCard,
    edit_say: &mut Option<(engine_script::Span, String)>,
    jump_span: &mut Option<engine_script::Span>,
) {
    match &card.kind {
        engine_script::ScriptCardKind::Say {
            text,
            literal_span: Some(sp),
            ..
        } => {
            let mut buf = text.clone();
            ui.horizontal(|ui| {
                ui.label(RichText::new("Say:").size(12.0).strong());
                let resp = ui.add(TextEdit::singleline(&mut buf).desired_width(f32::INFINITY));
                crate::script_ui::note_line_box(
                    ui.ctx(),
                    crate::script_ui::split_cards_line_boxes_id(),
                    resp.id,
                );
                if resp.changed() {
                    *edit_say = Some((*sp, buf));
                }
            });
        }
        engine_script::ScriptCardKind::If {
            condition,
            then_cards,
            else_cards,
            ..
        } => {
            ui.label(
                RichText::new(format!("if {condition}"))
                    .monospace()
                    .size(12.0),
            );
            for tc in then_cards {
                draw_compact_card_recursive(ui, tc, edit_say, jump_span);
            }
            if !else_cards.is_empty() {
                ui.label(RichText::new("else").monospace().size(12.0));
                for ec in else_cards {
                    draw_compact_card_recursive(ui, ec, edit_say, jump_span);
                }
            }
        }
        engine_script::ScriptCardKind::SourceBacked { summary } => {
            ui.horizontal(|ui| {
                ui.label(RichText::new(summary).monospace().size(12.0));
                if ui.small_button("Edit in Text").clicked() {
                    *jump_span = Some(card.span);
                }
            });
        }
        _ => {}
    }
}

/// Renders the `Save / Discard / Cancel` guard dialog when closing a dirty Document Tab!
pub fn draw_dirty_tab_close_modal(ctx: &egui::Context, studio: &mut StudioState) {
    let Some(tab_idx) = studio.files.pending_close_dirty_tab else {
        return;
    };
    let Some(tab) = studio.files.open_tabs.get(tab_idx).cloned() else {
        studio.files.pending_close_dirty_tab = None;
        return;
    };
    let p = palette_for(studio.theme);
    let path_str = tab.canonical_path().to_owned();

    egui::Window::new("Unsaved Document Changes")
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, vec2(0.0, 0.0))
        .show(ctx, |ui| {
            ui.label(semibold(
                format!("Save changes to `{path_str}` before closing?"),
                14.5,
            ));
            ui.add_space(4.0);
            ui.label(
                RichText::new("Your unsaved draft will be preserved if you click Cancel.")
                    .size(12.5)
                    .color(p.text_secondary),
            );
            ui.add_space(10.0);
            if let Some(error) = &studio.last_error_banner {
                ui.colored_label(p.error, error);
            }
            ui.horizontal(|ui| {
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("Save & Close")
                                .strong()
                                .color(p.text_on_accent),
                        )
                        .fill(p.accent),
                    )
                    .clicked()
                {
                    let _ = studio.confirm_save_and_close_tab(tab_idx);
                }
                if ui
                    .button(RichText::new("Discard Changes").color(p.error))
                    .clicked()
                {
                    studio.force_discard_and_close_tab(tab_idx);
                }
                if ui.button("Cancel").clicked() {
                    studio.files.pending_close_dirty_tab = None;
                }
            });
        });
}

/// Renders the central preview card when an `AssetPreview` tab (`Missing`, `InstalledLibrary`, `Sprite`, `Prefab`, `Sound`) is active!
pub fn draw_asset_preview_tab_canvas(
    root_ui: &mut Ui,
    studio: &mut StudioState,
    atlas_tex_id: egui::TextureId,
    rel_path: &str,
    kind: ProjectItemKind,
    is_missing: bool,
) {
    let p = palette_for(studio.theme);
    egui::CentralPanel::default()
        .frame(Frame::NONE.fill(p.bg_app).inner_margin(Margin::same(24)))
        .show(root_ui, |ui| {
            Frame::NONE
                .fill(p.bg_panel)
                .corner_radius(CornerRadius::same(10))
                .stroke(Stroke::new(
                    1.5,
                    if is_missing { p.error } else { p.border_default },
                ))
                .inner_margin(Margin::same(20))
                .show(ui, |ui| {
                    if is_missing {
                        ui.label(
                            semibold(format!("! Missing Project File: {rel_path}"), 17.0)
                                .color(p.error),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(
                                "This file is referenced by the project, but could not be found on disk. All open maps, script drafts, and undo history remain intact.",
                            )
                            .size(13.5)
                            .color(p.text_secondary),
                        );
                    } else {
                        ui.label(
                            semibold(
                                format!("{}  ·  {}", rel_path, kind.type_label()),
                                17.0,
                            )
                            .color(p.text_primary),
                        );
                        ui.add_space(8.0);
                        if matches!(kind, ProjectItemKind::Sprite | ProjectItemKind::Prefab) {
                            let (r, _) = ui.allocate_exact_size(vec2(64.0, 64.0), Sense::hover());
                            ui.painter().rect_filled(
                                r,
                                CornerRadius::same(8),
                                Color32::from_rgb(164, 214, 104),
                            );
                            let uv = if rel_path.contains("villager") {
                                atlas_uvs::PLAYER_SOUTH
                            } else if rel_path.contains("cottage") {
                                atlas_uvs::COTTAGE
                            } else if rel_path.contains("tree") {
                                atlas_uvs::OAK_TREE
                            } else {
                                atlas_uvs::NPC_GUIDE
                            };
                            ui.painter().image(
                                atlas_tex_id,
                                r.shrink(6.0),
                                Rect::from_min_max(
                                    Pos2::new(uv.min[0], uv.min[1]),
                                    Pos2::new(uv.max[0], uv.max[1]),
                                ),
                                Color32::WHITE,
                            );
                            ui.add_space(6.0);
                        }
                        if kind == ProjectItemKind::InstalledLibrary {
                            ui.label(
                                RichText::new(
                                    "Pinned installed library (read-only). Create an editable project copy to customize its `.pscript` definitions.",
                                )
                                .size(13.0)
                                .color(p.text_secondary),
                            );
                            ui.add_space(8.0);
                            if ui.button("Make an editable copy in Scripts").clicked() {
                                studio.make_editable_library_copy();
                            }
                        }
                    }

                    ui.add_space(12.0);
                    if ui.button("<- Return to Map").clicked() {
                        studio.activate_open_tab(0);
                    }
                });
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A copy of the bundled Meadowbrook starter project.
    fn meadowbrook() -> tempfile::TempDir {
        fn copy(from: &std::path::Path, to: &std::path::Path) {
            std::fs::create_dir_all(to).unwrap();
            for entry in std::fs::read_dir(from).unwrap() {
                let entry = entry.unwrap();
                let target = to.join(entry.file_name());
                if entry.file_type().unwrap().is_dir() {
                    copy(&entry.path(), &target);
                } else {
                    std::fs::copy(entry.path(), target).unwrap();
                }
            }
        }
        let project = tempfile::tempdir().unwrap();
        copy(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tools/distribution/templates/Meadowbrook"),
            project.path(),
        );
        project
    }

    /// Draws the Files panel once, as Studio does each frame while it shows, and returns the
    /// widget holding keyboard focus afterwards.
    fn draw_files(ctx: &egui::Context, studio: &mut StudioState) -> Option<Id> {
        let ui_state = StudioUiInteraction::default();
        let mut out = ctx.run_ui(Default::default(), |ui| {
            let c = ui.ctx().clone();
            draw_files_panel_contents(ui, &c, studio, &ui_state);
        });
        out.textures_delta.clear();
        ctx.memory(|m| m.focused())
    }

    /// Opening a different project leaves the Files filter box without keyboard focus when the
    /// panel next shows, as in a fresh session opening it, even after Find Project File asked
    /// for it in the previous project while the panel was not drawn (Project Files collapsed in
    /// the Advanced layout). It used to take focus there. Within one project, Find Project File
    /// still focuses the filter box the next time the panel draws, and the request is used up.
    #[test]
    fn the_filter_box_takes_no_focus_in_a_project_opened_after_find_project_file() {
        let filter = Id::unique("patina_files_filter_input");
        let (a, b) = (meadowbrook(), meadowbrook());
        let fresh_ctx = egui::Context::default();
        let mut fresh = StudioState::new_with_sample();
        fresh.open_project_directory(b.path()).unwrap();
        let fresh_focus = draw_files(&fresh_ctx, &mut fresh);
        assert_ne!(fresh_focus, Some(filter), "a fresh open");

        let ctx = egui::Context::default();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(a.path()).unwrap();
        studio.execute_command_action(crate::CommandAction::FindProjectFile);
        // The panel does not draw before the next project opens.
        studio.open_project_directory(b.path()).unwrap();
        assert_eq!(
            draw_files(&ctx, &mut studio),
            fresh_focus,
            "as a fresh open"
        );
        assert!(!studio.files.request_filter_focus, "nothing left to use up");

        // Within one project the request focuses the filter box when the panel draws.
        studio.execute_command_action(crate::CommandAction::FindProjectFile);
        assert_eq!(
            draw_files(&ctx, &mut studio),
            Some(filter),
            "within one project"
        );
        assert!(!studio.files.request_filter_focus, "used up");
    }

    /// Opening a different project leaves the Files tree without keyboard focus when the panel
    /// next shows, as in a fresh session opening it, even after Toggle Project Files asked for
    /// it in the previous project while the panel was not drawn (Project Files collapsed in the
    /// Advanced layout). It used to take focus there. Within one project, Toggle Project Files
    /// still focuses the tree the next time the panel draws, and the request is used up.
    #[test]
    fn the_tree_takes_no_focus_in_a_project_opened_after_toggle_project_files() {
        let tree = Id::unique("patina_files_tree_keyboard_host");
        let (a, b) = (meadowbrook(), meadowbrook());
        let fresh_ctx = egui::Context::default();
        let mut fresh = StudioState::new_with_sample();
        fresh.open_project_directory(b.path()).unwrap();
        let fresh_focus = draw_files(&fresh_ctx, &mut fresh);
        assert_ne!(fresh_focus, Some(tree), "a fresh open");

        let ctx = egui::Context::default();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(a.path()).unwrap();
        studio.execute_command_action(crate::CommandAction::ToggleProjectFiles);
        // The panel does not draw before the next project opens.
        studio.open_project_directory(b.path()).unwrap();
        assert_eq!(
            draw_files(&ctx, &mut studio),
            fresh_focus,
            "as a fresh open"
        );
        assert!(!studio.files.request_tree_focus, "nothing left to use up");

        // Within one project the request focuses the tree when the panel draws.
        studio.execute_command_action(crate::CommandAction::ToggleProjectFiles);
        assert_eq!(
            draw_files(&ctx, &mut studio),
            Some(tree),
            "within one project"
        );
        assert!(!studio.files.request_tree_focus, "used up");
    }
}
