//! `egui 0.37` + `AccessKit` UI for the **Patina Studio** `Files` explorer, left activity rail,
//! persistent Document Tab Bar, overflow menu, side-by-side `Map + Script` split, and Missing/Library
//! asset inspector cards (`T-35`, `docs/design/studio-project-files.md`, `docs/studio-design/explorer-*.png`).

use egui::accesskit::Role;
use egui::{
    Align, Color32, CornerRadius, Frame, Id, Key, Layout, Margin, Panel, Pos2, Rect, RichText,
    ScrollArea, Sense, Stroke, StrokeKind, TextEdit, Ui, WidgetInfo, vec2,
};

use engine_scene::document::Space;
use engine_scene::viewport::studio::{FileFocus, StudioPatch};

use crate::project_files::{
    BehaviorPlace, OpenTabKind, PendingFileDialog, ProjectItemKind, VisibleTreeRow,
};
use crate::script_workspace::BehaviorTemplateKind;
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
        ProjectItemKind::Prefab | ProjectItemKind::Model3d => StudioIcon::Prefab,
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
                let focus = studio.controls().files_focus;
                let map_active =
                    focus == FileFocus::None && studio.scripts.surface == WorkspaceSurface::Map;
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
                    if matches!(
                        studio.files.open_tabs.get(studio.files.active_tab),
                        Some(OpenTabKind::MapScene { .. })
                    ) && studio.scripts.surface == WorkspaceSurface::Map
                    {
                        studio.set_workspace(StudioPatch {
                            files_focus: Some(FileFocus::None),
                            focus: Some(false),
                            ..Default::default()
                        });
                    } else {
                        studio.last_error_banner =
                            Some("Select the map tab to show Map tools.".into());
                    }
                }

                // 2. Files button (with dirty indicator dot when any project file has unsaved changes!)
                let files_active = focus == FileFocus::Tree;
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
                    crate::ui::focus_files(
                        ui.ctx(),
                        studio,
                        crate::CommandAction::ToggleProjectFiles,
                    );
                }

                // 3. Search button (`Ctrl+Shift+F` filter in Files)
                if rail_button(
                    ui,
                    studio.theme,
                    ui_state.icon_tex_id,
                    StudioIcon::Search,
                    "Search",
                    "Filter project files (Ctrl+Shift+F)",
                    focus == FileFocus::Search,
                    false,
                ) {
                    crate::ui::focus_files(ui.ctx(), studio, crate::CommandAction::FindProjectFile);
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

/// The new behavior card's name box.
fn new_behavior_input_id() -> Id {
    Id::unique("patina_files_new_behavior_input")
}

/// The new prefab card's name box.
fn new_prefab_input_id() -> Id {
    Id::unique("patina_files_new_prefab_input")
}

/// The new behavior card's library name box.
fn library_input_id() -> Id {
    Id::unique("patina_files_new_library_input")
}

/// The new behavior card, starting from the Talking character template.
fn new_behavior(place: BehaviorPlace) -> FileIntent {
    FileIntent::Dialog(PendingFileDialog::NewBehavior {
        name: String::new(),
        template: BehaviorTemplateKind::TalkingCharacter.slug().to_owned(),
        place,
    })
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
        PendingFileDialog::NewBehavior { .. } => {
            ctx.data_mut(|d| d.remove::<egui::text_edit::TextEditState>(library_input_id()));
            // The first thing to do is name it.
            ctx.memory_mut(|m| m.request_focus(new_behavior_input_id()));
            Some(new_behavior_input_id())
        }
        PendingFileDialog::NewPrefab { .. } => {
            ctx.memory_mut(|m| m.request_focus(new_prefab_input_id()));
            Some(new_prefab_input_id())
        }
    };
    if let Some(id) = input {
        ctx.data_mut(|d| d.remove::<egui::text_edit::TextEditState>(id));
    }
    studio.files.pending_file_dialog = Some(dialog);
}

/// The project file browser. The surrounding workspace owns Scenes and the tab bar.
pub fn draw_files_panel_contents(
    ui: &mut Ui,
    ctx: &egui::Context,
    studio: &mut StudioState,
    _ui_state: &StudioUiInteraction,
) {
    ui.scope(|ui| {
        ui.set_width(ui.available_width());
        ui.spacing_mut().item_spacing = vec2(5., 4.);
        ui.spacing_mut().interact_size.y = 26.;
        let mut action = None;
        file_toolbar(ui, studio, &mut action);
        let filter = file_filter(ui, studio);
        let rows = studio.build_project_tree_rows();
        file_summary(ui, studio, &rows);
        let host = file_tree_focus(ui, ctx, studio);
        let typing = filter.has_focus() || ctx.memory(|m| m.focused() == Some(filter.id));
        let mut reveal = host.gained_focus();

        if studio.modal.is_none()
            && !studio.command_palette_open
            && studio.files.pending_file_dialog.is_none()
            && !egui::Popup::is_any_open(ctx)
        {
            if filter.lost_focus() && ctx.input(|i| i.key_pressed(Key::Enter)) {
                if let Some(row) = rows.iter().find(|row| row.folder_expanded.is_none()) {
                    studio.files.selected_row_key = Some(row.key.clone());
                    host.request_focus();
                    reveal = true;
                }
            } else if (host.has_focus() || ctx.memory(|m| m.focused() == Some(host.id))) && !typing
            {
                reveal |= tree_keys(ctx, studio, &rows, &mut action);
            }
        }
        match studio.files.pending_file_dialog.clone() {
            Some(PendingFileDialog::NewBehavior {
                name,
                template,
                place,
            }) => draw_new_behavior(ui, studio, name, template, place),
            Some(PendingFileDialog::NewPrefab { name, space }) => {
                draw_new_prefab(ui, studio, name, space);
            }
            Some(dialog) => draw_file_confirmation(ui, studio, dialog),
            None => {}
        }
        let mut names = std::collections::BTreeSet::new();
        let mut duplicates = std::collections::BTreeSet::new();
        for row in rows.iter().filter(|r| r.folder_expanded.is_none()) {
            if !names.insert(&row.label) {
                duplicates.insert(&row.label);
            }
        }
        let focus = host.has_focus();
        ScrollArea::vertical()
            .id_salt(("patina_project_files_scroll", &studio.files.project_root))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let p = palette_for(studio.theme);
                ui.spacing_mut().item_spacing.y = 1.;
                if rows.is_empty() {
                    ui.add_space(8.);
                    ui.label(
                        RichText::new("No matching files")
                            .size(14.)
                            .color(p.text_secondary),
                    );
                    if ui.button("Clear search").clicked() {
                        studio.files.set_filter(String::new());
                        filter.request_focus();
                    }
                }
                for row in &rows {
                    let duplicate =
                        row.folder_expanded.is_none() && duplicates.contains(&row.label);
                    let selected = studio.files.selected_row_key.as_ref() == Some(&row.key);
                    let r = draw_tree_row(ui, studio, row, duplicate, selected, selected && focus);
                    if (selected && reveal) || r.gained_focus() {
                        r.scroll_to_me(None);
                    }
                    if r.clicked() || r.secondary_clicked() {
                        studio.files.selected_row_key = Some(row.key.clone());
                        host.request_focus();
                    }
                    if let Some(expanded) = row.folder_expanded {
                        if r.clicked() {
                            studio.files.set_selected_expanded(&rows, !expanded);
                        }
                        if let Some(place) = folder_place(studio, &row.target_path) {
                            r.context_menu(|ui| folder_menu(ui, place, &mut action));
                        }
                    } else {
                        if r.double_clicked()
                            || (r.clicked() && !r.clicked_by(egui::PointerButton::Primary))
                        {
                            action = Some(FileIntent::Open(row.target_path.clone()));
                        }
                        r.context_menu(|ui| file_menu(ui, row, &mut action, p.error));
                    }
                }
            });
        if let Some(action) = action {
            action.run(ctx, studio);
        }
    });
}

/// Every project operation still goes through the same Studio commands as
/// the contextual menu. Selection, expansion and search are view state.
enum FileIntent {
    Open(String),
    Beside(String),
    Place(String),
    Dialog(PendingFileDialog),
    Trash(String),
    Undo,
    Command(crate::CommandAction),
}

impl FileIntent {
    fn run(self, ctx: &egui::Context, studio: &mut StudioState) {
        match self {
            Self::Open(path) => studio.open_project_file(&path),
            Self::Beside(path) => studio.open_project_file_beside_map(&path),
            Self::Place(id) => {
                if let Err(error) = studio.place_prefab_at(&id, studio.cursor_cell_center()) {
                    studio.last_error_banner = Some(error.to_string());
                }
                studio.scripts.surface = WorkspaceSurface::Map;
            }
            Self::Dialog(dialog) => open_file_dialog(ctx, studio, dialog),
            Self::Trash(rel_path) => {
                let dependents = studio.dependents_of_project_file(&rel_path);
                open_file_dialog(
                    ctx,
                    studio,
                    PendingFileDialog::ConfirmTrash {
                        rel_path,
                        dependents,
                    },
                );
            }
            Self::Undo => {
                if let Err(error) = studio.undo_file_operation() {
                    studio.log(crate::state::LogLevel::Warn, error.to_string());
                }
            }
            Self::Command(command) => studio.execute_command_action(command),
        }
    }
}

/// Where a new behavior made from the folder `folder`'s menu goes: the project's scripts, or
/// the library the folder is.
fn folder_place(studio: &StudioState, folder: &str) -> Option<BehaviorPlace> {
    if folder == "Scripts" {
        return Some(BehaviorPlace::Scripts);
    }
    if folder == "Libraries" {
        return Some(BehaviorPlace::NewLibrary(String::new()));
    }
    // The folder itself, wherever it is: a library's own folder, or one inside it or Scripts.
    let dir = studio.files.folder_dir(folder)?;
    Some(if studio.files.libraries().contains(&dir) {
        BehaviorPlace::Library(dir)
    } else {
        BehaviorPlace::Folder(dir)
    })
}

fn folder_menu(ui: &mut Ui, place: BehaviorPlace, action: &mut Option<FileIntent>) {
    ui.set_min_width(178.);
    let new_library = matches!(place, BehaviorPlace::NewLibrary(_));
    if !new_library && ui.button("New behavior here…").clicked() {
        *action = Some(new_behavior(place));
        ui.close();
    } else if ui.button("New library…").clicked() {
        *action = Some(new_behavior(BehaviorPlace::NewLibrary(String::new())));
        ui.close();
    }
}

fn file_toolbar(ui: &mut Ui, studio: &StudioState, action: &mut Option<FileIntent>) {
    let p = palette_for(studio.theme);
    ui.horizontal(|ui| {
        ui.spacing_mut().button_padding = vec2(5., 3.);
        ui.spacing_mut().item_spacing.x = 3.;
        let undo = !studio.files.file_undo_stack.is_empty();
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let menu = ui
                .menu_button(
                    RichText::new("•••").size(12.).color(p.text_secondary),
                    |ui| {
                        ui.set_min_width(183.);
                        if let Some(root) = &studio.files.project_root {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&studio.files.project_name).strong(),
                                )
                                .truncate(),
                            )
                            .on_hover_text(root.display().to_string());
                        } else {
                            ui.label("No project folder open");
                        }
                        if studio.place_offers_starter {
                            ui.label(
                                RichText::new("Includes starter assets")
                                    .size(13.)
                                    .color(p.text_secondary),
                            );
                        }
                        ui.separator();
                        for (name, command) in [
                            ("Open scene…", crate::CommandAction::OpenSceneModal),
                            ("Import LDtk level…", crate::CommandAction::ImportLdtkModal),
                            ("Save all", crate::CommandAction::SaveAll),
                        ] {
                            if ui.button(name).clicked() {
                                *action = Some(FileIntent::Command(command));
                                ui.close();
                            }
                        }
                        if let Some(key) = &studio.files.selected_row_key
                            && key.starts_with("file:")
                        {
                            let rows = studio.build_project_tree_rows();
                            if let Some(row) = rows.iter().find(|r| &r.key == key) {
                                ui.separator();
                                ui.push_id(&row.key, |ui| file_menu(ui, row, action, p.error));
                            }
                        }
                    },
                )
                .response;
            menu.widget_info(|| WidgetInfo::labeled(Role::Button, true, "File actions"));
            paint_focus_ring(ui, &menu, studio.theme);
            menu.on_hover_text("Project and selected file actions");
            if undo {
                let (rect, reset) = ui.allocate_exact_size(vec2(25., 25.), Sense::click());
                if reset.hovered() {
                    ui.painter().rect_filled(rect, 4., p.bg_hover);
                }
                let c = rect.center();
                let stroke = Stroke::new(1.5, p.text_secondary);
                ui.painter().add(egui::Shape::line(
                    vec![c + vec2(-3., -7.), c + vec2(-7., -3.), c + vec2(-3., 1.)],
                    stroke,
                ));
                ui.painter().add(egui::Shape::line(
                    vec![
                        c + vec2(-7., -3.),
                        c + vec2(3., -3.),
                        c + vec2(6., 0.),
                        c + vec2(6., 3.),
                        c + vec2(3., 6.),
                        c + vec2(-2., 6.),
                    ],
                    stroke,
                ));
                reset.widget_info(|| {
                    WidgetInfo::labeled(Role::Button, true, "Undo last file explorer action")
                });
                paint_focus_ring(ui, &reset, studio.theme);
                if reset
                    .on_hover_text("Undo last Create, Rename, Move or Trash")
                    .clicked()
                {
                    *action = Some(FileIntent::Undo);
                }
            }
            let create = ui
                .menu_button(
                    RichText::new("+ New").size(13.).color(p.accent_text),
                    |ui| {
                        ui.set_min_width(200.);
                        if ui
                            .button("New behavior…")
                            .on_hover_text("A Patina Script for characters and objects, started from a template")
                            .clicked()
                        {
                            *action = Some(new_behavior(BehaviorPlace::Scripts));
                            ui.close();
                        }
                        if ui
                            .button("New library…")
                            .on_hover_text("A folder of behaviors in libraries/, with its first behavior")
                            .clicked()
                        {
                            *action = Some(new_behavior(BehaviorPlace::NewLibrary(String::new())));
                            ui.close();
                        }
                        if ui
                            .button("New prefab…")
                            .on_hover_text("An object to set up once and place in maps as often as you like")
                            .clicked()
                        {
                            // For the kind of map that is open, unless changed in the card.
                            let space = studio.doc.space().unwrap_or(Space::TwoD);
                            *action = Some(FileIntent::Dialog(PendingFileDialog::NewPrefab {
                                name: String::new(),
                                space,
                            }));
                            ui.close();
                        }
                    },
                )
                .response;
            create.widget_info(|| {
                WidgetInfo::labeled(Role::Button, true, "Create a behavior, library or prefab")
            });
            paint_focus_ring(ui, &create, studio.theme);
            create.on_hover_text("New behavior, library or prefab");
            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                // Keep this count in the fixed-height heading. Inserting a
                // row on the first edit moves every file and can start a
                // scrollbar animation on every paint and undo.
                let unsaved = studio
                    .files
                    .entries
                    .keys()
                    .filter(|path| studio.is_project_path_dirty(path))
                    .count();
                let title = if unsaved > 0 {
                    format!("Unsaved {unsaved}")
                } else if studio.files.project_root.is_some() {
                    format!("Files   {}", studio.files.entries.len())
                } else {
                    "Sample files".to_owned()
                };
                let label = ui.add_sized(
                    vec2(ui.available_width(), 27.),
                    egui::Label::new(RichText::new(title).size(15.).strong().color(
                        if unsaved > 0 {
                            p.copper_text
                        } else {
                            p.text_primary
                        },
                    ))
                    .halign(Align::Min)
                    .truncate(),
                );
                if let Some(root) = &studio.files.project_root {
                    label.on_hover_text(format!(
                        "{} · {} files\n{}",
                        studio.files.project_name,
                        studio.files.entries.len(),
                        root.display()
                    ));
                } else {
                    label.on_hover_text("No project folder open");
                }
            });
        });
    });
}

fn file_summary(ui: &mut Ui, studio: &StudioState, rows: &[VisibleTreeRow]) {
    let p = palette_for(studio.theme);
    if !studio.files.filter_query.trim().is_empty() {
        let count = rows.iter().filter(|r| r.folder_expanded.is_none()).count();
        if count != 0 {
            let noun = if count == 1 { "match" } else { "matches" };
            ui.label(
                RichText::new(format!("{count} {noun}"))
                    .size(12.5)
                    .color(p.text_secondary),
            );
        }
        return;
    }
    // Project totals must stay true with folders folded. Only the folder
    // rows include their children's diagnostic counts in both states.
    let problems: usize = rows
        .iter()
        .filter(|r| r.folder_expanded.is_some())
        .map(|r| r.error_count + r.warning_count)
        .sum();
    let missing = studio
        .files
        .entries
        .values()
        .filter(|e| e.is_missing)
        .count();
    if problems != 0 || missing != 0 {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().interact_size.y = 16.;
            for (name, count, color) in [
                ("Problems", problems, p.warning),
                ("Missing", missing, p.error),
            ] {
                if count > 0 {
                    ui.label(
                        RichText::new(format!("{name} {count}"))
                            .size(12.)
                            .color(color),
                    );
                }
            }
        });
    }
}

fn file_filter(ui: &mut Ui, studio: &mut StudioState) -> egui::Response {
    let p = palette_for(studio.theme);
    let id = Id::unique("patina_files_filter_input");
    let focused = ui.ctx().memory(|m| m.focused() == Some(id));
    let mut query = studio.files.filter_query.clone();
    Frame::NONE
        .fill(p.bg_sunken)
        .corner_radius(5.)
        .stroke(Stroke::new(
            1.,
            if focused { p.focus } else { p.border_control },
        ))
        .inner_margin(Margin::symmetric(6, 3))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().interact_size = vec2(22., 22.);
            ui.spacing_mut().button_padding = vec2(2., 1.);
            ui.horizontal(|ui| {
                let (r, _) = ui.allocate_exact_size(vec2(16., 22.), Sense::hover());
                let center = r.center() - vec2(1.5, 1.5);
                let ink = Stroke::new(1.4, p.text_secondary);
                ui.painter().circle_stroke(center, 4.6, ink);
                ui.painter()
                    .line_segment([center + vec2(3.5, 3.5), center + vec2(7., 7.)], ink);
                let response = ui.add(
                    TextEdit::singleline(&mut query)
                        .frame(Frame::NONE)
                        .margin(Margin::ZERO)
                        .id(id)
                        .hint_text("Search files")
                        .desired_width((ui.available_width() - 28.).max(32.)),
                );
                response.widget_info(|| {
                    WidgetInfo::labeled(Role::Search, true, "Filter project files")
                });
                if studio.files.request_filter_focus {
                    studio.files.request_filter_focus = false;
                    response.request_focus();
                }
                if response.changed() {
                    studio.files.set_filter(query.clone());
                }
                if !query.is_empty() {
                    let clear =
                        ui.add(egui::Button::new("×").frame(false).min_size(vec2(22., 22.)));
                    clear.widget_info(|| {
                        WidgetInfo::labeled(Role::Button, true, "Clear file search")
                    });
                    if clear.on_hover_text("Clear search").clicked() {
                        studio.files.set_filter(String::new());
                        response.request_focus();
                    }
                }
                response.on_hover_text("Find a file by name or path (Ctrl+Shift+F)")
            })
            .inner
        })
        .inner
}

fn file_tree_focus(ui: &mut Ui, ctx: &egui::Context, studio: &mut StudioState) -> egui::Response {
    let id = Id::unique("patina_files_tree_keyboard_host");
    let (_, rect) = ui.allocate_space(vec2(ui.available_width(), 1.));
    let response = ui.interact(rect, id, Sense::focusable_noninteractive());
    let layer = ui.layer_id();
    if studio.files.request_tree_focus {
        studio.files.request_tree_focus = false;
        response.request_focus();
        ctx.request_repaint();
    }
    ctx.memory_mut(|m| {
        m.interested_in_focus(id, layer);
        m.set_focus_lock_filter(
            id,
            egui::EventFilter {
                tab: false,
                horizontal_arrows: true,
                vertical_arrows: true,
                escape: false,
            },
        );
    });
    response.widget_info(|| {
        WidgetInfo::labeled(
            Role::Tree,
            true,
            "Project Files tree (Arrow keys to navigate, Enter to open)",
        )
    });
    response
}

fn tree_keys(
    ctx: &egui::Context,
    studio: &mut StudioState,
    rows: &[VisibleTreeRow],
    action: &mut Option<FileIntent>,
) -> bool {
    let files = &mut studio.files;
    if ctx.input(|i| i.key_pressed(Key::ArrowDown)) {
        files.move_selection(rows, 1);
    } else if ctx.input(|i| i.key_pressed(Key::ArrowUp)) {
        files.move_selection(rows, -1);
    } else if ctx.input(|i| i.key_pressed(Key::ArrowLeft)) {
        files.set_selected_expanded(rows, false);
    } else if ctx.input(|i| i.key_pressed(Key::ArrowRight)) {
        files.set_selected_expanded(rows, true);
    } else if ctx.input(|i| i.key_pressed(Key::Home)) {
        files.jump_selection_endpoint(rows, false);
    } else if ctx.input(|i| i.key_pressed(Key::End)) {
        files.jump_selection_endpoint(rows, true);
    } else if let Some(row) = rows
        .iter()
        .find(|r| Some(&r.key) == files.selected_row_key.as_ref())
    {
        if ctx.input(|i| i.key_pressed(Key::Enter)) {
            if ctx.input(|i| i.modifiers.command) {
                *action = row.placeable_prefab.clone().map(FileIntent::Place);
            } else if let Some(expanded) = row.folder_expanded {
                files.set_selected_expanded(rows, !expanded);
            } else {
                *action = Some(FileIntent::Open(row.target_path.clone()));
            }
        } else if row.folder_expanded.is_none() && row.kind != ProjectItemKind::InstalledLibrary {
            if ctx.input(|i| i.key_pressed(Key::F2)) {
                *action = Some(rename_intent(row));
            } else if ctx.input(|i| i.key_pressed(Key::Delete)) {
                *action = Some(FileIntent::Trash(row.target_path.clone()));
            } else {
                return false;
            }
        } else {
            return false;
        }
    } else {
        return false;
    }
    true
}

fn rename_intent(row: &VisibleTreeRow) -> FileIntent {
    FileIntent::Dialog(PendingFileDialog::Rename {
        old_rel: row.target_path.clone(),
        new_name: row.label.clone(),
    })
}

fn file_menu(ui: &mut Ui, row: &VisibleTreeRow, action: &mut Option<FileIntent>, error: Color32) {
    let path = &row.target_path;
    ui.set_min_width(178.);
    ui.set_max_width(320.);
    ui.add(egui::Label::new(RichText::new(path).size(13.).weak()).truncate())
        .on_hover_text(path);
    if ui.button("Open  (Enter)").clicked() {
        *action = Some(FileIntent::Open(path.clone()));
        ui.close();
    }
    if row.kind == ProjectItemKind::Script && ui.button("Open beside Map").clicked() {
        *action = Some(FileIntent::Beside(path.clone()));
        ui.close();
    }
    if let Some(id) = &row.placeable_prefab
        && ui.button("Place on map...  (Ctrl+Enter)").clicked()
    {
        *action = Some(FileIntent::Place(id.clone()));
        ui.close();
    }
    if row.kind != ProjectItemKind::InstalledLibrary {
        ui.separator();
        if ui.button("Rename…  (F2)").clicked() {
            *action = Some(rename_intent(row));
            ui.close();
        }
        if ui.button("Move to folder…").clicked() {
            let folder = path.rsplit_once('/').map_or("behaviors", |(dir, _)| dir);
            *action = Some(FileIntent::Dialog(PendingFileDialog::Move {
                old_rel: path.clone(),
                target_dir: folder.to_owned(),
            }));
            ui.close();
        }
        if ui
            .button(RichText::new("Move to Trash…  (Delete)").color(error))
            .clicked()
        {
            *action = Some(FileIntent::Trash(path.clone()));
            ui.close();
        }
    }
    ui.separator();
    if ui.button("Copy relative path").clicked() {
        ui.ctx().copy_text(path.clone());
        ui.close();
    }
}

fn draw_file_confirmation(ui: &mut Ui, studio: &mut StudioState, mut dialog: PendingFileDialog) {
    let p = palette_for(studio.theme);
    let mut confirm = false;
    let mut cancel = false;
    Frame::NONE
        .fill(p.bg_raised)
        .corner_radius(5.)
        .inner_margin(Margin::symmetric(7, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            let (path, verb) = match &dialog {
                PendingFileDialog::Rename { old_rel, .. } => (old_rel, "Rename"),
                PendingFileDialog::Move { old_rel, .. } => (old_rel, "Move"),
                PendingFileDialog::ConfirmTrash { rel_path, .. } => (rel_path, "Move to Trash"),
                PendingFileDialog::NewBehavior { .. } | PendingFileDialog::NewPrefab { .. } => {
                    return;
                }
            };
            let destructive = matches!(dialog, PendingFileDialog::ConfirmTrash { .. });
            let title = if destructive {
                format!("Move {path} to Trash?")
            } else {
                format!("{verb} {path}")
            };
            ui.add(
                egui::Label::new(RichText::new(title).size(13.5).color(if destructive {
                    p.warning
                } else {
                    p.text_primary
                }))
                .truncate(),
            )
            .on_hover_text(path);
            match &mut dialog {
                PendingFileDialog::Rename { old_rel, new_name } => {
                    let deps = studio.dependents_of_project_file(old_rel);
                    if !deps.is_empty() {
                        ui.label(
                            RichText::new(format!("Updates {} reference(s)", deps.len()))
                                .size(12.5)
                                .color(p.accent_text),
                        );
                    }
                    confirm = edit_file_target(ui, rename_input_id(), new_name, "File name");
                }
                PendingFileDialog::Move { target_dir, .. } => {
                    confirm =
                        edit_file_target(ui, move_input_id(), target_dir, "Folder in this project");
                }
                PendingFileDialog::ConfirmTrash { dependents, .. } if !dependents.is_empty() => {
                    ScrollArea::vertical()
                        .id_salt("trash-references")
                        .max_height(54.)
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(format!("Referenced by {}", dependents.join(", ")))
                                    .size(12.5)
                                    .color(p.error),
                            );
                        });
                }
                PendingFileDialog::ConfirmTrash { .. }
                | PendingFileDialog::NewBehavior { .. }
                | PendingFileDialog::NewPrefab { .. } => {}
            }
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().button_padding.x = 6.;
                let ink = if destructive { p.error } else { p.accent_text };
                confirm |= ui
                    .button(RichText::new(verb).size(13.).color(ink))
                    .clicked();
                cancel = ui.button(RichText::new("Cancel").size(13.)).clicked();
            });
        });
    let completed = cancel
        || confirm
            && match &dialog {
                PendingFileDialog::Rename { old_rel, new_name } => {
                    studio.rename_project_file(old_rel, new_name).is_ok()
                }
                PendingFileDialog::Move {
                    old_rel,
                    target_dir,
                } => studio.move_project_file(old_rel, target_dir).is_ok(),
                PendingFileDialog::ConfirmTrash { rel_path, .. } => {
                    studio.trash_project_file(rel_path).is_ok()
                }
                PendingFileDialog::NewBehavior { .. } | PendingFileDialog::NewPrefab { .. } => {
                    false
                }
            };
    if completed {
        studio.files.pending_file_dialog = None;
        studio.files.request_tree_focus = true;
    } else {
        studio.files.pending_file_dialog = Some(dialog);
    }
}

/// The **+ New** card: a behavior's name, where it goes and what it starts from, made with the
/// same command as MCP's `project_file_edit` `create`.
fn draw_new_behavior(
    ui: &mut Ui,
    studio: &mut StudioState,
    mut name: String,
    mut template: String,
    mut place: BehaviorPlace,
) {
    let p = palette_for(studio.theme);
    let mut confirm = false;
    let mut cancel = false;
    let libraries = studio.files.libraries();
    let chosen = BehaviorTemplateKind::from_slug(&template)
        .unwrap_or(BehaviorTemplateKind::TalkingCharacter);
    let shown = engine_scene::file_ops::new_behavior_path(&studio.files, &name, &place);
    Frame::NONE
        .fill(p.bg_raised)
        .corner_radius(5.)
        .inner_margin(Margin::symmetric(7, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            let new_library = matches!(place, BehaviorPlace::NewLibrary(_));
            ui.label(
                semibold(
                    if new_library {
                        "New library"
                    } else {
                        "New behavior"
                    },
                    14.,
                )
                .color(p.text_primary),
            );
            if let BehaviorPlace::NewLibrary(library) = &mut place {
                ui.label(
                    RichText::new(
                        "A library is a folder of behaviors you can reuse. It starts with one.",
                    )
                    .size(12.5)
                    .color(p.text_secondary),
                );
                confirm |= edit_file_target(
                    ui,
                    library_input_id(),
                    library,
                    "Library name, for example Village",
                );
            }
            confirm |= edit_file_target(
                ui,
                new_behavior_input_id(),
                &mut name,
                if new_library {
                    "First behavior, for example Shopkeeper"
                } else {
                    "Behavior name, for example Shopkeeper"
                },
            );
            let width = ui.available_width();
            let where_label = |place: &BehaviorPlace| match place {
                BehaviorPlace::Scripts => "Project scripts".to_owned(),
                BehaviorPlace::Library(folder) => {
                    format!("Library {}", folder.rsplit('/').next().unwrap_or(folder))
                }
                BehaviorPlace::Folder(dir) => format!("Folder {dir}"),
                BehaviorPlace::NewLibrary(_) => "A new library".to_owned(),
            };
            egui::ComboBox::from_id_salt("patina_files_new_behavior_place")
                .width(width)
                .selected_text(format!("In: {}", where_label(&place)))
                .show_ui(ui, |ui| {
                    let mut choices = vec![BehaviorPlace::Scripts];
                    if let BehaviorPlace::Folder(_) = &place {
                        choices.push(place.clone());
                    }
                    choices.extend(libraries.iter().cloned().map(BehaviorPlace::Library));
                    choices.push(BehaviorPlace::NewLibrary(String::new()));
                    for choice in choices {
                        let selected = std::mem::discriminant(&choice)
                            == std::mem::discriminant(&place)
                            && (!matches!(choice, BehaviorPlace::Library(_)) || choice == place);
                        let label = where_label(&choice);
                        if ui.selectable_label(selected, label).clicked() && !selected {
                            place = choice;
                        }
                    }
                });
            egui::ComboBox::from_id_salt("patina_files_new_behavior_template")
                .width(width)
                .selected_text(format!("Start from: {}", chosen.label()))
                .show_ui(ui, |ui| {
                    for kind in BehaviorTemplateKind::ALL {
                        if ui
                            .selectable_label(kind == chosen, kind.label())
                            .on_hover_text(kind.summary())
                            .clicked()
                        {
                            kind.slug().clone_into(&mut template);
                        }
                    }
                });
            ui.label(
                RichText::new(chosen.summary())
                    .size(12.)
                    .color(p.text_secondary),
            );
            match &shown {
                Ok(path) => ui.label(
                    RichText::new(format!("Creates {path}"))
                        .size(12.)
                        .color(p.text_tertiary),
                ),
                Err(error) => ui.label(
                    RichText::new(plain_words(error))
                        .size(12.)
                        .color(p.text_secondary),
                ),
            };
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().button_padding.x = 6.;
                confirm |= ui
                    .add_enabled(
                        shown.is_ok(),
                        egui::Button::new(RichText::new("Create").size(13.).color(p.accent_text)),
                    )
                    .clicked();
                cancel = ui.button(RichText::new("Cancel").size(13.)).clicked();
            });
        });
    // From what the boxes hold now: a key typed with Enter in one frame counts.
    let chosen = BehaviorTemplateKind::from_slug(&template).unwrap_or(chosen);
    let created = confirm
        && match engine_scene::file_ops::new_behavior_path(&studio.files, &name, &place)
            .and_then(|path| studio.create_project_script_from(&path, chosen))
        {
            Ok(_) => true,
            Err(error) => {
                report(studio, &error);
                false
            }
        };
    if cancel || created {
        studio.files.pending_file_dialog = None;
        studio.files.request_tree_focus = cancel;
    } else {
        studio.files.pending_file_dialog = Some(PendingFileDialog::NewBehavior {
            name,
            template,
            place,
        });
    }
}

/// The **+ New** prefab card: its name and the maps it is for, made with the same command as
/// MCP's `project_file_edit` `create`.
fn draw_new_prefab(ui: &mut Ui, studio: &mut StudioState, mut name: String, mut space: Space) {
    let p = palette_for(studio.theme);
    let mut confirm = false;
    let mut cancel = false;
    let shown = studio.new_prefab_path(&name);
    Frame::NONE
        .fill(p.bg_raised)
        .corner_radius(5.)
        .inner_margin(Margin::symmetric(7, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(semibold("New prefab", 14.).color(p.text_primary));
            confirm |= edit_file_target(
                ui,
                new_prefab_input_id(),
                &mut name,
                "Prefab name, for example Old lamp",
            );
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("For").size(13.).color(p.text_secondary));
                ui.radio_value(&mut space, Space::TwoD, "2D maps");
                ui.radio_value(&mut space, Space::ThreeD, "3D maps");
            });
            ui.label(
                RichText::new("This cannot be changed later.")
                    .size(12.)
                    .color(p.text_secondary),
            );
            match &shown {
                Ok(path) => ui.label(
                    RichText::new(format!("Creates {path}"))
                        .size(12.)
                        .color(p.text_tertiary),
                ),
                Err(error) => ui.label(
                    RichText::new(plain_words(error))
                        .size(12.)
                        .color(p.text_secondary),
                ),
            };
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().button_padding.x = 6.;
                confirm |= ui
                    .add_enabled(
                        shown.is_ok(),
                        egui::Button::new(RichText::new("Create").size(13.).color(p.accent_text)),
                    )
                    .clicked();
                cancel = ui.button(RichText::new("Cancel").size(13.)).clicked();
            });
        });
    // From what the box holds now: a key typed with Enter in one frame counts.
    let created = confirm
        && match studio
            .new_prefab_path(&name)
            .and_then(|path| studio.create_project_prefab(&path, space))
        {
            Ok(_) => true,
            Err(error) => {
                report(studio, &error);
                false
            }
        };
    if cancel || created {
        studio.files.pending_file_dialog = None;
        studio.files.request_tree_focus = cancel;
    } else {
        studio.files.pending_file_dialog = Some(PendingFileDialog::NewPrefab { name, space });
    }
}

fn edit_file_target(ui: &mut Ui, id: Id, value: &mut String, hint: &str) -> bool {
    let response = ui.add(
        TextEdit::singleline(value)
            .id(id)
            .hint_text(hint)
            .desired_width(f32::INFINITY),
    );
    (response.lost_focus() || response.has_focus()) && ui.input(|i| i.key_pressed(Key::Enter))
}

fn row_description(row: &VisibleTreeRow, duplicate: bool) -> String {
    let mut parts = vec![format!("{} ({})", row.label, row.kind.type_label())];
    if duplicate {
        parts.push(row.target_path.clone());
    }
    if row.is_unsaved {
        parts.push("Unsaved".into());
    }
    let problems = row.error_count + row.warning_count;
    if problems > 0 {
        parts.push(format!("{problems} problems"));
    }
    if row.is_missing {
        parts.push("Missing".into());
    }
    if let Some(version) = &row.library_version {
        parts.push(format!("Pinned v{version} read-only"));
    }
    if row.kind == ProjectItemKind::InstalledLibrary {
        parts.push(
            "Comes with Patina and cannot be changed. Open it to copy a behavior into the project"
                .into(),
        );
    }
    if let Some(open) = row.folder_expanded {
        parts.push(if open { "Expanded" } else { "Collapsed" }.into());
        parts.push(format!("{} files", row.child_count));
    }
    parts.join(", ")
}

fn draw_tree_row(
    ui: &mut Ui,
    studio: &StudioState,
    row: &VisibleTreeRow,
    duplicate: bool,
    selected: bool,
    focused: bool,
) -> egui::Response {
    let p = palette_for(studio.theme);
    let folder = row.folder_expanded.is_some();
    let extra = !folder && duplicate;
    let height = if extra {
        43.
    } else if folder {
        30.
    } else {
        27.
    };
    let (_, rect) = ui.allocate_space(vec2(ui.available_width(), height));
    let id = ui
        .scope_id()
        .with(("file", &studio.files.project_root, &row.key));
    let response = ui.interact(rect, id, Sense::click());
    response.widget_info(|| {
        WidgetInfo::selected(
            Role::TreeItem,
            true,
            selected,
            row_description(row, duplicate),
        )
    });
    if !ui.is_rect_visible(rect) {
        return response;
    }
    let active = !folder
        && studio
            .files
            .open_tabs
            .get(studio.files.active_tab)
            .is_some_and(|tab| tab.canonical_path() == row.target_path);
    let painter = ui.painter();
    if selected || response.hovered() {
        painter.rect_filled(rect, 4., if selected { p.bg_selected } else { p.bg_hover });
    }
    if active {
        painter.rect_filled(
            Rect::from_center_size(rect.left_center() + vec2(2., 0.), vec2(3., height - 10.)),
            2.,
            p.accent,
        );
    }
    let ink = if row.is_missing {
        p.error
    } else if active || selected {
        p.accent_text
    } else {
        p.text_primary
    };
    let tint = if row.is_missing || selected {
        ink
    } else {
        match row.kind {
            ProjectItemKind::Folder => p.text_secondary,
            ProjectItemKind::Script | ProjectItemKind::Sprite => p.info,
            ProjectItemKind::MapScene | ProjectItemKind::Sound => p.accent_text,
            ProjectItemKind::Prefab => p.success,
            ProjectItemKind::Model3d => p.copper_text,
            ProjectItemKind::InstalledLibrary => p.text_tertiary,
        }
    };
    let center = rect.center().y;
    let mut left = rect.left() + 7.;
    if let Some(open) = row.folder_expanded {
        let point = Pos2::new(left + 4., center);
        for shift in [-3.5, 3.5] {
            let (start, end) = if open {
                (vec2(shift, -1.8), vec2(0., 1.8))
            } else {
                (vec2(-1.8, shift), vec2(1.8, 0.))
            };
            painter.line_segment(
                [point + start, point + end],
                Stroke::new(1.4, p.text_secondary),
            );
        }
        left += 14.;
    } else {
        let spine = left + 4.;
        painter.vline(
            spine,
            rect.top()..=rect.bottom(),
            Stroke::new(1., p.border_default),
        );
        left += 19.;
    }
    file_symbol(painter, Pos2::new(left + 8., center), row.kind, tint);
    left += 22.;

    let mut right = rect.right() - 7.;
    if row.is_unsaved {
        painter.circle_filled(Pos2::new(right - 3.5, center), 3.2, p.copper);
        right -= 13.;
    }
    let mut marker = |text: String, color| {
        let max = (right - left - 58.).clamp(0., 68.);
        if max > 10. {
            let galley = tree_text(painter, text, 12., color, max);
            right -= galley.size().x;
            painter.galley(
                Pos2::new(right, center - galley.size().y * 0.5),
                galley,
                color,
            );
            right -= 7.;
        }
    };
    if row.is_missing {
        marker("Missing".to_owned(), p.error);
    } else if row.error_count != 0 {
        marker(format!("! {}", row.error_count), p.error);
    } else if row.warning_count != 0 {
        marker(format!("! {}", row.warning_count), p.warning);
    }
    if folder {
        marker(row.child_count.to_string(), p.text_tertiary);
    } else if let Some(version) = &row.library_version {
        marker(format!("v{version}"), p.text_secondary);
    } else if row.kind == ProjectItemKind::InstalledLibrary {
        marker("Built-in".to_owned(), p.text_secondary);
    }

    // The explorer publishes custom script folders as independent groups.
    // Include the parent in their title even when its own group is collapsed.
    let title = if folder && row.depth > 0 {
        row.target_path.replace('/', " / ")
    } else {
        row.label.clone()
    };
    let text = tree_text(
        painter,
        title,
        if folder { 14.5 } else { 14. },
        ink,
        right - left,
    );
    let top = if extra { center - 8. } else { center };
    painter.galley(Pos2::new(left, top - text.size().y * 0.5), text, ink);
    if extra {
        let path = row.target_path.rsplit_once('/').map_or(".", |(dir, _)| dir);
        let folder = painter.layout_no_wrap(
            path.to_owned(),
            egui::FontId::proportional(12.),
            p.text_secondary,
        );
        let clip = Rect::from_min_max(Pos2::new(left, center), rect.right_bottom() - vec2(8., 0.));
        let x = left.min(clip.right() - folder.size().x);
        painter.with_clip_rect(clip).galley(
            Pos2::new(x, center + 9. - folder.size().y * 0.5),
            folder,
            p.text_secondary,
        );
    }
    if focused {
        painter.rect_stroke(
            rect.shrink(0.8),
            4.,
            Stroke::new(1.5, p.focus),
            StrokeKind::Inside,
        );
    }
    paint_focus_ring(ui, &response, studio.theme);
    response.on_hover_text(format!(
        "{}\n{}",
        row.target_path,
        row_description(row, false)
    ))
}

fn tree_text(
    painter: &egui::Painter,
    text: String,
    size: f32,
    color: Color32,
    width: f32,
) -> std::sync::Arc<egui::Galley> {
    let mut job =
        egui::text::LayoutJob::simple_singleline(text, egui::FontId::proportional(size), color);
    job.wrap = egui::text::TextWrapping::truncate_at_width(width.max(1.));
    painter.layout_job(job)
}

/// Sixteen-point line icons keep folders, editable assets and pinned
/// libraries legible without an image atlas or a symbol font.
fn file_symbol(p: &egui::Painter, center: Pos2, kind: ProjectItemKind, color: Color32) {
    let stroke = Stroke::new(1.35, color);
    let at = |x, y| center + vec2(x, y);
    let line = |points: &[(f32, f32)]| {
        for pair in points.array_windows::<2>() {
            let [(ax, ay), (bx, by)] = *pair;
            p.line_segment([at(ax, ay), at(bx, by)], stroke);
        }
    };
    let outline = |x, y, w, h| {
        p.rect_stroke(
            Rect::from_min_size(at(x, y), vec2(w, h)),
            1.5,
            stroke,
            StrokeKind::Middle,
        );
    };
    match kind {
        ProjectItemKind::Folder => {
            line(&[
                (-7., 5.),
                (-7., -5.),
                (-2., -5.),
                (0., -3.),
                (7., -3.),
                (7., 5.),
                (-7., 5.),
            ]);
            line(&[(-7., -1.), (7., -1.)]);
        }
        ProjectItemKind::MapScene => {
            line(&[
                (-7., 6.),
                (-7., -4.),
                (-2., -6.),
                (2., -4.),
                (7., -6.),
                (7., 4.),
                (2., 6.),
                (-2., 4.),
                (-7., 6.),
            ]);
            line(&[(-2., -6.), (-2., 4.)]);
            line(&[(2., -4.), (2., 6.)]);
        }
        ProjectItemKind::Script => {
            line(&[
                (-5., 7.),
                (-5., -7.),
                (1., -7.),
                (5., -3.),
                (5., 7.),
                (-5., 7.),
            ]);
            line(&[(1., -7.), (1., -3.), (5., -3.)]);
            line(&[(-2.5, 0.), (2.5, 0.)]);
            line(&[(-2.5, 3.), (1., 3.)]);
        }
        ProjectItemKind::Sprite => {
            outline(-7., -6., 14., 12.);
            line(&[(-7., 4.), (-2., -1.), (1., 2.), (3., 0.), (7., 4.)]);
            p.circle_filled(at(3., -3.), 1.35, color);
        }
        ProjectItemKind::Sound => {
            for (x, half) in [(-6., 2.), (-3., 4.), (0., 7.), (3., 3.), (6., 1.)] {
                line(&[(x, -half), (x, half)]);
            }
        }
        ProjectItemKind::Prefab => {
            line(&[
                (0., -7.),
                (6., -3.5),
                (6., 3.5),
                (0., 7.),
                (-6., 3.5),
                (-6., -3.5),
                (0., -7.),
            ]);
            line(&[(-6., -3.5), (0., 0.), (6., -3.5)]);
            line(&[(0., 0.), (0., 7.)]);
        }
        ProjectItemKind::Model3d => {
            line(&[(0., -7.), (6.5, 0.), (0., 7.), (-6.5, 0.), (0., -7.)]);
            line(&[(-6.5, 0.), (0., 2.), (6.5, 0.)]);
            line(&[(0., -7.), (0., 7.)]);
        }
        ProjectItemKind::InstalledLibrary => {
            outline(-5., -1., 10., 8.);
            line(&[
                (-3., -1.),
                (-3., -5.),
                (-1., -7.),
                (1., -7.),
                (3., -5.),
                (3., -1.),
            ]);
            p.circle_filled(at(0., 3.), 1.2, color);
        }
    }
}

#[cfg(test)]
mod browser_tests {
    use super::*;

    #[test]
    fn narrow_search_distinguishes_duplicates_and_opens_the_selected_missing_preview() {
        let mut studio = StudioState::new_with_sample();
        let first = "behaviors/north/warden.pscript";
        let last = "behaviors/south/warden.pscript";
        for path in [first, last] {
            studio.files.register_script_entry(path, true);
        }
        let before = studio.files.selected_row_key.clone();
        studio.files.set_filter("warden".into());
        studio.files.request_tree_focus = true;
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        crate::theme::install_studio_fonts(&ctx);
        crate::theme::apply_studio_theme(&ctx, studio.theme);
        let state = StudioUiInteraction::default();
        let frame = |studio: &mut StudioState, key: Option<Key>| {
            let events = key
                .map(|key| egui::Event::Key {
                    key,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                })
                .into_iter()
                .collect();
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(206., 280.))),
                    events,
                    ..Default::default()
                },
                |ui| {
                    draw_files_panel_contents(ui, &ctx, studio, &state);
                    assert!(
                        ui.min_rect().width() <= 207.,
                        "narrow panel expanded to {:?}",
                        ui.min_rect()
                    );
                },
            );
            out.textures_delta.clear();
            out.platform_output
                .accesskit_update
                .unwrap()
                .nodes
                .iter()
                .filter(|(_, node)| node.role() == Role::TreeItem)
                .filter_map(|(_, node)| node.label().map(str::to_owned))
                .collect::<Vec<_>>()
        };
        let labels = frame(&mut studio, None);
        for path in [first, last] {
            assert!(
                labels
                    .iter()
                    .any(|label| label.contains(path) && label.contains("Missing")),
                "{labels:?}"
            );
        }
        frame(&mut studio, Some(Key::End));
        assert_eq!(studio.files.selected_row_key, Some(format!("file:{last}")));
        frame(&mut studio, Some(Key::Enter));
        assert!(matches!(
            &studio.files.open_tabs[studio.files.active_tab],
            OpenTabKind::AssetPreview { rel_path, is_missing:true, .. } if rel_path == last
        ));
        studio.files.set_filter(String::new());
        assert_eq!(studio.files.selected_row_key, before);
    }

    /// A folder's **New behavior here…** puts the behavior in that very folder: the project's
    /// scripts, a library, or a folder inside either.
    #[test]
    fn a_folder_menu_creates_in_that_folder() {
        let mut studio = StudioState::new_with_sample();
        for path in [
            "behaviors/ai/brain.pscript",
            "libraries/village/greeter.pscript",
            "libraries/village/npc/a.pscript",
        ] {
            studio.files.register_script_entry(path, false);
        }
        let place = |folder: &str| folder_place(&studio, folder);
        assert_eq!(place("Scripts"), Some(BehaviorPlace::Scripts));
        assert_eq!(
            place("Scripts/ai"),
            Some(BehaviorPlace::Folder("behaviors/ai".into()))
        );
        assert_eq!(
            place("Libraries/village"),
            Some(BehaviorPlace::Library("libraries/village".into()))
        );
        assert_eq!(
            place("Libraries/village/npc"),
            Some(BehaviorPlace::Folder("libraries/village/npc".into()))
        );
        assert_eq!(
            place("Libraries"),
            Some(BehaviorPlace::NewLibrary(String::new()))
        );
    }

    /// What a person types in the new behavior card goes to a project path, beside the
    /// libraries the project has, and a name with no letter or number is refused.
    #[test]
    fn new_behavior_names_become_paths_in_their_place() {
        use engine_scene::file_ops::new_behavior_path as path;
        let mut studio = StudioState::new_with_sample();
        let files = &studio.files;
        assert_eq!(
            path(files, "Market Greeter", &BehaviorPlace::Scripts).unwrap(),
            "behaviors/market_greeter.pscript"
        );
        assert_eq!(
            path(
                files,
                "Shop",
                &BehaviorPlace::NewLibrary("Village Folk".into())
            )
            .unwrap(),
            "libraries/village_folk/shop.pscript"
        );
        assert!(path(files, " -- ", &BehaviorPlace::Scripts).is_err());
        assert!(path(files, "Shop", &BehaviorPlace::NewLibrary("?".into())).is_err());
        studio
            .files
            .register_script_entry("Libraries/Town/gate.pscript", false);
        assert_eq!(studio.files.libraries(), ["Libraries/Town"]);
        assert_eq!(
            path(
                &studio.files,
                "Bell",
                &BehaviorPlace::NewLibrary("Harbor".into())
            )
            .unwrap(),
            "Libraries/harbor/bell.pscript"
        );
    }
}

/// Open documents in project order. The strip only scrolls when the active
/// document leaves the visible range. Switching nearby tabs keeps their targets still.
pub fn draw_document_tab_bar(
    root_ui: &mut Ui,
    studio: &mut StudioState,
    ui_state: &StudioUiInteraction,
    compact_width: bool,
) {
    if studio.pie.is_some() || studio.files.open_tabs.is_empty() {
        return;
    }
    let p = palette_for(studio.theme);
    let root = Id::unique("document-strip").with(&studio.files.project_root);
    let intent = Panel::top("patina_document_tabs_bar")
        .exact_size(34.)
        .frame(
            Frame::NONE
                .fill(p.bg_app)
                .inner_margin(Margin::symmetric(6, 0)),
        )
        .show(root_ui, |ui| {
            let tabs = &studio.files.open_tabs;
            let titles = document_titles(studio);
            let (_, rect) = ui.allocate_space(vec2(ui.available_width(), 34.));
            let compact = compact_width || rect.width() < 560.;
            let split = !compact && tabs.iter().any(|t| matches!(t, OpenTabKind::Script { .. }));
            let menu_width = if rect.width() < 360. {
                59.
            } else if compact {
                100.
            } else {
                130.
            };
            let menu =
                Rect::from_min_max(rect.right_top() - vec2(menu_width, 0.), rect.right_bottom());
            let end = menu.left() - if split { 87. } else { 4. };
            let left = ui.data(|data| data.get_temp::<String>(root));
            let first = left
                .and_then(|path| tabs.iter().position(|t| t.canonical_path() == path))
                .unwrap_or_default();
            let (visible, width) = document_window(
                tabs.len(),
                studio.files.active_tab,
                first,
                end - rect.left(),
                compact,
            );
            let start = tabs[visible.start].canonical_path();
            ui.data_mut(|data| data.insert_temp(root, start.to_owned()));
            let mut intent = None;
            let mut x = rect.left();
            for idx in visible {
                let slot = Rect::from_min_max(
                    Pos2::new(x, rect.top()),
                    Pos2::new((x + width).min(end), rect.bottom()),
                );
                let item = DocumentTab::new(studio, idx, &titles[idx]);
                let id = root.with(("tab", item.path()));
                let action = item.draw(
                    ui,
                    studio,
                    DocumentSurface::Strip(ui_state.icon_tex_id),
                    id,
                    slot,
                );
                intent = intent.or(action);
                x = slot.right();
            }
            if split {
                let toggle = Rect::from_min_max(
                    Pos2::new(end + 4., rect.top()),
                    menu.left_bottom() - vec2(3., 0.),
                );
                let active = studio.files.split_script_beside_map;
                let response = document_control(
                    ui,
                    studio,
                    root.with("split"),
                    toggle,
                    active,
                    "Split",
                    true,
                );
                response.widget_info(|| {
                    WidgetInfo::selected(
                        Role::CheckBox,
                        true,
                        active,
                        "Show Map and Patina Script side by side",
                    )
                });
                if response
                    .on_hover_text("Edit the map and script side by side")
                    .clicked()
                {
                    intent = Some(DocumentIntent::Split);
                }
            }
            let choice = open_documents(ui, studio, root, menu, &titles);
            choice.or(intent)
        })
        .inner;
    match intent {
        Some(DocumentIntent::Activate(index)) => {
            studio.activate_open_tab(index);
            // A refused script or scene switch can leave another tab active.
            if !root_ui.input(|i| i.pointer.any_click())
                && let Some(active) = studio.files.open_tabs.get(studio.files.active_tab)
            {
                let target = root.with(("tab", active.canonical_path()));
                root_ui.memory_mut(|m| m.request_focus(target));
            }
        }
        Some(DocumentIntent::Close(index)) => studio.request_close_tab(index),
        Some(DocumentIntent::Split) => {
            studio.files.split_script_beside_map = !studio.files.split_script_beside_map;
            if studio.files.split_script_beside_map {
                studio.scripts.surface = WorkspaceSurface::Map;
            }
        }
        None => {}
    }
    if intent.is_some() {
        root_ui.ctx().request_repaint();
    }
}

#[derive(Clone, Copy)]
enum DocumentIntent {
    Activate(usize),
    Close(usize),
    Split,
}

/// All indices are local to the current open-tab slice. Only a path is remembered.
fn document_window(
    total: usize,
    active: usize,
    first: usize,
    available: f32,
    compact: bool,
) -> (std::ops::Range<usize>, f32) {
    let (min, max) = if compact { (131., 193.) } else { (154., 230.) };
    let mut count = 0;
    let mut columns = 0.;
    while count < total && (count == 0 || (columns + 1.) * min <= available) {
        count += 1;
        columns += 1.;
    }
    if count == 0 {
        return (0..0, 0.);
    }
    let active = active.min(total - 1);
    let start = first
        .min(active)
        .min(total - count)
        .max(active.saturating_sub(count - 1));
    (start..start + count, (available / columns).clamp(0., max))
}

fn document_titles(studio: &StudioState) -> Vec<String> {
    // Two branches of the tree can have identical parent and base names.
    // Keep the usual short title unless even the parent failed to distinguish it.
    let mut titles = studio.files.disambiguated_tab_titles();
    let mut seen = std::collections::BTreeSet::new();
    let mut collisions = std::collections::BTreeSet::new();
    for title in &titles {
        if !seen.insert(title) {
            collisions.insert(title.clone());
        }
    }
    for (title, tab) in titles.iter_mut().zip(&studio.files.open_tabs) {
        if collisions.contains(title) {
            tab.canonical_path().clone_into(title);
        }
    }
    titles
}

#[derive(Clone, Copy)]
enum DocumentSurface {
    Strip(Option<egui::TextureId>),
    List,
}

struct DocumentTab<'a> {
    index: usize,
    tab: &'a OpenTabKind,
    title: &'a str,
    active: bool,
    missing: bool,
    dirty: bool,
    errors: usize,
}

impl<'a> DocumentTab<'a> {
    fn new(studio: &'a StudioState, index: usize, title: &'a str) -> Self {
        let tab = &studio.files.open_tabs[index];
        let path = tab.canonical_path();
        let missing = matches!(
            tab,
            OpenTabKind::AssetPreview {
                is_missing: true,
                ..
            }
        ) || studio
            .files
            .entries
            .get(path)
            .is_some_and(|entry| entry.is_missing);
        Self {
            index,
            tab,
            title,
            active: studio.files.active_tab == index,
            missing,
            dirty: studio.is_project_path_dirty(path),
            errors: studio.diagnostics_for_project_path(path).0,
        }
    }

    fn path(&self) -> &str {
        self.tab.canonical_path()
    }

    fn description(&self) -> String {
        let mut label = format!("{} ({})", self.title, self.path());
        if self.dirty {
            label.push_str(", Unsaved");
        }
        if self.missing {
            label.push_str(", Missing");
        }
        if self.errors > 0 {
            label.push_str(&format!(", {} errors", self.errors));
        }
        label
    }

    fn draw(
        &self,
        ui: &mut Ui,
        studio: &StudioState,
        surface: DocumentSurface,
        id: Id,
        rect: Rect,
    ) -> Option<DocumentIntent> {
        use crate::ui::icons::{Glyph, draw};
        let p = palette_for(studio.theme);
        let list = matches!(surface, DocumentSurface::List);
        let can_close = !list && studio.files.open_tabs.len() > 1;
        let mut face = rect;
        if can_close {
            face.max.x -= 29.;
        }
        let tab = ui.interact(face, id, Sense::click());
        let role = if list { Role::MenuItem } else { Role::Tab };
        tab.widget_info(|| WidgetInfo::selected(role, true, self.active, self.description()));
        if list && tab.gained_focus() {
            tab.scroll_to_me(None);
        }
        let close = can_close.then(|| {
            let close = ui.interact(
                Rect::from_min_max(face.right_top(), rect.right_bottom()),
                id.with("close"),
                Sense::click(),
            );
            close.widget_info(|| {
                WidgetInfo::labeled(Role::Button, true, format!("Close tab {}", self.title))
            });
            close
        });
        let hovered = tab.hovered() || close.as_ref().is_some_and(egui::Response::hovered);
        if ui.is_rect_visible(rect) {
            let painter = ui.painter().with_clip_rect(rect);
            if self.active || hovered {
                painter.rect_filled(
                    rect,
                    0.,
                    if self.active {
                        p.bg_selected
                    } else {
                        p.bg_hover
                    },
                );
            }
            if !list && self.active {
                painter.hline(
                    rect.x_range(),
                    rect.bottom() - 1.,
                    Stroke::new(2., p.accent),
                );
            } else if !list && !hovered {
                painter.vline(
                    rect.right() - 0.5,
                    rect.shrink(7.).y_range(),
                    Stroke::new(1., p.border_subtle),
                );
            }
            self.paint(ui, studio, surface, face, hovered);
        }
        paint_focus_ring(ui, &tab, studio.theme);
        if let Some(close) = close {
            let painter = ui.painter().with_clip_rect(close.rect);
            let hot = close.hovered() || close.has_focus();
            if hot {
                painter.rect_filled(close.rect.shrink2(vec2(3., 6.)), 4., p.bg_raised);
            }
            draw(
                &painter,
                Rect::from_center_size(close.rect.center(), vec2(14., 14.)),
                Glyph::Close,
                if hot {
                    p.text_primary
                } else {
                    p.text_secondary
                },
            );
            paint_focus_ring(ui, &close, studio.theme);
            if close
                .on_hover_text(format!("Close {}", self.path()))
                .clicked()
            {
                return Some(DocumentIntent::Close(self.index));
            }
        }
        if !list
            && tab.has_focus()
            && studio.files.pending_close_dirty_tab.is_none()
            && studio.modal.is_none()
            && !studio.command_palette_open
        {
            ui.memory_mut(|m| {
                m.set_focus_lock_filter(
                    id,
                    egui::EventFilter {
                        horizontal_arrows: true,
                        vertical_arrows: false,
                        tab: false,
                        escape: false,
                    },
                )
            });
            let target = ui.input_mut(|i| {
                let last = studio.files.open_tabs.len() - 1;
                let mut pressed = |key| i.consume_key(egui::Modifiers::NONE, key);
                if pressed(Key::Home) {
                    Some(0)
                } else if pressed(Key::End) {
                    Some(last)
                } else if pressed(Key::ArrowLeft) {
                    Some(self.index.saturating_sub(1))
                } else if pressed(Key::ArrowRight) {
                    Some((self.index + 1).min(last))
                } else {
                    None
                }
            });
            if let Some(idx) = target {
                return Some(DocumentIntent::Activate(idx));
            }
        }
        tab.on_hover_text(self.description())
            .clicked()
            .then_some(DocumentIntent::Activate(self.index))
    }
    fn paint(
        &self,
        ui: &Ui,
        studio: &StudioState,
        surface: DocumentSurface,
        face: Rect,
        hovered: bool,
    ) {
        use crate::ui::icons::{Glyph, draw};
        let p = palette_for(studio.theme);
        let painter = ui.painter().with_clip_rect(face);
        let list = matches!(surface, DocumentSurface::List);
        let ink = if self.missing {
            p.error
        } else if self.active || hovered || list {
            p.text_primary
        } else {
            p.text_secondary
        };
        let tint = if self.active {
            p.accent_text
        } else {
            p.text_secondary
        };
        let symbol = Rect::from_center_size(face.left_center() + vec2(17., 0.), vec2(16., 16.));
        if self.missing || self.errors != 0 {
            draw(&painter, symbol, Glyph::Warning, p.error);
        } else {
            match (self.tab, surface) {
                (OpenTabKind::MapScene { .. }, _) => draw(&painter, symbol, Glyph::Scene, tint),
                (OpenTabKind::Script { .. }, _) => {
                    file_symbol(&painter, symbol.center(), ProjectItemKind::Script, tint)
                }
                (OpenTabKind::AssetPreview { kind, .. }, DocumentSurface::Strip(Some(texture))) => {
                    paint_studio_icon_in(ui, Some(texture), symbol, icon_for_item(*kind), 16., tint)
                }
                (OpenTabKind::AssetPreview { kind, .. }, _) => {
                    file_symbol(&painter, symbol.center(), *kind, tint)
                }
            }
        }
        let y = face.center().y - if list { 8. } else { 0. };
        let mut right = face.right() - if list { 10. } else { 4. };
        if self.dirty {
            painter.circle_filled(Pos2::new(right - 4., y), 3.3, p.copper);
            right -= 13.;
        }
        let left = symbol.right() + 6.;
        if list && self.missing {
            right = painter
                .text(
                    Pos2::new(right, y),
                    egui::Align2::RIGHT_CENTER,
                    "Missing",
                    egui::FontId::proportional(12.),
                    p.error,
                )
                .left()
                - 8.;
        } else if self.errors > 0 && right - left >= 60. {
            let number = tree_text(&painter, format!("!{}", self.errors), 12., p.error, 32.);
            right -= number.size().x;
            painter.galley(Pos2::new(right, y - number.size().y * 0.5), number, p.error);
            right -= 5.;
        }
        let name = tree_text(&painter, self.title.to_owned(), 13.5, ink, right - left);
        painter.galley(Pos2::new(left, y - name.size().y * 0.5), name, ink);
        if list {
            let path = tree_text(
                &painter,
                self.path().to_owned(),
                12.,
                p.text_secondary,
                face.right() - left - 8.,
            );
            painter.galley(
                Pos2::new(left, y + 17. - path.size().y * 0.5),
                path,
                p.text_secondary,
            );
        }
    }
}

fn document_control(
    ui: &mut Ui,
    studio: &StudioState,
    id: Id,
    rect: Rect,
    active: bool,
    label: &str,
    split: bool,
) -> egui::Response {
    use crate::ui::icons::{Glyph, draw};
    let p = palette_for(studio.theme);
    let button = ui.interact(rect.shrink2(vec2(0., 3.)), id, Sense::click());
    let painter = ui.painter().with_clip_rect(rect);
    let ink = if active {
        p.accent_text
    } else if button.hovered() {
        p.text_primary
    } else {
        p.text_secondary
    };
    if active || button.hovered() {
        painter.rect_filled(
            button.rect,
            4.,
            if active { p.bg_selected } else { p.bg_hover },
        );
    }
    let (glyph, center, text) = if split {
        (
            Glyph::PanelRight,
            rect.left_center() + vec2(15., 0.),
            rect.left_center() + vec2(29., 0.),
        )
    } else {
        (
            Glyph::Chevron,
            rect.right_center() - vec2(14., 0.),
            rect.left_center() + vec2(9., 0.),
        )
    };
    draw(
        &painter,
        Rect::from_center_size(center, vec2(15., 15.)),
        glyph,
        ink,
    );
    let label = tree_text(&painter, label.to_owned(), 13., ink, rect.width() - 34.);
    painter.galley(text - vec2(0., label.size().y * 0.5), label, ink);
    paint_focus_ring(ui, &button, studio.theme);
    button
}

/// Every open path is reachable even when the strip can fit just one tab.
fn open_documents(
    ui: &mut Ui,
    studio: &StudioState,
    root: Id,
    rect: Rect,
    titles: &[String],
) -> Option<DocumentIntent> {
    let count = titles.len();
    let id = root.with("open-files-menu");
    let open = egui::Popup::is_id_open(ui.ctx(), id);
    let label = if rect.width() < 70. {
        count.to_string()
    } else if rect.width() < 120. {
        format!("More ({count})")
    } else {
        format!("Open files {count}")
    };
    let button = document_control(
        ui,
        studio,
        root.with("open-files"),
        rect,
        open,
        &label,
        false,
    );
    button.widget_info(|| WidgetInfo::labeled(Role::Button, true, &label));
    let area = ui.input(|i| i.content_rect());
    let width = (area.width() - 36.).clamp(162., 392.);
    let height = (area.bottom() - rect.bottom() - 26.).clamp(88., 408.);
    let mut choice = None;
    egui::Popup::from_toggle_button_response(&button)
        .id(id)
        .kind(egui::PopupKind::Menu)
        .align(egui::RectAlign::BOTTOM_END)
        .accessible_name("Open documents")
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .layout(Layout::top_down(Align::Min))
        .width(width + 14.)
        .show(|ui| {
            ui.set_width(width);
            ui.spacing_mut().item_spacing.y = 2.;
            ScrollArea::vertical()
                .id_salt(id)
                .max_height(height)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    for (idx, title) in titles.iter().enumerate() {
                        let doc = DocumentTab::new(studio, idx, title);
                        let (_, bounds) = ui.allocate_space(vec2(ui.available_width(), 43.));
                        if let Some(action) = doc.draw(
                            ui,
                            studio,
                            DocumentSurface::List,
                            id.with(doc.path()),
                            bounds,
                        ) {
                            choice = Some(action);
                            ui.close();
                        }
                    }
                });
        });
    if open && ui.input(|i| i.key_pressed(Key::Escape)) {
        button.request_focus();
    }
    button.on_hover_text(format!("Show all {count} open documents"));
    choice
}

#[cfg(test)]
mod document_tabs {
    use super::*;
    use egui::accesskit::{Action, ActionRequest, TreeId, TreeUpdate};
    use egui::{Context, Event, Modifiers};

    #[test]
    fn activity_rail_focus_uses_view_history_and_keeps_the_tab_on_refusal() {
        use engine_scene::viewport::ViewportOp;
        let ctx = Context::default();
        ctx.enable_accesskit();
        crate::theme::install_studio_fonts(&ctx);
        let mut studio = StudioState::new_with_sample();
        let state = StudioUiInteraction::default();
        let draw = |s: &mut StudioState, events| {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800., 540.))),
                events,
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                draw_left_activity_rail(ui, s, &state);
                if s.controls().files_focus != FileFocus::None {
                    draw_files_panel_contents(ui, &ctx, s, &state);
                }
            });
            out.textures_delta.clear();
            out.platform_output.accesskit_update.unwrap()
        };
        let tabs = studio.files.open_tabs.clone();
        let initial = studio.controls();
        let tree = draw(&mut studio, vec![]);
        let search = click(&tree, Role::Tab, "Filter project files");
        let gesture = studio.start_gesture();
        let revision = studio.view_revision();
        draw(&mut studio, vec![search.clone()]);
        assert_eq!(studio.controls(), initial);
        assert_eq!(studio.view_revision(), revision);
        assert!(!studio.files.request_filter_focus && !studio.files.request_tree_focus);
        studio.undo.end_gesture(gesture);

        let tree = draw(&mut studio, vec![search]);
        assert_eq!(studio.controls().files_focus, FileFocus::Search);
        assert_eq!(studio.view_revision(), revision.checked_add(1).unwrap());
        let focused = || ctx.memory(|m| m.focused());
        assert_eq!(focused(), Some(Id::unique("patina_files_filter_input")));
        let files = click(&tree, Role::Tab, "Project Files explorer");
        let tree = draw(&mut studio, vec![files]);
        assert_eq!(studio.controls().files_focus, FileFocus::Tree);
        assert_eq!(
            focused(),
            Some(Id::unique("patina_files_tree_keyboard_host"))
        );
        draw(
            &mut studio,
            vec![click(&tree, Role::Tab, "Map tools panel")],
        );
        assert_eq!(studio.controls().files_focus, FileFocus::None);
        for target in [FileFocus::Tree, FileFocus::Search, FileFocus::None] {
            studio
                .apply_viewport(&[ViewportOp::Undo {}], studio.view_revision(), false)
                .unwrap();
            draw(&mut studio, vec![]);
            assert_eq!(studio.controls().files_focus, target);
            assert!(!studio.files.request_filter_focus && !studio.files.request_tree_focus);
        }
        assert_eq!(studio.controls(), initial);
        assert_eq!(studio.files.open_tabs, tabs);
        assert_eq!(studio.files.active_tab, 0);
    }

    #[test]
    fn width_and_active_path_bound_a_stable_slice_of_the_existing_order() {
        for (width, compact) in [(143., true), (914., true), (1250., false)] {
            for active in 0..50 {
                let (visible, size) = document_window(50, active, 48, width, compact);
                assert!(visible.contains(&active) && visible.end <= 50);
                assert!(size > 0. && visible.clone().map(|_| size).sum::<f32>() <= width + 0.01);
                for next in visible.clone() {
                    let (after, _) = document_window(50, next, visible.start, width, compact);
                    assert_eq!(after, visible);
                }
            }
        }
        assert!(document_window(50, 49, 0, 914., true).0.len() > 2);
        assert!(document_window(50, 49, 0, 1250., false).0.len() > 5);
    }

    fn frame(
        ctx: &Context,
        studio: &mut StudioState,
        width: f32,
        events: Vec<Event>,
    ) -> TreeUpdate {
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(width, 640.))),
            events,
            ..Default::default()
        };
        let state = StudioUiInteraction::default();
        let mut out = ctx.run_ui(input, |ui| {
            draw_document_tab_bar(ui, studio, &state, width < 1180.)
        });
        out.textures_delta.clear();
        out.platform_output.accesskit_update.unwrap()
    }

    fn click(tree: &TreeUpdate, role: Role, prefix: &str) -> Event {
        let (id, _) = tree
            .nodes
            .iter()
            .find(|(_, node)| {
                node.role() == role && node.label().is_some_and(|t| t.starts_with(prefix))
            })
            .unwrap_or_else(|| panic!("Missing {role:?} {prefix}"));
        Event::AccessKitActionRequest(ActionRequest {
            action: Action::Click,
            target_tree: TreeId::ROOT,
            target_node: *id,
            data: None,
        })
    }

    #[test]
    fn active_long_missing_tab_is_revealed_on_resize_and_keyboard_and_menu_switches() {
        let ctx = Context::default();
        ctx.enable_accesskit();
        let mut studio = StudioState::new_with_sample();
        let last = format!("sprites/{}.png", "glow_".repeat(36));
        let mut paths = vec![
            "north/tiles/tree.png".to_owned(),
            "south/tiles/tree.png".to_owned(),
        ];
        paths.extend((0..35).map(|n| format!("sprites/spark_{n}.png")));
        paths.push(last.clone());
        for path in &paths {
            studio.files.open_or_focus_tab(OpenTabKind::AssetPreview {
                rel_path: path.clone(),
                kind: ProjectItemKind::Sprite,
                is_missing: *path == last,
            });
        }
        let order = studio.files.open_tabs.clone();
        assert_eq!(&document_titles(&studio)[1..=2], &paths[..2]);
        let width = 1024.;
        for width in [1440., width, 320., width] {
            let tree = frame(&ctx, &mut studio, width, vec![]);
            let tab = tree
                .nodes
                .iter()
                .find(|(_, n)| {
                    n.role() == Role::Tab
                        && n.label()
                            .is_some_and(|s| s.contains(&last) && s.contains("Missing"))
                })
                .unwrap();
            let bounds = tab.1.bounds().unwrap();
            assert!(bounds.x0 >= 0. && bounds.x1 <= f64::from(width) && bounds.x1 > bounds.x0);
            assert!(tree.nodes.iter().any(|(_, n)| n.role() == Role::Button
                && n.label().is_some_and(|s| s.starts_with("Close tab glow_"))));
        }
        let tree = frame(&ctx, &mut studio, width, vec![]);
        frame(
            &ctx,
            &mut studio,
            width,
            vec![click(&tree, Role::Tab, "glow_")],
        );
        for (key, index) in [
            (Key::Home, 0),
            (Key::ArrowRight, 1),
            (Key::End, order.len() - 1),
        ] {
            frame(&ctx, &mut studio, width, vec![]);
            let events = [true, false].map(|pressed| Event::Key {
                key,
                pressed,
                repeat: false,
                physical_key: None,
                modifiers: Modifiers::NONE,
            });
            frame(&ctx, &mut studio, width, events.into());
            assert_eq!(studio.files.active_tab, index);
            let tree = frame(&ctx, &mut studio, width, vec![]);
            let path = order[index].canonical_path();
            assert!(
                tree.nodes
                    .iter()
                    .any(|(_, n)| n.role() == Role::Tab
                        && n.label().is_some_and(|s| s.contains(path)))
            );
        }
        let tree = frame(&ctx, &mut studio, width, vec![]);
        frame(
            &ctx,
            &mut studio,
            width,
            vec![click(&tree, Role::Button, "More (")],
        );
        let tree = frame(&ctx, &mut studio, width, vec![]);
        frame(
            &ctx,
            &mut studio,
            width,
            vec![click(&tree, Role::MenuItem, &paths[1])],
        );
        assert_eq!(studio.files.active_tab, 2);
        // Switching back moved the window to the chosen document. The next
        // visible tab also works by mouse after the popup has closed.
        frame(&ctx, &mut studio, width, vec![]);
        let pos = Pos2::new(194., 17.);
        for pressed in [true, false] {
            let pointer = Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            };
            frame(
                &ctx,
                &mut studio,
                width,
                vec![Event::PointerMoved(pos), pointer],
            );
        }
        assert_eq!(studio.files.active_tab, 3);
        assert_eq!(studio.files.open_tabs, order);
    }

    #[test]
    fn split_and_close_keep_the_named_draft_behind_the_existing_guard() {
        let ctx = Context::default();
        ctx.enable_accesskit();
        let mut studio = StudioState::new_with_sample();
        let script = studio
            .attach_behavior_template(
                studio.selected_entity.unwrap(),
                crate::script_workspace::BehaviorTemplateKind::TalkingCharacter,
                true,
            )
            .unwrap();
        studio.open_project_file(&script);
        let text = format!("{}\n# draft\n", studio.scripts.active_doc().unwrap().source);
        studio.update_active_script_source(text.clone());
        let active = studio.files.active_tab;
        let tree = frame(&ctx, &mut studio, 1440., vec![]);
        assert!(tree.nodes.iter().any(|(_, n)| {
            n.role() == Role::Tab
                && n.label()
                    .is_some_and(|s| s.contains(&script) && s.contains("Unsaved"))
        }));
        frame(
            &ctx,
            &mut studio,
            1440.,
            vec![click(
                &tree,
                Role::CheckBox,
                "Show Map and Patina Script side by side",
            )],
        );
        assert!(studio.files.split_script_beside_map);
        assert_eq!(studio.scripts.surface, WorkspaceSurface::Map);
        let tree = frame(&ctx, &mut studio, 1024., vec![]);
        frame(
            &ctx,
            &mut studio,
            1024.,
            vec![click(&tree, Role::Button, "Close tab guide.pscript")],
        );
        assert_eq!(studio.files.pending_close_dirty_tab, Some(active));
        assert_eq!(studio.scripts.drafts.documents[&script].source, text);
        assert!(studio.is_project_path_dirty(&script));
    }
}

/// Minimum outer widths shared with the workspace dock limits, in points.
pub(crate) const SPLIT_MAP_MIN: f32 = 344.;
pub(crate) const SPLIT_SCRIPT_MIN: f32 = 404.;

/// Draw the existing script editor while leaving a usable viewport beside it.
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

    let limit = (root_ui.available_width() - SPLIT_MAP_MIN).clamp(SPLIT_SCRIPT_MIN, 760.);
    Panel::right("patina_side_by_side_script_pane")
        .default_size(520.0)
        .min_size(SPLIT_SCRIPT_MIN)
        .max_size(limit)
        .resizable(true)
        .frame(pane_frame)
        .show(root_ui, |ui| {
            // Compact script header (`guide.pscript` + `[Cards | Text]` + `Open Full` + `Close split`)
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.;
                ui.spacing_mut().button_padding.x = 6.;
                draw_studio_icon(ui, ui_state.icon_tex_id, StudioIcon::Script, 16.0, p.copper);
                // Keep both editor modes, Full view and Close reachable with long names.
                let actions = if err_cnt > 0 { 316. } else { 244. };
                let title = (ui.available_width() - actions).max(44.);
                ui.allocate_ui_with_layout(
                    vec2(title, 28.),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        ui.add(
                            egui::Label::new(semibold(&short_name, 14.).color(p.text_primary))
                                .truncate(),
                        )
                        .on_hover_text(&active_script);
                    },
                );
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
                    } else if kind == ProjectItemKind::InstalledLibrary {
                        built_in_behaviors(ui, studio);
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
                    }

                    ui.add_space(12.0);
                    if ui.button("Return to Map").clicked() {
                        studio.activate_open_tab(0);
                    }
                });
        });
}

/// The built-in library's page: what it holds, why it cannot change, and a copy of any of its
/// behaviors for the project.
fn built_in_behaviors(ui: &mut Ui, studio: &mut StudioState) {
    let p = palette_for(studio.theme);
    ui.label(semibold("Built-in behaviors", 17.0).color(p.text_primary));
    ui.add_space(4.0);
    ui.label(
        RichText::new(
            "These behaviors come with Patina. They are locked so that updating Patina never \
             changes your game. Copy one into your project to change it. The copy is yours: \
             open it from Scripts, edit it, and attach it in the Inspector.",
        )
        .size(13.0)
        .color(p.text_secondary),
    );
    ui.add_space(4.0);
    ui.label(
        RichText::new("For your own reusable set, choose + New > New library… in Files.")
            .size(13.0)
            .color(p.text_secondary),
    );
    ui.add_space(8.0);
    let mut copy = None;
    ScrollArea::vertical()
        .id_salt("patina_built_in_behaviors")
        .max_height((ui.available_height() - 48.0).max(120.0))
        .show(ui, |ui| {
            for kind in BehaviorTemplateKind::ALL {
                ui.separator();
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.set_width((ui.available_width() - 150.0).max(120.0));
                        ui.label(semibold(kind.label(), 14.0).color(p.text_primary));
                        ui.label(
                            RichText::new(kind.summary())
                                .size(12.5)
                                .color(p.text_secondary),
                        );
                    });
                    let button = ui.button("Copy to project");
                    button.widget_info(|| {
                        WidgetInfo::labeled(
                            Role::Button,
                            true,
                            format!("Copy {} to project", kind.label()),
                        )
                    });
                    if button.clicked() {
                        copy = Some(kind);
                    }
                });
            }
        });
    if let Some(kind) = copy
        && let Err(error) = studio.copy_built_in_behavior(kind)
    {
        report(studio, &error);
    }
}

/// Shows why a create was refused, unless the refusal already said so.
fn report(studio: &mut StudioState, error: &engine_scene::SceneSdkError) {
    if studio.last_error_banner.is_none() {
        studio.last_error_banner = Some(plain_words(error));
    }
}

fn plain_words(error: &engine_scene::SceneSdkError) -> String {
    match error {
        engine_scene::SceneSdkError::Io(words) => words.clone(),
        other => other.to_string(),
    }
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
