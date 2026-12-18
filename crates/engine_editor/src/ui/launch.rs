//! Project welcome screen. The lists share Studio's normal open, recovery
//! and template commands, including their checks for unsaved work.

use super::*;
use egui::{Align2, Button, FontId, Response, ScrollArea, TextureId, UiBuilder};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy)]
enum Action {
    Open,
    Create,
    Recent(usize),
    Remove(usize),
    Locate,
    Recover,
    Meadowbrook,
    Crossing,
    Tour,
    Adventure,
    Trial,
    Road,
    Supply,
    Roster,
    Digest,
    Blank,
    Import,
    Help,
    Theme,
    Mode,
    Back,
}

// Installed executables sit next to templates/, except inside the macOS app.
// A local build can also reach the distribution templates in its own checkout.
// Never take a project from the process's working directory.
fn example_path(exe: &Path, folder: &str) -> Option<PathBuf> {
    let bin = exe.parent()?;
    let install = if bin.ends_with("Contents/MacOS") {
        bin.ancestors().nth(3)?
    } else {
        bin
    };
    let project = install.join("templates").join(folder);
    if project.join(engine_scene::project::MANIFEST).is_file() {
        return Some(project);
    }
    let target = bin
        .ancestors()
        .take(5)
        .find(|dir| dir.ends_with("target"))?;
    let source = target.parent()?;
    if !source.join("crates/engine_editor/Cargo.toml").is_file() {
        return None;
    }
    let project = source.join("tools/distribution/templates").join(folder);
    project
        .join(engine_scene::project::MANIFEST)
        .is_file()
        .then_some(project)
}

fn open_example(studio: &mut StudioState, folder: &str) {
    let root = std::env::current_exe()
        .ok()
        .and_then(|exe| example_path(&exe, folder));
    if let Some(root) = root {
        match studio.open_project_directory(&root) {
            Ok(()) if matches!(studio.modal, Some(StudioModal::StartScreen)) => {
                studio.cancel_modal()
            }
            Ok(()) => {}
            Err(error) => {
                studio.last_error_banner = Some(format!("Cannot open {}. {error}", root.display()))
            }
        }
    } else if folder == "Meadowbrook" {
        studio.request_open_sample();
    } else {
        studio.last_error_banner = Some(format!(
            "Copy templates/{folder} from the Patina download, then choose Open project and select the copy."
        ));
    }
}

impl Action {
    fn run(self, studio: &mut StudioState, state: &mut StudioUiInteraction) {
        match self {
            Self::Open | Self::Create => {
                studio.cancel_modal();
                state.new_project.begin(matches!(self, Self::Create));
            }
            Self::Recent(index) => {
                let path = studio.recent_projects[index].path.clone();
                let _ = studio.open_recent_project_entry(path, Some(index));
            }
            Self::Remove(index) => {
                studio.remove_recent_project(index);
                studio.locating_recent_index = None;
            }
            Self::Locate => {
                if let Some((index, path)) = studio.locating_recent_index.clone() {
                    let _ = studio.locate_recent_project(index, path);
                }
            }
            Self::Recover => {
                let _ = studio.request_recover_autosave();
            }
            Self::Meadowbrook => open_example(studio, "Meadowbrook"),
            Self::Crossing => open_example(studio, "FireflyCrossing"),
            Self::Tour => {
                studio.request_open_sample();
                if studio.modal.is_none() {
                    studio.open_modal(StudioModal::ControlsHelp);
                }
            }
            Self::Adventure => studio.request_open_sample(),
            Self::Trial => studio.request_open_trial_template(),
            Self::Road => studio.request_open_approach_template(),
            Self::Supply => studio.request_open_supply_template(),
            Self::Roster => studio.request_open_roster_template(),
            Self::Digest => studio.request_open_digest_template(),
            Self::Blank => studio.execute_command_action(CommandAction::NewBlankScene),
            Self::Import => studio.execute_command_action(CommandAction::ImportLdtkModal),
            Self::Help => studio.open_modal(StudioModal::ControlsHelp),
            Self::Theme => studio.execute_command_action(CommandAction::ToggleTheme),
            Self::Mode => studio.execute_command_action(CommandAction::ToggleUiMode),
            Self::Back => studio.cancel_modal(),
        }
    }
}

pub(super) fn draw(
    root_ui: &mut Ui,
    ctx: &egui::Context,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    atlas_tex_id: TextureId,
    compact_width: bool,
) {
    let theme = studio.theme;
    let p = palette_for(theme);
    let background = match theme {
        StudioTheme::PatinaDark => Color32::from_rgb(14, 28, 32),
        StudioTheme::PatinaLight => p.bg_panel,
    };
    let mut action = None;
    egui::CentralPanel::default()
        .frame(Frame::NONE.fill(background))
        .show(root_ui, |ui| {
            let available = ui.max_rect();
            let short = available.height() < 620.0;
            let pad = if short { 16.0 } else { 36.0 };
            let width =
                (available.width() - if compact_width { 52.0 } else { 108.0 }).clamp(1.0, 1160.0);
            let height = (available.height() - 2.0 * pad).clamp(1.0, 850.0);
            let bounds = Rect::from_center_size(available.center(), vec2(width, height));
            let header =
                Rect::from_min_size(bounds.min, vec2(width, if short { 52.0 } else { 76.0 }));
            let footer =
                Rect::from_min_size(bounds.left_bottom() - vec2(0.0, 36.0), vec2(width, 36.0));
            let upper = header.bottom() + pad;
            let lower = footer.top() - pad;
            let line = Stroke::new(1.0, p.border_default);
            ui.painter().hline(bounds.x_range(), upper, line);
            ui.painter().hline(bounds.x_range(), lower, line);
            let split = bounds.left() + (width * 0.425).round();
            let content = Rect::from_min_max(
                Pos2::new(bounds.left(), upper + pad),
                Pos2::new(bounds.right(), lower - pad),
            );
            ui.painter().vline(split, content.y_range(), line);
            let mut left = content;
            let mut right = content;
            left.max.x = split - pad;
            right.min.x = split + pad;

            let column = |rect| {
                UiBuilder::new()
                    .max_rect(rect)
                    .layout(Layout::top_down(Align::Min))
            };
            let row = |rect| {
                UiBuilder::new()
                    .max_rect(rect)
                    .layout(Layout::left_to_right(Align::Center))
            };
            ui.scope_builder(row(header), |ui| {
                brand(ui, ui_state, theme, short, &mut action);
            });
            ui.scope_builder(column(left), |ui| {
                recents(ui, studio, ui_state.icon_tex_id, &mut action);
            });
            ui.scope_builder(column(right), |ui| {
                examples(ui, studio, atlas_tex_id, short, &mut action);
            });
            ui.scope_builder(row(footer), |ui| {
                footer_actions(ui, studio, &mut action);
            });
        });
    if !ui_state.new_project.is_open() && !studio.command_palette_open {
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::F1)) {
            action = Some(Action::Help);
        }
        if let Some(action) = action {
            action.run(studio, ui_state);
        }
    }
}

fn brand(
    ui: &mut Ui,
    state: &StudioUiInteraction,
    theme: StudioTheme,
    short: bool,
    action: &mut Option<Action>,
) {
    let p = palette_for(theme);
    let size = if short { 46.0 } else { 64.0 };
    ui.spacing_mut().item_spacing.x = 14.0;
    if let Some(Ok(mark)) = &state.brand {
        ui.image((mark.id(), vec2(size, size)));
    }
    ui.label(semibold("Patina Studio", if short { 24.0 } else { 32.0 }).color(p.text_primary));
    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
        let create = ui.add(
            Button::new(semibold("+  New project", 15.0).color(p.text_on_copper))
                .fill(p.copper)
                .stroke(Stroke::NONE)
                .min_size(vec2(154.0, 42.0)),
        );
        create.widget_info(|| WidgetInfo::labeled(Role::Button, true, "New empty project…"));
        if activated(ui, &create, theme) {
            *action = Some(Action::Create);
        }
        let open = ui.add(
            Button::new(semibold("Open project", 15.0).color(p.text_primary))
                .stroke(Stroke::new(1.0, p.border_control))
                .min_size(vec2(144.0, 42.0)),
        );
        open.widget_info(|| WidgetInfo::labeled(Role::Button, true, "Open project directory"));
        if activated(ui, &open, theme) {
            *action = Some(Action::Open);
        }
    });
}

fn activated(ui: &Ui, response: &Response, theme: StudioTheme) -> bool {
    if response.gained_focus() {
        response.scroll_to_me(None);
    }
    paint_focus_ring(ui, response, theme);
    response.clicked()
}

fn footer_actions(ui: &mut Ui, studio: &StudioState, action: &mut Option<Action>) {
    let theme = studio.theme;
    let p = palette_for(theme);
    let back = ui.add(
        Button::new(semibold("Keep current map  ·  Esc", 14.0).color(p.accent_text)).frame(false),
    );
    back.widget_info(|| {
        WidgetInfo::labeled(
            Role::Button,
            true,
            "Close Start Screen and keep current map",
        )
    });
    if activated(ui, &back, theme) {
        *action = Some(Action::Back);
    }
    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
        let help = ui.add(Button::new("Controls  ·  F1").frame(false));
        help.widget_info(|| WidgetInfo::labeled(Role::Button, true, "Controls & Quick Tour (F1)"));
        if activated(ui, &help, theme) {
            *action = Some(Action::Help);
        }
        let label = match theme {
            StudioTheme::PatinaDark => "Light",
            StudioTheme::PatinaLight => "Dark",
        };
        let toggle = ui.add(Button::new(label).frame(false));
        if activated(ui, &toggle, theme) {
            *action = Some(Action::Theme);
        }
        toggle.on_hover_text("Switch theme");
        ui.separator();
        for (mode, label) in [(UiMode::Advanced, "Advanced"), (UiMode::Simple, "Simple")] {
            let control = ui.selectable_label(mode == studio.ui_mode, label);
            if activated(ui, &control, theme) && studio.ui_mode != mode {
                *action = Some(Action::Mode);
            }
        }
    });
}

fn recents(
    ui: &mut Ui,
    studio: &mut StudioState,
    icons: Option<TextureId>,
    action: &mut Option<Action>,
) {
    let theme = studio.theme;
    let p = palette_for(theme);
    ui.horizontal(|ui| {
        ui.label(semibold("Recent projects", 19.0).color(p.text_primary));
    });
    ui.add_space(8.0);
    ScrollArea::vertical()
        .id_salt("start_recent_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if let Some(message) = &studio.last_error_banner {
                ui.colored_label(p.error, message);
            }
            if let Some(recovery) = studio.autosave_recovery() {
                match recovery {
                    Ok(()) => {
                        let button =
                            ui.button(RichText::new("Recovery copy available").color(p.info));
                        if activated(ui, &button, theme) {
                            *action = Some(Action::Recover);
                        }
                    }
                    Err(reason) => {
                        ui.colored_label(p.warning, reason);
                    }
                }
            }
            if studio.recent_projects.is_empty() {
                empty_recents(ui, theme);
            }
            let locating = &mut studio.locating_recent_index;
            for (index, entry) in studio.recent_projects.iter().enumerate() {
                let sense = if entry.is_missing {
                    Sense::hover()
                } else {
                    Sense::click()
                };
                let (slot, row) = ui.allocate_exact_size(vec2(ui.available_width(), 58.0), sense);
                let hot = row.hovered() || row.has_focus();
                if hot && !entry.is_missing {
                    ui.painter().rect_filled(slot, 6, p.bg_hover);
                }
                let tint = if entry.is_missing {
                    p.warning
                } else {
                    p.accent_text
                };
                let icon = if entry.is_missing {
                    StudioIcon::Warning
                } else {
                    StudioIcon::Folder
                };
                let start = if icons.is_some() { 42.0 } else { 8.0 };
                paint_studio_icon_in(
                    ui,
                    icons,
                    Rect::from_center_size(slot.left_center() + vec2(18.0, 0.0), vec2(22.0, 22.0)),
                    icon,
                    22.0,
                    tint,
                );
                let text =
                    Rect::from_min_max(slot.min + vec2(start, 0.0), slot.max - vec2(10.0, 0.0));
                line(
                    ui,
                    text,
                    -10.0,
                    &entry.name,
                    bold(15.0),
                    if entry.is_missing {
                        p.warning
                    } else {
                        p.text_primary
                    },
                );
                line(
                    ui,
                    text,
                    11.0,
                    &entry.path,
                    FontId::proportional(13.0),
                    p.text_secondary,
                );
                if entry.is_missing {
                    row.widget_info(|| {
                        WidgetInfo::labeled(
                            Role::Label,
                            true,
                            format!("Missing project {} ({})", entry.name, entry.path),
                        )
                    });
                    row.on_hover_text(&entry.path);
                    if let Some((selected, path)) = locating
                        && *selected == index
                    {
                        let editor = ui.add(
                            egui::TextEdit::singleline(path)
                                .id(Id::unique("locate_recent_input"))
                                .desired_width(f32::INFINITY)
                                .hint_text("New path on disk…"),
                        );
                        let submit = editor.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                        paint_focus_ring(ui, &editor, theme);
                        ui.horizontal(|ui| {
                            let open = ui.button("Open located");
                            if activated(ui, &open, theme) || submit {
                                *action = Some(Action::Locate);
                            }
                            if ui.button("Cancel").clicked() {
                                *locating = None;
                            }
                        });
                    } else {
                        ui.horizontal(|ui| {
                            ui.add_space(start - ui.spacing().item_spacing.x);
                            let locate = ui.button("Locate…");
                            locate.widget_info(|| {
                                WidgetInfo::labeled(
                                    Role::Button,
                                    true,
                                    format!("Locate {}", entry.name),
                                )
                            });
                            if activated(ui, &locate, theme) {
                                *locating = Some((index, entry.path.clone()));
                                ui.ctx().memory_mut(|m| {
                                    m.request_focus(Id::unique("locate_recent_input"))
                                });
                            }
                            let remove = ui.add(Button::new("Remove").frame(false));
                            remove.widget_info(|| {
                                WidgetInfo::labeled(
                                    Role::Button,
                                    true,
                                    format!("Remove {} from recent", entry.name),
                                )
                            });
                            if activated(ui, &remove, theme) {
                                *action = Some(Action::Remove(index));
                            }
                        });
                    }
                } else {
                    row.widget_info(|| {
                        WidgetInfo::labeled(
                            Role::Button,
                            true,
                            format!("Open recent project {} ({})", entry.name, entry.path),
                        )
                    });
                    if activated(ui, &row, theme) {
                        *action = Some(Action::Recent(index));
                    }
                    row.on_hover_cursor(egui::CursorIcon::PointingHand)
                        .on_hover_text(format!("{}\n{}", entry.path, entry.opened_label));
                }
                ui.separator();
            }
        });
}

// Folded map on an empty desk. Drawn in viewport points for both color schemes.
fn empty_recents(ui: &mut Ui, theme: StudioTheme) {
    let p = palette_for(theme);
    ui.add_space((ui.available_height() * 0.17).min(72.0));
    ui.vertical_centered(|ui| {
        let (rect, _) = ui.allocate_exact_size(vec2(132.0, 90.0), Sense::hover());
        let point = |x, y| rect.min + vec2(x, y);
        let sheet = [(10., 23.), (48., 10.), (84., 23.), (122., 10.)];
        for (i, pair) in sheet.windows(2).enumerate() {
            let (ax, ay) = pair[0];
            let (bx, by) = pair[1];
            ui.painter().add(egui::Shape::convex_polygon(
                vec![
                    point(ax, ay),
                    point(bx, by),
                    point(bx, by + 52.),
                    point(ax, ay + 52.),
                ],
                if i == 1 { p.selection } else { p.bg_selected },
                Stroke::new(1.2, p.accent),
            ));
        }
        let route = vec![
            point(23., 57.),
            point(48., 37.),
            point(84., 55.),
            point(105., 35.),
        ];
        ui.painter().circle_filled(route[0], 3., p.accent_text);
        ui.painter().circle_filled(route[3], 6., p.copper);
        ui.painter()
            .add(egui::Shape::line(route, Stroke::new(2., p.accent_text)));
        ui.add_space(4.);
        ui.label(RichText::new("No recent projects yet").color(p.text_secondary));
    });
}

fn bold(size: f32) -> FontId {
    FontId::new(
        size,
        egui::FontFamily::Name(crate::theme::INTER_SEMIBOLD_FAMILY.into()),
    )
}

// Give long file paths and project names the available space on their own line.
// The accessible name and hover text always carry the full string.
fn line(ui: &Ui, area: Rect, y: f32, text: &str, font: FontId, color: Color32) {
    let mut job = egui::text::LayoutJob::simple_singleline(text.to_owned(), font, color);
    job.wrap = egui::text::TextWrapping::truncate_at_width(area.width().max(1.0));
    let galley = ui.painter().layout_job(job);
    let pos = area.left_center() + vec2(0.0, y - galley.size().y * 0.5);
    ui.painter().with_clip_rect(area).galley(pos, galley, color);
}

type Entry = (&'static str, &'static str, AtlasUv, Action);

const MAPS: &[Entry] = &[
    (
        "Meadowbrook",
        "Explore a village and talk to Rowan",
        atlas_uvs::COTTAGE,
        Action::Meadowbrook,
    ),
    (
        "Firefly Crossing",
        "Cross a creek on an isometric map",
        atlas_uvs::OAK_TREE,
        Action::Crossing,
    ),
    (
        "Top-down adventure",
        "Player, cottage & starter tiles",
        atlas_uvs::PLAYER_SOUTH,
        Action::Adventure,
    ),
    (
        "Gated 3v3 trial",
        "Steward, ledger & 5 guard rules",
        atlas_uvs::WAYSTONE,
        Action::Trial,
    ),
    (
        "Approach road",
        "Seen gate & 3-line signpost",
        atlas_uvs::SIGNPOST,
        Action::Road,
    ),
    (
        "Supply counter",
        "Coin-checked shop & free rest",
        atlas_uvs::NPC_GUIDE,
        Action::Supply,
    ),
    (
        "Party / Roster gate",
        "Squad swap, pages & inspect",
        atlas_uvs::PORTAL_PAD,
        Action::Roster,
    ),
    (
        "Reconnect digest",
        "While You Were Away & resume",
        atlas_uvs::BOULDER,
        Action::Digest,
    ),
    (
        "Empty map",
        "Blank 20 x 12 starter grid",
        atlas_uvs::palette_tile(1),
        Action::Blank,
    ),
    (
        "Import LDtk level",
        "Import .ldtk layers & entities",
        atlas_uvs::palette_tile(4),
        Action::Import,
    ),
];

const TUTORIALS: &[Entry] = &[
    (
        "Paint your first path",
        "Tiles",
        atlas_uvs::palette_tile(3),
        Action::Tour,
    ),
    (
        "Make a character talk",
        "Scripts",
        atlas_uvs::NPC_GUIDE,
        Action::Tour,
    ),
    (
        "Build a gated 3v3 trial",
        "Guard rules",
        atlas_uvs::WAYSTONE,
        Action::Trial,
    ),
    (
        "Tease a future road",
        "Signposts",
        atlas_uvs::SIGNPOST,
        Action::Road,
    ),
    (
        "Price a supply counter",
        "Shops",
        atlas_uvs::NPC_GUIDE,
        Action::Supply,
    ),
    (
        "Swap a party roster",
        "Squads",
        atlas_uvs::PORTAL_PAD,
        Action::Roster,
    ),
    (
        "Build a reconnect digest",
        "Resuming play",
        atlas_uvs::BOULDER,
        Action::Digest,
    ),
    (
        "Play, test and fix a problem",
        "Play and Problems",
        atlas_uvs::PLAYER_SOUTH,
        Action::Tour,
    ),
];

fn examples(
    ui: &mut Ui,
    studio: &mut StudioState,
    atlas: TextureId,
    short: bool,
    action: &mut Option<Action>,
) {
    let theme = studio.theme;
    let p = palette_for(theme);
    let mut reset_scroll = false;
    ui.horizontal(|ui| {
        ui.label(semibold("Examples", 19.0).color(p.text_primary));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            for filter in ["Tutorials", "Maps", "All"] {
                let selected = studio.start_category_filter == filter
                    || (filter == "All" && studio.start_category_filter.is_empty());
                let tab = ui.selectable_label(selected, filter);
                if activated(ui, &tab, theme) && !selected {
                    filter.clone_into(&mut studio.start_category_filter);
                    reset_scroll = true;
                }
            }
        });
    });
    ui.add_space(3.0);
    let search = ui.add(
        egui::TextEdit::singleline(&mut studio.start_search_query)
            .id(Id::unique("patina_start_search_input"))
            .desired_width(f32::INFINITY)
            .margin(Margin::symmetric(12, 8))
            .hint_text("Search examples"),
    );
    search
        .widget_info(|| WidgetInfo::labeled(Role::Search, true, "Search templates and tutorials"));
    if ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, Key::F)) {
        search.request_focus();
    }
    paint_focus_ring(ui, &search, theme);
    reset_scroll |= search.changed();
    ui.add_space(4.0);
    let query = studio.start_search_query.trim().to_lowercase();
    let just_opened = std::mem::take(&mut studio.start_screen_just_opened);
    let mut first = true;
    ScrollArea::vertical()
        .id_salt("start_examples")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 4.0;
            ui.add_space(6.0);
            for (category, entries) in [("Maps", MAPS), ("Tutorials", TUTORIALS)] {
                let filter = studio.start_category_filter.as_str();
                if !matches!(filter, "" | "All") && filter != category {
                    continue;
                }
                let mut heading = category == "Tutorials" && filter != category;
                for &entry in entries {
                    let (title, detail, _, _) = entry;
                    if !query.is_empty()
                        && !format!("{title} {detail}").to_lowercase().contains(&query)
                    {
                        continue;
                    }
                    if heading {
                        ui.add_space(10.0);
                        ui.label(semibold("Tutorials", 16.0).color(p.accent_text));
                        heading = false;
                    }
                    if first && (reset_scroll || just_opened) {
                        ui.scroll_to_cursor(Some(Align::Min));
                    }
                    example(ui, entry, theme, atlas, short, just_opened && first, action);
                    first = false;
                }
            }
            if first {
                if just_opened {
                    search.request_focus();
                }
                ui.label(RichText::new("No matching examples").color(p.text_secondary));
                if ui.button("Clear filters").clicked() {
                    studio.start_search_query.clear();
                    studio.start_category_filter.clear();
                    search.request_focus();
                }
            }
        });
}

fn example(
    ui: &mut Ui,
    (title, detail, art, target): Entry,
    theme: StudioTheme,
    atlas: TextureId,
    short: bool,
    focus: bool,
    action: &mut Option<Action>,
) {
    let p = palette_for(theme);
    let height = if short { 54.0 } else { 62.0 };
    let (slot, _) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
    let mut hit = slot.shrink2(vec2(7., 1.));
    let village = matches!(target, Action::Meadowbrook);
    if village {
        hit.max.x -= 80.0;
    }
    let id = if village {
        Id::unique("patina_start_open_sample_btn")
    } else {
        ui.scope_id().with(title)
    };
    let row = ui.interact(hit, id, Sense::click());
    if focus {
        row.request_focus();
    }
    row.widget_info(|| {
        let label = match target {
            Action::Meadowbrook => "Open sample (Meadowbrook)".to_owned(),
            Action::Crossing => "Open Firefly Crossing project".to_owned(),
            _ => format!("{title} — {detail}"),
        };
        WidgetInfo::labeled(Role::Button, true, label)
    });
    if row.hovered() || row.has_focus() {
        ui.painter().rect_filled(
            hit,
            6,
            if row.has_focus() {
                p.bg_selected
            } else {
                p.bg_hover
            },
        );
    }
    let thumb = Rect::from_center_size(hit.left_center() + vec2(34., 0.), vec2(60., 42.));
    paint_start_template_icon_2x(ui, thumb, atlas, art);
    let mut labels = hit;
    labels.min.x += 72.;
    labels.max.x -= 20.;
    line(ui, labels, -10.0, title, bold(15.0), p.text_primary);
    line(
        ui,
        labels,
        11.0,
        detail,
        FontId::proportional(13.0),
        p.text_secondary,
    );
    let arrow = hit.right_center() - vec2(13., 0.);
    ui.painter().add(egui::Shape::line(
        vec![
            arrow - vec2(3., 5.),
            arrow + vec2(2., 0.),
            arrow + vec2(-3., 5.),
        ],
        Stroke::new(1.5, p.text_tertiary),
    ));
    if activated(ui, &row, theme) {
        *action = Some(target);
    }
    let row = row.on_hover_cursor(egui::CursorIcon::PointingHand);
    if matches!(target, Action::Meadowbrook | Action::Crossing) {
        row.on_hover_text("Open the example in place. To keep the original, copy its folder first and choose Open project.");
    }
    if village {
        let tour_rect = Rect::from_center_size(hit.right_center() + vec2(47., 0.), vec2(64., 32.));
        let tour = ui.interact(tour_rect, ui.scope_id().with("quick-tour"), Sense::click());
        tour.widget_info(|| {
            WidgetInfo::labeled(
                Role::Button,
                true,
                "Open Meadowbrook sample with Quick Tour",
            )
        });
        ui.painter().rect_stroke(
            tour_rect,
            6,
            Stroke::new(
                1.,
                if tour.hovered() {
                    p.accent
                } else {
                    p.border_control
                },
            ),
            StrokeKind::Inside,
        );
        ui.painter().text(
            tour_rect.center(),
            Align2::CENTER_CENTER,
            "Tour",
            bold(13.),
            p.accent_text,
        );
        if activated(ui, &tour, theme) {
            *action = Some(Action::Tour);
        }
        tour.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
}
