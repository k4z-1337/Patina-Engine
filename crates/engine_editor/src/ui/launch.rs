//! Project welcome screen. The lists share Studio's normal open, recovery
//! and template commands, including their checks for unsaved work.

use super::*;
use crate::ui::new_project::AfterOpen;
use egui::{Align2, Button, FontId, Response, ScrollArea, TextureId, UiBuilder};
use engine_scene::{project::Template, starter::maps::Sample};
use std::path::Path;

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
    Errand,
    Practice,
    Blank,
    Import,
    Help,
    Theme,
    Mode,
    Back,
}

impl Action {
    fn run(self, studio: &mut StudioState, state: &mut StudioUiInteraction) {
        let cold = !studio.has_open_workspace();
        let unrooted_clean = cold && !studio.has_any_unsaved_changes();
        let unrooted_dirty = cold && studio.has_any_unsaved_changes();
        let return_welcome = studio.should_return_to_welcome();
        match self {
            Self::Open | Self::Create => {
                if unrooted_dirty {
                    let pending = if matches!(self, Self::Create) {
                        crate::state::PendingDestructiveAction::NewProject {
                            template: None,
                            sample: None,
                        }
                    } else {
                        crate::state::PendingDestructiveAction::OpenProject { path: None }
                    };
                    studio.open_modal(StudioModal::UnsavedChangesPrompt { pending });
                } else {
                    studio.dismiss_modal_for_picker();
                    state
                        .new_project
                        .begin_from_welcome(matches!(self, Self::Create), return_welcome);
                }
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
            // A template opens as the person's own copy, in a folder they choose, through the
            // same creation draft MCP's project_create stages; the bundled copy is never opened.
            Self::Meadowbrook | Self::Crossing => {
                let template = if matches!(self, Self::Meadowbrook) {
                    Template::Meadowbrook
                } else {
                    Template::FireflyCrossing
                };
                if unrooted_dirty {
                    studio.open_modal(StudioModal::UnsavedChangesPrompt {
                        pending: crate::state::PendingDestructiveAction::NewProject {
                            template: Some(template),
                            sample: None,
                        },
                    });
                } else {
                    studio.dismiss_modal_for_picker();
                    state
                        .new_project
                        .begin_template_from_welcome(template, return_welcome);
                }
            }
            Self::Tour => {
                if return_welcome || unrooted_clean {
                    studio.dismiss_modal_for_picker();
                    state.new_project.begin_sample(
                        Sample::MeadowbrookSample,
                        Some(AfterOpen::ControlsHelp),
                        return_welcome,
                    );
                } else {
                    studio.request_open_sample();
                    if studio.modal.is_none() {
                        studio.open_modal(StudioModal::ControlsHelp);
                    }
                }
            }
            Self::Adventure => {
                if return_welcome || unrooted_clean {
                    studio.dismiss_modal_for_picker();
                    state
                        .new_project
                        .begin_sample(Sample::MeadowbrookSample, None, return_welcome);
                } else {
                    studio.request_open_sample();
                }
            }
            Self::Trial => {
                if return_welcome || unrooted_clean {
                    studio.dismiss_modal_for_picker();
                    state
                        .new_project
                        .begin_sample(Sample::TrialCourtyard, None, return_welcome);
                } else {
                    studio.request_open_trial_template();
                }
            }
            Self::Road => {
                if return_welcome || unrooted_clean {
                    studio.dismiss_modal_for_picker();
                    state
                        .new_project
                        .begin_sample(Sample::ApproachRoad, None, return_welcome);
                } else {
                    studio.request_open_approach_template();
                }
            }
            Self::Supply => {
                if return_welcome || unrooted_clean {
                    studio.dismiss_modal_for_picker();
                    state
                        .new_project
                        .begin_sample(Sample::SupplyWaystation, None, return_welcome);
                } else {
                    studio.request_open_supply_template();
                }
            }
            Self::Roster => {
                if return_welcome || unrooted_clean {
                    studio.dismiss_modal_for_picker();
                    state
                        .new_project
                        .begin_sample(Sample::RosterGate, None, return_welcome);
                } else {
                    studio.request_open_roster_template();
                }
            }
            Self::Digest => {
                if return_welcome || unrooted_clean {
                    studio.dismiss_modal_for_picker();
                    state
                        .new_project
                        .begin_sample(Sample::ReconnectDigest, None, return_welcome);
                } else {
                    studio.request_open_digest_template();
                }
            }
            Self::Errand => {
                if return_welcome || unrooted_clean {
                    studio.dismiss_modal_for_picker();
                    state
                        .new_project
                        .begin_sample(Sample::ErrandNoticeBoard, None, return_welcome);
                } else {
                    studio.request_open_errand_template();
                }
            }
            Self::Practice => {
                if return_welcome || unrooted_clean {
                    studio.dismiss_modal_for_picker();
                    state
                        .new_project
                        .begin_sample(Sample::PracticeTrial, None, return_welcome);
                } else {
                    studio.request_open_practice_trial_template();
                }
            }
            Self::Blank => {
                if return_welcome || unrooted_clean {
                    studio.dismiss_modal_for_picker();
                    state.new_project.begin_blank_from_welcome(return_welcome);
                } else {
                    studio.execute_command_action(CommandAction::NewBlankScene);
                }
            }
            Self::Import => {
                if return_welcome || unrooted_clean {
                    studio.dismiss_modal_for_picker();
                    state
                        .new_project
                        .begin_for_ldtk_from_welcome(return_welcome);
                } else {
                    studio.execute_command_action(CommandAction::ImportLdtkModal);
                }
            }
            Self::Help => {
                state.return_to_start_screen = return_welcome;
                studio.open_modal(StudioModal::ControlsHelp);
            }
            Self::Theme => studio.execute_command_action(CommandAction::ToggleTheme),
            Self::Mode => studio.execute_command_action(CommandAction::ToggleUiMode),
            Self::Back => {
                if !return_welcome {
                    studio.cancel_modal();
                }
            }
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
            // Zoom can leave less height than the header and footer together.
            // Let the whole surface scroll, including both sets of actions.
            if available.width() < 720. || available.height() < 360. {
                stacked(ui, studio, ui_state, atlas_tex_id, &mut action);
                return;
            }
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
                recents(ui, studio, ui_state.icon_tex_id, false, &mut action);
            });
            ui.scope_builder(column(right), |ui| {
                examples(ui, studio, atlas_tex_id, short, false, &mut action);
            });
            ui.scope_builder(row(footer), |ui| {
                footer_actions(ui, studio, false, &mut action);
            });
        });
    if matches!(studio.modal, Some(StudioModal::StartScreen))
        && !ui_state.new_project.is_open()
        && !studio.command_palette_open
    {
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::F1)) {
            action = Some(Action::Help);
        }
        if let Some(action) = action {
            action.run(studio, ui_state);
        }
    }
}

fn stacked(
    ui: &mut Ui,
    studio: &mut StudioState,
    state: &StudioUiInteraction,
    atlas: TextureId,
    action: &mut Option<Action>,
) {
    let opening = studio.start_screen_just_opened;
    let mut scroll = ScrollArea::vertical()
        .id_salt("start_stacked")
        .min_scrolled_height(1.)
        .auto_shrink([false, false]);
    if opening {
        scroll = scroll.vertical_scroll_offset(0.);
    }
    scroll.show(ui, |ui| {
        Frame::NONE
            .inner_margin(Margin {
                left: 10,
                right: 16,
                top: 6,
                bottom: 10,
            })
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing = vec2(6., 6.);
                ui.horizontal(|ui| {
                    let width = (ui.available_width() - ui.spacing().item_spacing.x) * 0.5;
                    let p = palette_for(studio.theme);
                    let open = ui.add_sized(
                        [width, 36.],
                        Button::new(semibold("Open project", 13.).color(p.text_primary))
                            .stroke(Stroke::new(1., p.border_control)),
                    );
                    open.widget_info(|| {
                        WidgetInfo::labeled(Role::Button, true, "Open project directory")
                    });
                    if opening {
                        open.request_focus();
                    }
                    if activated(ui, &open, studio.theme) {
                        *action = Some(Action::Open);
                    }
                    let create = ui.add_sized(
                        [width, 36.],
                        Button::new(semibold("New project", 13.).color(p.text_on_copper))
                            .fill(p.copper)
                            .stroke(Stroke::NONE),
                    );
                    create.widget_info(|| WidgetInfo::labeled(Role::Button, true, "New project…"));
                    if activated(ui, &create, studio.theme) {
                        *action = Some(Action::Create);
                    }
                });
                recents(ui, studio, state.icon_tex_id, true, action);
                ui.separator();
                examples(ui, studio, atlas, true, true, action);
                ui.separator();
                footer_actions(ui, studio, true, action);
            });
    });
}

// No nested wheel or focus targets in the scrolling single column.
fn list(ui: &mut Ui, id: &'static str, stacked: bool, contents: impl FnOnce(&mut Ui)) {
    if stacked {
        ui.push_id(id, contents);
    } else {
        ScrollArea::vertical()
            .id_salt(id)
            .auto_shrink([false, false])
            .show(ui, contents);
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
        create.widget_info(|| WidgetInfo::labeled(Role::Button, true, "New project…"));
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

fn footer_actions(ui: &mut Ui, studio: &StudioState, stacked: bool, action: &mut Option<Action>) {
    let theme = studio.theme;
    let p = palette_for(theme);
    if !studio.should_return_to_welcome() {
        let back = ui.add(
            Button::new(semibold("Keep current map  ·  Esc", 14.0).color(p.accent_text))
                .frame(false),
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
    }
    let options = |ui: &mut Ui| {
        let help = ui.add(Button::new("Controls  ·  F1").frame(false));
        help.widget_info(|| WidgetInfo::labeled(Role::Button, true, "Controls & Quick Tour (F1)"));
        if activated(ui, &help, theme) {
            *action = Some(Action::Help);
        }
        if !stacked {
            ui.separator();
        }
        let label = match theme {
            StudioTheme::PatinaDark => "Light theme",
            StudioTheme::PatinaLight => "Dark theme",
        };
        let toggle = ui.add(Button::new(label).frame(false));
        if activated(ui, &toggle, theme) {
            *action = Some(Action::Theme);
        }
        toggle.on_hover_text("Switch theme");
        if !stacked {
            ui.separator();
        }
        for (mode, label) in [(UiMode::Advanced, "Advanced"), (UiMode::Simple, "Simple")] {
            let control = ui.selectable_label(mode == studio.ui_mode, label);
            if activated(ui, &control, theme) && studio.ui_mode != mode {
                *action = Some(Action::Mode);
            }
        }
    };
    if stacked {
        ui.horizontal_wrapped(options);
    } else {
        ui.with_layout(Layout::right_to_left(Align::Center), options);
    }
}

// Use the same lexical path as recovery. Resolving the path here would
// perform extra disk reads and could change which sidecar a link names.
fn recovery_source(scene: &Path) -> (String, String) {
    let copy = engine_scene::document::autosave_path_for(scene);
    let name = copy.file_name().unwrap_or_default().to_string_lossy();
    (name.into_owned(), copy.display().to_string())
}

fn recents(
    ui: &mut Ui,
    studio: &mut StudioState,
    icons: Option<TextureId>,
    stacked: bool,
    action: &mut Option<Action>,
) {
    let theme = studio.theme;
    let p = palette_for(theme);
    if !stacked || !studio.recent_projects.is_empty() {
        ui.horizontal(|ui| {
            ui.label(semibold("Recent projects", 19.0).color(p.text_primary));
        });
        ui.add_space(8.0);
    }
    list(ui, "start_recent_scroll", stacked, |ui| {
        if let Some(message) = &studio.last_error_banner {
            ui.colored_label(p.error, message);
        }
        if let Some(recovery) = studio.autosave_recovery() {
            match recovery {
                Ok(()) => {
                    let (label, source) = recovery_source(&studio.scene_path);
                    let button = ui.button(RichText::new("Recovery copy available").color(p.info));
                    button.widget_info(|| {
                        WidgetInfo::labeled(Role::Button, true, format!("Recover {source}"))
                    });
                    if activated(ui, &button, theme) {
                        *action = Some(Action::Recover);
                    }
                    button.on_hover_text(&source);
                    ui.add(
                        egui::Label::new(RichText::new(label).size(13.).color(p.text_secondary))
                            .truncate(),
                    )
                    .on_hover_text(source);
                }
                Err(reason) => {
                    ui.colored_label(p.warning, reason);
                }
            }
        }
        if studio.recent_projects.is_empty() {
            if stacked {
                ui.label(RichText::new("No recent projects yet").color(p.text_secondary));
            } else {
                empty_recents(ui, theme);
            }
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
            let text = Rect::from_min_max(slot.min + vec2(start, 0.0), slot.max - vec2(10.0, 0.0));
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
                    if stacked && editor.gained_focus() {
                        editor.scroll_to_me(None);
                    }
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
                            ui.ctx()
                                .memory_mut(|m| m.request_focus(Id::unique("locate_recent_input")));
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
        "Errand notice board",
        "Notice board, steps & turn-in",
        atlas_uvs::SIGNPOST,
        Action::Errand,
    ),
    (
        "Practice trial",
        "Coach, tactical ring & retry",
        atlas_uvs::WAYSTONE,
        Action::Practice,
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
    stacked: bool,
    action: &mut Option<Action>,
) {
    let theme = studio.theme;
    let p = palette_for(theme);
    let mut reset_scroll = false;
    let filters = |ui: &mut Ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let tabs = if stacked {
            ["All", "Maps", "Tutorials"]
        } else {
            ["Tutorials", "Maps", "All"]
        };
        for filter in tabs {
            let selected = studio.start_category_filter == filter
                || (filter == "All" && studio.start_category_filter.is_empty());
            let tab = ui.selectable_label(selected, filter);
            if activated(ui, &tab, theme) && !selected {
                filter.clone_into(&mut studio.start_category_filter);
                reset_scroll = true;
            }
        }
    };
    if stacked {
        ui.label(semibold("Examples", 19.0).color(p.text_primary));
        ui.horizontal_wrapped(filters);
    } else {
        ui.horizontal(|ui| {
            ui.label(semibold("Examples", 19.0).color(p.text_primary));
            ui.with_layout(Layout::right_to_left(Align::Center), filters);
        });
    }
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
    let find = ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, Key::F));
    if find {
        search.request_focus();
    }
    if stacked && (find || search.gained_focus()) {
        search.scroll_to_me(Some(Align::Min));
    }
    paint_focus_ring(ui, &search, theme);
    reset_scroll |= search.changed();
    ui.add_space(4.0);
    let query = studio.start_search_query.trim().to_lowercase();
    let just_opened = std::mem::take(&mut studio.start_screen_just_opened) && !stacked;
    let mut first = true;
    list(ui, "start_examples", stacked, |ui| {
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
                if !query.is_empty() && !format!("{title} {detail}").to_lowercase().contains(&query)
                {
                    continue;
                }
                if heading {
                    ui.add_space(10.0);
                    ui.label(semibold("Tutorials", 16.0).color(p.accent_text));
                    heading = false;
                }
                if !stacked && first && (reset_scroll || just_opened) {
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
            Action::Meadowbrook => "Copy Meadowbrook to a new project".to_owned(),
            Action::Crossing => "Copy Firefly Crossing to a new project".to_owned(),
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
    let mut labels = hit;
    if hit.width() >= 215. {
        let thumb = Rect::from_center_size(hit.left_center() + vec2(34., 0.), vec2(60., 42.));
        paint_start_template_icon_2x(ui, thumb, atlas, art);
        labels.min.x += 72.;
    } else {
        labels.min.x += 6.;
    }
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
        row.on_hover_text("Make your own copy of this example in a folder you choose. The bundled template is never changed.");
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
        tour.on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text("Create a Meadowbrook starter map and open Quick Tour. If a project is open, the map belongs to that project.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::place_browser_tests::Window;
    use egui::{Event, Modifiers};

    fn welcome(size: egui::Vec2) -> (Window, StudioState, Rect) {
        let mut studio = StudioState::new_with_sample();
        studio.open_modal(StudioModal::StartScreen);
        let mut window = Window::new(
            |ui, ctx, studio, state| {
                if matches!(studio.modal, Some(StudioModal::StartScreen)) {
                    draw_studio_ui(
                        ui,
                        studio,
                        state,
                        TextureId::default(),
                        TextureId::default(),
                        0.,
                    );
                } else {
                    state.new_project.show(ctx, studio);
                }
            },
            size,
        );
        window.wait(&mut studio, 3);
        // The stacked title and menu take 72 points, the MCP status bar takes 40.
        let body = Rect::from_min_max(egui::pos2(0., 72.), egui::pos2(size.x, size.y - 40.));
        (window, studio, body)
    }

    fn button(window: &Window, name: &str) -> Rect {
        window.rect_where(name, |label, _, _| label == name)
    }

    /// Every file under `root` with its bytes, but not a host's lock files.
    fn tree(root: &Path) -> Vec<(String, Vec<u8>)> {
        let mut files = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                let rel = path.strip_prefix(root).unwrap().to_str().unwrap();
                let rel = rel.replace('\\', "/");
                if path.is_dir() {
                    stack.push(path);
                } else if !(rel.starts_with(".patina-") && rel.ends_with(".lock")) {
                    files.push((rel, std::fs::read(&path).unwrap()));
                }
            }
        }
        files.sort();
        files
    }

    /// Welcome's templates open as the person's own copy: a click picks the template in New
    /// project, the person chooses a folder, and saving copies the template there unchanged.
    /// Editing and saving the copy never touches the bundled template, and unsaved work is
    /// refused before anything is written.
    #[test]
    fn welcome_templates_open_as_the_persons_own_copy_and_leave_the_bundled_one_untouched() {
        let bundled_root =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/distribution/templates");
        let bundled = tree(&bundled_root);
        for (template, row) in [
            (Template::Meadowbrook, "Copy Meadowbrook to a new project"),
            (
                Template::FireflyCrossing,
                "Copy Firefly Crossing to a new project",
            ),
        ] {
            let temp = tempfile::tempdir().unwrap();
            let root = temp.path().join(format!("My {}", template.folder()));
            let (mut window, mut studio, _) = welcome(vec2(1280., 800.));
            window.click(&mut studio, row);
            window.wait(&mut studio, 2);
            assert!(studio.modal.is_none(), "Welcome hands over to New project");
            window.frame(&mut studio, vec![Event::Text(root.display().to_string())]);
            // The row chose its own template, shown with the template's name and tile size.
            let summary = format!(
                "{} · 32 px tiles · your own copy of the template",
                template.title()
            );
            let copy_summary = |window: &mut Window| {
                window.rect_where("summary", |_, v, _| v == Some(summary.as_str()));
                window.rect_where("name", |_, v, _| v == Some(template.title()));
            };
            copy_summary(&mut window);
            // Start with offers the blank starts and both templates; any can be chosen back,
            // and a blank start keeps the name it had, not the template's.
            window.click(&mut studio, "Playable map");
            window.rect_where("player spawn", |_, v, _| {
                v.is_some_and(|v| v.ends_with("player spawn and starter art"))
            });
            window.rect_where("typed name", |_, v, _| v == Some("Untitled Project"));
            window.click(&mut studio, template.title());
            copy_summary(&mut window);
            // Unsaved work in a warm session is refused before anything is copied.
            studio.cold_welcome_active = false;
            let at = glam::IVec2::ZERO;
            let old = studio.doc.layer("Ground").unwrap().get_tile(at);
            let other = if old == 3 { 1 } else { 3 };
            studio
                .paint_specific_tile_at("Ground", at, other, None)
                .unwrap();
            window.click(&mut studio, "Stage project");
            window.click(&mut studio, "Save and open project");
            window.rect_where("refusal", |l, v, _| {
                l.contains("Save or discard") || v.is_some_and(|v| v.contains("Save or discard"))
            });
            assert!(!root.exists(), "nothing written while work is unsaved");
            studio.undo.mark_saved();
            window.click(&mut studio, "Save and open project");

            let copy = root.join(template.scene());
            assert_eq!(studio.files.project_root.as_deref(), Some(root.as_path()));
            assert_eq!(studio.scene_path, copy);
            let prefix = format!("{}/", template.folder());
            let original: Vec<_> = bundled
                .iter()
                .filter_map(|(p, b)| p.strip_prefix(&prefix).map(|p| (p.to_owned(), b.clone())))
                .collect();
            assert_eq!(
                tree(&root),
                original,
                "the copy is the template, byte for byte"
            );

            // The person edits and saves their copy; the bundled template stays as it was.
            let old = studio.doc.layer("Ground").unwrap().get_tile(at);
            studio
                .paint_specific_tile_at("Ground", at, if old == 3 { 1 } else { 3 }, None)
                .unwrap();
            assert_eq!(studio.save_scene().unwrap(), copy);
            let saved = std::fs::read(&copy).unwrap();
            assert_ne!(
                saved,
                original
                    .iter()
                    .find(|(p, _)| p == template.scene())
                    .unwrap()
                    .1,
                "the copy took the edit"
            );
            assert_eq!(
                tree(&bundled_root),
                bundled,
                "the bundled templates are untouched"
            );
        }
    }

    #[test]
    fn welcome_identifies_the_recovery_source_before_opening_it() {
        let (mut window, mut studio, body) = welcome(vec2(400., 270.));
        assert!(
            studio.autosave_recovery().is_none(),
            "unrooted cold Welcome never probes or offers a launch-folder recovery copy"
        );

        let project = tempfile::tempdir().unwrap();
        studio
            .bootstrap_and_open_sample_project(project.path())
            .unwrap();
        let copy = studio.doc.write_autosave(&studio.scene_path).unwrap();
        let (caption, source) = recovery_source(&studio.scene_path);
        assert_eq!(caption, "meadowbrook.scene.json.autosave.json");
        assert_eq!(source, copy.display().to_string());
        studio.open_modal(StudioModal::StartScreen);
        window.wait(&mut studio, 3);
        let recover = format!("Recover {}", copy.display());
        let choice = button(&window, &recover);
        let file = "meadowbrook.scene.json.autosave.json";
        let caption = window.rect_where(file, |name, value, _| name == file || value == Some(file));
        assert!(body.contains_rect(choice) && body.contains_rect(caption));
        assert!(choice.bottom() <= caption.top());
        assert!(!studio.undo.is_dirty());
        window.click(&mut studio, &recover);
        assert!(studio.modal.is_none() && studio.undo.is_dirty());
    }

    #[test]
    fn wide_welcome_separates_theme_from_controls() {
        for size in [vec2(800., 540.), vec2(1440., 900.)] {
            let (mut window, mut studio, _) = welcome(size);
            let theme = button(&window, "Light theme");
            let help = button(&window, "Controls & Quick Tour (F1)");
            assert!(theme.right() < help.left() && help.right() <= size.x);
            window.click(&mut studio, "Light theme");
            assert_eq!(studio.theme, StudioTheme::PatinaLight);
            assert!(button(&window, "Dark theme").right() < help.left());
        }
    }

    #[test]
    fn magnified_welcome_keeps_both_project_actions_visible_and_clickable() {
        for size in [vec2(400., 270.), vec2(267., 180.)] {
            for (label, dialog) in [
                ("Open project directory", "Open project"),
                ("New project…", "New project"),
            ] {
                let (mut window, mut studio, body) = welcome(size);
                let open = button(&window, "Open project directory");
                let new = button(&window, "New project…");
                assert!(
                    body.contains_rect(open) && body.contains_rect(new),
                    "{body:?} {open:?} {new:?}"
                );
                assert!(open.right() < new.left() && open.height() >= 30. && new.height() >= 30.);
                window.click(&mut studio, label);
                window.wait(&mut studio, 2);
                assert!(studio.modal.is_none());
                window.rect_where(dialog, |l, value, _| l == dialog || value == Some(dialog));
            }
        }
    }

    #[test]
    fn magnified_welcome_scrolls_to_recent_relocation_and_filtered_examples() {
        for size in [vec2(400., 270.), vec2(267., 180.)] {
            let (mut window, mut studio, body) = welcome(size);
            let locate = "Locate Old Crossing";
            let delta = body.center().y - button(&window, locate).center().y;
            window.frame(
                &mut studio,
                vec![
                    Event::PointerMoved(body.center()),
                    Event::MouseWheel {
                        unit: egui::MouseWheelUnit::Point,
                        source: egui::MouseWheelSource::Unknown,
                        phase: egui::TouchPhase::Move,
                        delta: vec2(0., delta),
                        modifiers: Modifiers::NONE,
                    },
                ],
            );
            window.wait(&mut studio, 6);
            assert!(body.contains(button(&window, locate).center()));
            window.click(&mut studio, locate);
            window.wait(&mut studio, 4);
            assert!(window.focused("locate_recent_input"));
            assert!(studio.locating_recent_index.is_some());
            window.key(&mut studio, Key::F, Modifiers::COMMAND);
            window.wait(&mut studio, 4);
            assert!(window.focused("patina_start_search_input"));
            window.frame(&mut studio, vec![Event::Text("LDtk".into())]);
            window.key(&mut studio, Key::Tab, Modifiers::NONE);
            window.wait(&mut studio, 5);
            let import = "Import LDtk level — Import .ldtk layers & entities";
            assert!(body.contains(button(&window, import).center()));
            window.click(&mut studio, import);
            window.wait(&mut studio, 2);
            assert!(
                studio.modal.is_none(),
                "hands over to New project folder picker"
            );
            window.rect_where("new project", |l, value, _| {
                l == "New project" || value == Some("New project")
            });
        }
    }

    #[test]
    fn cold_welcome_entries_and_escape_require_a_project_folder_and_never_write_to_cwd() {
        let (mut window, mut studio, _) = welcome(vec2(1440., 900.));
        window.key(&mut studio, Key::Escape, Modifiers::NONE);
        window.wait(&mut studio, 2);
        assert_eq!(
            studio.modal,
            Some(StudioModal::StartScreen),
            "Escape on cold Welcome must not drop into a rootless CWD session"
        );
        assert!(studio.files.project_root.is_none());

        let mut unrooted = StudioState::new_with_sample();
        unrooted
            .paint_tile_at(glam::IVec2::new(0, 0), None)
            .unwrap();
        assert!(
            unrooted.save_scene().is_err(),
            "unrooted default scene_path must never write into launch CWD"
        );
        unrooted.tick_autosave(61.0);
        assert!(
            !std::path::Path::new("scenes/meadowbrook_sample.scene.json.autosave.json").exists(),
            "autosave must never write into launch CWD when project_root is None"
        );

        for (slug, filter, row, expected_scene, opens_tour) in [
            (
                "tour",
                "",
                "Open Meadowbrook sample with Quick Tour",
                "scenes/meadowbrook_sample.scene.json",
                true,
            ),
            (
                "adventure",
                "",
                "Top-down adventure — Player, cottage & starter tiles",
                "scenes/meadowbrook_sample.scene.json",
                false,
            ),
            (
                "trial",
                "",
                "Gated 3v3 trial — Steward, ledger & 5 guard rules",
                "scenes/trial_courtyard.scene.json",
                false,
            ),
            (
                "road",
                "",
                "Approach road — Seen gate & 3-line signpost",
                "scenes/approach_road.scene.json",
                false,
            ),
            (
                "supply",
                "",
                "Supply counter — Coin-checked shop & free rest",
                "scenes/supply_waystation.scene.json",
                false,
            ),
            (
                "roster",
                "Roster",
                "Party / Roster gate — Squad swap, pages & inspect",
                "scenes/roster_gate.scene.json",
                false,
            ),
            (
                "digest",
                "Reconnect digest",
                "Reconnect digest — While You Were Away & resume",
                "scenes/reconnect_digest.scene.json",
                false,
            ),
            (
                "errand",
                "Errand notice board",
                "Errand notice board — Notice board, steps & turn-in",
                "scenes/errand_notice_board.scene.json",
                false,
            ),
            (
                "practice",
                "Practice trial",
                "Practice trial — Coach, tactical ring & retry",
                "scenes/practice_trial.scene.json",
                false,
            ),
            (
                "tutorial",
                "Paint your first path",
                "Paint your first path — Tiles",
                "scenes/meadowbrook_sample.scene.json",
                true,
            ),
            (
                "blank",
                "Empty map",
                "Empty map — Blank 20 x 12 starter grid",
                "scenes/main.scene.json",
                false,
            ),
        ] {
            let temp = tempfile::tempdir().unwrap();
            let root = temp.path().join(format!("chosen_{slug}"));
            let (mut window, mut studio, _) = welcome(vec2(1440., 900.));
            if !filter.is_empty() {
                studio.start_search_query = filter.into();
                window.wait(&mut studio, 2);
            }
            window.click(&mut studio, row);
            window.wait(&mut studio, 2);
            assert!(
                studio.files.project_root.is_none(),
                "{slug}: no project opened before choosing a folder"
            );
            // Cancelling folder selection on cold start returns to Welcome, never an unrooted workspace.
            if slug == "tour" {
                window.key(&mut studio, Key::Escape, Modifiers::NONE);
                window.wait(&mut studio, 2);
                assert_eq!(studio.modal, Some(StudioModal::StartScreen));
                window.click(&mut studio, row);
                window.wait(&mut studio, 2);
            }
            // Must be in New project folder selection, not already dropped into an unrooted scene!
            window.frame(&mut studio, vec![Event::Text(root.display().to_string())]);
            window.click(&mut studio, "Stage project");
            assert!(
                !root.exists(),
                "{slug}: staging is memory-only until Save and open project"
            );
            window.click(&mut studio, "Save and open project");
            assert_eq!(
                studio.files.project_root.as_deref(),
                Some(root.as_path()),
                "{slug}: opened with real project_root"
            );
            assert!(
                root.join("patina.project.json").is_file(),
                "{slug}: manifest written in chosen folder"
            );
            assert_eq!(
                studio.scene_path,
                root.join(expected_scene),
                "{slug}: scene rooted in chosen folder"
            );
            if opens_tour {
                assert_eq!(studio.modal, Some(StudioModal::ControlsHelp));
            } else {
                assert_eq!(studio.modal, None);
            }
        }
    }

    #[test]
    fn cold_controls_help_and_open_project_redirects_always_return_to_start_screen() {
        let mut studio = StudioState::new_with_sample();
        studio.open_modal(StudioModal::StartScreen);
        let mut window = Window::new(
            |ui, _, studio, state| {
                draw_studio_ui(
                    ui,
                    studio,
                    state,
                    TextureId::default(),
                    TextureId::default(),
                    0.,
                );
            },
            vec2(1440., 900.),
        );
        window.wait(&mut studio, 3);

        // 1. Closing cold ControlsHelp via Esc, F1, and "Close (Esc)" returns to StartScreen.
        window.click(&mut studio, "Controls & Quick Tour (F1)");
        window.wait(&mut studio, 2);
        assert_eq!(studio.modal, Some(StudioModal::ControlsHelp));
        window.key(&mut studio, Key::Escape, Modifiers::NONE);
        window.wait(&mut studio, 2);
        assert_eq!(studio.modal, Some(StudioModal::StartScreen));

        window.key(&mut studio, Key::F1, Modifiers::NONE);
        window.wait(&mut studio, 2);
        assert_eq!(studio.modal, Some(StudioModal::ControlsHelp));
        window.key(&mut studio, Key::F1, Modifiers::NONE);
        window.wait(&mut studio, 2);
        assert_eq!(studio.modal, Some(StudioModal::StartScreen));

        window.click(&mut studio, "Controls & Quick Tour (F1)");
        window.wait(&mut studio, 2);
        assert_eq!(studio.modal, Some(StudioModal::ControlsHelp));
        window.click(&mut studio, "Close (Esc)");
        window.wait(&mut studio, 2);
        assert_eq!(studio.modal, Some(StudioModal::StartScreen));

        // 2. Cancelling cold Open project (button, Esc, and Ctrl+O) returns to StartScreen.
        window.click(&mut studio, "Open project directory");
        window.wait(&mut studio, 2);
        assert_eq!(studio.modal, None);
        window.click(&mut studio, "Cancel");
        window.wait(&mut studio, 2);
        assert_eq!(studio.modal, Some(StudioModal::StartScreen));

        window.key(&mut studio, Key::O, Modifiers::COMMAND);
        window.wait(&mut studio, 2);
        assert_eq!(studio.modal, None);
        window.rect_where("open project", |l, value, _| {
            l == "Open project" || value == Some("Open project")
        });
        window.key(&mut studio, Key::Escape, Modifiers::NONE);
        window.wait(&mut studio, 2);
        assert_eq!(studio.modal, Some(StudioModal::StartScreen));

        // 3. While cold ControlsHelp is open, File-menu redirects and Ctrl+O keep return_to_welcome = true!
        window.key(&mut studio, Key::F1, Modifiers::NONE);
        window.wait(&mut studio, 2);
        assert_eq!(studio.modal, Some(StudioModal::ControlsHelp));
        window.click(&mut studio, "File");
        window.wait(&mut studio, 2);
        window.click(&mut studio, "Open Sample Scene");
        window.wait(&mut studio, 2);
        assert_eq!(studio.modal, None);
        window.click(&mut studio, "Cancel");
        window.wait(&mut studio, 2);
        assert_eq!(
            studio.modal,
            Some(StudioModal::StartScreen),
            "cancelling File -> Open Sample Scene launched from cold ControlsHelp must return to StartScreen"
        );
        assert!(!studio.has_open_workspace());

        window.key(&mut studio, Key::F1, Modifiers::NONE);
        window.wait(&mut studio, 2);
        assert_eq!(studio.modal, Some(StudioModal::ControlsHelp));
        // Item C: While cold ControlsHelp is open, the map workspace behind it (such as the
        // Scenes panel's `Open scene file` / `Create new scene` buttons) is NOT rendered, and
        // `cancel_modal()` on any modal while `should_return_to_welcome()` returns to `StartScreen`.
        assert_eq!(window.ui_state().drawn_surface, Some("start"));
        assert!(
            window
                .rects_where(|l, _, _| l == "Create new scene" || l == "Open scene file")
                .is_empty(),
            "workspace Scenes buttons must not be live behind cold ControlsHelp"
        );
        window.key(&mut studio, Key::O, Modifiers::COMMAND);
        window.wait(&mut studio, 2);
        window.rect_where("open project from help", |l, value, _| {
            l == "Open project" || value == Some("Open project")
        });
        window.click(&mut studio, "Cancel");
        window.wait(&mut studio, 2);
        assert_eq!(studio.modal, Some(StudioModal::StartScreen));

        studio.open_modal(StudioModal::NewScene {
            space: engine_scene::document::Space::TwoD,
            name: "Cold Escape Attempt".into(),
            tile_size: 32,
            refused: None,
        });
        studio.cancel_modal();
        assert_eq!(
            studio.modal,
            Some(StudioModal::StartScreen),
            "cancelling NewScene while cold_welcome_active must restore StartScreen"
        );

        // Item E + Nit N3: A relative RecentProjectEntry resolves against `cwd` even when another
        // project `/w/B` is currently open, and a dirty unrooted session logs its autosave skip
        // notice once on `tick_autosave(61.0)` without repeating on subsequent ticks.
        let mut unrooted_dirty = StudioState::new_with_sample();
        unrooted_dirty.entered_unrooted_workspace = true;
        unrooted_dirty
            .paint_tile_at(glam::IVec2::new(2, 0), None)
            .unwrap();
        unrooted_dirty.tick_autosave(61.0);
        let skip_logs = unrooted_dirty
            .console
            .iter()
            .filter(|e| {
                e.text
                    .contains("Autosave skipped: create or open a project folder")
            })
            .count();
        assert_eq!(skip_logs, 1, "unrooted autosave skip logged once");
        unrooted_dirty.tick_autosave(61.0);
        let skip_logs_after = unrooted_dirty
            .console
            .iter()
            .filter(|e| {
                e.text
                    .contains("Autosave skipped: create or open a project folder")
            })
            .count();
        assert_eq!(skip_logs_after, 1, "unrooted autosave skip must not spam");

        let cwd_recent_holder = tempfile::Builder::new()
            .prefix("patina_recent_cwd_")
            .tempdir_in(std::env::current_dir().unwrap())
            .unwrap();
        let rel_recent_a = Path::new(cwd_recent_holder.path().file_name().unwrap())
            .join("proj_a")
            .display()
            .to_string()
            .replace('\\', "/");
        let abs_recent_a = cwd_recent_holder.path().join("proj_a");
        let other_open_b = tempfile::tempdir().unwrap();
        let proj_b = other_open_b.path().join("proj_b");
        let mut recent_studio = StudioState::new_with_sample();
        recent_studio
            .bootstrap_and_open_sample_project(&abs_recent_a)
            .unwrap();
        recent_studio
            .bootstrap_and_open_sample_project(&proj_b)
            .unwrap();
        assert_eq!(
            recent_studio.files.project_root.as_deref(),
            Some(proj_b.as_path())
        );
        // Simulate a legacy/relative entry `"patina_recent_cwd_.../proj_a"` stored in `recent_projects`:
        recent_studio.recent_projects.insert(
            0,
            crate::RecentProjectEntry {
                name: "Proj A".into(),
                path: rel_recent_a.clone(),
                opened_label: "Earlier".into(),
                is_missing: false,
            },
        );
        recent_studio
            .open_recent_project_entry(rel_recent_a, Some(0))
            .expect("relative RecentProjectEntry must resolve against cwd, not open project_root");
        assert_eq!(
            recent_studio.files.project_root.as_deref(),
            Some(abs_recent_a.as_path())
        );

        // #5159 Important 1 & 2: While cold Welcome is active, the title-bar `Map` menu and
        // `guard_map_edit` / `set_scene_property` refuse mutating the hidden placeholder map, and
        // clicking a Recent project row on cold Welcome opens the project and dismisses StartScreen.
        let mut cold_recent = StudioState::new_with_sample();
        cold_recent.recent_projects = vec![crate::RecentProjectEntry {
            name: "Cold Recent".into(),
            path: abs_recent_a.display().to_string(),
            opened_label: "Just now".into(),
            is_missing: false,
        }];
        cold_recent.open_modal(StudioModal::StartScreen);
        assert!(cold_recent.should_return_to_welcome());

        let cold_edit_err = cold_recent
            .set_scene_property(
                "game_projection",
                Some(serde_json::json!("isometric_2_to_1")),
            )
            .expect_err("guard_map_edit must refuse map edits while cold Welcome is active");
        assert!(
            cold_edit_err
                .to_string()
                .contains("Open or create a project before"),
            "{cold_edit_err}"
        );
        assert!(!cold_recent.has_any_unsaved_changes());
        assert_eq!(cold_recent.undo.undo_len(), 0);
        cold_recent.last_error_banner = None;

        let draw_full: crate::ui::place_browser_tests::DrawPanel = |ui, _, studio, state| {
            draw_studio_ui(
                ui,
                studio,
                state,
                TextureId::default(),
                TextureId::default(),
                0.,
            );
        };
        let mut cold_map_win = Window::new(draw_full, vec2(1440., 900.));
        cold_map_win.wait(&mut cold_recent, 2);
        cold_map_win.click(&mut cold_recent, "Map");
        cold_map_win.wait(&mut cold_recent, 1);
        cold_map_win.click(&mut cold_recent, "Game · Diamond isometric");
        cold_map_win.wait(&mut cold_recent, 1);
        assert_eq!(
            cold_recent.game_projection(),
            engine_scene::viewport::GridProjection::Orthogonal,
            "disabled Map menu on cold Welcome must not mutate hidden placeholder map"
        );
        assert!(!cold_recent.has_any_unsaved_changes());

        let mut cold_recent_win = Window::new(draw_full, vec2(1440., 900.));
        cold_recent_win.wait(&mut cold_recent, 2);
        let recent_btn = format!(
            "Open recent project Cold Recent ({})",
            abs_recent_a.display()
        );
        cold_recent_win.click(&mut cold_recent, &recent_btn);
        cold_recent_win.wait(&mut cold_recent, 2);
        assert_eq!(
            cold_recent.files.project_root.as_deref(),
            Some(abs_recent_a.as_path())
        );
        assert_eq!(
            cold_recent.modal, None,
            "clicking a Recent row on cold Welcome must dismiss StartScreen"
        );
        assert!(!cold_recent.should_return_to_welcome());
        assert_ne!(
            cold_recent_win.ui_state().drawn_surface,
            Some("start"),
            "opened project workspace must draw instead of StartScreen"
        );
    }

    #[test]
    fn cold_welcome_keeps_open_step_undone_until_a_workspace_opens_while_direct_entries_credit_it()
    {
        use crate::runner::{StudioLaunchOptions, initial_studio};
        use crate::script_workspace::ScriptViewMode;
        use engine_scene::first_steps::Step;

        let mut cold_cli = initial_studio(
            &StudioLaunchOptions {
                show_start_screen: true,
                screenshot_path: Some(std::path::PathBuf::from("welcome.png")),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert!(!cold_cli.first_steps().done(Step::Open));
        assert_eq!(cold_cli.first_steps().completed(), 0);

        for opts in [
            StudioLaunchOptions {
                show_start_screen: true,
                start_script_cards_demo: true,
                ..Default::default()
            },
            StudioLaunchOptions {
                show_start_screen: true,
                start_files_demo: true,
                ..Default::default()
            },
            StudioLaunchOptions {
                show_start_screen: true,
                apply_demo_e1: true,
                ..Default::default()
            },
        ] {
            let mut cold_showcase = initial_studio(&opts, None).unwrap();
            assert_eq!(cold_showcase.modal, Some(StudioModal::StartScreen));
            assert!(!cold_showcase.has_any_unsaved_changes());
            assert!(!cold_showcase.first_steps().done(Step::Open));
            assert_eq!(cold_showcase.first_steps().completed(), 0);
        }

        let base = tempfile::tempdir().unwrap();
        let sound_fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/upgrade/constructed/sound-loop-v0");
        let sound_copy = base.path().join("sound_loop_v0");
        std::fs::create_dir_all(sound_copy.join("sounds")).unwrap();
        std::fs::copy(
            sound_fixture.join("sounds").join("bell.wav.meta.json"),
            sound_copy.join("sounds").join("bell.wav.meta.json"),
        )
        .unwrap();
        let mut mapless_upgrade = initial_studio(
            &StudioLaunchOptions {
                initial_project: Some(sound_copy),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert!(mapless_upgrade.upgrade_recovery_root.is_some());
        assert!(!mapless_upgrade.first_steps().done(Step::Open));

        let interrupted_copy = base.path().join("interrupted_meadowbrook");
        std::fs::create_dir_all(interrupted_copy.join("scenes")).unwrap();
        std::fs::copy(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../testdata/upgrade/preview1/meadowbrook/scenes/meadowbrook.scene.json"),
            interrupted_copy.join("scenes/meadowbrook.scene.json"),
        )
        .unwrap();
        let upgrade_registry = engine_sprite::upgrade::project_registry().unwrap();
        let upgrade_plan = engine_upgrade::fs::inspect(&interrupted_copy, &upgrade_registry)
            .unwrap()
            .plan;
        engine_upgrade::fs::apply_with_fault(
            &interrupted_copy,
            &upgrade_registry,
            &upgrade_plan.plan_id,
            "test",
            engine_upgrade::fs::Fault::StopAfterRenames(1),
        )
        .unwrap();
        for opts in [
            StudioLaunchOptions {
                initial_project: Some(interrupted_copy.clone()),
                ..Default::default()
            },
            StudioLaunchOptions {
                initial_scene: Some(interrupted_copy.join("scenes/meadowbrook.scene.json")),
                ..Default::default()
            },
        ] {
            let mut interrupted = initial_studio(&opts, None).unwrap();
            assert_eq!(
                interrupted.upgrade_recovery_root.as_deref(),
                Some(interrupted_copy.as_path())
            );
            assert!(interrupted.recovery_root_is_interrupted());
            assert!(!interrupted.first_steps().done(Step::Open));
            assert_eq!(interrupted.first_steps().completed(), 0);
        }

        let chosen_proj = base.path().join("welcome_opened");
        let mut studio = StudioState::new_with_sample();
        studio.open_modal(StudioModal::StartScreen);
        let mut window = Window::new(
            |ui, _, studio, state| {
                draw_studio_ui(
                    ui,
                    studio,
                    state,
                    TextureId::default(),
                    TextureId::default(),
                    0.,
                );
            },
            vec2(1440., 900.),
        );
        window.wait(&mut studio, 3);
        assert_eq!(studio.first_steps().completed(), 0);
        window.click(&mut studio, "Controls & Quick Tour (F1)");
        window.wait(&mut studio, 2);
        assert!(!studio.first_steps().done(Step::Open));
        window.key(&mut studio, Key::Escape, Modifiers::NONE);
        window.wait(&mut studio, 2);
        window.click(
            &mut studio,
            "Top-down adventure — Player, cottage & starter tiles",
        );
        window.wait(&mut studio, 2);
        window.frame(
            &mut studio,
            vec![Event::Text(chosen_proj.display().to_string())],
        );
        window.click(&mut studio, "Stage project");
        assert!(
            !studio.first_steps().done(Step::Open),
            "memory-only staging before Save and open project must not credit Step::Open"
        );
        window.key(&mut studio, Key::Escape, Modifiers::NONE);
        window.wait(&mut studio, 2);
        assert_eq!(studio.modal, Some(StudioModal::StartScreen));
        assert!(!studio.first_steps().done(Step::Open));

        window.click(
            &mut studio,
            "Top-down adventure — Player, cottage & starter tiles",
        );
        window.wait(&mut studio, 2);
        window.frame(
            &mut studio,
            vec![Event::Text(chosen_proj.display().to_string())],
        );
        window.click(&mut studio, "Stage project");
        window.click(&mut studio, "Save and open project");
        assert!(studio.first_steps().done(Step::Open));
        assert_eq!(studio.first_steps().completed(), 1);

        let cli_proj = base.path().join("cli_proj");
        let loose_scene = base.path().join("loose.scene.json");
        std::fs::write(
            &loose_scene,
            engine_scene::SceneDocument::new_template("Loose", 32)
                .to_json_pretty()
                .unwrap(),
        )
        .unwrap();
        for (label, opts, min_completed) in [
            ("default-direct", StudioLaunchOptions::default(), 1),
            (
                "headless",
                StudioLaunchOptions {
                    headless: true,
                    ..Default::default()
                },
                1,
            ),
            (
                "screenshot",
                StudioLaunchOptions {
                    screenshot_path: Some(base.path().join("shot.png")),
                    ..Default::default()
                },
                1,
            ),
            (
                "keyboard-accept",
                StudioLaunchOptions {
                    run_keyboard_acceptance: true,
                    ..Default::default()
                },
                1,
            ),
            (
                "play",
                StudioLaunchOptions {
                    start_in_play_mode: true,
                    ..Default::default()
                },
                1,
            ),
            (
                "project",
                StudioLaunchOptions {
                    initial_project: Some(cli_proj.clone()),
                    ..Default::default()
                },
                1,
            ),
            (
                "loose-scene",
                StudioLaunchOptions {
                    initial_scene: Some(loose_scene),
                    ..Default::default()
                },
                1,
            ),
            (
                "demo-e1",
                StudioLaunchOptions {
                    apply_demo_e1: true,
                    ..Default::default()
                },
                4,
            ),
            (
                "script-cards",
                StudioLaunchOptions {
                    start_script_cards_demo: true,
                    ..Default::default()
                },
                2,
            ),
            (
                "script-broken-play",
                StudioLaunchOptions {
                    start_script_broken_play_demo: true,
                    ..Default::default()
                },
                2,
            ),
            (
                "files-demo",
                StudioLaunchOptions {
                    start_files_demo: true,
                    ..Default::default()
                },
                2,
            ),
            (
                "files-split-demo",
                StudioLaunchOptions {
                    start_files_split_demo: true,
                    ..Default::default()
                },
                2,
            ),
        ] {
            let mut launched = initial_studio(&opts, None).unwrap();
            assert!(
                launched.first_steps().done(Step::Open),
                "{label} direct launch must complete Step::Open"
            );
            assert!(
                launched.first_steps().completed() >= min_completed,
                "{label} expected >= {min_completed} completed steps, got {}",
                launched.first_steps().completed()
            );
        }

        let corrupt_scene = base.path().join("corrupt.scene.json");
        std::fs::write(&corrupt_scene, "{invalid").unwrap();
        for (label, opts) in [
            (
                "missing-loose-scene",
                StudioLaunchOptions {
                    initial_scene: Some(base.path().join("missing.scene.json")),
                    ..Default::default()
                },
            ),
            (
                "corrupt-loose-scene",
                StudioLaunchOptions {
                    initial_scene: Some(corrupt_scene),
                    ..Default::default()
                },
            ),
            (
                "missing-project-scene",
                StudioLaunchOptions {
                    initial_scene: Some(cli_proj.join("scenes/missing.scene.json")),
                    ..Default::default()
                },
            ),
            (
                "missing-ldtk",
                StudioLaunchOptions {
                    initial_ldtk: Some(base.path().join("missing.ldtk")),
                    ..Default::default()
                },
            ),
        ] {
            let mut failed = initial_studio(&opts, None).unwrap();
            assert!(
                failed.last_error_banner.is_some(),
                "{label} must surface an error banner"
            );
            assert!(
                !failed.has_open_workspace(),
                "{label} falls back to sample without claiming an open workspace"
            );
            assert!(
                !failed.first_steps().done(Step::Open),
                "{label} failed CLI open fallback must not credit Step::Open"
            );
            assert_eq!(failed.first_steps().completed(), 0, "{label}");
        }

        let mut ldtk = StudioState::new_with_sample();
        assert!(ldtk.import_ldtk_json("{invalid", None).is_err());
        assert!(!ldtk.first_steps().done(Step::Open));
        ldtk.import_ldtk_json(
            include_str!("../../../engine_tilemap/tests/fixtures/small.ldtk"),
            Some("Level_0"),
        )
        .unwrap();
        assert!(ldtk.first_steps().done(Step::Open));

        let mut activate_direct = StudioState::new_with_sample();
        assert_eq!(activate_direct.first_steps().completed(), 0);
        let current = activate_direct.current_map_path();
        activate_direct.activate_map_document(&current).unwrap();
        assert!(activate_direct.first_steps().done(Step::Open));

        studio.open_project_directory(&chosen_proj).unwrap();
        assert!(studio.first_steps().done(Step::Open));

        let script_cards: fn(&mut StudioState) = |s| s.apply_script_showcase(ScriptViewMode::Cards);
        let files_tabs: fn(&mut StudioState) = |s| s.apply_files_showcase(false);
        let files_split: fn(&mut StudioState) = |s| s.apply_files_showcase(true);
        for (label, apply, expected_open) in [
            ("script_cards", script_cards, false),
            (
                "script_broken",
                StudioState::apply_script_broken_play_showcase,
                false,
            ),
            // `apply_files_showcase(false)` explicitly calls `activate_open_tab(0)` ->
            // `activate_map_document`, whereas `side_by_side_split: true` does not.
            ("files_tabs", files_tabs, true),
            ("files_split", files_split, false),
            ("e1_demo", StudioState::apply_e1_demo_showcase, false),
        ] {
            let mut direct = StudioState::new_with_sample();
            assert_eq!(direct.first_steps().completed(), 0);
            apply(&mut direct);
            assert_eq!(
                direct.first_steps().done(Step::Open),
                expected_open,
                "{label} Step::Open mismatch"
            );
        }
    }
}
