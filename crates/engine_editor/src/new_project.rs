//! Studio's native project picker and shared cold-start creation draft.
use crate::{
    RecentProjectEntry, StudioState, StudioTheme,
    theme::{paint_focus_ring, palette_for, semibold},
};
use egui::{
    Align, Align2, Button, Color32, CornerRadius, FontId, Frame, Id, Key, Layout, Margin, Rect,
    RichText, Sense, Stroke, StrokeKind, Ui, WidgetInfo, accesskit::Role, vec2,
};
use engine_scene::{
    actor::STUDIO,
    project::{
        EmptyProject, FIRST_SCENE, MANIFEST, ProjectDraft, ProjectHistory, ProjectStart, Template,
        check_destination,
    },
    starter::maps::Sample,
};
use std::borrow::Cow;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::{path::Path, process::Command};

/// The chosen folder, cancellation, or a failure the user can act on.
type PickResult = Result<Option<String>, String>;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum AfterOpen {
    ControlsHelp,
    ImportLdtk,
    /// The MCP menu, where the opened project's scene can be shared.
    McpMenu,
}

#[derive(Default)]
pub(super) struct Panel {
    open: bool,
    create: bool,
    focus_directory: bool,
    directory: String,
    name: String,
    tile_size: u32,
    start: ProjectStart,
    /// A bundled template to copy instead of a new map: Welcome's template rows choose one.
    template: Option<Template>,
    /// A built-in starter or recipe sample to create in the chosen folder.
    sample: Option<Sample>,
    /// Present when saving an already-edited unrooted session into a newly chosen project folder.
    save_current: Option<crate::state::UnrootedSaveFollowUp>,
    after_open: Option<AfterOpen>,
    return_to_welcome: bool,
    draft: ProjectDraft,
    error: Option<String>,
    // A manual edit made while the native chooser is open takes precedence.
    browsing: Option<(String, Receiver<PickResult>)>,
}

impl Panel {
    // A desktop dialog blocks its own thread until dismissed. Keep Studio responsive.
    fn start_browse(&mut self, pick: impl FnOnce() -> PickResult + Send + 'static) {
        if self.browsing.is_some() {
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        match std::thread::Builder::new()
            .name("patina-folder-picker".into())
            .spawn(move || {
                let _ = tx.send(pick());
            }) {
            Ok(_) => self.browsing = Some((self.directory.clone(), rx)),
            Err(e) => {
                self.error = Some(format!(
                    "Enter the directory path here. The folder picker could not start ({e})."
                ));
            }
        }
    }

    /// Apply a finished folder picker's result. Returns whether one is still open.
    fn poll_browse(&mut self) -> bool {
        let Some((before, rx)) = &self.browsing else {
            return false;
        };
        let result = match rx.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return true,
            Err(TryRecvError::Disconnected) => {
                Err("The folder picker stopped without an answer. Enter the path here.".into())
            }
        };
        if self.directory == *before {
            match result {
                Ok(Some(path)) => {
                    self.directory = path;
                    self.error = None;
                    self.focus_directory = true;
                }
                Ok(None) => {}
                Err(e) => self.error = Some(e),
            }
        }
        self.browsing = None;
        false
    }

    pub(super) fn begin(&mut self, create: bool) {
        *self = Self {
            open: true,
            create,
            focus_directory: true,
            name: "Untitled Project".into(),
            tile_size: 16,
            // A person's first project should already play. MCP's default stays empty.
            start: ProjectStart::Playable,
            ..Self::default()
        };
    }

    pub(super) fn begin_from_welcome(&mut self, create: bool, return_to_welcome: bool) {
        self.begin(create);
        self.return_to_welcome = return_to_welcome;
    }

    /// Open project, from the MCP menu: it says why a project is needed, and returns there.
    pub(super) fn begin_open_to_share(&mut self) {
        self.begin(false);
        self.after_open = Some(AfterOpen::McpMenu);
    }

    fn saving_to_share(&self) -> bool {
        self.save_current == Some(crate::state::UnrootedSaveFollowUp::Share)
    }

    /// New project with `template` chosen: the person picks a folder for their own copy.
    pub(super) fn begin_template(&mut self, template: Template) {
        self.begin(true);
        self.template = Some(template);
    }

    pub(super) fn begin_template_from_welcome(
        &mut self,
        template: Template,
        return_to_welcome: bool,
    ) {
        self.begin_template(template);
        self.return_to_welcome = return_to_welcome;
    }

    /// New project with a built-in starter or recipe `sample` chosen.
    pub(super) fn begin_sample(
        &mut self,
        sample: Sample,
        after_open: Option<AfterOpen>,
        return_to_welcome: bool,
    ) {
        self.begin(true);
        self.tile_size = 32;
        self.sample = Some(sample);
        self.after_open = after_open;
        self.return_to_welcome = return_to_welcome;
    }

    pub(super) fn begin_blank_from_welcome(&mut self, return_to_welcome: bool) {
        self.begin(true);
        self.tile_size = 32;
        self.return_to_welcome = return_to_welcome;
    }

    pub(super) fn begin_for_ldtk_from_welcome(&mut self, return_to_welcome: bool) {
        self.begin(true);
        self.tile_size = 32;
        self.after_open = Some(AfterOpen::ImportLdtk);
        self.return_to_welcome = return_to_welcome;
    }

    pub(super) fn begin_save_current_session(
        &mut self,
        studio: &StudioState,
        follow_up: crate::state::UnrootedSaveFollowUp,
        return_to_welcome: bool,
    ) {
        let doc_name = studio.doc.name.trim();
        let name = if doc_name.is_empty() {
            "Untitled Project".into()
        } else {
            doc_name.to_owned()
        };
        let tile_size = studio.doc.tile_size.clamp(1, 256);
        let start = if studio.place_offers_starter
            && engine_scene::starter::maps::BLANK_TILE_SIZES.contains(&tile_size)
        {
            ProjectStart::Playable
        } else {
            ProjectStart::Empty
        };
        *self = Self {
            open: true,
            create: true,
            focus_directory: true,
            name,
            tile_size,
            start,
            save_current: Some(follow_up),
            return_to_welcome,
            ..Self::default()
        };
    }

    pub(super) fn close_without_reopen(&mut self) {
        self.open = false;
        self.browsing = None;
        self.save_current = None;
    }

    fn cancel(&mut self, studio: &mut StudioState) {
        let follow_up = self.save_current.take();
        let reopen_welcome = self.return_to_welcome && !studio.has_open_workspace();
        self.open = false;
        self.browsing = None;
        match follow_up {
            Some(crate::state::UnrootedSaveFollowUp::ContinuePending(pending)) => {
                studio.modal = Some(crate::state::StudioModal::UnsavedChangesPrompt { pending });
            }
            Some(crate::state::UnrootedSaveFollowUp::CloseTab(idx)) => {
                studio.files.pending_close_dirty_tab = Some(idx);
            }
            _ if reopen_welcome => {
                studio.open_modal(crate::state::StudioModal::StartScreen);
            }
            _ => {}
        }
    }

    fn finish_open(&mut self, studio: &mut StudioState) {
        match self.after_open.take() {
            Some(AfterOpen::ControlsHelp) => {
                studio.open_modal(crate::state::StudioModal::ControlsHelp);
            }
            Some(AfterOpen::ImportLdtk) => {
                studio.execute_command_action(crate::state::CommandAction::ImportLdtkModal);
            }
            Some(AfterOpen::McpMenu) => studio.show_mcp_menu(),
            None => {}
        }
    }

    pub(super) fn is_open(&self) -> bool {
        self.open
    }

    pub(super) fn modal_name(&self) -> Option<&'static str> {
        self.open.then_some(if self.create {
            "new_project"
        } else {
            "open_project"
        })
    }

    pub(super) fn show(&mut self, ctx: &egui::Context, studio: &mut StudioState) {
        if !self.is_open() {
            return;
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::Escape)) {
            self.cancel(studio);
            return;
        }
        if self.poll_browse() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        let p = palette_for(studio.theme);
        let screen = ctx.content_rect().size();
        let pad = if screen.x < 720.0 || screen.y < 700.0 {
            16
        } else {
            24
        };
        let inset = 2.0 * f32::from(pad) + 24.0;
        let width = (screen.x * 0.74)
            .clamp(740.0, 916.0)
            .min((screen.x - inset).max(1.0));
        let frame = Frame::NONE
            .fill(p.bg_panel)
            .corner_radius(CornerRadius::same(12))
            .stroke(Stroke::new(1.0, p.border_control))
            .inner_margin(Margin::same(pad))
            .shadow(egui::Shadow {
                offset: [0, 12],
                blur: 32,
                spread: 0,
                color: p.shadow,
            });
        egui::Modal::new(Id::unique(("project-picker", self.create)))
            .frame(frame)
            .show(ctx, |ui| {
                // Modal's default centre area can clip the action row before
                // ScrollArea observes the actual content extent. Reserve the body.
                let height = if self.create {
                    620.0
                } else {
                    (screen.y * 0.70).clamp(420., 670.)
                };
                let height = height.min((screen.y - inset).max(1.0));
                ui.set_width(width);
                ui.set_height(height);
                egui::ScrollArea::vertical()
                    .id_salt("project-picker-content")
                    .max_height(height)
                    .auto_shrink([false, true])
                    .show(ui, |ui| self.contents(ui, studio, screen.y));
            });
        if !self.open {
            // A late reply belongs to this session only.
            self.browsing = None;
        }
    }

    fn contents(&mut self, ui: &mut Ui, studio: &mut StudioState, height: f32) {
        let theme = studio.theme;
        let p = palette_for(theme);
        let info = self.draft.inspect();
        let staged =
            !info["project"].is_null() || !info["template"].is_null() || !info["sample"].is_null();
        let (title, guidance, primary): (&str, Cow<'static, str>, &str) = if !self.create {
            (
                "Open project",
                if self.after_open == Some(AfterOpen::McpMenu) {
                    "Agents join Studio through a project folder. Choose the project whose scene you want to share: a folder containing patina.project.json, scenes or Maps."
                        .into()
                } else {
                    "Choose a folder containing patina.project.json, scenes or Maps.".into()
                },
                "Open project",
            )
        } else if staged {
            (
                "New project",
                if self.saving_to_share() {
                    "Review the staged project. Saving it also shares this map with agents on this computer."
                        .into()
                } else if self.save_current.is_some() {
                    "Review the staged project. Undo creation to change its name or folder.".into()
                } else {
                    "Review the staged project. Undo creation to change its name, tile size or start."
                        .into()
                },
                if self.saving_to_share() {
                    "Save and share project"
                } else {
                    "Save and open project"
                },
            )
        } else if self.saving_to_share() {
            (
                "New project",
                "Agents join Studio through a project folder, and this map is not in one yet. Choose an empty folder or type a new folder name to save your map and edits there, then share it."
                    .into(),
                "Stage project",
            )
        } else if self.save_current.is_some() {
            (
                "New project",
                "Choose an empty folder or type a new folder name to save your current map and edits as a project."
                    .into(),
                "Stage project",
            )
        } else if let Some(template) = self.template {
            (
                "New project",
                match template {
                    Template::Meadowbrook => {
                        "Choose an empty folder for your own copy of Meadowbrook.".into()
                    }
                    Template::FireflyCrossing => {
                        "Choose an empty folder for your own copy of Firefly Crossing.".into()
                    }
                },
                "Stage project",
            )
        } else if let Some(sample) = self.sample {
            (
                "New project",
                format!(
                    "Choose an empty folder for your own {} project.",
                    sample.title()
                )
                .into(),
                "Stage project",
            )
        } else {
            (
                "New project",
                "Choose an empty folder or type a new folder name inside an existing directory."
                    .into(),
                "Stage project",
            )
        };

        ui.horizontal(|ui| {
            let (rect, _) = ui.allocate_exact_size(vec2(52.0, 52.0), Sense::hover());
            ui.painter().rect_filled(rect, 10, p.bg_selected);
            folder(ui, rect.center(), p.accent_text, self.create);
            ui.add_space(6.0);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 3.0;
                ui.label(semibold(title, 24.0).color(p.text_primary));
                ui.label(RichText::new(guidance.as_ref()).color(p.text_secondary));
            });
        });
        ui.add_space(6.0);
        ui.separator();
        ui.add_space(5.0);
        let mut submit = self.directory_field(ui, theme);
        if self.create {
            ui.add_space(5.0);
            submit |= self.project_fields(ui, studio, theme, staged);
        }
        ui.add_space(6.0);
        let ready = self.browsing.is_none() && !self.directory.trim().is_empty();
        ui.horizontal_wrapped(|ui| {
            let action = ui.add_enabled(
                ready,
                Button::new(semibold(primary, 15.0).color(p.text_on_copper))
                    .min_size(vec2(152.0, 40.0))
                    .fill(p.copper)
                    .stroke(Stroke::NONE),
            );
            paint_focus_ring(ui, &action, theme);
            if ready && (action.clicked() || submit) {
                self.error = self.submit(studio, staged).err();
            }
            if self.create && (staged || info["can_redo"] == true) {
                let (label, op) = if staged {
                    ("Undo creation", ProjectHistory::Undo)
                } else {
                    ("Redo creation", ProjectHistory::Redo)
                };
                let history = ui.add(Button::new(label).min_size(vec2(124.0, 40.0)));
                paint_focus_ring(ui, &history, theme);
                if history.clicked() {
                    self.error = self.change_draft(op).err();
                }
            }
            let cancel = ui.add(Button::new("Cancel").min_size(vec2(90.0, 40.0)));
            paint_focus_ring(ui, &cancel, theme);
            if cancel.on_hover_text("Cancel (Esc)").clicked() {
                self.cancel(studio);
            }
        });

        if let Some(error) = &self.error {
            ui.add_space(6.0);
            ui.colored_label(p.error, error);
            if !self.create {
                let back = ui.button("Back to recent projects");
                paint_focus_ring(ui, &back, theme);
                if back.clicked() {
                    self.error = None;
                    self.focus_directory = true;
                }
            }
        } else if !self.create {
            ui.add_space(10.0);
            ui.separator();
            ui.add_space(6.0);
            self.recent_projects(ui, studio, height);
        }
    }

    fn directory_field(&mut self, ui: &mut Ui, theme: StudioTheme) -> bool {
        let p = palette_for(theme);
        let title = if self.create {
            "New or empty project directory"
        } else {
            "Project directory"
        };
        let label = ui.label(semibold(title, 15.0).color(p.text_primary));
        ui.horizontal(|ui| {
            let width = (ui.available_width() - ui.spacing().item_spacing.x - 118.0).max(60.0);
            let directory = ui
                .add_sized(
                    [width, 40.0],
                    egui::TextEdit::singleline(&mut self.directory)
                        .id(Id::unique(("project-directory", self.create)))
                        .hint_text("Type or paste a folder path")
                        .desired_width(f32::INFINITY)
                        .margin(Margin::symmetric(10, 9)),
                )
                .labelled_by(label.id);
            if std::mem::take(&mut self.focus_directory)
                || ui.input(|i| i.modifiers.command && i.key_pressed(Key::L))
            {
                directory.request_focus();
            }
            paint_focus_ring(ui, &directory, theme);
            if directory.changed() {
                self.error = None;
            }
            let choosing = self.browsing.is_some();
            let browse = ui.add_enabled(
                !choosing,
                Button::new(if choosing { "Choosing…" } else { "Browse…" })
                    .min_size(vec2(118.0, 40.0)),
            );
            paint_focus_ring(ui, &browse, theme);
            if browse.clicked() {
                self.start_browse(choose_directory);
                ui.ctx().request_repaint();
            }
            directory.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter))
        })
        .inner
    }

    fn project_fields(
        &mut self,
        ui: &mut Ui,
        studio: &StudioState,
        theme: StudioTheme,
        staged: bool,
    ) -> bool {
        let p = palette_for(theme);
        let mut submit = false;
        let tile_width = 170.0;
        let wide = ui.available_width() >= 480.0;
        let saving_current = self.save_current.is_some();
        let template = self.template;
        let sample = self.sample;
        let fixed_preset = template.is_some() || sample.is_some();
        // A template or sample keeps its own name and tile size: shown, read-only, without
        // replacing what the person typed for a new map.
        let (mut preset_name, mut preset_tile) = if let Some(t) = template {
            (t.title().to_owned(), t.tile_size())
        } else if let Some(s) = sample {
            (s.title().to_owned(), 32)
        } else {
            (String::new(), self.tile_size)
        };
        ui.add_enabled_ui(!staged, |ui| {
            ui.horizontal_wrapped(|ui| {
                let width = if wide {
                    ui.available_width() - tile_width - ui.spacing().item_spacing.x
                } else {
                    ui.available_width()
                };
                ui.add_enabled_ui(!fixed_preset, |ui| {
                    ui.allocate_ui_with_layout(
                        vec2(width, 0.0),
                        Layout::top_down(Align::Min),
                        |ui| {
                            let label =
                                ui.label(semibold("Project name", 15.0).color(p.text_primary));
                            let shown = if fixed_preset {
                                &mut preset_name
                            } else {
                                &mut self.name
                            };
                            let name = ui
                                .add_sized(
                                    [width, 40.0],
                                    egui::TextEdit::singleline(shown)
                                        .desired_width(f32::INFINITY)
                                        .margin(Margin::symmetric(10, 9)),
                                )
                                .labelled_by(label.id);
                            paint_focus_ring(ui, &name, theme);
                            if name.changed() {
                                self.error = None;
                            }
                            submit = name.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                        },
                    );
                });
                ui.add_enabled_ui(!fixed_preset && !saving_current, |ui| {
                    ui.vertical(|ui| {
                        let label =
                            ui.label(semibold("Tile size (pixels)", 15.0).color(p.text_primary));
                        let shown = if fixed_preset || saving_current {
                            &mut preset_tile
                        } else {
                            &mut self.tile_size
                        };
                        let size = ui
                            .add_sized(
                                [tile_width, 40.0],
                                egui::DragValue::new(shown).range(1..=256),
                            )
                            .labelled_by(label.id);
                        paint_focus_ring(ui, &size, theme);
                        if size.changed() {
                            self.error = None;
                        }
                    });
                });
            });
            ui.add_space(5.0);
            ui.label(semibold("Start with", 15.0).color(p.text_primary));
            ui.horizontal_wrapped(|ui| {
                if saving_current {
                    let choice = ui
                        .add(
                            Button::selectable(true, "Current session").min_size(vec2(128.0, 29.0)),
                        )
                        .on_hover_text(
                            "Saves your open map, edits, undo history, tabs and scripts into the chosen project folder.",
                        );
                    paint_focus_ring(ui, &choice, theme);
                    return;
                }
                for (start, text, hint) in [
                    (
                        ProjectStart::Playable,
                        "Playable map",
                        "A player spawn, starter tiles and characters. Press Play right away.",
                    ),
                    (
                        ProjectStart::Empty,
                        "Empty map",
                        "No player and no starter art. Import your own sprites and tiles.",
                    ),
                ] {
                    let chosen =
                        self.template.is_none() && self.sample.is_none() && self.start == start;
                    let choice = ui
                        .add(Button::selectable(chosen, text).min_size(vec2(128.0, 29.0)))
                        .on_hover_text(hint);
                    paint_focus_ring(ui, &choice, theme);
                    if choice.clicked() {
                        self.start = start;
                        self.template = None;
                        self.sample = None;
                        self.error = None;
                    }
                }
                for choice in Template::ALL {
                    let button = ui
                        .add(
                            Button::selectable(self.template == Some(choice), choice.title())
                                .min_size(vec2(128.0, 29.0)),
                        )
                        .on_hover_text(
                            "Your own copy of this example. The bundled template is never changed.",
                        );
                    paint_focus_ring(ui, &button, theme);
                    if button.clicked() {
                        self.template = Some(choice);
                        self.sample = None;
                        self.error = None;
                    }
                }
                for choice in Sample::ALL {
                    let button = ui
                        .add(
                            Button::selectable(self.sample == Some(choice), choice.title())
                                .min_size(vec2(128.0, 29.0)),
                        )
                        .on_hover_text(
                            "Your own starter or recipe project, with its map and companion scripts.",
                        );
                    paint_focus_ring(ui, &button, theme);
                    if button.clicked() {
                        self.sample = Some(choice);
                        self.template = None;
                        self.error = None;
                    }
                }
            });
        });
        ui.add_space(6.0);
        Frame::NONE
            .fill(p.bg_sunken)
            .stroke(Stroke::new(1.0, p.border_default))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(11))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                if saving_current {
                    let current = studio.current_map_path();
                    let active_rel = if engine_scene::project_path::validate_rel(&current).is_ok()
                        && engine_scene::project_path::has_scene_json_suffix(&current)
                    {
                        current
                    } else {
                        FIRST_SCENE.to_owned()
                    };
                    ui.label(
                        semibold(
                            format!(
                                "{} · {} px tiles · current session",
                                studio.doc.name, self.tile_size
                            ),
                            16.0,
                        )
                        .color(p.accent_text),
                    );
                    let mut files = vec![active_rel, MANIFEST.to_owned()];
                    for parked in studio.parked_maps.keys() {
                        if !files.contains(parked) {
                            files.insert(files.len() - 1, parked.clone());
                        }
                    }
                    ui.label(
                        RichText::new(files.join("   ·   "))
                            .monospace()
                            .color(p.text_secondary),
                    );
                    ui.label(
                        RichText::new(if staged {
                            "Ready to save. Your open map, edits and scripts will be written into the folder above."
                        } else {
                            "Staging is reversible. Files are written only when you save."
                        })
                        .color(p.text_secondary),
                    );
                    return;
                }
                if let Some(template) = self.template {
                    ui.label(
                        semibold(
                            format!(
                                "{} · {} px tiles · your own copy of the template",
                                template.title(),
                                template.tile_size()
                            ),
                            16.0,
                        )
                        .color(p.accent_text),
                    );
                    let mut files: Vec<_> = template.files().iter().map(|(f, _)| *f).collect();
                    files.push(MANIFEST);
                    ui.label(
                        RichText::new(files.join("   ·   "))
                            .monospace()
                            .color(p.text_secondary),
                    );
                    ui.label(
                        RichText::new(if staged {
                            "Ready to save. The template's files will be copied into the folder above. The bundled template is never changed."
                        } else {
                            "Staging is reversible. Files are copied only when you save."
                        })
                        .color(p.text_secondary),
                    );
                    return;
                }
                if let Some(sample) = self.sample {
                    ui.label(
                        semibold(
                            format!("{} · 32 px tiles · starter project", sample.title()),
                            16.0,
                        )
                        .color(p.accent_text),
                    );
                    let mut files: Vec<&str> = StudioState::sample_project_scripts(sample)
                        .into_iter()
                        .map(|(f, _)| f)
                        .collect();
                    files.push(sample.scene());
                    files.push(MANIFEST);
                    ui.label(
                        RichText::new(files.join("   ·   "))
                            .monospace()
                            .color(p.text_secondary),
                    );
                    ui.label(
                        RichText::new(if staged {
                            "Ready to save. The project's files will be created in the folder above."
                        } else {
                            "Staging is reversible. Files are created only when you save."
                        })
                        .color(p.text_secondary),
                    );
                    return;
                }
                let contents = match self.start {
                    ProjectStart::Playable => "player spawn and starter art",
                    ProjectStart::Empty => "0 entities",
                };
                ui.label(
                    semibold(
                        format!("Main · {} px tiles · {contents}", self.tile_size),
                        16.0,
                    )
                    .color(p.accent_text),
                );
                ui.label(
                    RichText::new(format!("{MANIFEST}   ·   {FIRST_SCENE}"))
                        .monospace()
                        .color(p.text_secondary),
                );
                ui.label(
                    RichText::new(if staged {
                        "Ready to save. Both files will be created in the folder above."
                    } else {
                        "Staging is reversible. Files are created only when you save."
                    })
                    .color(p.text_secondary),
                );
            });
        submit
    }

    fn recent_projects(&mut self, ui: &mut Ui, studio: &mut StudioState, height: f32) {
        let theme = studio.theme;
        let p = palette_for(theme);
        ui.label(semibold("Recent projects", 16.0).color(p.text_primary));
        if studio.recent_projects.is_empty() {
            ui.label(RichText::new("Projects you open will appear here.").color(p.text_secondary));
            return;
        }
        let recent = egui::ScrollArea::vertical()
            .id_salt("project-picker-recents")
            .max_height((height - 400.0).clamp(142.0, 328.0))
            .show(ui, |ui| {
                let mut chosen = None;
                ui.add_enabled_ui(self.browsing.is_none(), |ui| {
                    for (index, entry) in studio.recent_projects.iter().enumerate() {
                        if recent_row(ui, theme, entry) {
                            chosen = Some((index, entry.path.clone()));
                        }
                    }
                });
                chosen
            })
            .inner;
        if let Some((index, path)) = recent {
            self.error = self.open_existing(studio, Some((index, path))).err();
        }
    }

    fn open_existing(
        &mut self,
        studio: &mut StudioState,
        recent: Option<(usize, String)>,
    ) -> Result<(), String> {
        let recovering = |s: &StudioState| s.upgrade_prompt && s.upgrade_recovery_root.is_some();
        let pending = recovering(studio);
        if recent.is_none() && !studio.has_open_workspace() && studio.has_any_unsaved_changes() {
            let clean = crate::state::clean_absolute_project_root(Path::new(self.directory.trim()))
                .map_err(|e| e.to_string())?;
            if !clean.is_dir() {
                return Err(format!("{}: directory does not exist.", clean.display()));
            }
            self.open = false;
            studio.open_modal(crate::state::StudioModal::UnsavedChangesPrompt {
                pending: crate::state::PendingDestructiveAction::OpenProject {
                    path: Some(clean.display().to_string()),
                },
            });
            return Ok(());
        }
        let result = match recent {
            Some((index, path)) => studio.open_recent_project_entry(path, Some(index)),
            None => studio.open_project_directory(Path::new(self.directory.trim())),
        };
        // File > Open project can run on Welcome. Reopening the held folder
        // reuses its documents and leaves the start screen for us to dismiss.
        if result.is_ok() && matches!(studio.modal, Some(crate::state::StudioModal::StartScreen)) {
            studio.dismiss_modal_for_picker();
        }
        // An interrupted upgrade opens a separate recovery window. Release
        // the modal so Restore and Not now can receive keyboard and mouse input.
        if result.is_ok() || (!pending && recovering(studio)) {
            self.open = false;
            if result.is_ok() {
                self.finish_open(studio);
            }
        }
        result.map_err(|e| e.to_string())
    }

    fn submit(&mut self, studio: &mut StudioState, staged: bool) -> Result<(), String> {
        if !self.create {
            return self.open_existing(studio, None);
        }
        let root = Path::new(self.directory.trim());
        if staged {
            if self.save_current.is_some() {
                studio.save_current_session_into_staged_project(root, &self.draft)?;
                let follow_up = self.save_current.take();
                studio.pending_unrooted_save = None;
                self.open = false;
                self.browsing = None;
                self.error = None;
                self.finish_open(studio);
                if let Some(follow_up) = follow_up {
                    studio.finish_unrooted_save_follow_up(follow_up);
                }
                return Ok(());
            }
            studio.open_staged_project(root, &self.draft)?;
        } else {
            check_destination(root).map_err(|e| e.to_string())?;
            if let Some(template) = self.template {
                self.draft
                    .copy_template(self.draft.revision(), template, false, STUDIO)?;
                return Ok(());
            }
            if let Some(sample) = self.sample {
                self.draft.create_sample(
                    self.draft.revision(),
                    sample,
                    StudioState::sample_project_scripts(sample),
                    false,
                    STUDIO,
                )?;
                return Ok(());
            }
            self.draft.create(
                self.draft.revision(),
                EmptyProject {
                    name: self.name.clone(),
                    tile_size: self.tile_size,
                    start: self.start,
                },
                false,
                STUDIO,
            )?;
            return Ok(());
        }
        self.open = false;
        self.finish_open(studio);
        Ok(())
    }

    fn change_draft(&mut self, op: ProjectHistory) -> Result<(), String> {
        self.draft.history(self.draft.revision(), op, STUDIO)?;
        if matches!(op, ProjectHistory::Redo) {
            self.template = self.draft.template();
            self.sample = self.draft.sample();
            if let Some(project) = self.draft.project(false) {
                self.name = project.name.clone();
                self.tile_size = project.tile_size;
                self.start = project.start;
            }
        }
        Ok(())
    }
}

fn folder(ui: &Ui, center: egui::Pos2, ink: Color32, new: bool) {
    let painter = ui.painter();
    let tab = Rect::from_min_size(center - vec2(15.0, 12.0), vec2(14.0, 9.0));
    let body = Rect::from_center_size(center + vec2(0.0, 2.0), vec2(30.0, 19.0));
    painter.rect_filled(tab, 3, ink);
    painter.rect_filled(body, 3, ink);
    let c = body.center();
    let stroke = Stroke::new(2.0, ui.visuals().panel_fill);
    if new {
        painter.line_segment([c - vec2(5.0, 0.0), c + vec2(5.0, 0.0)], stroke);
        painter.line_segment([c - vec2(0.0, 5.0), c + vec2(0.0, 5.0)], stroke);
    } else {
        let fold = c - vec2(8.0, 4.0);
        painter.line_segment([body.left_bottom() + vec2(2.0, 0.0), fold], stroke);
        painter.line_segment([fold, body.right_top() + vec2(0.0, 5.5)], stroke);
    }
}

/// Keep the full name and path available to keyboard and screen reader users
/// even where a long path must be clipped to one line on screen.
fn recent_row(ui: &mut Ui, theme: StudioTheme, entry: &RecentProjectEntry) -> bool {
    let p = palette_for(theme);
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 62.0), Sense::click());
    response.widget_info(|| {
        WidgetInfo::labeled(
            Role::Button,
            response.enabled(),
            format!("Open recent project {} ({})", entry.name, entry.path),
        )
    });
    let hover = response.hovered() || response.has_focus();
    if response.gained_focus() {
        response.scroll_to_me(None);
    }
    let painter = ui.painter();
    painter.rect_filled(rect, 7, if hover { p.bg_selected } else { p.bg_raised });
    painter.rect_stroke(
        rect,
        7,
        Stroke::new(1.0, if hover { p.accent } else { p.border_default }),
        StrokeKind::Inside,
    );
    let tint = if entry.is_missing {
        p.warning
    } else {
        p.accent_text
    };
    folder(ui, rect.left_center() + vec2(31.0, 0.0), tint, false);
    let caption = if entry.is_missing {
        "Missing"
    } else {
        "Open →"
    };
    painter.text(
        rect.right_center() - vec2(18.0, 0.0),
        Align2::RIGHT_CENTER,
        caption,
        FontId::proportional(14.0),
        tint,
    );
    let area = Rect::from_min_max(
        rect.left_top() + vec2(60.0, 0.0),
        rect.right_bottom() - vec2(90.0, 0.0),
    );
    let text = painter.with_clip_rect(area);
    text.text(
        area.left_center() - vec2(0.0, 11.0),
        Align2::LEFT_CENTER,
        &entry.name,
        FontId::proportional(16.0),
        p.text_primary,
    );
    text.text(
        area.left_center() + vec2(0.0, 11.0),
        Align2::LEFT_CENTER,
        &entry.path,
        FontId::monospace(13.0),
        p.text_secondary,
    );
    paint_focus_ring(ui, &response, theme);
    response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(&entry.path)
        .clicked()
}

impl StudioState {
    /// Publish a staged blank project, then replace the active scene with its saved default.
    pub fn open_staged_project(&mut self, root: &Path, draft: &ProjectDraft) -> Result<(), String> {
        if self.has_any_unsaved_changes() {
            return Err(
                "Save or discard the current project's edits before creating another project."
                    .into(),
            );
        }
        check_destination(root).map_err(|e| e.to_string())?;
        let clean_root =
            crate::state::clean_absolute_project_root(root).map_err(|e| e.to_string())?;
        draft.persist(draft.revision(), &clean_root)?;
        self.open_project_directory(&clean_root)
            .map_err(|e| e.to_string())?;
        let scene = self.current_map_path();
        self.record_carried_project_audit(&clean_root, draft, &scene);
        Ok(())
    }
}

#[cfg(target_os = "windows")]
fn choose_directory() -> PickResult {
    use std::os::windows::process::CommandExt;

    // Windows PowerShell ships with .NET Framework. Use Explorer's resizable
    // Common Item Dialog on its STA. Keep the script constant, with no paths
    // or other user input interpolated into it. Cancel returns empty stdout.
    const PICKER: &str = r#"
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

public static class PatinaFolders {
    [ComImport, Guid("DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7")]
    class FileOpenDialog {}

    // IFileDialog in shell order through GetResult. Unused slots are never called.
    [ComImport, Guid("42F85136-DB7E-439C-85F1-E4075D135FC8"),
     InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IFileDialog {
        [PreserveSig] int Show(IntPtr owner);
        void SetFileTypes(); void SetFileTypeIndex(); void GetFileTypeIndex();
        void Advise(); void Unadvise();
        void SetOptions(uint flags); uint GetOptions();
        void SetDefaultFolder(); void SetFolder(); void GetFolder(); void GetCurrentSelection();
        void SetFileName(); void GetFileName();
        void SetTitle([MarshalAs(UnmanagedType.LPWStr)] string title);
        void SetOkButtonLabel(); void SetFileNameLabel();
        IShellItem GetResult();
    }

    [ComImport, Guid("43826D1E-E718-42EE-BC55-A1E261C37BFE"),
     InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IShellItem {
        void BindToHandler(); void GetParent();
        [return: MarshalAs(UnmanagedType.LPWStr)] string GetDisplayName(uint type);
    }

    public static string Choose() {
        const uint PICKFOLDERS = 0x20, FORCEFILESYSTEM = 0x40, NOCHANGEDIR = 8;
        const uint FILESYSPATH = 0x80058000;
        const int CANCELLED = unchecked((int)0x800704C7);
        var dialog = (IFileDialog)new FileOpenDialog();
        try {
            dialog.SetOptions(dialog.GetOptions() | PICKFOLDERS | FORCEFILESYSTEM | NOCHANGEDIR);
            dialog.SetTitle("Choose a Patina project folder");
            int result = dialog.Show(IntPtr.Zero);
            if (result == CANCELLED) return String.Empty;
            Marshal.ThrowExceptionForHR(result);
            var item = dialog.GetResult();
            try { return item.GetDisplayName(FILESYSPATH); }
            finally { Marshal.ReleaseComObject(item); }
        } finally { Marshal.ReleaseComObject(dialog); }
    }
}
'@
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
[Console]::Write([PatinaFolders]::Choose())
"#;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let output = Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-STA", "-Command", PICKER])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| {
            format!("Could not start the Windows folder picker ({e}). Enter the path here.")
        })?;
    if !output.status.success() {
        return Err(
            "Windows could not open the folder picker. Type or paste the project folder path here."
                .into(),
        );
    }
    let path = String::from_utf8(output.stdout)
        .map_err(|_| "The selected path could not be read. Type or paste it here.")?;
    Ok((!path.is_empty()).then_some(path))
}

#[cfg(not(target_os = "windows"))]
fn choose_directory() -> PickResult {
    #[cfg(target_os = "linux")]
    let dialogs: &[(&str, &[&str])] = &[
        (
            "zenity",
            &[
                "--file-selection",
                "--directory",
                "--title=Choose a project directory",
            ],
        ),
        (
            "kdialog",
            &[
                "--getexistingdirectory",
                ".",
                "--title",
                "Choose a project directory",
            ],
        ),
    ];
    #[cfg(target_os = "macos")]
    let dialogs: &[(&str, &[&str])] = &[(
        "osascript",
        &[
            "-e",
            "POSIX path of (choose folder with prompt \"Choose a project directory\")",
        ],
    )];
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let dialogs: &[(&str, &[&str])] = &[];
    for (program, args) in dialogs {
        match Command::new(program).args(*args).output() {
            Ok(output) if output.status.success() => {
                let path = String::from_utf8(output.stdout).map_err(|e| e.to_string())?;
                let path = path.trim_end_matches(['\r', '\n']);
                return Ok((!path.is_empty()).then(|| path.to_owned()));
            }
            Ok(output) if output.status.code() == Some(1) => return Ok(None),
            _ => {}
        }
    }
    Err("Enter the directory path here. The desktop folder picker is unavailable.".into())
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    #[test]
    fn the_folder_picker_runs_off_the_ui_thread() {
        let mut panel = Panel::default();
        panel.begin(false);
        let (release, wait) = std::sync::mpsc::channel::<()>();
        // A picker that stays open until the test closes it, like a real dialog.
        panel.start_browse(move || {
            let _ = wait.recv();
            Ok(Some("/projects/meadow".into()))
        });
        // Returned at once; the dialog is still open and the panel knows it.
        assert!(panel.poll_browse());
        assert_eq!(panel.directory, "");
        release.send(()).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while panel.poll_browse() {
            assert!(
                std::time::Instant::now() < deadline,
                "picker result never arrived"
            );
            std::thread::yield_now();
        }
        assert_eq!(panel.directory, "/projects/meadow");
        assert!(panel.error.is_none());
        // A picker that fails reports why.
        panel.start_browse(|| Err("no dialog".into()));
        while panel.poll_browse() {
            std::thread::yield_now();
        }
        assert_eq!(panel.error.as_deref(), Some("no dialog"));
    }

    #[test]
    fn cancelled_and_stale_picks_keep_the_typed_path() {
        let mut panel = Panel::default();
        panel.begin(false);
        panel.directory = "manual".into();
        let (tx, rx) = std::sync::mpsc::channel();
        panel.browsing = Some((panel.directory.clone(), rx));
        tx.send(Ok(None)).unwrap();
        assert!(!panel.poll_browse());
        assert_eq!(panel.directory, "manual");

        let (tx, rx) = std::sync::mpsc::channel();
        panel.browsing = Some((panel.directory.clone(), rx));
        panel.directory = "changed".into();
        tx.send(Ok(Some("late".into()))).unwrap();
        assert!(!panel.poll_browse());
        assert_eq!(panel.directory, "changed");

        let (tx, rx) = std::sync::mpsc::channel();
        panel.browsing = Some((panel.directory.clone(), rx));
        panel.begin(true);
        assert!(tx.send(Ok(Some("late".into()))).is_err());
        assert!(!panel.poll_browse());
        assert!(panel.directory.is_empty());
    }

    // Use the same AccessKit input driver as the Start screen and menu tests.
    use crate::ui::{StudioUiInteraction, place_browser_tests::Window};

    fn picker<const CREATE: bool>(
        _: &mut Ui,
        ctx: &egui::Context,
        studio: &mut StudioState,
        ui: &mut StudioUiInteraction,
    ) {
        if ui.new_project.tile_size == 0 {
            crate::theme::apply_studio_theme(ctx, studio.theme);
            ui.new_project.begin(CREATE);
        }
        ui.new_project.show(ctx, studio);
    }

    #[test]
    fn recent_project_row_opens_the_recorded_folder_in_both_layouts() {
        for (size, theme) in [
            (vec2(1024.0, 640.0), StudioTheme::PatinaDark),
            (vec2(1440.0, 900.0), StudioTheme::PatinaLight),
        ] {
            let root = tempfile::tempdir().unwrap();
            let mut draft = ProjectDraft::default();
            draft
                .create(
                    0,
                    EmptyProject {
                        name: "Copper Coast".into(),
                        tile_size: 32,
                        start: Default::default(),
                    },
                    false,
                    STUDIO,
                )
                .unwrap();
            draft.persist(draft.revision(), root.path()).unwrap();
            let mut studio = StudioState::new_with_sample();
            studio.theme = theme;
            studio.record_recent_project("Copper Coast", root.path().display().to_string());
            let path = &studio.recent_projects[0].path;
            let label = format!("Open recent project Copper Coast ({path})");
            let mut window = Window::new(picker::<false>, size);
            window.wait(&mut studio, 3);
            let field = window.rect_where("path", |_, _, text| text);
            let browse = window.rect_where("browse", |name, _, _| name == "Browse…");
            let row = window.rect_where("recent project", |name, _, _| name == label);
            let screen = Rect::from_min_size(egui::Pos2::ZERO, size);
            assert!(
                field.width() > 550.0 && row.width() > 700.0,
                "{field:?} {row:?}"
            );
            assert!(screen.contains_rect(row) && screen.contains_rect(browse));
            assert!(field.right() < browse.left());
            window.click(&mut studio, &label);
            assert_eq!(studio.doc.name, "Main");
            assert_eq!(studio.doc.tile_size, 32);
            assert_eq!(
                studio.files.project_root.unwrap().canonicalize().unwrap(),
                root.path().canonicalize().unwrap()
            );
        }
    }

    #[test]
    fn open_and_recent_hand_interrupted_projects_to_recovery_only() {
        use engine_upgrade::fs;
        let interrupted = tempfile::tempdir().unwrap();
        let root = interrupted.path();
        let scene = "scenes/meadowbrook.scene.json";
        std::fs::create_dir(root.join("scenes")).unwrap();
        std::fs::copy(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../testdata/upgrade/preview1/meadowbrook")
                .join(scene),
            root.join(scene),
        )
        .unwrap();
        let registry = engine_sprite::upgrade::project_registry().unwrap();
        let plan = fs::inspect(root, &registry).unwrap().plan;
        fs::apply_with_fault(
            root,
            &registry,
            &plan.plan_id,
            STUDIO,
            fs::Fault::StopAfterRenames(1),
        )
        .unwrap();
        let current = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .bootstrap_and_open_sample_project(current.path())
            .unwrap();
        let prior = studio.scene_path.clone();
        for recent in [false, true] {
            studio.record_recent_project("Interrupted", root.display().to_string());
            let path = studio.recent_projects[0].path.clone();
            let mut window = Window::new(
                |ui, ctx, studio, state| {
                    picker::<false>(ui, ctx, studio, state);
                    if studio.upgrade_recovery_root.is_some() {
                        assert!(!state.new_project.is_open());
                    }
                    state.project_upgrade.show(ctx, studio);
                },
                vec2(1024., 640.),
            );
            window.wait(&mut studio, 3);
            if recent {
                window.click(
                    &mut studio,
                    &format!("Open recent project Interrupted ({path})"),
                );
            } else {
                window.frame(&mut studio, vec![egui::Event::Text(path)]);
                window.key(&mut studio, Key::Enter, egui::Modifiers::NONE);
            }
            window.wait(&mut studio, 2);
            assert_eq!(studio.upgrade_recovery_root.as_deref(), Some(root));
            assert_eq!(studio.scene_path, prior);
            window.rect_where("Restore", |label, _, _| label == "Restore upgrade 1");
            window.click(&mut studio, "Not now");
            assert!(studio.upgrade_recovery_root.is_none());
            assert_eq!(studio.scene_path, prior);
        }
    }

    #[test]
    fn ordinary_open_failure_keeps_the_picker_and_typed_path() {
        let temp = tempfile::tempdir().unwrap();
        let missing = temp.path().join("missing").display().to_string();
        let mut studio = StudioState::new_with_sample();
        let mut window = Window::new(picker::<false>, vec2(1024., 640.));
        window.wait(&mut studio, 3);
        window.frame(&mut studio, vec![egui::Event::Text(missing.clone())]);
        window.key(&mut studio, Key::Enter, egui::Modifiers::NONE);
        window.click(&mut studio, "Back to recent projects");
        window.rect_where("retained path", |_, value, input| {
            input && value == Some(missing.as_str())
        });
        assert!(studio.upgrade_recovery_root.is_none());
    }

    /// By hand, the New project panel stages the same command an agent sends over MCP and
    /// writes the same files: a person's first project opens on a map Play accepts.
    #[test]
    fn a_person_stages_undoes_and_saves_the_same_playable_start_an_agent_sends() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("First game");
        let mut studio = StudioState::new_with_sample();
        let mut window = Window::new(picker::<true>, vec2(1024.0, 640.0));
        window.wait(&mut studio, 3);
        window.frame(
            &mut studio,
            vec![egui::Event::Text(root.display().to_string())],
        );
        // The guided default is the playable start. Choosing Empty and back is reversible.
        window.rect_where("player spawn", |_, v, _| {
            v.is_some_and(|v| v.ends_with("player spawn and starter art"))
        });
        window.click(&mut studio, "Empty map");
        window.rect_where("0 entities", |_, v, _| {
            v.is_some_and(|v| v.ends_with("0 entities"))
        });
        window.click(&mut studio, "Playable map");
        window.click(&mut studio, "Stage project");
        assert!(!root.exists());
        window.click(&mut studio, "Undo creation");
        window.click(&mut studio, "Empty map");
        window.click(&mut studio, "Redo creation");
        // Redo restores the staged start along with the name and tile size.
        window.rect_where("player spawn", |_, v, _| {
            v.is_some_and(|v| v.ends_with("player spawn and starter art"))
        });
        window.click(&mut studio, "Save and open project");

        let agent = temp.path().join("Agent");
        let mut draft = ProjectDraft::default();
        let wire = serde_json::json!({"name":"Untitled Project","tile_size":16,"start":"playable"});
        draft
            .create(
                0,
                serde_json::from_value(wire).unwrap(),
                false,
                "stdio:agent",
            )
            .unwrap();
        draft.persist(1, &agent).unwrap();
        for path in [MANIFEST, FIRST_SCENE] {
            assert_eq!(
                std::fs::read(root.join(path)).unwrap(),
                std::fs::read(agent.join(path)).unwrap(),
                "{path}"
            );
        }
        assert_eq!(studio.files.project_root.as_deref(), Some(root.as_path()));
        assert!(studio.place_offers_starter);
        assert_eq!(studio.doc.entities.len(), 1);
        studio.start_play().unwrap();
        assert!(studio.pie.is_some());
    }

    #[test]
    fn new_project_keyboard_stage_undo_redo_and_explicit_save() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("New project");
        let mut studio = StudioState::new_with_sample();
        let mut window = Window::new(picker::<true>, vec2(1024.0, 640.0));
        window.wait(&mut studio, 3);
        window.frame(
            &mut studio,
            vec![egui::Event::Text(root.display().to_string())],
        );
        window.key(&mut studio, Key::Enter, egui::Modifiers::NONE);
        assert!(!root.exists());
        window.click(&mut studio, "Undo creation");
        window.click(&mut studio, "Redo creation");
        assert!(!root.exists());
        window.click(&mut studio, "Save and open project");
        assert!(root.join(MANIFEST).is_file());
        assert!(root.join(FIRST_SCENE).is_file());
        assert_eq!(studio.files.project_root.as_deref(), Some(root.as_path()));
        assert_eq!(studio.doc.name, "Main");
    }

    #[test]
    fn unrooted_dirty_session_saves_current_map_and_edits_into_chosen_project_and_continues() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("SavedTrial");
        let mut studio = StudioState::new_with_sample();
        studio.open_trial_template_scene();
        let cell = glam::IVec2::new(1, 1);
        let original = studio.doc.layer("Ground").unwrap().get_tile(cell);
        let painted = if original == 4 { 2 } else { 4 };
        studio
            .paint_specific_tile_at("Ground", cell, painted, None)
            .unwrap();
        assert!(!studio.has_open_workspace());
        assert!(studio.has_any_unsaved_changes());

        // Ctrl+S / SaveScene queues current-session save in new_project::Panel without dead-ending.
        studio.execute_command_action(crate::state::CommandAction::SaveScene);
        let mut window = Window::new(
            |_, ctx, studio, ui| {
                crate::theme::apply_studio_theme(ctx, studio.theme);
                if let Some(follow_up) = studio.pending_unrooted_save.take() {
                    let welcome = studio.should_return_to_welcome();
                    ui.new_project
                        .begin_save_current_session(studio, follow_up, welcome);
                }
                ui.new_project.show(ctx, studio);
            },
            vec2(1024.0, 640.0),
        );
        window.wait(&mut studio, 3);
        window.frame(
            &mut studio,
            vec![egui::Event::Text(root.display().to_string())],
        );
        window.click(&mut studio, "Stage project");
        assert!(!root.exists(), "staging must not touch disk");
        window.click(&mut studio, "Save and open project");

        assert_eq!(studio.files.project_root.as_deref(), Some(root.as_path()));
        assert!(!studio.has_any_unsaved_changes());
        assert_eq!(
            studio.doc.layer("Ground").unwrap().get_tile(cell),
            painted,
            "in-memory painted edit preserved"
        );
        let disk_scene = engine_scene::SceneDocument::from_json(
            &std::fs::read_to_string(root.join("scenes/trial_courtyard.scene.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            disk_scene.layer("Ground").unwrap().get_tile(cell),
            painted,
            "disk scene in chosen project contains the painted edit"
        );
        assert!(
            root.join("behaviors/steward_trial.pscript").is_file(),
            "companion scripts saved into chosen project"
        );
        // Undo stack survives adopting the project folder!
        studio.undo().unwrap().unwrap();
        assert_eq!(studio.doc.layer("Ground").unwrap().get_tile(cell), original);

        // Also verify UnsavedChangesPrompt -> Save & Continue (`CloseWindow`) on an unrooted dirty session!
        let close_root = temp.path().join("SavedOnClose");
        let mut closing = StudioState::new_with_sample();
        closing
            .paint_specific_tile_at("Ground", cell, painted, None)
            .unwrap();
        assert!(!closing.request_close_window());
        assert!(matches!(
            closing.modal,
            Some(crate::state::StudioModal::UnsavedChangesPrompt { .. })
        ));
        closing.confirm_save_and_continue().unwrap();
        let mut close_win = Window::new(
            |_, ctx, studio, ui| {
                crate::theme::apply_studio_theme(ctx, studio.theme);
                if let Some(follow_up) = studio.pending_unrooted_save.take() {
                    let welcome = studio.should_return_to_welcome();
                    ui.new_project
                        .begin_save_current_session(studio, follow_up, welcome);
                }
                ui.new_project.show(ctx, studio);
            },
            vec2(1024.0, 640.0),
        );
        close_win.wait(&mut closing, 3);
        // Cancelling returns to UnsavedChangesPrompt without losing edits.
        close_win.click(&mut closing, "Cancel");
        assert!(matches!(
            closing.modal,
            Some(crate::state::StudioModal::UnsavedChangesPrompt { .. })
        ));
        closing.confirm_save_and_continue().unwrap();
        close_win.wait(&mut closing, 2);
        close_win.frame(
            &mut closing,
            vec![egui::Event::Text(close_root.display().to_string())],
        );
        close_win.click(&mut closing, "Stage project");
        close_win.click(&mut closing, "Save and open project");
        assert!(closing.should_exit_app);
        let saved_close_doc = engine_scene::SceneDocument::from_json(
            &std::fs::read_to_string(close_root.join("scenes/meadowbrook_sample.scene.json"))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            saved_close_doc.layer("Ground").unwrap().get_tile(cell),
            painted
        );
    }

    fn collect_project_tree(root: &Path) -> Vec<(String, Vec<u8>)> {
        fn walk(base: &Path, dir: &Path, out: &mut Vec<(String, Vec<u8>)>) {
            for entry in std::fs::read_dir(dir).unwrap().flatten() {
                let path = entry.path();
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if name_str.starts_with(".patina-") && name_str.ends_with(".lock") {
                    continue;
                }
                if path.is_dir() {
                    walk(base, &path, out);
                } else {
                    let rel = path
                        .strip_prefix(base)
                        .unwrap()
                        .to_string_lossy()
                        .replace('\\', "/");
                    out.push((rel, std::fs::read(&path).unwrap()));
                }
            }
        }
        let mut files = Vec::new();
        walk(root, root, &mut files);
        files.sort_by(|a, b| a.0.cmp(&b.0));
        files
    }

    #[test]
    fn new_project_panel_offers_and_stages_every_sample_matching_mcp() {
        let temp = tempfile::tempdir().unwrap();
        for (idx, sample) in Sample::ALL.into_iter().enumerate() {
            let studio_dir = temp.path().join(format!("panel_{idx}"));
            let agent_dir = temp.path().join(format!("agent_{idx}"));
            let mut studio = StudioState::new_with_sample();
            let mut window = Window::new(picker::<true>, vec2(1280.0, 760.0));
            window.wait(&mut studio, 3);
            window.frame(
                &mut studio,
                vec![egui::Event::Text(studio_dir.display().to_string())],
            );
            window.click(&mut studio, sample.title());
            window.click(&mut studio, "Stage project");
            assert!(!studio_dir.exists());
            window.click(&mut studio, "Save and open project");

            let mut draft = ProjectDraft::default();
            draft
                .create_sample(
                    0,
                    sample,
                    StudioState::sample_project_scripts(sample),
                    false,
                    "stdio:agent",
                )
                .unwrap();
            draft.persist(1, &agent_dir).unwrap();
            assert_eq!(
                collect_project_tree(&studio_dir),
                collect_project_tree(&agent_dir),
                "{sample:?}: full project tree must match MCP byte-for-byte with zero extra files"
            );
        }
    }

    #[test]
    fn unrooted_prefab_edits_and_queued_follow_ups_persist_cleanly_and_release_picker() {
        use crate::state::{PendingDestructiveAction, StudioModal, UnrootedSaveFollowUp};
        use engine_scene::drafts::PrefabOp;

        let temp = tempfile::tempdir().unwrap();

        // 1. Item A + N1 + N8: Unrooted `--trial-template` prefab draft edit saved on `CloseTab`
        // (`Save & Close`), removing unused `scenes/main.scene.json` (`FIRST_SCENE`).
        let mut trial = StudioState::new_with_sample();
        trial.entered_unrooted_workspace = true;
        trial.open_trial_template_scene();
        assert!(trial.files.project_root.is_none());
        trial.open_project_file("prefabs/guide_ranger.prefab.json");
        let prefab_tab_idx = trial
            .files
            .open_tabs
            .iter()
            .position(|t| t.canonical_path() == "prefabs/guide_ranger.prefab.json")
            .expect("prefab tab opened");
        trial
            .edit_prefab(
                "prefabs/guide_ranger.prefab.json",
                PrefabOp::DisplayName("Saved Trial Ranger".into()),
                None,
            )
            .unwrap();
        assert!(trial.prefab_drafts.any_dirty());
        assert!(trial.has_any_unsaved_changes());

        trial.pending_unrooted_save = Some(UnrootedSaveFollowUp::CloseTab(prefab_tab_idx));
        let trial_root = temp.path().join("saved_trial_prefab");
        let mut win = Window::new(
            |_, ctx, studio, ui| {
                crate::theme::apply_studio_theme(ctx, studio.theme);
                if let Some(follow_up) = studio.pending_unrooted_save.take() {
                    let welcome = studio.should_return_to_welcome();
                    ui.new_project
                        .begin_save_current_session(studio, follow_up, welcome);
                }
                ui.new_project.show(ctx, studio);
            },
            vec2(1024.0, 640.0),
        );
        win.wait(&mut trial, 3);
        win.frame(
            &mut trial,
            vec![egui::Event::Text(trial_root.display().to_string())],
        );
        win.click(&mut trial, "Stage project");
        win.click(&mut trial, "Save and open project");

        assert_eq!(
            trial.files.project_root.as_deref(),
            Some(trial_root.as_path())
        );
        assert!(!trial.has_any_unsaved_changes());
        assert!(
            !trial
                .files
                .open_tabs
                .iter()
                .any(|t| t.canonical_path() == "prefabs/guide_ranger.prefab.json"),
            "CloseTab follow-up closes the prefab tab after persisting its edits"
        );
        let saved_prefab =
            std::fs::read_to_string(trial_root.join("prefabs/guide_ranger.prefab.json")).unwrap();
        assert!(
            saved_prefab.contains("Saved Trial Ranger"),
            "{saved_prefab}"
        );
        assert!(
            !trial_root.join("scenes/main.scene.json").exists(),
            "unused FIRST_SCENE removed when saving scenes/trial_courtyard.scene.json"
        );

        // 2. Item B: Queued relative `OpenScene` resolves against `cwd` (before adopting new root),
        // and a failing `OpenScene` follow-up still closes `new_project::Panel`, clears `save_current`,
        // and surfaces the error on `last_error_banner`!
        let cwd_holder = tempfile::Builder::new()
            .prefix("patina_rel_followup_")
            .tempdir_in(std::env::current_dir().unwrap())
            .unwrap();
        let rel_holder = cwd_holder.path().file_name().unwrap();
        let rel_external_scene = Path::new(rel_holder).join("external_cave.scene.json");
        let external_doc = engine_scene::SceneDocument::new_template("External Cave", 32);
        std::fs::write(
            cwd_holder.path().join("external_cave.scene.json"),
            external_doc.to_json_pretty().unwrap(),
        )
        .unwrap();

        let mut unrooted = StudioState::new_with_sample();
        unrooted.entered_unrooted_workspace = true;
        unrooted
            .paint_specific_tile_at("Ground", glam::IVec2::new(1, 1), 4, None)
            .unwrap();
        unrooted
            .request_open_scene(rel_external_scene.display().to_string())
            .unwrap();
        unrooted.confirm_save_and_continue().unwrap();
        let saved_for_open = temp.path().join("saved_before_rel_open");
        win.wait(&mut unrooted, 3);
        win.frame(
            &mut unrooted,
            vec![egui::Event::Text(saved_for_open.display().to_string())],
        );
        win.click(&mut unrooted, "Stage project");
        win.click(&mut unrooted, "Save and open project");
        assert_eq!(unrooted.doc.name, "External Cave");
        assert!(
            saved_for_open
                .join("scenes/meadowbrook_sample.scene.json")
                .is_file()
        );

        let mut failing_followup = StudioState::new_with_sample();
        failing_followup.entered_unrooted_workspace = true;
        failing_followup
            .paint_specific_tile_at("Ground", glam::IVec2::new(2, 2), 5, None)
            .unwrap();
        failing_followup
            .request_open_scene("definitely_missing_followup.scene.json")
            .unwrap();
        failing_followup.confirm_save_and_continue().unwrap();
        let saved_despite_fail = temp.path().join("saved_despite_missing_followup");
        let mut panel_win = Window::new(
            |_, ctx, studio, ui| {
                crate::theme::apply_studio_theme(ctx, studio.theme);
                if let Some(follow_up) = studio.pending_unrooted_save.take() {
                    ui.new_project
                        .begin_save_current_session(studio, follow_up, false);
                }
                ui.new_project.show(ctx, studio);
            },
            vec2(1024.0, 640.0),
        );
        panel_win.wait(&mut failing_followup, 3);
        panel_win.frame(
            &mut failing_followup,
            vec![egui::Event::Text(saved_despite_fail.display().to_string())],
        );
        panel_win.click(&mut failing_followup, "Stage project");
        panel_win.click(&mut failing_followup, "Save and open project");
        assert!(
            !panel_win.ui_state().new_project.is_open()
                && panel_win.ui_state().new_project.save_current.is_none(),
            "new_project::Panel must close and clear save_current once the project save succeeds"
        );
        assert_eq!(
            failing_followup.files.project_root.as_deref(),
            Some(saved_despite_fail.as_path())
        );
        assert!(!failing_followup.has_any_unsaved_changes());
        assert!(
            failing_followup
                .last_error_banner
                .as_deref()
                .is_some_and(|b| b.contains("definitely_missing_followup.scene.json")),
            "follow-up error surfaced on last_error_banner: {:?}",
            failing_followup.last_error_banner
        );

        // 3. Nit N2: Dirty unrooted session `OpenProject` follow-up saves into chosen folder first,
        // then switches cleanly to the requested existing project!
        let target_proj = temp.path().join("other_existing_proj");
        let mut seed_studio = StudioState::new_with_sample();
        seed_studio
            .bootstrap_and_open_sample_project(&target_proj)
            .unwrap();

        let mut switch_proj = StudioState::new_with_sample();
        switch_proj.entered_unrooted_workspace = true;
        switch_proj
            .paint_specific_tile_at("Ground", glam::IVec2::new(0, 1), 6, None)
            .unwrap();
        switch_proj.open_modal(StudioModal::UnsavedChangesPrompt {
            pending: PendingDestructiveAction::OpenProject {
                path: Some(target_proj.display().to_string()),
            },
        });
        switch_proj.confirm_save_and_continue().unwrap();
        let saved_before_switch = temp.path().join("saved_before_open_project");
        win.wait(&mut switch_proj, 3);
        win.frame(
            &mut switch_proj,
            vec![egui::Event::Text(saved_before_switch.display().to_string())],
        );
        win.click(&mut switch_proj, "Stage project");
        win.click(&mut switch_proj, "Save and open project");
        assert_eq!(
            switch_proj.files.project_root.as_deref(),
            Some(target_proj.as_path())
        );
        assert!(
            saved_before_switch
                .join("scenes/meadowbrook_sample.scene.json")
                .is_file()
        );
    }
}
