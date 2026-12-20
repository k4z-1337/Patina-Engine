//! Studio's local MCP host. Sharing stays an explicit human choice (ADR-0014).
//! The client discovers the host by project. Never copy its record, socket or token.
use super::{StudioState, StudioUiInteraction};
use crate::{
    state::{CommandAction, UnrootedSaveFollowUp},
    theme::{PatinaPalette, paint_focus_ring, palette_for, semibold},
};
use egui::{
    Align, Align2, Button, FontId, Frame, Id, Label, Layout, Margin, Popup, PopupCloseBehavior,
    PopupKind, RectAlign, RichText, ScrollArea, Sense, Stroke, Ui, WidgetInfo, accesskit::Role,
    vec2,
};
use engine_mcp::embed::HostActivity;
use engine_scene::viewport::studio::StudioPatch;
use std::{
    path::{Path, PathBuf},
    time::Duration,
};

fn menu_id() -> Id {
    Id::unique("patina-mcp-menu")
}

pub(super) fn draw(ui: &mut Ui, studio: &mut StudioState, state: &mut StudioUiInteraction) {
    let running = studio.sharing.is_some();
    let p = palette_for(studio.theme);
    let open = studio.workspace.mcp;
    let (rect, _) = ui.allocate_exact_size(vec2(124., 28.), Sense::hover());
    let button = ui.interact(rect, menu_id().with("toggle"), Sense::click());
    let text = if running { "MCP running" } else { "MCP off" };
    button.widget_info(|| WidgetInfo::labeled(Role::Button, button.enabled(), text));
    let ink = if running {
        p.accent_text
    } else {
        p.text_secondary
    };
    let bg = if open || button.hovered() {
        p.bg_hover
    } else if running {
        p.bg_selected
    } else {
        p.bg_raised
    };
    let painter = ui.painter();
    painter.rect_filled(rect, 6., bg);
    let dot = rect.left_center() + vec2(if running { 10. } else { 13. }, 0.);
    if running {
        painter.circle_filled(dot, 3.5, p.accent);
    } else {
        super::icons::draw(
            painter,
            egui::Rect::from_center_size(dot, vec2(15., 15.)),
            super::icons::Glyph::Plug,
            p.text_secondary,
        );
    }
    painter.text(
        dot + vec2(10., 0.),
        Align2::LEFT_CENTER,
        text,
        FontId::proportional(13.5),
        ink,
    );

    let frame = Frame::popup(ui.style())
        .fill(p.bg_overlay)
        .stroke(Stroke::new(1., p.border_default))
        .corner_radius(9.)
        .inner_margin(Margin::same(15));
    let (width, height) = ui.input(|i| {
        let area = i.content_rect();
        (
            (area.width() - 48.).clamp(180., 346.),
            (area.height() - 126.).clamp(120., 610.),
        )
    });
    if button.clicked() {
        studio.set_workspace(StudioPatch {
            mcp: Some(!open),
            ..Default::default()
        });
    }
    let mut visible = studio.workspace.mcp;
    Popup::from_response(&button)
        .open_bool(&mut visible)
        .id(menu_id())
        .kind(PopupKind::Menu)
        .accessible_name("MCP sharing")
        .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
        .align(RectAlign::BOTTOM_END)
        .gap(6.)
        .frame(frame)
        .layout(Layout::top_down(Align::Min))
        .width(width + 32.)
        .show(|ui| {
            state.visible_panels.push("mcp");
            ui.set_width(width);
            ui.set_height(height.min(if running {
                572.
            } else if studio.files.project_root.is_some() {
                424.
            } else {
                190.
            }));
            ui.spacing_mut().item_spacing = vec2(8., 7.);
            ui.spacing_mut().interact_size.y = 28.;
            ScrollArea::vertical()
                .id_salt(("session", &studio.files.project_root))
                .auto_shrink([false, true])
                .max_height(height)
                .show(ui, |ui| menu(ui, studio, state));
        });
    if visible != studio.workspace.mcp {
        studio.set_workspace(StudioPatch {
            mcp: Some(visible),
            ..Default::default()
        });
    }
    ui.ctx().accesskit_node_builder(button.id, |node| {
        node.set_has_popup(egui::accesskit::HasPopup::Menu);
        node.set_expanded(studio.workspace.mcp);
    });
    let corner = rect.right_center() - vec2(10., 0.);
    let dy = if studio.workspace.mcp { -1.8 } else { 1.8 };
    for dx in [-3.8, 3.8] {
        painter.line_segment(
            [corner + vec2(dx, -dy), corner + vec2(0., dy)],
            Stroke::new(1.4, ink),
        );
    }
    paint_focus_ring(ui, &button, studio.theme);
    if open && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
        button.request_focus();
    }
    button.on_hover_text("Share a saved scene and connect a local MCP client");
}

fn menu(ui: &mut Ui, studio: &mut StudioState, state: &mut StudioUiInteraction) {
    let theme = studio.theme;
    let p = palette_for(theme);
    let status = studio.sharing_status();
    let shared = status.is_some();
    let current = studio.current_map_path();
    let map = status.as_ref().map_or(current.as_str(), |s| &s.map);
    let origin = studio.shared_history().origin();
    let parked = shared && origin != studio.undo.origin();
    let has_project = studio.files.project_root.is_some();
    // A sample or other map held only in Studio can become a project in one step. A map
    // opened from its own file already has a home, so it needs the project that holds it.
    let can_save = !studio.has_open_workspace();
    let action = if shared {
        "Stop sharing"
    } else if has_project {
        "Share scene"
    } else if can_save {
        "Save and share…"
    } else {
        "Open project…"
    };

    // Do not let a press for a given tab turn into consent to share a
    // different map, or let a press to stop turn into a new share.
    let clicked = ui
        .push_id((shared, origin, &studio.files.project_root, map), |ui| {
            ui.horizontal(|ui| {
                ui.label(semibold("Local MCP", 17.).color(p.text_primary));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let mut control = Button::new(semibold(action, 14.));
                    if !shared {
                        control = Button::new(semibold(action, 14.).color(p.text_on_accent))
                            .fill(p.accent);
                    }
                    let response = ui.add(control);
                    paint_focus_ring(ui, &response, theme);
                    response.clicked()
                })
                .inner
            })
            .inner
        })
        .inner;
    if clicked {
        if has_project || shared {
            studio.execute_command_action(CommandAction::ToggleSharingWithAgents);
        } else if can_save {
            studio.pending_unrooted_save = Some(UnrootedSaveFollowUp::Share);
        } else {
            state.new_project.begin_open_to_share();
        }
        ui.close();
        return;
    }
    if !has_project && !shared {
        let name = &studio.doc.name;
        if !can_save {
            note(
                ui,
                &format!(
                    "{name} was opened on its own, outside a project. Agents on this computer join Studio through a project folder, so open the project whose scene you want to share."
                ),
                p,
            );
            return;
        }
        note(
            ui,
            &format!(
                "{name} is open in Studio but is not saved in a project folder yet. Agents on this computer join Studio through that folder."
            ),
            p,
        );
        note(
            ui,
            "Save and share puts this map in a folder you choose, with your edits, then shares it. To share a different game, open its project.",
            p,
        );
        let open = ui.button("Open project…");
        paint_focus_ring(ui, &open, theme);
        if open.clicked() {
            state.new_project.begin_open_to_share();
            ui.close();
        }
        return;
    }
    let label = if parked {
        "Shared in another tab"
    } else if shared {
        "Shared scene"
    } else {
        "Active scene"
    };
    ui.add(
        Label::new(
            RichText::new(format!("{label}  ·  {map}"))
                .size(13.)
                .color(p.text_secondary),
        )
        .truncate(),
    )
    .on_hover_text(map);

    if parked {
        let revision = studio.shared_history().revision();
        let switch = ui
            .push_id((origin, revision, studio.undo.origin(), &current), |ui| {
                let b = ui.button("Share this map instead");
                paint_focus_ring(ui, &b, theme);
                b.on_hover_text(format!("Switch sharing to {current}"))
                    .clicked()
            })
            .inner;
        if switch {
            let _ = studio.share_map_instead(&current, &revision.to_string(), false);
            ui.close();
            return;
        }
    }

    if let Some(activity) = studio.sharing_activity() {
        activity_row(ui, &activity, p);
    } else {
        note(
            ui,
            "Share a saved scene to let agents under your account join its live edits and undo history.",
            p,
        );
    }

    ui.separator();
    ui.label(semibold("Connect an agent", 15.));
    if shared {
        note(
            ui,
            "Launch the stdio server in your MCP client. Check session_info for a Studio host.",
            p,
        );
    } else {
        note(
            ui,
            "Start sharing first. Launching the stdio server now opens a separate session.",
            p,
        );
    }
    connection(ui, studio, state);
    note(
        ui,
        "The copied setup is read-only. Clients can add --write for edits or --execute for playtests.",
        p,
    );
    ui.separator();
    ui.label(semibold("Inspect with viewport {}", 14.).color(p.accent_text));
    note(
        ui,
        "display.studio shows the workspace, selection, Play and MCP. display.stats includes frame, CPU, GPU and memory data when available.",
        p,
    );
}

fn note(ui: &mut Ui, text: &str, p: &PatinaPalette) {
    ui.add(Label::new(RichText::new(text).size(13.5).color(p.text_secondary)).wrap());
}

fn uptime(ms: u64) -> String {
    let seconds = ms / 1000;
    let minutes = seconds / 60;
    let hours = minutes / 60;
    if hours >= 24 {
        format!("{}d {}h", hours / 24, hours % 24)
    } else if hours != 0 {
        format!("{hours}h {:02}m", minutes % 60)
    } else {
        format!("{minutes}m {:02}s", seconds % 60)
    }
}

fn activity_row(ui: &mut Ui, activity: &HostActivity, p: &PatinaPalette) {
    ui.ctx().request_repaint_after(Duration::from_secs(1));
    ui.columns(3, |columns| {
        for (ui, (name, value)) in columns.iter_mut().zip([
            ("Connected", activity.agents.len().to_string()),
            ("Tool calls", activity.calls_served.to_string()),
            ("Uptime", uptime(activity.uptime_ms)),
        ]) {
            ui.spacing_mut().item_spacing.y = 1.;
            ui.add(Label::new(semibold(&value, 17.).color(p.text_primary)).truncate())
                .on_hover_text(value);
            let caption = ui.label(RichText::new(name).size(13.).color(p.text_secondary));
            if name == "Tool calls" {
                caption.on_hover_text(
                    "Calls answered this session, including refusals. Notifications are excluded.",
                );
            }
        }
    });
    if activity.agents.is_empty() {
        note(ui, "Waiting for an agent to connect.", p);
    } else {
        ScrollArea::vertical()
            .id_salt("mcp-agents")
            .max_height(70.)
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 3.;
                for agent in &activity.agents {
                    ui.add(
                        Label::new(RichText::new(agent).size(14.).color(p.accent_text)).truncate(),
                    )
                    .on_hover_text(agent);
                }
            });
    }
}

const SESSION_DIR: &str = "PATINA_SESSION_DIR";

/// Search only beside Studio, including tools/ beside the macOS app bundle.
/// Use the client's PATH for a separately installed bridge.
fn bridge_path(studio: &Path) -> Option<PathBuf> {
    let bin = studio.parent()?;
    let base = if bin.ends_with("Contents/MacOS") {
        bin.ancestors().nth(3)?
    } else {
        bin
    };
    let name = format!("patina-mcp{}", std::env::consts::EXE_SUFFIX);
    [base.join("tools").join(&name), bin.join(name)]
        .into_iter()
        .find(|path| path.is_file())
}

fn absolute(path: &Path) -> Option<String> {
    std::path::absolute(path)
        .ok()?
        .into_os_string()
        .into_string()
        .ok()
}

struct Bridge {
    program: String,
    root: String,
    sessions: Option<String>,
}

impl Bridge {
    fn for_project(ui: &Ui, studio: &StudioState) -> Option<Self> {
        let root = absolute(studio.files.project_root.as_deref()?)?;
        let sessions = studio.session_dir.clone().or_else(|| {
            std::env::var_os(SESSION_DIR)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        });
        let sessions = match sessions {
            Some(path) => Some(absolute(&path)?),
            None => None,
        };
        // Refresh on opening, without probing the install folder every frame.
        let id = menu_id().with("bridge");
        let program = if !ui.is_sizing_pass()
            && let Some(path) = ui.ctx().data(|d| d.get_temp::<String>(id))
        {
            path
        } else {
            let path = match std::env::current_exe()
                .ok()
                .as_deref()
                .and_then(bridge_path)
            {
                Some(path) => path.into_os_string().into_string().ok()?,
                None => "patina-mcp".to_owned(),
            };
            ui.ctx().data_mut(|d| d.insert_temp(id, path.clone()));
            path
        };
        Some(Self {
            program,
            root,
            sessions,
        })
    }

    // Omit --scene so a parked or renamed shared map keeps working. Each
    // reader joins with its own grants, even though Studio can host writers.
    fn config(&self) -> String {
        let mut entry = serde_json::json!({
            "command":self.program,
            "args":["--stdio", "--project", self.root]
        });
        if let Some(dir) = &self.sessions {
            entry["env"] = serde_json::json!({ "PATINA_SESSION_DIR":dir });
        }
        entry.to_string()
    }

    fn command(&self, powershell: bool) -> Option<String> {
        // Keep custom environment changes and unusual paths in JSON only.
        // PowerShell treats typographic single quotes as string delimiters.
        if self.sessions.is_some()
            || [&self.program, &self.root].iter().any(|s| {
                s.chars().any(char::is_control) || (powershell && s.contains(['‘', '’', '‚', '‛']))
            })
        {
            return None;
        }
        let quote = |s: &str| {
            let escape = if powershell { "''" } else { "'\"'\"'" };
            format!("'{}'", s.replace('\'', escape))
        };
        let call = if powershell { "& " } else { "" };
        Some(format!(
            "{call}{} --stdio --project {}",
            quote(&self.program),
            quote(&self.root)
        ))
    }
}

impl StudioUiInteraction {
    pub(crate) fn finish_connection_copy(&mut self, ctx: &egui::Context, sent: bool) {
        let Some((feedback, json)) = self.pending_connection_copy.take() else {
            return;
        };
        if sent {
            let until = ctx.input(|i| i.time) + 1.6;
            ctx.data_mut(|d| d.insert_temp(feedback, (json, until)));
            ctx.request_repaint_after(Duration::from_millis(1650));
        } else {
            ctx.data_mut(|d| d.remove::<(bool, f64)>(feedback));
        }
        ctx.request_repaint();
    }
}

fn connection(ui: &mut Ui, studio: &StudioState, state: &mut StudioUiInteraction) {
    let p = palette_for(studio.theme);
    let Some(bridge) = Bridge::for_project(ui, studio) else {
        note(
            ui,
            "Enter the project path manually in your MCP client. Studio cannot copy it exactly.",
            p,
        );
        return;
    };
    let command = bridge.command(cfg!(windows));
    let config = bridge.config();
    let preview = command.as_deref().unwrap_or(&config);
    Frame::NONE
        .fill(p.bg_sunken)
        .corner_radius(5.)
        .inner_margin(8.)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.add(
                Label::new(
                    RichText::new("patina-mcp --stdio --project")
                        .monospace()
                        .size(13.),
                )
                .truncate(),
            );
            ui.add(
                Label::new(
                    RichText::new(&bridge.root)
                        .monospace()
                        .size(12.5)
                        .color(p.text_secondary),
                )
                .truncate(),
            )
            .on_hover_text(&bridge.root);
        })
        .response
        .on_hover_text(preview);
    let feedback = menu_id().with((&bridge.root, &bridge.program, &bridge.sessions, "copied"));
    // Each button has its own identity scope. A wrapped horizontal layout
    // cannot know the scope's intrinsic width until the button is drawn.
    const BUTTON_WIDTH: f32 = 146.;
    let copy_buttons = |ui: &mut Ui| {
        let now = ui.input(|i| i.time);
        let copied = ui.ctx().data(|d| d.get_temp::<(bool, f64)>(feedback));
        for (json, name, value) in [
            (false, "Copy command", command.as_deref()),
            (true, "Copy server JSON", Some(config.as_str())),
        ] {
            let Some(value) = value else { continue };
            let recent = copied.is_some_and(|(which, until)| which == json && now < until);
            let response = ui
                .push_id((feedback, json), |ui| {
                    ui.add(
                        Button::new(if recent { "Copied" } else { name })
                            .min_size(vec2(BUTTON_WIDTH, 28.)),
                    )
                })
                .inner;
            paint_focus_ring(ui, &response, studio.theme);
            let hint = if json {
                "One MCP server entry with command and arguments"
            } else if cfg!(windows) {
                "Copy the PowerShell command"
            } else {
                "Copy the shell command"
            };
            if response.on_hover_text(hint).clicked() {
                ui.ctx().copy_text(value.to_owned());
                state.pending_connection_copy = Some((feedback, json));
            }
        }
    };
    if ui.available_width() < 2. * BUTTON_WIDTH + ui.spacing().item_spacing.x {
        ui.vertical(copy_buttons);
    } else {
        // Allocate one row, rather than centering inside the remaining menu.
        ui.horizontal(copy_buttons);
    }
    if bridge.sessions.is_some() {
        note(
            ui,
            "The JSON includes this host’s custom session folder.",
            p,
        );
    }
    if bridge.program == "patina-mcp" {
        note(ui, "Install patina-mcp on your client’s PATH.", p);
    }
}

#[cfg(test)]
mod tests {
    use super::super::place_browser_tests::Window;
    use super::*;

    #[test]
    fn clipboard_failure_clears_recent_success_for_the_same_connection() {
        let ctx = egui::Context::default();
        let key = menu_id().with("copied");
        let mut state = StudioUiInteraction::new();
        let feedback = || ctx.data(|d| d.get_temp::<(bool, f64)>(key));
        state.pending_connection_copy = Some((key, true));
        assert!(feedback().is_none());
        state.finish_connection_copy(&ctx, true);
        assert!(feedback().is_some_and(|(json, _)| json));
        state.pending_connection_copy = Some((key, false));
        state.finish_connection_copy(&ctx, false);
        assert!(feedback().is_none());
        state.finish_connection_copy(&ctx, true);
        assert!(feedback().is_none());
    }

    #[test]
    fn command_quotes_the_project_and_default_config_follows_the_shared_map_read_only() {
        let mut bridge = Bridge {
            program: "/Patina Kit/tools/patina-mcp".into(),
            root: "/games/Rowan's $pond".into(),
            sessions: None,
        };
        assert_eq!(
            bridge.command(false).unwrap(),
            r#"'/Patina Kit/tools/patina-mcp' --stdio --project '/games/Rowan'"'"'s $pond'"#
        );
        assert_eq!(
            bridge.command(true).unwrap(),
            "& '/Patina Kit/tools/patina-mcp' --stdio --project '/games/Rowan''s $pond'"
        );
        let config = || serde_json::from_str::<serde_json::Value>(&bridge.config()).unwrap();
        assert_eq!(
            config(),
            serde_json::json!({
                "command":"/Patina Kit/tools/patina-mcp",
                "args":["--stdio","--project","/games/Rowan's $pond"]
            })
        );
        bridge.root.push('\n');
        assert!(bridge.command(false).is_none());
        bridge.root.pop();
        bridge.sessions = Some("/private sessions".into());
        assert!(bridge.command(true).is_none());
        let entry: serde_json::Value = serde_json::from_str(&bridge.config()).unwrap();
        assert_eq!(
            entry["env"],
            serde_json::json!({"PATINA_SESSION_DIR":"/private sessions"})
        );
    }

    #[test]
    fn uptime_keeps_whole_units() {
        assert_eq!(uptime(0), "0m 00s");
        assert_eq!(uptime(60_999), "1m 00s");
        assert_eq!(uptime(3_660_000), "1h 01m");
        assert_eq!(uptime(90_000_000), "1d 1h");
    }

    fn menu_window() -> Window {
        sized_menu_window(vec2(1024., 640.))
    }

    fn sized_menu_window(size: egui::Vec2) -> Window {
        Window::new(
            |ui, ctx, studio, state| {
                if ctx.cumulative_pass_nr() == 0 {
                    crate::theme::install_studio_fonts(ctx);
                    crate::theme::apply_studio_theme(ctx, studio.theme);
                }
                ui.horizontal(|ui| draw(ui, studio, state));
            },
            size,
        )
    }

    #[test]
    fn zoomed_sharing_popup_stays_inside_the_desktop() {
        let project = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .bootstrap_and_open_sample_project(project.path())
            .unwrap();
        for size in [vec2(267., 180.), vec2(400., 270.)] {
            let mut window = sized_menu_window(size);
            window.wait(&mut studio, 3);
            window.click(&mut studio, "MCP off");
            window.wait(&mut studio, 3);
            for name in ["Local MCP", "Share scene", "Copy server JSON"] {
                let rect =
                    window.rect_where(name, |label, value, _| label == name || value == Some(name));
                assert!(
                    rect.left() >= 0. && rect.right() <= size.x,
                    "{size:?} {name} {rect:?}"
                );
            }
            window.key(&mut studio, egui::Key::Escape, egui::Modifiers::NONE);
            window.wait(&mut studio, 2);
            assert!(!studio.workspace.mcp);
            assert!(studio.sharing_activity().is_none());
        }
    }

    #[test]
    fn accesskit_reports_the_mcp_menu_state_independently_of_sharing() {
        let mut studio = StudioState::new_with_sample();
        let mut state = StudioUiInteraction::new();
        let ctx = egui::Context::default();
        crate::theme::install_studio_fonts(&ctx);
        ctx.enable_accesskit();
        for expanded in [true, false] {
            studio.set_workspace(StudioPatch {
                mcp: Some(expanded),
                ..Default::default()
            });
            let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
                ui.horizontal(|ui| draw(ui, &mut studio, &mut state));
            });
            output.textures_delta.clear();
            let tree = output.platform_output.accesskit_update.unwrap();
            let (_, button) = tree
                .nodes
                .iter()
                .find(|(_, node)| node.role() == Role::Button && node.label() == Some("MCP off"))
                .unwrap();
            assert_eq!(button.has_popup(), Some(egui::accesskit::HasPopup::Menu));
            assert_eq!(button.is_expanded(), Some(expanded));
            assert!(studio.sharing_activity().is_none());
        }
    }

    #[test]
    fn opening_the_menu_never_starts_a_session() {
        let mut studio = StudioState::new_with_sample();
        let mut window = menu_window();
        window.wait(&mut studio, 2);
        window.click(&mut studio, "MCP off");
        window.wait(&mut studio, 2);
        window.rect_where("Open project", |label, _, _| label == "Open project…");
        assert!(studio.sharing_activity().is_none());
    }

    /// The whole of Studio, as a person sees it.
    fn studio_window() -> Window {
        Window::new(
            |ui, ctx, studio, state| {
                if ctx.cumulative_pass_nr() == 0 {
                    crate::theme::install_studio_fonts(ctx);
                    crate::theme::apply_studio_theme(ctx, studio.theme);
                }
                super::super::draw_studio_ui(
                    ui,
                    studio,
                    state,
                    egui::TextureId::default(),
                    egui::TextureId::default(),
                    0.,
                );
            },
            vec2(1280., 800.),
        )
    }

    fn says(window: &Window, words: &str) -> bool {
        !window
            .rects_where(|label, value, _| {
                label.contains(words) || value.is_some_and(|v| v.contains(words))
            })
            .is_empty()
    }

    #[test]
    fn a_playing_sample_explains_the_project_then_saves_and_shares_itself() {
        let home = tempfile::tempdir().unwrap();
        let sessions = tempfile::tempdir().unwrap();
        let root = home.path().join("MyMeadow");
        let mut studio = StudioState::new_with_sample();
        studio.session_dir = Some(sessions.path().join("s"));
        let cell = glam::IVec2::new(1, 1);
        let was = studio.doc.layer("Ground").unwrap().get_tile(cell);
        let painted = if was == 4 { 2 } else { 4 };
        studio
            .paint_specific_tile_at("Ground", cell, painted, None)
            .unwrap();
        studio.start_play().unwrap();
        let mut window = studio_window();
        window.wait(&mut studio, 3);
        window.click(&mut studio, "MCP off");
        window.wait(&mut studio, 2);
        assert!(says(&window, "is not saved in a project folder yet"));

        // Looking for another project: its dialog says why, and Cancel changes nothing.
        window.click(&mut studio, "Open project…");
        window.wait(&mut studio, 2);
        assert_eq!(
            window.ui_state().new_project.modal_name(),
            Some("open_project")
        );
        assert!(says(
            &window,
            "Choose the project whose scene you want to share"
        ));
        window.key(&mut studio, egui::Key::Escape, egui::Modifiers::NONE);
        window.wait(&mut studio, 2);
        assert!(!window.ui_state().new_project.is_open());

        window.click(&mut studio, "MCP off");
        window.wait(&mut studio, 2);
        window.click(&mut studio, "Save and share…");
        window.wait(&mut studio, 3);
        assert!(says(&window, "this map is not in one yet"));
        window.frame(
            &mut studio,
            vec![egui::Event::Text(root.display().to_string())],
        );
        window.click(&mut studio, "Stage project");
        assert!(!root.exists() && studio.sharing_status().is_none());
        assert!(says(&window, "Saving it also shares this map"));
        window.click(&mut studio, "Save and share project");
        window.wait(&mut studio, 2);

        assert_eq!(studio.last_error_banner, None);
        let map = studio.sharing_status().expect("shared").map;
        let saved = engine_scene::SceneDocument::from_json(
            &std::fs::read_to_string(root.join(&map)).unwrap(),
        )
        .unwrap();
        assert_eq!(saved.layer("Ground").unwrap().get_tile(cell), painted);
        assert!(studio.pie.is_some(), "Play goes on");
        // The menu is open on the setup an agent needs.
        assert!(studio.workspace.mcp);
        window.rect_where("copy setup", |label, _, _| label == "Copy server JSON");
        window.key(&mut studio, egui::Key::Escape, egui::Modifiers::NONE);
        studio.stop_play();
        studio.undo().unwrap().unwrap();
        assert_eq!(studio.doc.layer("Ground").unwrap().get_tile(cell), was);
    }

    #[test]
    fn the_palettes_share_without_a_project_opens_the_explanation() {
        let mut studio = StudioState::new_with_sample();
        let mut window = studio_window();
        window.wait(&mut studio, 3);
        studio.execute_command_action(CommandAction::ToggleSharingWithAgents);
        window.wait(&mut studio, 2);
        assert!(studio.workspace.mcp && studio.sharing_status().is_none());
        assert_eq!(studio.last_error_banner, None);
        assert!(says(&window, "is not saved in a project folder yet"));
        window.key(&mut studio, egui::Key::Escape, egui::Modifiers::NONE);
        window.wait(&mut studio, 2);
        assert!(!studio.workspace.mcp);

        // The History panel's button too: the press that opens the menu does not close it.
        window.click(&mut studio, "History");
        window.wait(&mut studio, 2);
        window.click(&mut studio, "Share with agents");
        window.wait(&mut studio, 2);
        assert!(studio.workspace.mcp && studio.sharing_status().is_none());
        assert!(says(&window, "is not saved in a project folder yet"));
    }

    #[test]
    fn a_map_opened_on_its_own_asks_for_the_project_that_holds_it() {
        let project = tempfile::tempdir().unwrap();
        let mut made = StudioState::new_with_sample();
        made.bootstrap_and_open_sample_project(project.path())
            .unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.scene_path = project.path().join("loose.scene.json");
        studio.doc.save_to_path(&studio.scene_path).unwrap();
        assert!(studio.files.project_root.is_none() && studio.has_open_workspace());
        let mut window = studio_window();
        window.wait(&mut studio, 3);
        window.click(&mut studio, "MCP off");
        window.wait(&mut studio, 2);
        assert!(says(&window, "was opened on its own, outside a project"));
        assert!(!says(&window, "Save and share"));
        window.click(&mut studio, "Open project…");
        window.wait(&mut studio, 2);
        window.frame(
            &mut studio,
            vec![egui::Event::Text(project.path().display().to_string())],
        );
        window.click(&mut studio, "Open project");
        window.wait(&mut studio, 2);
        // Back at the menu, one press from sharing. Nothing is shared without it.
        assert!(
            studio.files.project_root.is_some(),
            "{:?}",
            studio.last_error_banner
        );
        assert!(studio.workspace.mcp && studio.sharing_status().is_none());
        window.rect_where("share", |label, _, _| label == "Share scene");
    }

    #[test]
    fn explicit_share_tracks_the_parked_history_until_the_person_switches_or_stops() {
        let project = tempfile::tempdir().unwrap();
        let sessions = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .bootstrap_and_open_sample_project(project.path())
            .unwrap();
        let original = studio.current_map_path();
        let other = "scenes/second.scene.json";
        std::fs::copy(&studio.scene_path, project.path().join(other)).unwrap();
        studio.files.register_map_entry(other);
        studio.session_dir = Some(sessions.path().join("s"));
        let mut window = menu_window();
        window.wait(&mut studio, 2);
        window.click(&mut studio, "MCP off");
        window.wait(&mut studio, 2);
        assert!(studio.sharing_activity().is_none());
        window.click(&mut studio, "Share scene");
        assert_eq!(studio.sharing_status().unwrap().map, original);
        studio.open_project_file(other);
        window.wait(&mut studio, 2);
        window.click(&mut studio, "MCP running");
        window.wait(&mut studio, 2);
        window.rect_where("parked scene", |label, value, _| {
            label.contains(&original) || value.is_some_and(|v| v.contains(&original))
        });
        assert_eq!(studio.sharing_status().unwrap().map, original);
        window.click(&mut studio, "Share this map instead");
        assert_eq!(studio.sharing_status().unwrap().map, other);
        window.wait(&mut studio, 2);
        window.click(&mut studio, "MCP running");
        window.wait(&mut studio, 2);
        window.click(&mut studio, "Stop sharing");
        assert!(studio.sharing_activity().is_none());
    }
}
