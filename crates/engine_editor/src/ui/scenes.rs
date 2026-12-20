//! Studio's scene list. Files supplies the catalog and the document tabs own edits.
use super::{
    CommandAction, StudioState, StudioTheme, StudioUiInteraction, paint_focus_ring, palette_for,
    semibold,
};
use crate::ProjectItemKind;
use egui::{
    Align, Align2, Button, Color32, FontId, Frame, Layout, Pos2, Rect, RichText, Sense, Ui,
    WidgetInfo, accesskit::Role, vec2,
};
use std::borrow::Cow;

struct Scene<'a> {
    path: &'a str,
    name: Cow<'a, str>,
    active: bool,
    dirty: bool,
    missing: bool,
}

impl Scene<'_> {
    fn label(&self) -> String {
        let mut text = format!("Open scene {} ({})", self.name, self.path);
        if self.active {
            text.push_str(", active");
        }
        if self.dirty {
            text.push_str(", unsaved");
        }
        if self.missing {
            text.push_str(", missing");
        }
        text
    }

    /// Retain the folder and stem, including for maps with identical titles.
    fn location(&self) -> &str {
        engine_scene::project_path::strip_scene_json_suffix(self.path).unwrap_or(self.path)
    }
}

fn filename_title(path: &str) -> String {
    let base = path.rsplit('/').next().unwrap_or(path);
    let stem = engine_scene::project_path::strip_scene_json_suffix(base).unwrap_or(base);
    let name = stem.replace(['_', '-'], " ");
    let mut letters = name.trim().chars();
    let Some(initial) = letters.next() else {
        return base.to_owned();
    };
    initial.to_uppercase().chain(letters).collect()
}

/// Use exact Files keys in deterministic order, independent of tree expansion and search.
/// A standalone document may already be in the viewport before it has a Files row.
fn inventory<'a>(studio: &'a StudioState, current: &'a str) -> Vec<Scene<'a>> {
    let mut rows = Vec::new();
    let mut has_current = false;
    for entry in studio
        .files
        .entries
        .values()
        .filter(|e| e.kind == ProjectItemKind::MapScene)
    {
        let path = entry.rel_path.as_str();
        let active = path == current;
        has_current |= active;
        let parked = studio.parked_maps.get(path);
        let title = if active {
            Some(&studio.doc.name)
        } else {
            parked.map(|map| &map.doc.name)
        };
        let name = title
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map_or_else(|| Cow::Owned(filename_title(path)), Cow::Borrowed);
        let dirty = if active {
            studio.active_map_dirty()
        } else {
            parked.is_some_and(|map| map.dirty())
        };
        rows.push(Scene {
            path,
            name,
            active,
            dirty,
            missing: entry.is_missing,
        });
    }
    if !has_current {
        rows.insert(
            0,
            Scene {
                path: current,
                name: Cow::Borrowed(&studio.doc.name),
                active: true,
                dirty: studio.active_map_dirty(),
                missing: false,
            },
        );
    }
    rows
}

pub(super) fn draw(
    ui: &mut Ui,
    studio: &mut StudioState,
    state: &mut StudioUiInteraction,
    compact: bool,
    space_below: f32,
) {
    let current = studio.current_map_path();
    let rows = inventory(studio, &current);
    let theme = studio.theme;
    let p = palette_for(theme);
    let offer_project = rows.len() == 1 || studio.files.project_root.is_none();
    let mut open = None;
    let mut command = None;
    let mut open_project = false;
    Frame::NONE.fill(p.bg_panel).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.spacing_mut().item_spacing.y = 3.0;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            ui.spacing_mut().button_padding = vec2(4.0, 3.0);
            ui.spacing_mut().interact_size = vec2(24.0, 27.0);
            ui.add_space(3.0);
            if ui.available_width() > 216.0 {
                let (rect, _) = ui.allocate_exact_size(vec2(18.0, 18.0), Sense::hover());
                scene_icon(ui, rect.center(), p.accent_text);
            }
            ui.label(semibold("Scenes", 15.0).color(p.text_primary));
            ui.label(
                RichText::new(rows.len().to_string())
                    .size(13.0)
                    .color(p.text_secondary),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 14.0;
                for (text, label, key, action) in [
                    (
                        "Open",
                        "Open scene file",
                        egui::Key::O,
                        CommandAction::OpenSceneModal,
                    ),
                    (
                        "+ New",
                        "Create new scene",
                        egui::Key::N,
                        CommandAction::NewBlankScene,
                    ),
                ] {
                    let button =
                        ui.add(Button::new(semibold(text, 13.5).color(p.accent_text)).frame(false));
                    button.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
                    paint_focus_ring(ui, &button, theme);
                    if key == egui::Key::O {
                        let edge = button.rect.left_center();
                        ui.painter().vline(
                            edge.x - 7.0,
                            edge.y - 6.0..=edge.y + 6.0,
                            egui::Stroke::new(1.0, p.border_default),
                        );
                    }
                    let shortcut = egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, key);
                    let hint = format!("{label} ({})", ui.ctx().format_shortcut(&shortcut));
                    if button.on_hover_text(hint).clicked() {
                        command = Some(action);
                    }
                }
            });
        });
        let row_height = if compact { 38.0 } else { 40.0 };
        let reserve = if offer_project { 34.0 } else { 0.0 };
        let limit = (ui.available_height() - space_below - reserve).clamp(row_height, 310.0);
        let key = ui.make_persistent_id(("scenes-active", &studio.files.project_root));
        let reveal = ui.ctx().data_mut(|data| {
            let changed = data.get_temp::<String>(key).as_ref() != Some(&current);
            if changed {
                data.insert_temp(key, current.clone());
            }
            changed
        });
        egui::ScrollArea::vertical()
            .id_salt(("studio-scenes", &studio.files.project_root))
            .min_scrolled_height(row_height)
            .max_height(limit)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 1.0;
                for scene in &rows {
                    if draw_row(ui, scene, theme, row_height, reveal) {
                        open = Some(scene.path.to_owned());
                    }
                }
            });
        if offer_project {
            let link = ui.add(
                Button::new(
                    RichText::new("Open another project…")
                        .size(13.0)
                        .color(p.accent_text),
                )
                .frame(false),
            );
            paint_focus_ring(ui, &link, theme);
            if link.clicked() {
                open_project = true;
            }
        }
    });
    if open_project {
        if !studio.has_open_workspace() && studio.has_any_unsaved_changes() {
            studio.open_modal(crate::state::StudioModal::UnsavedChangesPrompt {
                pending: crate::state::PendingDestructiveAction::OpenProject { path: None },
            });
        } else {
            state
                .new_project
                .begin_from_welcome(false, studio.should_return_to_welcome());
        }
    } else if let Some(action) = command {
        state.focused_before_modal = ui.ctx().memory(|m| m.focused());
        if studio.should_return_to_welcome() {
            match action {
                CommandAction::OpenSceneModal => {
                    studio.dismiss_modal_for_picker();
                    state.new_project.begin_from_welcome(false, true);
                }
                CommandAction::NewBlankScene => {
                    studio.dismiss_modal_for_picker();
                    state.new_project.begin_blank_from_welcome(true);
                }
                other => studio.execute_command_action(other),
            }
        } else {
            studio.execute_command_action(action);
        }
    } else if let Some(path) = open {
        // This route also owns the missing-file preview and restores parked
        // documents with their selection, camera, held drafts and undo stack.
        studio.open_project_file(&path);
    }
}

fn scene_icon(ui: &Ui, center: Pos2, color: Color32) {
    super::icons::draw(
        ui.painter(),
        Rect::from_center_size(center, vec2(17., 17.)),
        super::icons::Glyph::Scene,
        color,
    );
}

fn draw_row(ui: &mut Ui, scene: &Scene<'_>, theme: StudioTheme, height: f32, reveal: bool) -> bool {
    let p = palette_for(theme);
    let (_, rect) = ui.allocate_space(vec2(ui.available_width(), height));
    let response = ui.interact(
        rect,
        ui.scope_id().with(("scene", scene.path)),
        Sense::click(),
    );
    response
        .widget_info(|| WidgetInfo::selected(Role::TreeItem, true, scene.active, scene.label()));
    if response.gained_focus() || (reveal && scene.active) {
        response.scroll_to_me(None);
    }
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        if scene.active {
            painter.rect_filled(rect, 3, p.bg_selected);
            let stripe = Rect::from_center_size(
                rect.left_center() + vec2(1.5, 0.0),
                vec2(3.0, height - 8.0),
            );
            painter.rect_filled(stripe, 2, p.accent);
        } else if response.hovered() {
            painter.rect_filled(rect, 3, p.bg_hover);
        }
        let text = if scene.active {
            p.accent_text
        } else {
            p.text_primary
        };
        let center = rect.center().y;
        scene_icon(
            ui,
            rect.left_center() + vec2(17.0, 0.0),
            if scene.active { text } else { p.text_tertiary },
        );
        let left = rect.left() + 32.0;
        let mut right = rect.right() - 9.0;
        if scene.dirty {
            painter.circle_filled(egui::pos2(right - 3.5, center), 3.5, p.copper);
            right -= 14.0;
        }
        if scene.missing {
            let tag = painter.text(
                egui::pos2(right, center - 8.0),
                Align2::RIGHT_CENTER,
                "Missing",
                FontId::proportional(12.0),
                p.error,
            );
            right = tag.left() - 6.0;
        }
        let mut title = egui::text::LayoutJob::simple_singleline(
            scene.name.to_string(),
            FontId::proportional(15.0),
            text,
        );
        title.wrap = egui::text::TextWrapping::truncate_at_width((right - left).max(1.0));
        let title = painter.layout_job(title);
        let origin = egui::pos2(left, center - 8.0 - title.size().y * 0.5);
        painter.galley(origin, title, text);
        // Show the end of long paths, where the distinguishing folders and file are.
        let path = painter.layout_no_wrap(
            scene.location().to_owned(),
            FontId::proportional(12.0),
            p.text_secondary,
        );
        let clip = Rect::from_min_max(
            egui::pos2(left, center),
            rect.right_bottom() - vec2(8.0, 0.0),
        );
        let origin = egui::pos2(
            (clip.right() - path.size().x).min(left),
            center + 9.0 - path.size().y * 0.5,
        );
        painter
            .with_clip_rect(clip)
            .galley(origin, path, p.text_secondary);
        paint_focus_ring(ui, &response, theme);
    }
    response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(scene.label())
        .clicked()
}

#[cfg(test)]
mod tests {
    use super::super::place_browser_tests::Window;
    use super::*;
    use crate::{OpenTabKind, StudioModal};

    fn navigator(width: f32, height: f32) -> Window {
        Window::new(
            |ui, _, studio, state| {
                let compact = ui.available_width() < 240.0;
                draw(ui, studio, state, compact, 0.0);
            },
            vec2(width, height),
        )
    }

    #[test]
    fn duplicate_filenames_have_distinct_locations_and_missing_uses_the_files_preview() {
        let mut studio = StudioState::new_with_sample();
        let north = "Maps/north/high_gate.scene.json";
        let south = "Maps/south/high_gate.scene.json";
        studio.files.register_map_entry(north);
        studio.files.register_map_entry(south);
        studio.files.entries.get_mut(south).unwrap().is_missing = true;
        studio.files.set_filter("not in scene names".into());
        studio.files.expanded_folders.clear();
        let active = studio.current_map_path();
        let rows = inventory(&studio, &active);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].name, "High gate");
        assert_eq!(rows[0].location(), "Maps/north/high_gate");
        assert_eq!(rows[1].location(), "Maps/south/high_gate");
        assert!(!rows[0].missing);
        assert!(rows[1].missing);
        let mut window = navigator(265.0, 260.0);
        window.wait(&mut studio, 2);
        window.click(
            &mut studio,
            "Open scene High gate (Maps/south/high_gate.scene.json), missing",
        );
        assert_eq!(studio.current_map_path(), active);
        assert!(matches!(
            &studio.files.open_tabs[studio.files.active_tab],
            OpenTabKind::AssetPreview {rel_path, is_missing: true, ..} if rel_path == south
        ));
        assert_eq!(studio.files.filter_query, "not in scene names");
    }

    #[test]
    fn scene_rows_keep_the_active_and_parked_draft_and_undo() {
        let project = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .bootstrap_and_open_sample_project(project.path())
            .unwrap();
        let original = studio.current_map_path();
        let second = "scenes/second.scene.json";
        studio.save_scene_to(&project.path().join(second)).unwrap();
        studio.open_project_file(&original);
        studio.files.set_filter("scripts only".into());
        let saved = studio.doc.clone();
        let tile = glam::IVec2::new(-2, 1);
        let different = if saved.layer("Ground").unwrap().get_tile(tile) == 3 {
            1
        } else {
            3
        };
        studio
            .paint_specific_tile_at("Ground", tile, different, None)
            .unwrap();
        let edited = studio.doc.clone();
        let mut window = navigator(220.0, 170.0);
        window.wait(&mut studio, 2);
        let first = format!("Open scene {} ({original})", saved.name);
        let label = format!("{first}, active, unsaved");
        window.rect_where("active unsaved map", |name, _, _| name == label);
        let other = format!("Open scene {} ({second})", saved.name);
        window.click(&mut studio, &other);
        assert_eq!(studio.current_map_path(), second);
        assert!(!studio.active_map_dirty());
        window.click(&mut studio, &format!("{first}, unsaved"));
        assert_eq!(studio.current_map_path(), original);
        assert_eq!(studio.doc, edited);
        assert!(studio.active_map_dirty());
        studio.undo().unwrap().unwrap();
        assert_eq!(studio.doc, saved);
        assert_eq!(studio.files.filter_query, "scripts only");
    }

    #[test]
    fn sample_offers_a_project_and_the_existing_scene_dialogs() {
        let mut studio = StudioState::new_with_sample();
        let mut window = navigator(220.0, 170.0);
        window.wait(&mut studio, 2);
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(220.0, 170.0));
        for label in [
            "Create new scene",
            "Open scene file",
            "Open another project…",
        ] {
            let rect = window.rect_where(label, |name, _, _| name == label);
            assert!(screen.contains_rect(rect), "{label} {rect:?}");
        }
        window.click(&mut studio, "Create new scene");
        assert!(matches!(studio.modal, Some(StudioModal::NewScene { .. })));
        studio.cancel_modal();
        window.click(&mut studio, "Open scene file");
        assert!(matches!(studio.modal, Some(StudioModal::OpenScene { .. })));
    }
}
