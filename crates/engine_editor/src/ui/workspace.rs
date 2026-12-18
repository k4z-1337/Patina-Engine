//! The window owns placement and navigation. Content providers own only their
//! surface, tools and contextual panels. A panel never needs to lay out a sibling.
use super::icons::Glyph;
use super::*;
use egui::{Align2, FontId, ScrollArea};
use engine_scene::viewport::DiagnosticsMode;
mod inspect;
mod navigation;
mod tools;

#[derive(Default)]
pub(super) struct Workspace {
    hide_navigation: bool,
    hide_inspector: bool,
    compact_inspector: bool,
    hierarchy: bool,
}

#[derive(Clone, Copy)]
enum Dock {
    Project,
    Properties,
    Drawer,
}

type Renderer = fn(&mut Ui, &mut StudioState, &mut StudioUiInteraction, egui::TextureId);
struct PanelSpec {
    id: &'static str,
    dock: Dock,
    render: Renderer,
}

const PROJECT: PanelSpec = PanelSpec {
    id: "scenes",
    dock: Dock::Project,
    render: navigation::project,
};
const CONTEXT: PanelSpec = PanelSpec {
    id: "properties",
    dock: Dock::Properties,
    render: inspect::context,
};
const METRICS: PanelSpec = PanelSpec {
    id: "diagnostics",
    dock: Dock::Properties,
    render: inspect::metrics,
};
const OUTPUT: PanelSpec = PanelSpec {
    id: "drawer",
    dock: Dock::Drawer,
    render: inspect::drawer,
};

/// Surfaces choose their commands and tools without branching in the frame renderer.
struct Surface {
    id: &'static str,
    context: Option<&'static PanelSpec>,
    tools: fn(&mut Ui, &mut StudioState, &mut StudioUiInteraction, bool),
    canvas: fn(
        &mut Ui,
        &egui::Context,
        &mut StudioState,
        &mut StudioUiInteraction,
        egui::TextureId,
        bool,
    ),
}

const MAP: Surface = Surface {
    id: "map",
    context: Some(&CONTEXT),
    tools: tools::map_tools,
    canvas: draw_central_workspace,
};

fn panel(
    root: &mut Ui,
    spec: &PanelSpec,
    s: &mut StudioState,
    state: &mut StudioUiInteraction,
    atlas: egui::TextureId,
) {
    let p = palette_for(s.theme);
    let frame = Frame::NONE
        .fill(p.bg_panel)
        .inner_margin(Margin::symmetric(12, 10));
    let panel = match spec.dock {
        Dock::Project => Panel::left(spec.id)
            .resizable(true)
            .default_size(if state.compact { 233. } else { 268. })
            .min_size(222.)
            .max_size(360.),
        Dock::Properties => {
            let stats = spec.id == "diagnostics";
            Panel::right(spec.id)
                .resizable(true)
                .default_size(if stats {
                    366.
                } else if state.compact {
                    274.
                } else {
                    318.
                })
                .min_size(if stats { 326. } else { 258. })
                .max_size(490.)
        }
        Dock::Drawer => {
            let limit = (root.available_height() * 0.47).max(114.);
            Panel::bottom(spec.id)
                .resizable(true)
                .default_size(190_f32.min(limit))
                .min_size(110.)
                .max_size(limit)
        }
    };
    state.visible_panels.push(spec.id);
    panel.frame(frame).show(root, |ui| {
        ui.set_min_width(ui.available_width());
        ui.spacing_mut().item_spacing = vec2(6., 6.);
        (spec.render)(ui, s, state, atlas);
    });
}

pub(super) fn mode(s: &StudioState) -> DiagnosticsMode {
    s.view_status()
        .map(|v| v.diagnostics_mode)
        .unwrap_or_default()
}

fn set_mode(s: &mut StudioState, value: DiagnosticsMode) {
    if let Err(error) = s.set_diagnostics(value) {
        s.last_error_banner = Some(error.to_string());
    }
}

pub(super) fn draw(
    root: &mut Ui,
    s: &mut StudioState,
    state: &mut StudioUiInteraction,
    viewport: egui::TextureId,
    atlas: egui::TextureId,
    dt: f32,
) {
    let ctx = root.ctx().clone();
    let compact = state.compact;
    let narrow = root.available_width() < 992.;
    let script = s.scripts.surface == WorkspaceSurface::Script && s.pie.is_none();
    let asset = (s.pie.is_none() && !script)
        .then(|| s.files.open_tabs.get(s.files.active_tab))
        .flatten()
        .and_then(|t| match t {
            OpenTabKind::AssetPreview {
                rel_path,
                kind,
                is_missing,
            } => Some((rel_path.clone(), *kind, *is_missing)),
            _ => None,
        });
    let map = (!script && asset.is_none()).then_some(&MAP);
    if s.files.request_tree_focus
        || s.files.request_filter_focus
        || s.files.pending_file_dialog.is_some()
    {
        state.workspace.hide_navigation = false;
        state.workspace.compact_inspector = false;
    }

    tools::strip(root, s, state, map, narrow);
    if !s.focus_map_view && s.pie.is_none() && s.files.open_tabs.len() > 1 {
        state.visible_panels.push("tabs");
        crate::files_ui::draw_document_tab_bar(root, s, state, compact);
    }
    navigation::status(root, s, state);
    if s.ui_mode == UiMode::Advanced && !s.focus_map_view && !script && s.pie.is_none() {
        panel(root, &OUTPUT, s, state, atlas);
    }

    let show_metrics = mode(s) == DiagnosticsMode::Panel;
    let edit = !s.focus_map_view && s.pie.is_none();
    let show_navigation = edit
        && !script
        && !state.workspace.hide_navigation
        && (!narrow || (!state.workspace.compact_inspector && !show_metrics));
    if show_navigation {
        panel(root, &PROJECT, s, state, atlas);
    }
    if show_metrics {
        panel(root, &METRICS, s, state, atlas);
    } else if edit
        && !state.workspace.hide_inspector
        && (!narrow || state.workspace.compact_inspector)
        && let Some(spec) = map.and_then(|m| m.context)
    {
        panel(root, spec, s, state, atlas);
    }
    if edit && !compact && s.files.split_script_beside_map && map.is_some() {
        state.visible_panels.push("split_script");
        crate::files_ui::draw_side_by_side_script_pane(root, s, state);
    }

    if script {
        state.visible_panels.push("script");
        crate::script_ui::draw_script_workspace(root, &ctx, s, state, atlas, compact);
    } else if let Some((path, kind, missing)) = asset {
        state.visible_panels.push("asset");
        match (kind, missing) {
            (crate::ProjectItemKind::Sprite | crate::ProjectItemKind::Sound, false) => {
                state.media_preview.show(root, s, &path, kind, dt)
            }
            (crate::ProjectItemKind::Prefab, false) => {
                crate::prefab_editor::draw_tab(root, s, state, &path)
            }
            _ => {
                crate::files_ui::draw_asset_preview_tab_canvas(root, s, atlas, &path, kind, missing)
            }
        }
    } else if let Some(surface) = map {
        state.visible_panels.push(surface.id);
        (surface.canvas)(root, &ctx, s, state, viewport, compact);
    }
    if s.command_palette_open {
        state.visible_panels.push("command_palette");
    }
    if mcp::is_open(&ctx) {
        state.visible_panels.push("mcp");
    }
}

pub(super) fn start_bar(root: &mut Ui, s: &mut StudioState, state: &mut StudioUiInteraction) {
    state.visible_panels.push("start");
    let p = palette_for(s.theme);
    Panel::bottom("start_status")
        .exact_size(40.0)
        .frame(
            Frame::NONE
                .fill(p.bg_app)
                .inner_margin(Margin::symmetric(16, 4)),
        )
        .show(root, |ui| {
            ui.horizontal_centered(|ui| {
                ui.label(
                    RichText::new("Patina Studio")
                        .color(p.text_secondary)
                        .size(13.),
                );
                ui.label(
                    RichText::new(env!("CARGO_PKG_VERSION"))
                        .color(p.text_tertiary)
                        .size(13.),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    mcp::draw(ui, s, state)
                });
            });
        });
}

#[cfg(test)]
pub(super) use navigation::identity;
pub(super) use tools::view_controls;
