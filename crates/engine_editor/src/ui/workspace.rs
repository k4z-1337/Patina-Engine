//! The window owns placement and navigation. Content providers own only their
//! surface, tools and contextual panels. A panel never needs to lay out a sibling.
use super::icons::Glyph;
use super::*;
use crate::files_ui::{SPLIT_MAP_MIN, SPLIT_SCRIPT_MIN};
use egui::{Align2, FontId, ScrollArea};
use engine_scene::viewport::{
    DiagnosticsMode, ViewportOp,
    studio::{Drawer, FileFocus, StudioPatch},
};
mod inspect;
mod navigation;
#[cfg(test)]
mod stability_tests;
mod surfaces;
#[cfg(test)]
mod tests;
use surfaces::Surface;
mod tools;

const PROJECT_MIN: f32 = 222.;
const INSPECTOR_MIN: f32 = 258.;
const STATS_MIN: f32 = 326.;
// Allow space for the 110-point drawer, its handle, and a readable panel body.
const STACKED_DOCK_HEIGHT: f32 = 190.;
// The drawer's tabs and a readable row of its contents beside the Project dock.
const DRAWER_BESIDE_MIN: f32 = 300.;
const SPLIT_MIN: f32 = SPLIT_MAP_MIN + SPLIT_SCRIPT_MIN + 2.;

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

fn panel(
    root: &mut Ui,
    spec: &PanelSpec,
    s: &mut StudioState,
    state: &mut StudioUiInteraction,
    atlas: egui::TextureId,
    reserve: f32,
) {
    let limit = root.available_width() - reserve;
    let p = palette_for(s.theme);
    // At 200–300% UI zoom the ordinary 326-point dock could cover the whole
    // canvas. A fixed, compact dock leaves at least 100 points on an 800px window.
    let short = root.available_height() < STACKED_DOCK_HEIGHT;
    let short_drawer = short && matches!(spec.dock, Dock::Drawer);
    let paused_comments = short_drawer && s.bottom_tab == BottomTab::Comments && s.comment_paused();
    let slim = paused_comments || (spec.id == "diagnostics" && limit < STATS_MIN + 180.);
    let margin = if slim || short {
        Margin::symmetric(4, 1)
    } else {
        Margin::symmetric(12, 10)
    };
    let frame = Frame::NONE.fill(p.bg_panel).inner_margin(margin);
    let panel = match spec.dock {
        Dock::Project => Panel::left(spec.id)
            .resizable(true)
            .default_size(if state.compact { 233. } else { 268. })
            .min_size(PROJECT_MIN)
            .max_size(limit.clamp(PROJECT_MIN, 360.)),
        _ if slim => Panel::right("compact_side_panel")
            .exact_size((limit * 0.56).clamp(162., STATS_MIN).min(limit.max(0.))),
        Dock::Properties => {
            let stats = spec.id == "diagnostics";
            let min = if stats { STATS_MIN } else { INSPECTOR_MIN };
            Panel::right(spec.id)
                .resizable(true)
                .default_size(if stats {
                    366.
                } else if state.compact {
                    274.
                } else {
                    318.
                })
                .min_size(min)
                .max_size(limit.clamp(min, 490.))
        }
        Dock::Drawer if short => {
            Panel::bottom("short_drawer").exact_size((root.available_height() * 0.55).min(104.))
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
        ui.spacing_mut().item_spacing = if slim { vec2(2., 2.) } else { vec2(6., 6.) };
        if paused_comments {
            // The first row contains Resume. Keep it in reach even at 3× zoom.
            state.visible_panels.push("comments");
            ScrollArea::both()
                .id_salt("paused_comments")
                .min_scrolled_height(1.)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_width(STATS_MIN);
                    state.comments.draw(ui, s);
                });
        } else if short_drawer {
            let width = ui.available_width().max(490.);
            ScrollArea::both()
                .id_salt("short_drawer_contents")
                .min_scrolled_height(1.)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_width(width);
                    ui.set_height(150.);
                    (spec.render)(ui, s, state, atlas);
                });
        } else {
            (spec.render)(ui, s, state, atlas);
        }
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

struct Placement {
    surface: &'static Surface,
    split: bool,
    narrow: bool,
}

fn has_split_script(s: &StudioState) -> bool {
    s.files.split_script_beside_map
        && s.pie.is_none()
        && !matches!(
            s.files.open_tabs.get(s.files.active_tab),
            Some(OpenTabKind::AssetPreview { .. })
        )
        && s.scripts.active_doc().is_some_and(|doc| {
            s.files.open_tabs.iter().any(
                |t| matches!(t, OpenTabKind::Script { rel_path } if rel_path == &doc.asset_path),
            )
        })
}

fn narrow_docks(width: f32, split: bool) -> bool {
    width < 992. || (split && width < SPLIT_MIN + PROJECT_MIN + STATS_MIN)
}

/// Show Files and close the palette together. Only hand off keyboard focus
/// after the active map accepts the whole view edit, including a no-op.
pub(crate) fn focus_files(ctx: &egui::Context, s: &mut StudioState, action: CommandAction) {
    let width = ctx.content_rect().width();
    // Leaving focus mode can restore the held split on this very frame.
    let split = width >= 1180. && has_split_script(s);
    let shared = split || surfaces::active(s).project_panel;
    let narrow = shared && narrow_docks(width, split);
    let controls = StudioPatch {
        focus: Some(false),
        files_focus: Some(match action {
            CommandAction::FindProjectFile => FileFocus::Search,
            CommandAction::ToggleProjectFiles => FileFocus::Tree,
            _ => return,
        }),
        command_palette: Some(false),
        project: shared.then_some(true),
        hierarchy: shared.then_some(false),
        compact_properties: narrow.then_some(false),
        ..Default::default()
    };
    if tools::reveal(s, controls, narrow && mode(s) == DiagnosticsMode::Panel) {
        ctx.request_repaint();
    }
}

/// Compact views keep the split request and show the active tab. Restore the
/// second pane on widening only while its script is still open and held.
fn placement(s: &mut StudioState, compact: bool, width: f32) -> Placement {
    let active = s.files.open_tabs.get(s.files.active_tab);
    let requested = !s.focus_map_view && has_split_script(s);
    if requested
        && matches!(active, Some(OpenTabKind::Script { rel_path }) if s.scripts.active_script.as_ref() == Some(rel_path))
    {
        s.scripts.surface = if compact {
            WorkspaceSurface::Script
        } else {
            WorkspaceSurface::Map
        };
    }
    let surface = surfaces::active(s);
    let split = requested && !compact && surface.supports_split;
    // Keep the same Inspector / Project switch as the small desktop layout
    // until the two editors and both side docks fit, including Statistics.
    let narrow = narrow_docks(width, split);
    Placement {
        surface,
        split,
        narrow,
    }
}

pub(super) fn draw(
    root: &mut Ui,
    s: &mut StudioState,
    state: &mut StudioUiInteraction,
    viewport: egui::TextureId,
    atlas: egui::TextureId,
    dt: f32,
) -> navigation::StatusBar {
    let compact = state.compact;
    let width = root.available_width();
    let before = placement(s, compact, width);

    let folded_tabs = tools::tabs_in_actions(root, s);
    tools::strip(root, s, state, before.surface, before.narrow);
    if !folded_tabs && !s.focus_map_view && s.pie.is_none() && s.files.open_tabs.len() > 1 {
        state.visible_panels.push("tabs");
        crate::files_ui::draw_document_tab_bar(root, s, state, compact);
    }
    // A tab, split toggle or Play action above can change this frame's surface.
    let Placement {
        surface,
        split,
        narrow,
    } = placement(s, compact, width);
    let status = navigation::status(root, s, surface.supports_drawer);
    if !surface.summary_in_canvas && mode(s) == DiagnosticsMode::Summary {
        state.visible_panels.push("frame_summary");
        Panel::top("surface_diagnostics")
            .exact_size(30.)
            .show(root, |ui| diagnostics::summary(ui, s.current_stats()));
    }
    // Reserve the short workspace for the requested statistics, except when
    // paused Comments needs its Resume button. These are layout choices only:
    // the other dock returns with the space or when the foreground one closes.
    let drawer = s.ui_mode == UiMode::Advanced
        && !s.focus_map_view
        && (s.bottom_tab == BottomTab::Comments || (surface.supports_drawer && s.pie.is_none()));
    let short = root.available_height() < STACKED_DOCK_HEIGHT;
    let paused = drawer && s.bottom_tab == BottomTab::Comments && s.comment_paused();
    let show_metrics = mode(s) == DiagnosticsMode::Panel && !(short && paused);
    let show_drawer = drawer && (!short || !show_metrics);
    // Project normally runs the full height to the status bar, as a sidebar
    // does, and the drawer sits under the canvas and right dock only. Then the
    // drawer never takes rows from the Files tree or meets it at a clipped row.
    // A window too narrow for the drawer beside Project keeps it full width.
    let drawer_first = show_drawer && root.available_width() < PROJECT_MIN + DRAWER_BESIDE_MIN;
    if drawer_first {
        panel(root, &OUTPUT, s, state, atlas, 0.);
    }
    let edit = !s.focus_map_view && s.pie.is_none();
    let inspector = surface.context.filter(|_| {
        edit && !s.workspace.hide_inspector && (!narrow || s.workspace.compact_inspector)
    });
    let show_navigation = edit
        && surface.project_panel
        && !s.workspace.hide_navigation
        && (!narrow || (!s.workspace.compact_inspector && !show_metrics));
    let reserve = if split { SPLIT_MIN } else { 0. };
    if show_navigation {
        let right_min = if show_metrics {
            STATS_MIN
        } else if inspector.is_some() {
            INSPECTOR_MIN
        } else {
            0.
        };
        panel(root, &PROJECT, s, state, atlas, reserve + right_min);
    }
    if show_drawer && !drawer_first {
        panel(root, &OUTPUT, s, state, atlas, 0.);
    }
    if show_metrics {
        panel(root, &METRICS, s, state, atlas, reserve);
    } else if let Some(spec) = inspector {
        panel(root, spec, s, state, atlas, reserve);
    }
    if split {
        state.visible_panels.push("split_script");
        crate::files_ui::draw_side_by_side_script_pane(root, s, state);
    }

    surface.draw(root, s, state, viewport, atlas, dt);
    if !surface.project_panel {
        // Return to Map can target a held scene whose last tab was closed.
        // Restore its tab on that explicit action so the script remains reachable.
        if compact
            && s.files.split_script_beside_map
            && s.scripts.surface == WorkspaceSurface::Map
            && matches!(
                s.files.open_tabs.get(s.files.active_tab),
                Some(OpenTabKind::Script { .. })
            )
        {
            s.open_project_file(&s.current_map_path());
        }
    }
    status
}

pub(super) fn start_bar(root: &mut Ui, s: &mut StudioState, state: &mut StudioUiInteraction) {
    state.drawn_surface = Some("start");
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
                // Keep the live MCP status in reach even when the desktop
                // is magnified and only one line of branding fits.
                if ui.available_width() >= 225. {
                    ui.label(
                        RichText::new("Patina Studio")
                            .color(p.text_secondary)
                            .size(13.),
                    );
                }
                if ui.available_width() >= 190. {
                    ui.label(
                        RichText::new(env!("CARGO_PKG_VERSION"))
                            .color(p.text_tertiary)
                            .size(13.),
                    );
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    mcp::draw(ui, s, state)
                });
            });
        });
}

#[cfg(test)]
pub(super) use navigation::identity;
pub(super) use tools::view_controls;

#[cfg(test)]
mod split_layout {
    use super::*;
    use crate::ui::place_browser_tests::Window;
    use egui::{Event, Modifiers, PointerButton};

    const GUIDE: &str = "behaviors/guide.pscript";

    pub(super) fn window(width: f32) -> Window {
        Window::new(
            |ui, _, s, state| {
                draw_studio_ui(
                    ui,
                    s,
                    state,
                    egui::TextureId::default(),
                    egui::TextureId::default(),
                    0.,
                );
            },
            vec2(width, 720.),
        )
    }

    fn button(w: &Window, name: &str) -> Rect {
        w.rect_where(name, |label, _, _| label == name)
    }

    fn geometry(w: &Window, width: f32) -> Rect {
        let map = w.rect_where("map", |label, _, _| label.starts_with("Map viewport ("));
        let full = button(w, "Full view");
        assert!(map.width() >= SPLIT_MAP_MIN - 1., "{width}: {map:?}");
        assert!(
            map.right() <= full.left() && full.right() <= width,
            "{width}: {map:?} {full:?}"
        );
        map
    }

    fn drag(w: &mut Window, s: &mut StudioState, from: Pos2, by: f32) {
        let to = from + vec2(by, 0.);
        let button = |pos, pressed| Event::PointerButton {
            pos,
            pressed,
            button: PointerButton::Primary,
            modifiers: Modifiers::NONE,
        };
        w.frame(s, vec![Event::PointerMoved(from)]);
        w.frame(s, vec![button(from, true)]);
        w.frame(s, vec![Event::PointerMoved(to)]);
        w.frame(s, vec![button(to, false)]);
        w.wait(s, 2);
    }

    #[test]
    fn split_reserves_the_map_after_dragging_both_edges_and_switching_docks() {
        let mut s = StudioState::new_with_sample();
        s.open_project_file_beside_map(GUIDE);
        for width in [1180., 1300., 1600.] {
            let mut w = window(width);
            w.wait(&mut s, 3);
            button(&w, "Open project chooser");
            let start = geometry(&w, width);
            // Begin on the dock side of each 3pt resize handle, outside the canvas.
            drag(&mut w, &mut s, start.left_center() - vec2(1.5, 0.), 250.);
            let enlarged = geometry(&w, width);
            if width == 1180. {
                assert!(
                    enlarged.left() > start.left() + 25.,
                    "the Project dock actually grew"
                );
            } else {
                button(&w, "Inspect");
            }
            drag(
                &mut w,
                &mut s,
                enlarged.right_center() + vec2(1.5, 0.),
                160.,
            );
            let reduced = geometry(&w, width);
            drag(
                &mut w,
                &mut s,
                reduced.right_center() + vec2(1.5, 0.),
                -260.,
            );
            let expanded = geometry(&w, width);
            if width == 1180. {
                assert!(
                    reduced.width() > expanded.width() + 25.,
                    "the script pane actually resized"
                );
                w.click(&mut s, "Show or hide inspector");
                button(&w, "Inspect");
                geometry(&w, width);
            }
            w.click(&mut s, "Toggle performance panel");
            button(&w, "Close statistics");
            geometry(&w, width);
            w.click(&mut s, "Toggle performance panel");
        }
    }

    #[test]
    fn compact_tabs_switch_documents_then_restore_the_requested_split_and_draft() {
        let mut s = StudioState::new_with_sample();
        s.open_project_file_beside_map(GUIDE);
        let mut narrow = window(800.);
        narrow.wait(&mut s, 3);
        assert_eq!(s.scripts.surface, WorkspaceSurface::Script);
        narrow.click(&mut s, "Return to Map workspace");
        assert_eq!(s.scripts.surface, WorkspaceSurface::Map);
        narrow.click(&mut s, "guide.pscript (behaviors/guide.pscript)");
        assert_eq!(s.scripts.surface, WorkspaceSurface::Script);
        assert!(s.files.split_script_beside_map);
        let text = format!("{}\n# draft\n", s.scripts.active_doc().unwrap().source);
        s.update_active_script_source(text.clone());
        let mut wide = window(1180.);
        wide.wait(&mut s, 3);
        geometry(&wide, 1180.);
        assert_eq!(s.scripts.surface, WorkspaceSurface::Map);
        assert_eq!(s.scripts.active_doc().unwrap().source, text);
        wide.click(&mut s, "Full view");
        assert_eq!(s.scripts.surface, WorkspaceSurface::Script);
        assert!(!s.files.split_script_beside_map);
        assert!(s.is_project_path_dirty(GUIDE));
    }

    #[test]
    fn closed_tabs_do_not_strand_the_one_remaining_editor() {
        let mut s = StudioState::new_with_sample();
        s.open_project_file_beside_map(GUIDE);
        s.request_close_tab(0);
        assert_eq!(s.files.open_tabs.len(), 1);
        let mut narrow = window(1024.);
        narrow.wait(&mut s, 3);
        narrow.click(&mut s, "Return to Map workspace");
        assert_eq!(s.scripts.surface, WorkspaceSurface::Map);
        button(&narrow, "Close tab guide.pscript");
        s.request_close_tab(0);
        assert!(!placement(&mut s, false, 1600.).split);
    }
}
