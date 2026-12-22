//! The same transient desktop settings are applied by a local gesture and a
//! shared viewport command. A popup can show connection instructions. Nothing
//! here grants access to a project or adds an agent to a session.
use super::{BottomTab, SimpleTab, StudioState, StudioTheme, StudioTool, UiMode};
use engine_scene::document::Space;
use engine_scene::viewport::gizmo3d::document_space;
use engine_scene::viewport::{ViewError, ViewportOp, studio::*};

#[derive(Default)]
pub(crate) struct Workspace {
    pub hide_navigation: bool,
    search_files: bool,
    pub hide_inspector: bool,
    pub compact_inspector: bool,
    pub hierarchy: bool,
    pub mcp: bool,
    /// The first-steps checklist card is open.
    pub first_steps: bool,
    // Lighting starts off. The other three overlays start on.
    lighting_gizmos: bool,
    hide_physics_gizmos: bool,
    hide_rig_gizmos: bool,
    hide_spline_gizmos: bool,
    pub window: Window,
    pub pending_window: Option<Window>,
}

macro_rules! mapping {
    ($ui:ident, $wire:ident, $($a:ident => $b:ident),+ $(,)?) => {
        impl From<$ui> for $wire {
            fn from(value: $ui) -> Self {
                match value { $($ui::$a => Self::$b,)+ }
            }
        }
        impl From<$wire> for $ui {
            fn from(value: $wire) -> Self {
                match value { $($wire::$b => Self::$a,)+ }
            }
        }
    }
}

mapping!(StudioTheme,Theme,PatinaDark=>Dark,PatinaLight=>Light);
mapping!(StudioTool,Tool,Select=>Select,Move=>Move,Rotate=>Rotate,Scale=>Scale,Brush=>Brush,Eraser=>Eraser,Fill=>Fill);
mapping!(SimpleTab,Context,Tiles=>Tiles,Place=>Place,Inspector=>Inspector);

impl From<BottomTab> for Drawer {
    fn from(value: BottomTab) -> Self {
        match value {
            BottomTab::TilePalette => Self::TilePalette,
            BottomTab::Comments => Self::Comments,
            BottomTab::Console => Self::Console,
            BottomTab::UndoHistory => Self::History,
            BottomTab::Problems => Self::Problems,
        }
    }
}

const ZOOM: [Zoom; super::ZOOM_SCALES.len()] = [
    Zoom::Overview,
    Zoom::Full,
    Zoom::Double,
    Zoom::Triple,
    Zoom::Quad,
];

pub(super) fn zoom_at(index: usize) -> Zoom {
    ZOOM[index.min(ZOOM.len() - 1)]
}

impl StudioState {
    pub(crate) fn comment_paused(&self) -> bool {
        self.pie.as_ref().is_some_and(|pie| pie.comment_paused)
    }

    pub(crate) fn active_map_tab_focused(&self) -> bool {
        (self.pie.is_some()
            || self.scripts.surface != crate::script_workspace::WorkspaceSurface::Script)
            && self
                .files
                .open_tabs
                .get(self.files.active_tab)
                .is_none_or(|tab| {
                    matches!(
                        tab,
                        crate::project_files::OpenTabKind::MapScene { rel_path }
                            if *rel_path == self.current_map_path()
                    )
                })
    }

    pub(super) fn studio_busy_for_tab_switch(&self) -> bool {
        self.pie.is_some()
            || self.play_pair.running()
            || self.undo.has_live_gesture()
            || self
                .parked_maps
                .values()
                .any(|tab| tab.play_pair.running() || tab.undo.has_live_gesture())
    }

    /// The side panel's tab. A 3D map has no tiles, so its Tiles tab reads as the Inspector,
    /// and a 2D map opened after it has its own tab back.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn shown_context(&self) -> SimpleTab {
        self.context_in(document_space(&self.doc))
    }

    fn context_in(&self, space: Space) -> SimpleTab {
        if self.simple_tab == SimpleTab::Tiles && space == Space::ThreeD {
            SimpleTab::Inspector
        } else {
            self.simple_tab
        }
    }

    /// The bottom panel's tab, with Problems in place of a 3D map's tile palette.
    pub(crate) fn shown_drawer(&self) -> BottomTab {
        self.drawer_in(document_space(&self.doc))
    }

    fn drawer_in(&self, space: Space) -> BottomTab {
        if self.bottom_tab == BottomTab::TilePalette && space == Space::ThreeD {
            BottomTab::Problems
        } else {
            self.bottom_tab
        }
    }

    pub(crate) fn controls(&self) -> StudioControls {
        self.controls_in(document_space(&self.doc))
    }

    /// The controls as they read over a map of `space`. A preview of switching tabs needs them
    /// before that map is the active one.
    pub(super) fn controls_in(&self, space: Space) -> StudioControls {
        let w = &self.workspace;
        let camera = self.camera();
        StudioControls {
            theme: self.theme.into(),
            tool: self.active_tool.into(),
            gizmo_space: self.gizmo_space,
            view_3d: self.view.view_3d,
            context: self.context_in(space).into(),
            drawer: if self.ui_mode == UiMode::Advanced {
                self.drawer_in(space).into()
            } else {
                Drawer::Closed
            },
            project: !w.hide_navigation,
            files_focus: match self.files.rail_mode {
                super::LeftRailMode::MapTools => FileFocus::None,
                super::LeftRailMode::Files if w.search_files => FileFocus::Search,
                super::LeftRailMode::Files => FileFocus::Tree,
            },
            properties: !w.hide_inspector,
            compact_properties: w.compact_inspector,
            hierarchy: w.hierarchy,
            focus: self.focus_map_view,
            mcp: w.mcp,
            first_steps: w.first_steps,
            command_palette: self.command_palette_open,
            window: w.pending_window.unwrap_or(w.window),
            lighting_gizmos: w.lighting_gizmos,
            physics_gizmos: !w.hide_physics_gizmos,
            rig_gizmos: !w.hide_rig_gizmos,
            spline_gizmos: !w.hide_spline_gizmos,
            grid: camera.show_grid,
            snap: self.snap_to_grid,
            collision: camera.show_collision,
            bounds: camera.show_bounds,
            camera_frame: camera.show_camera_frame,
            zoom: zoom_at(camera.zoom_index),
            active_tab: self.active_map_tab_focused(),
            playing: self.pie.is_some(),
            comment_paused: self.comment_paused(),
            hidden_layers: self.view.layers.hidden,
            locked_layers: self.view.layers.locked,
        }
    }

    pub(crate) fn set_workspace(&mut self, controls: StudioPatch) {
        self.apply_workspace(&[ViewportOp::Studio { controls }]);
    }

    pub(crate) fn apply_workspace(&mut self, ops: &[ViewportOp]) {
        if let Err(e) = self.apply_viewport(ops, self.view_revision(), false) {
            self.last_error_banner = Some(e.to_string());
        }
    }

    /// Points the 3D camera at the selection, as one view undo step.
    pub(crate) fn frame_selection_3d(&mut self) {
        self.apply_workspace(&[ViewportOp::SetCamera3d {
            camera: engine_scene::viewport::Camera3dPatch {
                frame_selection: Some(true),
                ..Default::default()
            },
        }]);
    }

    pub(super) fn apply_play_target(
        &mut self,
        playing: bool,
        dry_run: bool,
    ) -> Result<(), ViewError> {
        if playing {
            let result = if dry_run {
                self.preview_start_play()
            } else {
                self.start_play().map(|_| {
                    let run = self.pie.as_ref().and_then(|pie| pie.run_3d());
                    run.map_or_else(Vec::new, |run| run.warnings().to_vec())
                })
            };
            #[cfg(not(target_family = "wasm"))]
            if engine_scene::viewport::gizmo3d::document_space(&self.doc) == Space::ThreeD {
                self.play_start_3d = match &result {
                    Ok(warnings) => Some(Ok(warnings.clone())),
                    Err(super::SceneSdkError::Play3d(refused)) => Some(Err(refused.clone())),
                    Err(_) => None,
                };
            }
            result.map_err(|error| ViewError {
                code: "studio_play_failed",
                path: "ops[0].controls.playing",
                expected: "a playable current scene".into(),
                got: error.to_string(),
                hint: "Resolve the scene or script diagnostics and preview again.",
            })?;
        } else if !dry_run {
            self.stop_play();
        }
        Ok(())
    }

    pub(super) fn clear_file_focus_request(&mut self) {
        self.files.request_filter_focus = false;
        self.files.request_tree_focus = false;
    }

    // The target is part of view history. Only the single-frame handoff to egui
    // is transient. Repeating a request can return focus after editing a field.
    pub(super) fn queue_file_focus(&mut self, target: FileFocus) {
        self.workspace.search_files = target == FileFocus::Search;
        self.files.rail_mode = match target {
            FileFocus::None => super::LeftRailMode::MapTools,
            FileFocus::Search | FileFocus::Tree => super::LeftRailMode::Files,
        };
        self.files.request_filter_focus = target == FileFocus::Search;
        self.files.request_tree_focus = target == FileFocus::Tree;
    }

    pub(super) fn apply_controls(&mut self, old: StudioControls, next: StudioControls) {
        if old == next {
            return;
        }
        if let Some(pie) = &mut self.pie {
            pie.comment_paused = next.comment_paused;
        }
        if old.playing != next.playing {
            return;
        }
        self.theme = next.theme.into();
        self.active_tool = next.tool.into();
        self.gizmo_space = next.gizmo_space;
        self.view.view_3d = next.view_3d;
        if old.context != next.context {
            self.simple_tab = next.context.into();
        }
        // Stop restores the authoring controls. Keep explicit changes and
        // their inverses, leaving temporary navigation (e.g. focus_problem)
        // out of the saved state when an unrelated control changes.
        if let Some(pie) = &mut self.pie {
            if old.tool != next.tool {
                pie.saved_tool = self.active_tool;
            }
            if old.context != next.context {
                pie.saved_simple_tab = self.simple_tab;
            }
        }
        if old.drawer != next.drawer {
            self.ui_mode = if next.drawer == Drawer::Closed {
                UiMode::Simple
            } else {
                UiMode::Advanced
            };
            self.bottom_tab = match next.drawer {
                Drawer::Closed => self.bottom_tab,
                Drawer::TilePalette => BottomTab::TilePalette,
                Drawer::Comments => BottomTab::Comments,
                Drawer::Console => BottomTab::Console,
                Drawer::History => BottomTab::UndoHistory,
                Drawer::Problems => BottomTab::Problems,
            };
        }
        self.workspace.hide_navigation = !next.project;
        self.workspace.hide_inspector = !next.properties;
        self.workspace.compact_inspector = next.compact_properties;
        self.workspace.hierarchy = next.hierarchy;
        self.workspace.mcp = next.mcp;
        self.workspace.first_steps = next.first_steps;
        self.workspace.lighting_gizmos = next.lighting_gizmos;
        self.workspace.hide_physics_gizmos = !next.physics_gizmos;
        self.workspace.hide_rig_gizmos = !next.rig_gizmos;
        self.workspace.hide_spline_gizmos = !next.spline_gizmos;
        if old.window != next.window {
            self.workspace.pending_window = Some(next.window);
        }
        if old.command_palette != next.command_palette {
            self.command_palette_open = next.command_palette;
            self.command_palette_just_opened = next.command_palette;
            self.command_palette_query.clear();
            self.command_palette_selected = 0;
        }
        self.focus_map_view = next.focus;
        self.snap_to_grid = next.snap;
        let camera = &mut self.view.camera;
        camera.show_grid = next.grid;
        camera.show_bounds = next.bounds;
        camera.show_camera_frame = next.camera_frame;
        camera.show_collision = next.collision;
        if old.zoom != next.zoom {
            camera.zoom_index = match next.zoom {
                Zoom::Overview => 0,
                Zoom::Full => 1,
                Zoom::Double => 2,
                Zoom::Triple => 3,
                Zoom::Quad => 4,
            };
            self.pending_fit_to_map = false;
        }
        // Checked against this map's layers before the history took them (`apply_desktop`).
        self.view.layers.hidden = next.hidden_layers;
        self.view.layers.locked = next.locked_layers;
    }
}

/// Why a row past [`engine_scene::viewport::MAX_VIEW_LAYERS`] has no eye or lock.
#[cfg(not(target_family = "wasm"))]
pub(crate) const LAYERS_PAST_CAP: &str = "Eye and lock cover the first 256 layers";
const _: () = assert!(engine_scene::viewport::MAX_VIEW_LAYERS == 256);

// The Layers panel and the Edit viewport are desktop Studio.
#[cfg(not(target_family = "wasm"))]
impl StudioState {
    /// Tile layer `index`'s eye (`hidden`) and lock in this map's view: what the Layers panel
    /// draws and the Edit viewport shows.
    pub(crate) fn layer_flags(&self) -> super::camera::LayerFlags {
        self.view.layers
    }

    /// The Layers panel's eye of tile layer `index`: hides or shows it through this map's view
    /// history, as `viewport.studio` `hidden_layers` does. A refusal (a live gesture, the
    /// Collision layer, whose eye is `collision`) goes to the banner.
    pub(crate) fn set_layer_hidden(&mut self, index: u32, hidden: bool) {
        let set = self.view.layers.hidden.with(index, hidden);
        self.set_layer_patch(set, |set| StudioPatch {
            hidden_layers: Some(set),
            ..Default::default()
        });
    }

    /// The Layers panel's lock of tile layer `index`, through this map's view history as
    /// `viewport.studio` `locked_layers` does.
    pub(crate) fn set_layer_locked(&mut self, index: u32, locked: bool) {
        let set = self.view.layers.locked.with(index, locked);
        self.set_layer_patch(set, |set| StudioPatch {
            locked_layers: Some(set),
            ..Default::default()
        });
    }

    fn set_layer_patch(
        &mut self,
        set: Option<engine_scene::viewport::LayerSet>,
        patch: impl FnOnce(engine_scene::viewport::LayerSet) -> StudioPatch,
    ) {
        match set {
            Some(set) => self.set_workspace(patch(set)),
            // The panel disables rows past the cap; nothing else asks for them.
            None => self.last_error_banner = Some(LAYERS_PAST_CAP.to_owned()),
        }
    }
}
