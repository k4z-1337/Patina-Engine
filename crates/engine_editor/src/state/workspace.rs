//! The same transient desktop settings are applied by a local gesture and a
//! shared viewport command. A popup can show connection instructions. Nothing
//! here grants access to a project or adds an agent to a session.
use super::{BottomTab, SimpleTab, StudioState, StudioTheme, StudioTool, UiMode};
use engine_scene::viewport::{
    LayerSet, MAX_VIEW_LAYERS, ViewError, ViewportOp,
    layers::{COLLISION_LAYER, layer_index, layer_names},
    studio::*,
};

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
mapping!(StudioTool,Tool,Select=>Select,Move=>Move,Brush=>Brush,Eraser=>Eraser,Fill=>Fill);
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

    pub(crate) fn controls(&self) -> StudioControls {
        let w = &self.workspace;
        let camera = self.camera();
        StudioControls {
            theme: self.theme.into(),
            tool: self.active_tool.into(),
            context: self.simple_tab.into(),
            drawer: if self.ui_mode == UiMode::Advanced {
                self.bottom_tab.into()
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
            playing: self.pie.is_some(),
            comment_paused: self.comment_paused(),
            hidden_layers: self.layer_set(|s, name| {
                name != COLLISION_LAYER && s.layer_visibility.get(name) == Some(&false)
            }),
            locked_layers: self.layer_set(|s, name| s.layer_locked.get(name) == Some(&true)),
        }
    }

    /// The addressable layers, by scene index, for which `on` holds. A duplicate name counts
    /// once, at its first layer, as every tile edit resolves it.
    fn layer_set(&self, on: impl Fn(&Self, &str) -> bool) -> LayerSet {
        (0..MAX_VIEW_LAYERS)
            .zip(layer_names(&self.doc))
            .filter(|&(i, name)| layer_index(&self.doc, name) == Some(i) && on(self, name))
            .fold(LayerSet::default(), |set, (i, _)| {
                set.with(i, true).unwrap_or(set)
            })
    }

    pub(crate) fn set_workspace(&mut self, controls: StudioPatch) {
        self.apply_workspace(&[ViewportOp::Studio { controls }]);
    }

    pub(crate) fn apply_workspace(&mut self, ops: &[ViewportOp]) {
        if let Err(e) = self.apply_viewport(ops, self.view_revision(), false) {
            self.last_error_banner = Some(e.to_string());
        }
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
                self.start_play().map(drop)
            };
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
        self.simple_tab = next.context.into();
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
        // The Collision layer's eye is `collision` above, never a hidden bit.
        if old.hidden_layers != next.hidden_layers || old.locked_layers != next.locked_layers {
            for (i, name) in (0..MAX_VIEW_LAYERS).zip(layer_names(&self.doc)) {
                if layer_index(&self.doc, name) != Some(i) {
                    continue;
                }
                if old.hidden_layers != next.hidden_layers && name != COLLISION_LAYER {
                    self.layer_visibility
                        .insert(name.to_owned(), !next.hidden_layers.contains(i));
                }
                if old.locked_layers != next.locked_layers {
                    self.layer_locked
                        .insert(name.to_owned(), next.locked_layers.contains(i));
                }
            }
        }
    }
}
