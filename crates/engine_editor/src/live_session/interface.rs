//! The display comes from a completed present on the exact map being lent.
//! No file names typed in dialogs, draft contents, agent endpoints or workspace roots.
use super::SharedMap;
use crate::ui::{StudioUiInteraction, WindowStatus};
use crate::{StudioModal, StudioState, StudioTheme, UiMode};
use engine_debug::studio_stats::Snapshot;
use engine_mcp::embed::HostActivity;
use serde_json::{Value, json};

pub(crate) struct Presented {
    pub(super) stats: Snapshot,
    origin: u64,
    window: WindowStatus,
    surface: Option<&'static str>,
    panels: Vec<&'static str>,
    compact: bool,
    bounds: Option<(i32, i32, u32, u32)>,
    modal: Option<&'static str>,
}

/// Only canonical project keys may enter the workspace wire format. Also reject
/// Windows roots when reading a project moved from a different OS.
fn key(path: &str) -> Option<&str> {
    (!path.is_empty()
        && !path.contains([':', '\\'])
        && path.split('/').all(|s| !matches!(s, "" | "." | "..")))
    .then_some(path)
}

fn modal(value: &StudioModal) -> &'static str {
    match value {
        StudioModal::StartScreen => "start",
        StudioModal::OpenScene { .. } => "open_scene",
        StudioModal::ImportLdtk { .. } => "import_ldtk",
        StudioModal::SaveSceneAs { .. } => "save_scene_as",
        StudioModal::NewScene { .. } => "new_scene",
        StudioModal::UnsavedChangesPrompt { .. } => "unsaved_changes",
        StudioModal::ControlsHelp => "controls_help",
    }
}

impl StudioState {
    pub fn publish_display(&mut self, snapshot: Snapshot, ui: &StudioUiInteraction) {
        self.presented = Some(Box::new(Presented {
            stats: snapshot,
            origin: self.undo.origin(),
            window: ui.window,
            surface: ui.drawn_surface,
            panels: ui.visible_panels.clone(),
            compact: ui.compact,
            bounds: ui.viewport_bounds(self),
            modal: ui
                .project_modal()
                .or_else(|| self.modal.as_ref().map(modal)),
        }));
    }

    pub(crate) fn current_stats(&self) -> Option<&Snapshot> {
        let display = self.presented.as_deref()?;
        (display.origin == self.undo.origin() && display.stats.playing == self.pie.is_some())
            .then_some(&display.stats)
    }
}

impl SharedMap<'_, '_> {
    pub(super) fn display(&self) -> Option<&Presented> {
        let display = self.studio.presented.as_deref()?;
        (display.origin == self.origin && self.studio.undo.origin() == self.origin)
            .then_some(display)
    }
}

impl Presented {
    pub(super) fn interface(&self, s: &StudioState, activity: &HostActivity) -> Value {
        let files = &s.files;
        let title = s.window_title();
        let camera = s.camera();
        let tab = files.open_tabs.get(files.active_tab);
        let tabs: Vec<_> = files
            .open_tabs
            .iter()
            .filter_map(|t| key(t.canonical_path()))
            .collect();
        let selected: Vec<_> = s
            .secondary_selection
            .iter()
            .map(|id| id.0.to_string())
            .collect();
        let project_path = s.project_relative(&s.scene_path);
        let diagnostics = s.view_status().ok().map(|v| v.diagnostics_mode);
        let gizmo_space = match s.gizmo_space {
            engine_scene::viewport::studio::GizmoSpace::Local => "local",
            engine_scene::viewport::studio::GizmoSpace::World => "world",
        };
        let pose_3d = s.rig_3d().pose();
        let selection = json!({
            "primary":s.selected_entity.map(|id| id.0.to_string()), "secondary":selected,
            "tool":s.active_tool.label().to_ascii_lowercase(), "gizmo_space":gizmo_space,
            "layer":s.active_layer,
            "tile_id":s.selected_tile_id,
            "prefab":(!s.selected_prefab_id.is_empty()).then_some(&s.selected_prefab_id),
            "cursor_tile":s.cursor_tile.to_array(),
        });
        // A tab switch or Play command can precede the next present. Tab keys and
        // command state are live. Keep the drawn surface with its panels and bounds.
        let workspace = json!({
            "layout":if s.ui_mode == UiMode::Simple {"simple"} else {"advanced"},
            "theme":if s.theme == StudioTheme::PatinaDark {"dark"} else {"light"},
            "compact":self.compact, "focus":s.focus_map_view, "surface":self.surface,
            "split":self.panels.contains(&"split_script"), "tabs":tabs,
            "active_tab":tab.and_then(|t|key(t.canonical_path())),
            "panels":self.panels, "modal":self.modal,
        });
        let mut viewport = json!({
            "bounds_px": self.bounds, "projection":camera.projection,
            "center_world":camera.center_world.to_array(),
            "scale":camera.effective_px_scale(), "zoom":camera.scale(), "diagnostics_mode":diagnostics,
            "view_3d":s.view_3d(), "view_3d_active":s.view_3d_active(),
            "pose_3d":{
                "position_m":pose_3d.position_m,
                "rotation_xyzw":pose_3d.rotation_xyzw,
                "focus_m":s.rig_3d().focus_m,
                "yaw_rad":s.rig_3d().yaw_rad,
                "pitch_rad":s.rig_3d().pitch_rad,
                "distance_m":s.rig_3d().distance_m,
            },
            "renderer_3d": s.renderer_3d(),
            "renderer_3d_status": s.renderer_3d_status().map(|st| st.wire()),
        });
        if s.playing_3d() {
            viewport["game_frame_refused"] = json!(
                s.game_frame_refused_3d
                    .as_ref()
                    .map(|refused| engine_mcp::embed::play_3d_reply(refused))
            );
        }
        let mut mcp = activity.wire();
        mcp["running"] = json!(true);
        mcp["transport"] = json!("stdio");
        mcp["shared_map"] = json!(project_path.as_deref().and_then(key));
        json!({
            "version":1,"frame_id":self.stats.frame_id.to_string(),
            "project":{"name":files.project_name,"scene":s.doc.name,
                "path":project_path.as_deref().and_then(key),"dirty":s.has_any_unsaved_changes()},
            "selection":selection, "workspace":workspace, "viewport":viewport,
            "play":{"playing":s.pie.is_some(), "tick":s.pie.as_ref().map(|pie|pie.world_tick.to_string()),
                "comment_paused":s.comment_paused(), "game_menu_open":s.game_menu_open(),
                // What the Comments dock shows and a pin of the paused moment would keep.
                "recording":s.play_recording_wire(), "pins_revision":s.pins_revision().to_string()},
            "window":{"title":title, "size_px":self.stats.resolution.window_px,
                "maximized":self.window.maximized, "minimized":self.window.minimized, "focused":self.window.focused},
            "mcp":mcp,
            // Counted before this read ([`SharedMap::viewport`]): the checklist Studio draws.
            "first_steps":s.first_steps.wire(),
        })
    }
}

#[test]
fn private_paths_never_become_project_keys() {
    assert_eq!(key("maps/a.json"), Some("maps/a.json"));
    for path in [
        "/root/map.json",
        "../other",
        "a/../b",
        "C:/game",
        r"\\server\local",
        "./draft",
        "",
    ] {
        assert_eq!(key(path), None);
    }
}

#[test]
fn presented_interface_publishes_3d_gizmo_space_view_3d_and_pose_3d() {
    use crate::{CommandAction, StudioTool};
    use engine_debug::studio_stats::{Adapter, Frames, Resolution};
    let mut s = StudioState::new_with_sample();
    let ui = StudioUiInteraction::new();
    s.execute_command_action(CommandAction::ToggleGizmoSpace);
    s.execute_command_action(CommandAction::SelectTool(StudioTool::Rotate));
    s.publish_display(
        Snapshot {
            version: 1,
            frame_id: 1,
            captured_unix_ms: 0,
            scene: s.doc.name.clone(),
            playing: false,
            adapter: Adapter {
                name: "Fixture".into(),
                driver: None,
                driver_info: None,
                backend: "Fixture".into(),
            },
            resolution: Resolution {
                window_px: [1280, 720],
                viewport_px: None,
            },
            frame: Frames::default(),
            cpu: Default::default(),
            gpu: Default::default(),
            memory: Default::default(),
            render: Default::default(),
            world: Default::default(),
            network: Default::default(),
        },
        &ui,
    );
    let presented = s.presented.as_ref().expect("published display");
    let activity = HostActivity {
        agents: Vec::new(),
        calls_served: 0,
        uptime_ms: 0,
    };
    let wire = presented.interface(&s, &activity);
    assert_eq!(wire["selection"]["tool"], "rotate");
    assert_eq!(wire["selection"]["gizmo_space"], "world");
    assert_eq!(wire["viewport"]["view_3d"], true);
    assert_eq!(wire["viewport"]["view_3d_active"], true);
    assert_eq!(
        wire["viewport"]["pose_3d"]["position_m"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    assert_eq!(
        wire["viewport"]["pose_3d"]["rotation_xyzw"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
    assert!(wire["viewport"]["pose_3d"]["distance_m"].as_f64().unwrap() > 0.0);
}

#[cfg(test)]
mod tests;
