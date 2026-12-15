#![cfg(not(target_family = "wasm"))]
//! Exercise document-local close decisions with native Studio's egui inputs at compact size.
use egui::accesskit::{Action, ActionRequest, NodeId, Role, TreeId, TreeUpdate};
use egui::{Context, Event, Key, Modifiers, Pos2, RawInput, Rect, TextureId, vec2};
use engine_editor::StudioState;
use engine_editor::ui::{StudioUiInteraction, draw_studio_ui};
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

const MAP: &str = "scenes/meadowbrook.scene.json";
const GUIDE: &str = "behaviors/guide.pscript";
const GREETING: &str = "Document-local save confirmation.";

struct Editor {
    ctx: Context,
    studio: StudioState,
    interaction: StudioUiInteraction,
    project: PathBuf,
}

impl Editor {
    fn new(case: &str) -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let project = std::env::temp_dir().join(format!(
            "patina-document-{case}-{}-{nonce}",
            std::process::id()
        ));
        let mut studio = StudioState::new_with_sample();
        studio.bootstrap_and_open_sample_project(&project).unwrap();
        let ctx = Context::default();
        ctx.enable_accesskit();
        let mut ui = Self {
            ctx,
            studio,
            project,
            interaction: StudioUiInteraction::new(),
        };
        ui.frame(vec![], Modifiers::NONE);
        ui
    }

    fn frame(&mut self, mut events: Vec<Event>, modifiers: Modifiers) -> TreeUpdate {
        events.insert(0, Event::ModifiersChanged(modifiers));
        let input = RawInput {
            events,
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1024., 640.))),
            ..Default::default()
        };
        let mut output = self.ctx.run_ui(input, |root| {
            draw_studio_ui(
                root,
                &mut self.studio,
                &mut self.interaction,
                TextureId::User(1),
                TextureId::User(2),
                1. / 60.,
            );
        });
        output.textures_delta.clear();
        output.platform_output.accesskit_update.unwrap()
    }

    fn node(&mut self, prefix: &str, role: Role) -> Option<NodeId> {
        self.frame(vec![], Modifiers::NONE)
            .nodes
            .iter()
            .find_map(|(id, n)| {
                (n.role() == role && n.label().is_some_and(|s| s.starts_with(prefix)))
                    .then_some(*id)
            })
    }

    fn act(&mut self, label: &str, role: Role, action: Action) {
        let id = self
            .node(label, role)
            .unwrap_or_else(|| panic!("missing {label}"));
        self.frame(
            vec![Event::AccessKitActionRequest(ActionRequest {
                action,
                target_tree: TreeId::ROOT,
                target_node: id,
                data: None,
            })],
            Modifiers::NONE,
        );
        self.frame(vec![], Modifiers::NONE);
    }

    fn key(&mut self, key: Key, modifiers: Modifiers) {
        let events = [true, false].map(|pressed| Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers,
        });
        self.frame(events.into(), modifiers);
        self.frame(vec![], Modifiers::NONE);
    }

    fn command(&mut self, key: Key, shift: bool) {
        self.key(
            key,
            Modifiers {
                ctrl: true,
                command: true,
                shift,
                ..Modifiers::NONE
            },
        );
    }

    fn edit_both(&mut self) {
        self.act("Map viewport", Role::Canvas, Action::Focus);
        self.key(Key::ArrowRight, Modifiers::NONE);
        self.key(Key::Enter, Modifiers::NONE);
        assert!(self.studio.is_project_path_dirty(MAP));
        self.command(Key::E, true);
        self.key(Key::ArrowDown, Modifiers::NONE);
        self.key(Key::ArrowDown, Modifiers::NONE);
        self.key(Key::Enter, Modifiers::NONE);
        self.act("Dialogue line text", Role::TextInput, Action::Focus);
        self.command(Key::A, false);
        self.frame(vec![Event::Paste(GREETING.into())], Modifiers::NONE);
        assert!(self.studio.is_project_path_dirty(GUIDE));
    }

    fn file(&self, path: &str) -> String {
        fs::read_to_string(self.project.join(path)).unwrap()
    }
}
impl Drop for Editor {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.project);
    }
}

#[test]
fn ctrl_s_on_guide_saves_only_guide_and_leaves_map_dirty() {
    let mut ui = Editor::new("script-command-save");
    let original_map = ui.file(MAP);
    ui.edit_both();
    assert_eq!(
        ui.studio.files.open_tabs[ui.studio.files.active_tab].canonical_path(),
        GUIDE
    );
    ui.command(Key::S, false);
    let guide_written = ui.file(GUIDE).contains(GREETING);
    let guide_dirty = ui.studio.is_project_path_dirty(GUIDE);
    let map_written = ui.file(MAP) != original_map;
    let map_dirty = ui.studio.is_project_path_dirty(MAP);
    assert_eq!(
        (guide_written, guide_dirty, map_written, map_dirty),
        (true, false, false, true),
        "expected only Guide to become persisted and clean"
    );
}

#[test]
fn map_save_is_local_and_save_all_commits_remaining_drafts() {
    let mut ui = Editor::new("map-save-all");
    let original_map = ui.file(MAP);
    let original_guide = ui.file(GUIDE);
    ui.edit_both();
    ui.act("meadowbrook.scene.json (scenes/", Role::Tab, Action::Click);
    ui.command(Key::S, false);
    assert!(ui.file(MAP) != original_map);
    assert_eq!(ui.file(GUIDE), original_guide);
    assert!(ui.studio.is_project_path_dirty(GUIDE));
    assert!(!ui.studio.is_project_path_dirty(MAP));
    assert!(
        !ui.studio.request_close_window(),
        "script-only edits need a window close prompt"
    );
    ui.studio.modal = None;
    ui.key(
        Key::S,
        Modifiers {
            ctrl: true,
            command: true,
            alt: true,
            ..Modifiers::NONE
        },
    );
    assert!(ui.file(GUIDE).contains(GREETING));
    assert!(!ui.studio.has_any_unsaved_changes());
}

#[test]
fn confirmed_open_discards_drafts_only_after_the_new_scene_is_readable() {
    let mut ui = Editor::new("reopen-discard");
    let prior_guide = ui.file(GUIDE);
    ui.edit_both();
    let missing = ui.project.join("scenes/missing.scene.json");
    ui.studio
        .request_open_scene(missing.to_string_lossy().as_ref())
        .unwrap();
    ui.frame(vec![], Modifiers::NONE);
    ui.act("Discard Unsaved Changes", Role::Button, Action::Click);
    assert!(ui.studio.is_project_path_dirty(GUIDE));
    assert!(ui.studio.is_project_path_dirty(MAP));
    assert!(ui.studio.last_error_banner.is_some());
    ui.studio.cancel_modal();
    ui.studio
        .request_open_scene(ui.project.join(MAP).to_string_lossy().as_ref())
        .unwrap();
    ui.frame(vec![], Modifiers::NONE);
    ui.act("Discard Unsaved Changes", Role::Button, Action::Click);
    assert!(!ui.studio.has_any_unsaved_changes());
    assert_eq!(
        ui.studio.scripts.drafts.documents[GUIDE].source,
        prior_guide
    );
}

#[test]
fn save_all_preserves_externally_edited_clean_siblings() {
    for active in [GUIDE, MAP] {
        let mut ui = Editor::new(if active == GUIDE {
            "clean-guide"
        } else {
            "clean-map"
        });
        ui.edit_both();
        if active == MAP {
            ui.act("meadowbrook.scene.json (scenes/", Role::Tab, Action::Click);
        }
        ui.command(Key::S, false);
        assert!(!ui.studio.is_project_path_dirty(active));
        let external = if active == GUIDE {
            format!("{}\n# Revised elsewhere\n", ui.file(GUIDE))
        } else {
            let mut scene: serde_json::Value = serde_json::from_str(&ui.file(MAP)).unwrap();
            scene["name"] = "Revised elsewhere".into();
            serde_json::to_string_pretty(&scene).unwrap()
        };
        fs::write(ui.project.join(active), &external).unwrap();
        ui.key(
            Key::S,
            Modifiers {
                ctrl: true,
                command: true,
                alt: true,
                ..Modifiers::NONE
            },
        );
        assert_eq!(
            ui.file(active),
            external,
            "Save All overwrote a clean {active}"
        );
        assert!(!ui.studio.has_any_unsaved_changes());
    }
}

#[test]
fn failed_named_save_keeps_tab_modal_and_draft_for_retry() {
    let mut ui = Editor::new("save-retry");
    ui.edit_both();
    let path = ui.project.join(GUIDE);
    let saved = path.with_extension("original");
    fs::rename(&path, &saved).unwrap();
    fs::create_dir(&path).unwrap();
    ui.act("Close tab guide.pscript", Role::Button, Action::Click);
    ui.act("Save & Close", Role::Button, Action::Click);
    assert!(ui.studio.files.pending_close_dirty_tab.is_some());
    assert!(
        ui.studio
            .last_error_banner
            .as_deref()
            .is_some_and(|s| s.contains("guide.pscript"))
    );
    assert!(ui.studio.is_project_path_dirty(GUIDE));
    fs::remove_dir(&path).unwrap();
    fs::rename(&saved, &path).unwrap();
    ui.act("Save & Close", Role::Button, Action::Click);
    assert!(ui.file(GUIDE).contains(GREETING));
    assert!(ui.studio.is_project_path_dirty(MAP));
}

#[test]
fn discard_restores_an_empty_saved_script_without_saving_the_map() {
    let mut ui = Editor::new("empty-guide");
    ui.command(Key::E, true);
    ui.key(Key::ArrowDown, Modifiers::NONE);
    ui.key(Key::ArrowDown, Modifiers::NONE);
    ui.key(Key::Enter, Modifiers::NONE);
    ui.act("Text code view", Role::Tab, Action::Click);
    ui.act(
        "Patina Script source editor",
        Role::MultilineTextInput,
        Action::Focus,
    );
    ui.command(Key::A, false);
    ui.key(Key::Backspace, Modifiers::NONE);
    ui.command(Key::S, false);
    assert_eq!(ui.file(GUIDE), "");
    ui.frame(
        vec![Event::Paste("object Unfinished".into())],
        Modifiers::NONE,
    );
    assert!(ui.studio.is_project_path_dirty(GUIDE));
    ui.act("Close tab guide.pscript", Role::Button, Action::Click);
    ui.act("Discard Changes", Role::Button, Action::Click);
    assert_eq!(ui.studio.scripts.drafts.documents[GUIDE].source, "");
    assert_eq!(ui.file(GUIDE), "");
    assert!(!ui.studio.is_project_path_dirty(GUIDE));
}

#[test]
fn script_save_and_close_does_not_commit_sibling_map_edits() {
    let mut ui = Editor::new("script-save");
    let original_map = ui.file(MAP);
    ui.edit_both();
    ui.act("meadowbrook.scene.json (scenes/", Role::Tab, Action::Click);
    ui.act("Close tab guide.pscript", Role::Button, Action::Click);
    ui.act("Save & Close", Role::Button, Action::Click);
    assert!(ui.file(GUIDE).contains(GREETING));
    assert!(
        ui.file(MAP) == original_map,
        "Save & Close on guide.pscript persisted the unrelated map edit"
    );
    assert!(
        ui.studio.is_project_path_dirty(MAP),
        "the unrelated map edit lost its dirty indicator"
    );
}

#[test]
fn primary_map_is_pinned_or_discard_really_reverts_only_its_edits() {
    let mut ui = Editor::new("map-discard");
    let original_map = ui.file(MAP);
    ui.edit_both();
    if ui
        .node("Close tab meadowbrook.scene.json", Role::Button)
        .is_none()
    {
        assert!(
            ui.node("meadowbrook.scene.json (scenes/", Role::Tab)
                .is_some()
        );
        assert!(ui.studio.is_project_path_dirty(MAP));
        return;
    }
    ui.act(
        "Close tab meadowbrook.scene.json",
        Role::Button,
        Action::Click,
    );
    ui.act("Discard Changes", Role::Button, Action::Click);
    assert!(
        !ui.studio.is_project_path_dirty(MAP),
        "the map is still dirty after Discard Changes"
    );
    assert!(
        ui.studio.is_project_path_dirty(GUIDE),
        "discarding the map lost the other script draft"
    );
    ui.command(Key::S, false);
    assert!(
        ui.file(MAP) == original_map,
        "Ctrl+S resurrected a discarded map edit"
    );
    assert!(ui.file(GUIDE).contains(GREETING));
}
