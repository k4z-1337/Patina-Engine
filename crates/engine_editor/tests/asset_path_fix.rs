#![cfg(not(target_family = "wasm"))]
//! Studio's Problems list offers "Use / in asset paths" on a map asset path written with `\`,
//! and clicking it runs the shared `asset_paths.use_slash` command as one undo step.
use egui::accesskit::{Action, ActionRequest, NodeId, Role, TreeId, TreeUpdate};
use egui::{Context, Event, Key, Modifiers, Pos2, RawInput, Rect, TextureId, vec2};
use engine_editor::StudioState;
use engine_editor::state::{BottomTab, UiMode};
use engine_editor::ui::{StudioUiInteraction, draw_studio_ui};
use engine_scene::preview::ASSET_PATH_BACKSLASH;
use std::fs;

const MAP: &str = "scenes/meadowbrook.scene.json";
const FIX: &str = "Use / in asset paths";

struct Editor {
    ctx: Context,
    studio: StudioState,
    interaction: StudioUiInteraction,
}

impl Editor {
    fn frame(&mut self, mut events: Vec<Event>, modifiers: Modifiers) -> TreeUpdate {
        events.insert(0, Event::ModifiersChanged(modifiers));
        let input = RawInput {
            events,
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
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

    fn click(&mut self, label: &str) {
        let id = self
            .node(label, Role::Button)
            .unwrap_or_else(|| panic!("missing {label}"));
        self.frame(
            vec![Event::AccessKitActionRequest(ActionRequest {
                action: Action::Click,
                target_tree: TreeId::ROOT,
                target_node: id,
                data: None,
            })],
            Modifiers::NONE,
        );
        self.frame(vec![], Modifiers::NONE);
    }

    fn coded(&self) -> usize {
        self.studio
            .problems
            .iter()
            .filter(|p| p.code == Some(ASSET_PATH_BACKSLASH))
            .count()
    }
}

#[test]
fn the_problems_list_fixes_backslash_asset_paths_as_one_undo_step() {
    let project = tempfile::tempdir().unwrap();
    StudioState::new_with_sample()
        .bootstrap_and_open_sample_project(project.path())
        .unwrap();
    let map = project.path().join(MAP);
    let text = fs::read_to_string(&map).unwrap();
    assert_eq!(text.matches("\"behaviors/guide.pscript\"").count(), 1);
    fs::write(
        &map,
        text.replace(
            "\"behaviors/guide.pscript\"",
            "\"behaviors\\\\guide.pscript\"",
        ),
    )
    .unwrap();
    // A fresh Studio, as when the project is opened later.
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(project.path()).unwrap();
    studio.ui_mode = UiMode::Advanced;
    studio.bottom_tab = BottomTab::Problems;
    let ctx = Context::default();
    ctx.enable_accesskit();
    let mut ui = Editor {
        ctx,
        studio,
        interaction: StudioUiInteraction::new(),
    };
    assert_eq!(ui.coded(), 1);

    ui.click(FIX);
    assert_eq!(ui.coded(), 0, "the click fixed the path");
    assert_eq!(ui.studio.undo.history_labels(), [FIX]);
    assert!(ui.node(FIX, Role::Button).is_none(), "nothing left to fix");

    ui.frame(
        [true, false]
            .map(|pressed| Event::Key {
                key: Key::Z,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers: Modifiers::COMMAND,
            })
            .into(),
        Modifiers::COMMAND,
    );
    ui.frame(vec![], Modifiers::NONE);
    assert_eq!(ui.coded(), 1, "one undo restores the path");
    assert!(ui.node(FIX, Role::Button).is_some());
}
