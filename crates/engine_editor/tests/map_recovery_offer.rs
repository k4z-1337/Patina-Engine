#![cfg(not(target_family = "wasm"))]
//! Native Studio offers the open map's crash-recovery copy only while recovering it would be
//! accepted: the status note and the File menu's Recover Crash Autosave, through real frames.
use egui::accesskit::{Action, ActionRequest, NodeId, Role, TreeId, TreeUpdate};
use egui::{Context, Event, Pos2, RawInput, Rect, TextureId, vec2};
use engine_editor::StudioState;
use engine_editor::ui::{StudioUiInteraction, draw_studio_ui};
use engine_scene::SceneDocument;
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

const NOTE: &str = "Recovery copy available";
const RECOVER: &str = "Recover Crash Autosave";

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
            "patina-recovery-offer-{case}-{}-{nonce}",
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
        ui.frame(vec![]);
        ui
    }

    fn frame(&mut self, events: Vec<Event>) -> TreeUpdate {
        self.painted(events).0
    }

    /// One frame: its accessibility tree and every piece of text it painted.
    fn painted(&mut self, events: Vec<Event>) -> (TreeUpdate, Vec<String>) {
        let input = RawInput {
            events,
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1440., 900.))),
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
        let mut texts = Vec::new();
        let mut shapes: Vec<egui::Shape> = output.shapes.into_iter().map(|c| c.shape).collect();
        while let Some(shape) = shapes.pop() {
            match shape {
                egui::Shape::Text(text) => texts.push(text.galley.text().to_owned()),
                egui::Shape::Vec(more) => shapes.extend(more),
                _ => {}
            }
        }
        (output.platform_output.accesskit_update.unwrap(), texts)
    }

    /// The node labelled `label` with `role`, and whether it is disabled.
    fn node(&mut self, label: &str, role: Role) -> Option<(NodeId, bool)> {
        self.frame(vec![]).nodes.iter().find_map(|(id, n)| {
            (n.role() == role && n.label() == Some(label)).then(|| (*id, n.is_disabled()))
        })
    }

    fn click(&mut self, id: NodeId) {
        self.frame(vec![Event::AccessKitActionRequest(ActionRequest {
            action: Action::Click,
            target_tree: TreeId::ROOT,
            target_node: id,
            data: None,
        })]);
        self.frame(vec![]);
    }

    /// The File menu's Recover Crash Autosave, with the menu left open, and whether it is
    /// disabled.
    fn recover_entry(&mut self) -> Option<(NodeId, bool)> {
        let (file, _) = self.node("File", Role::Button).expect("the File menu");
        self.click(file);
        self.node(RECOVER, Role::Button)
    }

    fn close_menu(&mut self) {
        self.frame(vec![Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Default::default(),
        }]);
        self.frame(vec![]);
    }

    /// The File menu's entry, looked at with the menu opened and closed again.
    fn look(&mut self) -> Option<(NodeId, bool)> {
        let entry = self.recover_entry();
        self.close_menu();
        entry
    }

    /// Whether the status bar's note is painted.
    fn note(&mut self) -> bool {
        self.painted(vec![]).1.iter().any(|t| t == NOTE)
    }
}

impl Drop for Editor {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.project);
    }
}

/// A good copy: the note shows and the File menu's entry recovers it. A copy recovery would
/// refuse (not a scene, a folder): no note, and the entry is shown disabled, so clicking it does
/// nothing, and the copy stays byte for byte. No copy: neither.
#[test]
fn studio_offers_a_map_recovery_copy_only_while_it_would_recover() {
    let mut ui = Editor::new("frames");
    let copy = engine_scene::document::autosave_path_for(&ui.studio.scene_path);
    assert!(!ui.note(), "no copy: no note");
    assert_eq!(ui.look(), None, "no copy: no entry");

    let mut recovered = ui.studio.doc.clone();
    recovered.name = "Recovered map".into();
    recovered.write_autosave(&ui.studio.scene_path).unwrap();
    assert!(ui.note(), "a good copy: the note");
    let (_, disabled) = ui.look().expect("a good copy: the entry");
    assert!(!disabled, "a good copy is offered");

    for what in ["not a scene", "a folder"] {
        let _ = fs::remove_file(&copy);
        if what == "a folder" {
            fs::create_dir(&copy).unwrap();
        } else {
            fs::write(&copy, b"broken JSON").unwrap();
        }
        let doc = ui.studio.doc.clone();
        assert!(!ui.note(), "{what}: no note");
        let (_, disabled) = ui
            .look()
            .unwrap_or_else(|| panic!("{what}: the entry, with why"));
        assert!(disabled, "{what}: not offered");
        let (entry, _) = ui.recover_entry().unwrap();
        ui.click(entry);
        ui.close_menu();
        assert_eq!(ui.studio.doc, doc, "{what}: clicking it does nothing");
        assert!(ui.studio.modal.is_none() && ui.studio.last_error_banner.is_none());
        if what == "not a scene" {
            assert_eq!(
                fs::read(&copy).unwrap(),
                b"broken JSON",
                "{what}: the copy stays"
            );
        } else {
            assert!(
                fs::symlink_metadata(&copy).unwrap().is_dir(),
                "{what}: stays"
            );
            fs::remove_dir(&copy).unwrap();
        }
    }

    recovered.write_autosave(&ui.studio.scene_path).unwrap();
    let (entry, disabled) = ui.recover_entry().expect("good again: the entry");
    assert!(!disabled, "good again: offered");
    ui.click(entry);
    assert_eq!(ui.studio.doc, recovered, "the entry recovers it");
    assert_eq!(SceneDocument::load_from_path(&copy).unwrap(), recovered);
}
