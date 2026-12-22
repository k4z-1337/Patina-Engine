#![forbid(unsafe_code)]
//! **Patina Studio** (`engine_editor`) — cross-platform desktop level, prefab, and scene editor
//! built on the Patina Engine E1 SDK (`engine_scene`).
//!
//! Runtime game binaries NEVER depend on this crate (`EDITOR_DESIGN.md` Sec 4).

mod prefab_editor;
pub use engine_scene::project_files;
pub mod sample;
pub mod script_workspace;
mod selection;
pub use selection::TileStamp;
#[cfg(all(test, not(target_family = "wasm")))]
mod draft_recovery;
// Uses the native-only sprite importer, like the viewport renderer.
#[cfg(not(target_family = "wasm"))]
pub(crate) use engine_sprite::project_checks as import_checks;
pub mod state;
mod triggers;

#[cfg(not(target_family = "wasm"))]
pub mod animator_drafts;
#[cfg(not(target_family = "wasm"))]
mod comments;
#[cfg(not(target_family = "wasm"))]
mod crash_inspector;
#[cfg(not(target_family = "wasm"))]
pub mod files_ui;
#[cfg(not(target_family = "wasm"))]
pub mod gizmo3d_ui;
#[cfg(not(target_family = "wasm"))]
pub mod glb_inspector;
#[cfg(not(target_family = "wasm"))]
pub mod journey;
#[cfg(not(target_family = "wasm"))]
mod lighting_gizmos;
#[cfg(not(target_family = "wasm"))]
pub mod live_session;
#[cfg(not(target_family = "wasm"))]
mod media_editor;
#[cfg(not(target_family = "wasm"))]
pub mod observation;
#[cfg(not(target_family = "wasm"))]
mod physics_gizmos;
#[cfg(not(target_family = "wasm"))]
mod pin_changes;
#[cfg(not(target_family = "wasm"))]
mod play_3d_ui;
#[cfg(not(target_family = "wasm"))]
mod play_pins;
#[cfg(not(target_family = "wasm"))]
pub mod project_upgrade;
#[cfg(not(target_family = "wasm"))]
pub mod renderer3d_gpu;
#[cfg(not(target_family = "wasm"))]
pub mod renderer3d_ui;
#[cfg(not(target_family = "wasm"))]
pub mod replay;
#[cfg(not(target_family = "wasm"))]
mod rig_gizmos;
#[cfg(not(target_family = "wasm"))]
pub mod runner;
#[cfg(not(target_family = "wasm"))]
pub mod script_ui;
#[cfg(not(target_family = "wasm"))]
mod spline_gizmos;
#[cfg(not(target_family = "wasm"))]
mod sprite_author;
#[cfg(not(target_family = "wasm"))]
mod sprite_import;
#[cfg(not(target_family = "wasm"))]
mod studio_icon;
#[cfg(not(target_family = "wasm"))]
pub mod theme;
#[cfg(not(target_family = "wasm"))]
pub mod ui;
#[cfg(not(target_family = "wasm"))]
pub mod viewport_gpu;

pub use project_files::{
    LeftRailMode, MAX_PREFAB_SCAN_BYTES, MAX_PROJECT_MANIFEST_BYTES, MAX_PROJECT_SCAN_DEPTH,
    OpenTabKind, ProjectExplorerState, ProjectFileEntry, ProjectItemKind, ProjectScanNote,
    VisibleTreeRow,
};

pub use engine_scene::viewport::studio::GizmoSpace;
pub use sample::{
    PlayerSpawn, STUDIO_TILE_PALETTE, SampleNpc, SampleProp, TilePaletteEntry,
    build_meadowbrook_sample_scene, register_studio_sample_pack,
};
pub use script_workspace::{
    BehaviorTemplateKind, ScriptDocument, ScriptLeftTab, ScriptViewMode, ScriptWorkspaceState,
    SetEntityBehaviorCommand, WorkspaceSurface,
};
pub use state::{
    BehaviorCard, BottomTab, CameraRig3d, CommandAction, EDITABLE_LIBRARY_COPY, EditorPlugin,
    GridProjection, PendingDestructiveAction, RecentProjectEntry, SimpleTab, StudioModal,
    StudioState, StudioTheme, StudioTool, UiMode, ViewportCamera,
};

#[cfg(all(test, not(target_family = "wasm")))]
mod script_host_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{IVec2, Vec2};
    use serde_json::json;

    /// The checklist counts a history before Studio drops it, such as a save made from a tab's
    /// close prompt, and counts edits made to a map in a background tab.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn first_steps_count_a_prompt_save_before_its_map_is_replaced_and_a_parked_maps_edits() {
        use engine_scene::command_bus::SceneEdit;
        use engine_scene::first_steps::Step;
        let project = tempfile::tempdir().unwrap();
        let mut seed = StudioState::new_with_sample();
        seed.bootstrap_and_open_sample_project(project.path())
            .unwrap();
        drop(seed);
        let scenes = project.path().join("scenes");
        std::fs::copy(
            scenes.join("meadowbrook.scene.json"),
            scenes.join("other.scene.json"),
        )
        .unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(project.path()).unwrap();
        assert!(studio.first_steps().done(Step::Open), "opening a project");
        assert_eq!(studio.first_steps().completed(), 1);

        // A background tab's edits count: Main is parked while Other is open.
        studio.open_project_file("scenes/other.scene.json");
        assert!(studio.scene_path.ends_with("other.scene.json"));
        let main = studio
            .parked_maps
            .get_mut("scenes/meadowbrook.scene.json")
            .expect("Main stays open in a background tab");
        let ground = main.doc.layer("Ground").unwrap();
        let tile = (1..64)
            .find(|&t| (0..5).all(|x| ground.get_tile(IVec2::new(x, 9)) != t))
            .unwrap();
        let edits: Vec<_> = (0..5)
            .map(|x| SceneEdit::Paint {
                layer: "Ground".into(),
                cell: [x, 9],
                tile,
            })
            .collect();
        SceneEdit::execute_all(
            &edits,
            "Paint parked",
            &mut main.undo,
            &mut main.doc,
            &studio.registry,
            &studio.prefabs,
            None,
        )
        .unwrap();
        assert!(studio.first_steps().done(Step::Paint));

        // Save from a dirty tab's close prompt, which then drops that map's history in the
        // same call: nothing reads in between.
        studio.selected_tile_id = tile;
        studio.paint_tile_at(IVec2::new(0, 10), None).unwrap();
        assert!(studio.undo.is_dirty());
        assert!(!studio.first_steps.done(Step::Save));
        let other = studio
            .files
            .open_tabs
            .iter()
            .position(|t| t.canonical_path() == "scenes/other.scene.json")
            .unwrap();
        studio.request_close_tab(other);
        assert_eq!(studio.files.pending_close_dirty_tab, Some(other));
        studio.confirm_save_and_close_tab(other).unwrap();
        assert!(studio.scene_path.ends_with("meadowbrook.scene.json"));
        assert!(studio.first_steps().done(Step::Save));
    }

    #[test]
    fn e1_studio_complete_creator_flow_paint_place_move_inspect_undo_redo_save_cancel_and_pie() {
        use engine_scene::first_steps::Step;
        let mut studio = StudioState::new_with_sample();
        assert_eq!(studio.first_steps().completed(), 0, "nothing is opened yet");
        studio.open_sample_scene();
        assert!(studio.first_steps().done(Step::Open));
        assert!(!studio.undo.is_dirty());

        // 1. Paint 5 tiles in a single mouse stroke -> coalesced into ONE UndoStack entry!
        let stroke = studio.allocate_interaction_group();
        studio.selected_tile_id = 7; // Timber Floor
        for x in -2..=2 {
            studio
                .paint_tile_at(IVec2::new(x, 2), Some(stroke))
                .unwrap();
        }
        assert_eq!(studio.first_steps().tiles_painted(), 5);
        assert!(studio.first_steps().done(Step::Paint));
        assert_eq!(studio.undo.undo_len(), 1);
        assert!(studio.undo.is_dirty());

        // 2. Place a sample NPC ("npc.villager") & drag-move it across 3 mouse frames -> coalesced move!
        let npc_id = studio
            .place_prefab_at("npc.villager", Vec2::new(-192.0, 64.0))
            .unwrap();
        assert_eq!(studio.selected_entity, Some(npc_id));
        let undo_after_place = studio.undo.undo_len();

        let move_grp = studio.allocate_interaction_group();
        for x in [-128.0, -64.0, 0.0] {
            studio
                .move_entity_to(npc_id, Vec2::new(x, 64.0), Some(move_grp))
                .unwrap();
        }
        assert_eq!(studio.undo.undo_len(), undo_after_place + 1);
        assert_eq!(
            studio
                .doc
                .get_effective_property(
                    npc_id,
                    "engine.transform",
                    "xy",
                    &studio.registry,
                    &studio.prefabs
                )
                .unwrap(),
            Some(json!([0.0, 64.0]))
        );

        // 3. Edit NPC Name and Walk Speed in the Inspector!
        studio
            .set_entity_property(npc_id, "sample.npc", "display_name", json!("Bram"), None)
            .unwrap();
        studio
            .set_entity_property(npc_id, "sample.npc", "walk_speed", json!(5.25), None)
            .unwrap();

        // 4. Attempt an INVALID edit (negative walk_speed violates FieldSpec min: 0.0) -> rejected cleanly with visible banner!
        let snap_before_invalid = studio.doc.clone();
        let bad = studio.set_entity_property(npc_id, "sample.npc", "walk_speed", json!(-2.0), None);
        assert!(bad.is_err());
        assert!(studio.last_error_banner.is_some());
        assert_eq!(studio.doc, snap_before_invalid);

        // 5. Undo & Redo!
        studio.undo().unwrap();
        assert_eq!(
            studio
                .doc
                .get_effective_property(
                    npc_id,
                    "sample.npc",
                    "walk_speed",
                    &studio.registry,
                    &studio.prefabs
                )
                .unwrap(),
            Some(json!(2.0))
        );
        studio.redo().unwrap();
        assert_eq!(
            studio
                .doc
                .get_effective_property(
                    npc_id,
                    "sample.npc",
                    "walk_speed",
                    &studio.registry,
                    &studio.prefabs
                )
                .unwrap(),
            Some(json!(5.25))
        );

        // 6. Visible Scene Validation: setting walk_speed = 0.0 while patrol_mode = "ping_pong" raises a Warning!
        assert!(studio.problems.is_empty());
        studio
            .set_entity_property(npc_id, "sample.npc", "walk_speed", json!(0.0), None)
            .unwrap();
        assert!(
            studio
                .problems
                .iter()
                .any(|p| p.entity == Some(npc_id) && p.message.contains("Walk Speed is 0.0"))
        );
        // Restore walk_speed = 4.5 -> 0 problems!
        studio
            .set_entity_property(npc_id, "sample.npc", "walk_speed", json!(4.5), None)
            .unwrap();
        assert!(studio.problems.is_empty());

        // 7. Cancel-safe modals: opening StartScreen / OpenScene / NewScene and cancelling preserves authoring doc & dirty state!
        let doc_before_cancel = studio.doc.clone();
        let undo_count_before_cancel = studio.undo.undo_len();
        studio.open_modal(StudioModal::NewScene {
            space: engine_scene::document::Space::TwoD,
            name: "Wipe Attempt".to_owned(),
            tile_size: 32,
            refused: None,
        });
        studio.cancel_modal();
        assert!(studio.modal.is_none());
        assert_eq!(studio.doc, doc_before_cancel);
        assert_eq!(studio.undo.undo_len(), undo_count_before_cancel);
        assert!(studio.undo.is_dirty());

        // 8. Save to disk & Reopen in a fresh StudioState!
        #[cfg(not(target_family = "wasm"))]
        {
            let tmp_dir = std::env::temp_dir().join("patina_studio_t19_test");
            let scene_file = tmp_dir.join("e1_roundtrip.scene.json");
            studio.save_scene_to(&scene_file).unwrap();
            assert!(!studio.undo.is_dirty());
            assert!(studio.first_steps().done(Step::Save));

            let mut reopened = StudioState::new_with_sample();
            reopened.open_scene_from(&scene_file).unwrap();
            assert_eq!(reopened.doc, studio.doc);
            let _ = std::fs::remove_dir_all(&tmp_dir);
        }

        // 9. Play-In-Editor (F5 -> walk & patrol -> attempt authoring edit -> Esc Stop): authoring doc 100% isolated!
        let authoring_snapshot = studio.doc.clone();
        let _fork_us = studio.start_play().unwrap();
        assert!(studio.pie.is_some());

        // Step live simulation for 0.5 seconds walking right (+X): player & patrolling NPCs move in preview world!
        for _ in 0..30 {
            studio.step_play(1.0 / 60.0, Vec2::new(1.0, 0.0));
        }

        // Attempting to paint tiles while Play mode is active sets `discarded_edit_notice` and leaves `doc` untouched!
        let paint_during_play = studio.paint_tile_at(IVec2::new(0, 0), None);
        assert!(paint_during_play.is_err());
        assert!(
            studio
                .pie
                .as_ref()
                .and_then(|p| p.discarded_edit_notice.as_ref())
                .is_some()
        );
        assert_eq!(studio.doc, authoring_snapshot);

        studio.stop_play();
        assert!(studio.pie.is_none());
        assert_eq!(studio.doc, authoring_snapshot);
        // Step 8 saves only off wasm, so only there are all 7 E1 steps done.
        #[cfg(not(target_family = "wasm"))]
        assert_eq!(studio.first_steps().completed(), 7);
        #[cfg(target_family = "wasm")]
        {
            assert!(!studio.first_steps().done(Step::Save));
            assert_eq!(studio.first_steps().completed(), 6);
        }
    }

    #[test]
    fn dirty_scene_save_discard_cancel_and_save_failure_preserves_work() {
        let mut studio = StudioState::new_with_sample();
        // Default UI mode on fresh launch must be Simple (`EDITOR_DESIGN.md` / `#195`)!
        assert_eq!(studio.ui_mode, UiMode::Simple);
        studio.selected_tile_id = 7; // Timber Floor (differs from Cobble Path 3 at (0, 0))
        studio.paint_tile_at(IVec2::new(0, 0), None).unwrap();
        let edited_doc = studio.doc.clone();
        let saved_sel = studio.selected_entity;
        studio.set_camera_center(Vec2::new(192.0, -64.0)).unwrap();
        let saved_cam = studio.camera_center();
        assert!(studio.undo.is_dirty());

        // 1. Requesting Open Sample on a dirty map does NOT replace immediately — opens Save/Discard/Cancel!
        studio.request_open_sample();
        assert_eq!(
            studio.modal,
            Some(StudioModal::UnsavedChangesPrompt {
                pending: PendingDestructiveAction::OpenSample,
            })
        );
        assert_eq!(studio.doc, edited_doc);

        // 2. Cancel preserves document, selection, camera, and undo history!
        studio.cancel_modal();
        assert!(studio.modal.is_none());
        assert_eq!(studio.doc, edited_doc);
        assert_eq!(studio.selected_entity, saved_sel);
        assert_eq!(studio.camera_center(), saved_cam);
        assert_eq!(studio.undo.undo_len(), 1);

        // 3. Simulate a SAVE FAILURE (pointing scene_path at an existing directory so fs::write fails!):
        //    Document and undo history MUST stay intact for retry!
        #[cfg(not(target_family = "wasm"))]
        {
            let tmp_dir = std::env::temp_dir().join("patina_studio_save_fail_dir");
            let _ = std::fs::create_dir_all(&tmp_dir);
            studio.scene_path = tmp_dir.clone(); // directory, not a writable file!
            studio.request_new_scene("Replacement Scene", 32);
            let fail_res = studio.confirm_save_and_continue();
            assert!(fail_res.is_err());
            assert!(studio.last_error_banner.is_some());
            assert_eq!(studio.doc, edited_doc);
            assert_eq!(studio.undo.undo_len(), 1);
            assert!(studio.undo.is_dirty());

            // 4. Point scene_path to a valid file -> Save & Continue succeeds and replaces cleanly!
            let valid_file = tmp_dir.join("saved_before_new.scene.json");
            studio.scene_path = valid_file.clone();
            studio.confirm_save_and_continue().unwrap();
            assert_eq!(studio.doc.name, "Replacement Scene");
            assert!(valid_file.exists());
            let saved_on_disk = engine_scene::SceneDocument::load_from_path(&valid_file).unwrap();
            assert_eq!(saved_on_disk, edited_doc);

            // 5. Dirty again -> Discard Unsaved Changes replaces cleanly when explicitly chosen!
            studio.paint_tile_at(IVec2::new(1, 1), None).unwrap();
            assert!(studio.undo.is_dirty());
            studio.request_open_sample();
            studio.confirm_discard_and_continue().unwrap();
            assert_eq!(studio.doc.name, "Meadowbrook Sample");
            assert!(!studio.undo.is_dirty());

            // 6. Save As failure keeps SaveSceneAs modal open and surfaces error banner (`#195`)!
            studio.open_modal(StudioModal::SaveSceneAs {
                input_path: tmp_dir.display().to_string(),
            });
            assert!(studio.save_scene_to(&tmp_dir).is_err());
            assert!(matches!(
                studio.modal,
                Some(StudioModal::SaveSceneAs { .. })
            ));
            assert!(studio.last_error_banner.is_some());
            studio.cancel_modal();

            let _ = std::fs::remove_dir_all(&tmp_dir);
        }
    }

    #[cfg(not(target_family = "wasm"))]
    mod autosave_recovery {
        use super::*;
        use engine_scene::SceneDocument;
        use std::{fs, path::PathBuf};

        struct Case {
            studio: StudioState,
            scene: PathBuf,
            sidecar: PathBuf,
            original: SceneDocument,
            working: SceneDocument,
            recovered: SceneDocument,
        }

        impl Case {
            fn new(label: &str) -> Self {
                let dir = std::env::temp_dir()
                    .join(format!("patina-recovery-{}-{label}", std::process::id()));
                fs::create_dir(&dir).unwrap();
                let scene = dir.join("village.scene.json");
                let mut studio = StudioState::new_with_sample();
                studio.save_scene_to(&scene).unwrap();
                let original = studio.doc.clone();
                studio.selected_tile_id = 7;
                studio.paint_tile_at(IVec2::ZERO, None).unwrap();
                let working = studio.doc.clone();
                assert_ne!(working, original);
                let mut recovered = original.clone();
                recovered.name = "Recovered village".into();
                let sidecar = recovered.write_autosave(&scene).unwrap();
                Self {
                    studio,
                    scene,
                    sidecar,
                    original,
                    working,
                    recovered,
                }
            }

            fn request(&mut self) {
                self.studio.request_recover_autosave().unwrap();
                assert_eq!(
                    self.studio.modal,
                    Some(StudioModal::UnsavedChangesPrompt {
                        pending: PendingDestructiveAction::RecoverAutosave,
                    })
                );
            }

            fn assert_working_history(&mut self) {
                assert_eq!(self.studio.doc, self.working);
                assert!(self.studio.undo.is_dirty());
                assert_eq!(self.studio.undo.undo_len(), 1);
                self.studio.undo().unwrap();
                assert_eq!(self.studio.doc, self.original);
                self.studio.redo().unwrap();
                assert_eq!(self.studio.doc, self.working);
            }
        }

        impl Drop for Case {
            fn drop(&mut self) {
                // Each case exclusively owns the temporary directory it successfully created.
                let _ = fs::remove_dir_all(self.scene.parent().unwrap());
            }
        }

        #[test]
        fn save_then_recover_keeps_working_and_recovery_revisions_on_disk() {
            let mut case = Case::new("save");
            case.request();
            case.studio.tick_autosave(61.0);
            assert_eq!(
                SceneDocument::load_from_path(&case.sidecar).unwrap(),
                case.recovered
            );
            case.studio.confirm_save_and_continue().unwrap();
            assert_eq!(case.studio.doc, case.recovered);
            assert!(case.studio.undo.is_dirty());
            // One undoable entry on top of the working edit (hub #2730).
            assert_eq!(case.studio.undo.undo_len(), 2);
            assert_eq!(
                case.studio.undo.history_labels().last(),
                Some(&engine_scene::RecoverMapCommand::LABEL)
            );
            assert_eq!(
                SceneDocument::load_from_path(&case.scene).unwrap(),
                case.working
            );
            assert_eq!(
                SceneDocument::load_from_path(&case.sidecar).unwrap(),
                case.recovered
            );

            case.studio.save_scene().unwrap();
            assert_eq!(
                SceneDocument::load_from_path(&case.scene).unwrap(),
                case.recovered
            );
            assert!(!case.sidecar.exists());
            assert!(!case.studio.undo.is_dirty());
        }

        #[test]
        fn discard_installs_recovery_and_cancel_preserves_working_history() {
            let mut case = Case::new("cancel-discard");
            case.request();
            case.studio.cancel_modal();
            assert!(case.studio.modal.is_none());
            case.assert_working_history();
            assert_eq!(
                SceneDocument::load_from_path(&case.sidecar).unwrap(),
                case.recovered
            );
            assert_eq!(
                SceneDocument::load_from_path(&case.scene).unwrap(),
                case.original
            );

            case.request();
            case.studio.confirm_discard_and_continue().unwrap();
            assert_eq!(case.studio.doc, case.recovered);
            assert!(case.studio.undo.is_dirty());
            // One undoable entry on top of the working edit (hub #2730).
            assert_eq!(case.studio.undo.undo_len(), 2);
            assert_eq!(
                case.studio.undo.history_labels().last(),
                Some(&engine_scene::RecoverMapCommand::LABEL)
            );
            assert_eq!(
                SceneDocument::load_from_path(&case.scene).unwrap(),
                case.original
            );
        }

        /// A map recovery copy Studio cannot read whole as a regular file is refused plainly,
        /// on both the Save and the Discard path, and nothing changes: not the map on disk, not
        /// the copy, not the working document or its history. Over the limit (a valid scene
        /// padded past 32 MiB), a folder, a symlink to a valid scene, a FIFO (which used to
        /// block Studio until something wrote to it) and not UTF-8.
        #[cfg(unix)]
        #[test]
        fn a_map_recovery_copy_studio_cannot_read_whole_is_refused_and_left_alone() {
            use std::os::unix::fs::symlink;
            let cases = [
                "over the limit",
                "a folder",
                "a symlink",
                "a FIFO",
                "not UTF-8",
            ];
            for (n, what) in cases.into_iter().enumerate() {
                for path in ["save", "discard"] {
                    let mut case = Case::new(&format!("refused-{n}-{path}"));
                    let valid = case.recovered.to_json_pretty().unwrap();
                    fs::remove_file(&case.sidecar).unwrap();
                    match what {
                        "over the limit" => {
                            let limit = engine_scene::document::MAX_MAP_RECOVERY_BYTES;
                            let len = usize::try_from(limit).unwrap() + 1;
                            let mut padded = valid.clone();
                            padded.extend(std::iter::repeat_n(' ', len - valid.len()));
                            fs::write(&case.sidecar, padded).unwrap();
                        }
                        "a folder" => fs::create_dir(&case.sidecar).unwrap(),
                        "a symlink" => {
                            let real = case.scene.with_file_name("elsewhere.json");
                            fs::write(&real, &valid).unwrap();
                            symlink(real, &case.sidecar).unwrap();
                        }
                        "a FIFO" => {
                            let made = std::process::Command::new("mkfifo")
                                .arg(&case.sidecar)
                                .status();
                            assert!(made.unwrap().success());
                        }
                        _ => fs::write(&case.sidecar, [0xff, 0xfe]).unwrap(),
                    }
                    let state = |p: &std::path::Path| {
                        let m = fs::symlink_metadata(p).unwrap();
                        (m.len(), m.modified().unwrap(), m.file_type())
                    };
                    let (copy, map) = (state(&case.sidecar), fs::read(&case.scene).unwrap());
                    // Should the read wait on the FIFO, open it for writing after 5 s so the test
                    // ends, and record that it had to.
                    let (done, finished) = std::sync::mpsc::channel::<()>();
                    let fifo = case.sidecar.clone();
                    let watchdog = std::thread::spawn(move || {
                        let timeout = std::time::Duration::from_secs(5);
                        let waited = finished.recv_timeout(timeout).is_err();
                        if waited {
                            drop(fs::OpenOptions::new().write(true).open(&fifo));
                        }
                        waited
                    });
                    case.request();
                    let result = if path == "save" {
                        case.studio.confirm_save_and_continue()
                    } else {
                        case.studio.confirm_discard_and_continue()
                    };
                    let _ = done.send(());
                    assert!(
                        !watchdog.join().unwrap(),
                        "{what}: the read waited on the copy"
                    );
                    assert!(result.is_err(), "{what} ({path}) is refused");
                    assert!(
                        case.studio.last_error_banner.is_some(),
                        "{what}: said plainly"
                    );
                    case.assert_working_history();
                    assert_eq!(fs::read(&case.scene).unwrap(), map, "{what}: the map stays");
                    assert_eq!(state(&case.sidecar), copy, "{what}: the copy stays");
                }
            }
        }

        /// A map recovery copy that recovering would refuse is not offered (the File menu's
        /// Recover Crash Autosave, the status note and the start screen all ask
        /// `has_autosave_recovery`), and the reason recovering gives stays shown, word for word:
        /// over the limit, a folder, a symlink to a valid scene, a FIFO, not UTF-8, not a scene
        /// and unreadable. Judging it changes nothing on disk, and recovering it anyway is still
        /// refused as before.
        #[cfg(unix)]
        #[test]
        fn a_map_recovery_copy_recovery_would_refuse_is_not_offered() {
            use std::os::unix::fs::{PermissionsExt, symlink};
            let cases = [
                "over the limit",
                "a folder",
                "a symlink",
                "a FIFO",
                "not UTF-8",
                "not a scene",
                "unreadable",
            ];
            for (n, what) in cases.into_iter().enumerate() {
                let mut case = Case::new(&format!("not-offered-{n}"));
                let valid = case.recovered.to_json_pretty().unwrap();
                fs::remove_file(&case.sidecar).unwrap();
                match what {
                    "over the limit" => {
                        let limit = engine_scene::document::MAX_MAP_RECOVERY_BYTES;
                        let len = usize::try_from(limit).unwrap() + 1;
                        let mut padded = valid.clone();
                        padded.extend(std::iter::repeat_n(' ', len - valid.len()));
                        fs::write(&case.sidecar, padded).unwrap();
                    }
                    "a folder" => fs::create_dir(&case.sidecar).unwrap(),
                    "a symlink" => {
                        let real = case.scene.with_file_name("elsewhere.json");
                        fs::write(&real, &valid).unwrap();
                        symlink(real, &case.sidecar).unwrap();
                    }
                    "a FIFO" => {
                        let made = std::process::Command::new("mkfifo")
                            .arg(&case.sidecar)
                            .status();
                        assert!(made.unwrap().success());
                    }
                    "not UTF-8" => fs::write(&case.sidecar, [0xff, 0xfe]).unwrap(),
                    "not a scene" => fs::write(&case.sidecar, b"broken JSON").unwrap(),
                    _ => {
                        fs::write(&case.sidecar, &valid).unwrap();
                        let none = fs::Permissions::from_mode(0o000);
                        fs::set_permissions(&case.sidecar, none).unwrap();
                        if fs::read(&case.sidecar).is_ok() {
                            // Running as a user that reads anything: nothing to judge.
                            continue;
                        }
                    }
                }
                let state = |p: &std::path::Path| {
                    let m = fs::symlink_metadata(p).unwrap();
                    (
                        m.len(),
                        m.modified().unwrap(),
                        m.file_type(),
                        fs::read_link(p).ok(),
                    )
                };
                let (copy, map) = (state(&case.sidecar), fs::read(&case.scene).unwrap());

                assert!(!case.studio.has_autosave_recovery(), "{what}: not offered");
                let Some(Err(why)) = case.studio.autosave_recovery() else {
                    panic!("{what}: the reason is shown");
                };
                assert_eq!(
                    case.studio.autosave_recovery(),
                    Some(Err(why.clone())),
                    "{what}: judged once"
                );
                assert_eq!(
                    state(&case.sidecar),
                    copy,
                    "{what}: judging leaves the copy"
                );

                case.request();
                assert!(case.studio.confirm_discard_and_continue().is_err());
                assert_eq!(
                    case.studio.last_error_banner.as_deref(),
                    Some(why.as_str()),
                    "{what}: what recovering says"
                );
                case.assert_working_history();
                assert_eq!(fs::read(&case.scene).unwrap(), map, "{what}: the map stays");
                assert_eq!(state(&case.sidecar), copy, "{what}: the copy stays");
                if what == "unreadable" {
                    let back = fs::Permissions::from_mode(0o644);
                    fs::set_permissions(&case.sidecar, back).unwrap();
                }
                if !matches!(what, "a folder" | "a FIFO") {
                    let bytes = match what {
                        "over the limit" => None,
                        "a symlink" => Some(valid.clone().into_bytes()),
                        "not UTF-8" => Some(vec![0xff, 0xfe]),
                        "not a scene" => Some(b"broken JSON".to_vec()),
                        _ => Some(valid.clone().into_bytes()),
                    };
                    let on_disk = fs::read(&case.sidecar).unwrap();
                    match bytes {
                        Some(bytes) => assert_eq!(on_disk, bytes, "{what}: byte for byte"),
                        None => {
                            assert!(on_disk.starts_with(valid.as_bytes()), "{what}: as written");
                            assert!(on_disk[valid.len()..].iter().all(|b| *b == b' '));
                        }
                    }
                }
            }
        }

        /// The neighbours: a good copy is offered and recovers exactly as before; one that turns
        /// bad stops being offered and one made good again is offered again (it is judged afresh
        /// whenever it changes); no copy is not offered and says nothing; and a copy of exactly
        /// 32 MiB is offered and recovers.
        #[test]
        fn a_map_recovery_copy_is_offered_while_it_would_recover() {
            let mut case = Case::new("offered");
            assert!(case.studio.has_autosave_recovery());
            assert_eq!(case.studio.autosave_recovery(), Some(Ok(())));

            fs::write(&case.sidecar, b"broken JSON").unwrap();
            assert!(!case.studio.has_autosave_recovery(), "turned bad");
            let refused = format!(
                "Failed to recover `{}`: JSON error: expected value at line 1 column 1",
                case.sidecar.display()
            );
            assert_eq!(case.studio.autosave_recovery(), Some(Err(refused)));
            case.recovered.write_autosave(&case.scene).unwrap();
            assert!(case.studio.has_autosave_recovery(), "good again");

            case.request();
            case.studio.confirm_discard_and_continue().unwrap();
            assert_eq!(case.studio.doc, case.recovered);
            assert!(case.studio.undo.is_dirty());
            // One undoable entry on top of the working edit (hub #2730).
            assert_eq!(case.studio.undo.undo_len(), 2);
            assert_eq!(
                case.studio.undo.history_labels().last(),
                Some(&engine_scene::RecoverMapCommand::LABEL)
            );
            assert_eq!(
                SceneDocument::load_from_path(&case.sidecar).unwrap(),
                case.recovered
            );

            fs::remove_file(&case.sidecar).unwrap();
            assert!(!case.studio.has_autosave_recovery(), "no copy");
            assert_eq!(case.studio.autosave_recovery(), None);

            let mut case = Case::new("at-the-limit");
            let limit = usize::try_from(engine_scene::document::MAX_MAP_RECOVERY_BYTES).unwrap();
            let mut padded = case.recovered.to_json_pretty().unwrap();
            padded.extend(std::iter::repeat_n(' ', limit - padded.len()));
            fs::write(&case.sidecar, padded).unwrap();
            assert!(case.studio.has_autosave_recovery(), "exactly 32 MiB");
            case.request();
            case.studio.confirm_discard_and_continue().unwrap();
            assert_eq!(case.studio.doc, case.recovered);
        }

        /// Recovering is one undoable entry on the ordinary history (hub #2730), through each
        /// way Studio reaches it: the prompt's Save (the working map written first, then
        /// saved), its Discard, its Cancel (nothing happens), and a clean map with no prompt.
        /// The copy is installed and the revision advances; undo brings back the map as it
        /// was, and the history before it; redo installs the copy again. No revision is ever
        /// used twice, and the copy, and the map except on Save, stay byte for byte.
        #[test]
        fn recovery_is_one_undoable_entry_and_never_reuses_a_revision() {
            for path in ["save", "discard", "cancel", "clean"] {
                let mut case = Case::new(&format!("undoable-{path}"));
                if path == "clean" {
                    case.studio.save_scene().unwrap();
                    case.recovered.write_autosave(&case.scene).unwrap();
                }
                let copy = fs::read(&case.sidecar).unwrap();
                let map = fs::read(&case.scene).unwrap();
                let before = case.studio.doc.clone();
                let undo_len = case.studio.undo.undo_len();
                let mut revisions = vec![case.studio.undo.revision()];
                if path == "clean" {
                    assert!(!case.studio.undo.is_dirty());
                    case.studio.request_recover_autosave().unwrap();
                    assert!(case.studio.modal.is_none(), "a clean map has no prompt");
                } else {
                    case.request();
                    match path {
                        "save" => case.studio.confirm_save_and_continue().unwrap(),
                        "discard" => case.studio.confirm_discard_and_continue().unwrap(),
                        _ => case.studio.cancel_modal(),
                    }
                }
                assert_eq!(
                    fs::read(&case.sidecar).unwrap(),
                    copy,
                    "{path}: the copy stays"
                );
                if path == "cancel" {
                    assert_eq!(case.studio.doc, before, "cancel: nothing happens");
                    assert_eq!(case.studio.undo.revision(), revisions[0]);
                    assert_eq!(case.studio.undo.undo_len(), undo_len);
                    assert_eq!(fs::read(&case.scene).unwrap(), map);
                    continue;
                }
                if path == "save" {
                    assert_eq!(SceneDocument::load_from_path(&case.scene).unwrap(), before);
                } else {
                    assert_eq!(fs::read(&case.scene).unwrap(), map, "{path}: the map stays");
                }
                assert_eq!(case.studio.doc, case.recovered, "{path}: recovered");
                assert!(case.studio.undo.is_dirty());
                assert_eq!(case.studio.undo.undo_len(), undo_len + 1);
                assert_eq!(
                    case.studio.undo.history_labels().last(),
                    Some(&engine_scene::RecoverMapCommand::LABEL)
                );
                revisions.push(case.studio.undo.revision());

                assert_eq!(
                    case.studio.undo().unwrap().as_deref(),
                    Some(engine_scene::RecoverMapCommand::LABEL)
                );
                assert_eq!(case.studio.doc, before, "{path}: undo brings the map back");
                // On Save the working map is on disk, so it is clean again; else as it was.
                assert_eq!(case.studio.undo.is_dirty(), path == "discard", "{path}");
                revisions.push(case.studio.undo.revision());
                if path != "clean" {
                    // The edit before recovery is still there to undo, and to redo.
                    case.studio.undo().unwrap().unwrap();
                    assert_eq!(case.studio.doc, case.original, "{path}: earlier history");
                    revisions.push(case.studio.undo.revision());
                    case.studio.redo().unwrap().unwrap();
                    assert_eq!(case.studio.doc, before);
                    revisions.push(case.studio.undo.revision());
                }
                case.studio.redo().unwrap().unwrap();
                assert_eq!(
                    case.studio.doc, case.recovered,
                    "{path}: redo recovers again"
                );
                revisions.push(case.studio.undo.revision());
                assert!(
                    revisions.windows(2).all(|w| w[0] < w[1]),
                    "{path}: revisions only advance: {revisions:?}"
                );
                assert_eq!(
                    fs::read(&case.sidecar).unwrap(),
                    copy,
                    "{path}: the copy stays"
                );
            }
        }

        #[test]
        fn invalid_recovery_never_saves_over_the_original() {
            let mut case = Case::new("invalid");
            fs::write(&case.sidecar, b"broken JSON").unwrap();
            let result = case
                .studio
                .request_recover_autosave()
                .and_then(|()| case.studio.confirm_save_and_continue());
            assert!(result.is_err());
            case.assert_working_history();
            assert_eq!(
                SceneDocument::load_from_path(&case.scene).unwrap(),
                case.original
            );
            assert_eq!(fs::read(&case.sidecar).unwrap(), b"broken JSON");
        }

        #[test]
        fn failed_working_copy_save_keeps_recovery_and_allows_retry() {
            let mut case = Case::new("failed-save");
            let original_path = case.scene.with_extension("backup");
            fs::rename(&case.scene, &original_path).unwrap();
            fs::create_dir(&case.scene).unwrap(); // A directory cannot be replaced by a scene file.
            case.request();
            assert!(case.studio.confirm_save_and_continue().is_err());
            case.assert_working_history();
            assert_eq!(
                SceneDocument::load_from_path(&case.sidecar).unwrap(),
                case.recovered
            );
            assert_eq!(
                SceneDocument::load_from_path(&original_path).unwrap(),
                case.original
            );

            fs::remove_dir(&case.scene).unwrap();
            fs::rename(original_path, &case.scene).unwrap();
            case.studio.confirm_save_and_continue().unwrap();
            assert_eq!(case.studio.doc, case.recovered);
            assert!(case.studio.undo.is_dirty());
            assert_eq!(
                SceneDocument::load_from_path(&case.scene).unwrap(),
                case.working
            );
        }
    }

    #[test]
    fn isometric_projection_math_roundtrips_cleanly() {
        let cam = ViewportCamera {
            projection: GridProjection::Isometric2to1,
            ..Default::default()
        };
        let vp_size = Vec2::new(1280.0, 720.0);
        let ts = 64.0;

        for (gx, gy) in [(-4.0, 2.0), (0.0, 0.0), (5.5, -3.25), (3.0, 7.0)] {
            let logical = Vec2::new(gx * ts, gy * ts);
            let screen = cam.world_to_screen(logical, vp_size, ts);
            let roundtrip = cam.screen_to_world(screen, vp_size, ts);
            assert!(
                (roundtrip - logical).length() < 0.01,
                "expected {logical:?}, got {roundtrip:?}"
            );
        }
    }

    #[test]
    fn t28_fit_map_layer_lock_brush_footprint_and_play_stop_restore_tool_tab_focus() {
        let mut studio = StudioState::new_with_sample();
        assert_eq!(studio.doc.tile_size, 32);
        let (min_c, max_c) = studio.painted_map_tile_bounds();
        assert_eq!((max_c.x - min_c.x + 1, max_c.y - min_c.y + 1), (20, 12));

        // Fit-to-map chooses 200% on desktop (1560x860) and 100% on compact (720x460).
        studio.fit_camera_to_map(Vec2::new(1560.0, 860.0));
        assert_eq!(studio.camera().scale(), 2.0);
        studio.fit_camera_to_map(Vec2::new(480.0, 350.0));
        assert_eq!(studio.camera().scale(), 0.5);
        studio.fit_camera_to_map(Vec2::new(720.0, 460.0));
        assert_eq!(studio.camera().scale(), 1.0);

        // Locking Ground (a view command) prevents painting without mutating scene or undo stack.
        let before_lock = studio.doc.clone();
        let ground = engine_scene::viewport::layers::layer_index(&studio.doc, "Ground").unwrap();
        studio.set_workspace(engine_scene::viewport::studio::StudioPatch {
            locked_layers: engine_scene::viewport::LayerSet::default().with(ground, true),
            ..Default::default()
        });
        assert_eq!(studio.view_revision(), 1);
        studio.selected_tile_id = 7;
        assert!(matches!(
            studio.paint_tile_at(IVec2::ZERO, None),
            Err(engine_scene::SceneSdkError::LayerLocked { index, .. }) if index == ground
        ));
        assert_eq!(studio.doc, before_lock);
        assert_eq!(studio.undo.undo_len(), 0);

        // Undo view change unlocks Ground; a 2x2 footprint commits 4 cells as a single
        // undoable command.
        studio
            .apply_viewport(
                &[engine_scene::viewport::ViewportOp::Undo {}],
                studio.view_revision(),
                false,
            )
            .unwrap();
        studio.brush_footprint = 2;
        studio.paint_tile_at(IVec2::new(0, 0), None).unwrap();
        assert_eq!(studio.undo.undo_len(), 1);
        assert_eq!(studio.first_steps().tiles_painted(), 4);

        // Play -> Stop restores active_tool, simple_tab, camera, selection, and focus request!
        studio.simple_tab = SimpleTab::Inspector;
        studio.active_tool = StudioTool::Move;
        studio.set_camera_center(Vec2::new(-64.0, 32.0)).unwrap();
        let pre_cam = studio.camera_center();
        let pre_sel = studio.selected_entity;

        studio.start_play().unwrap();
        studio.step_play(0.1, Vec2::new(1.0, 0.0));
        studio.stop_play();

        assert_eq!(studio.simple_tab, SimpleTab::Inspector);
        assert_eq!(studio.active_tool, StudioTool::Move);
        assert_eq!(studio.camera_center(), pre_cam);
        assert_eq!(studio.selected_entity, pre_sel);
        assert!(studio.restore_focus_after_stop);
    }

    #[test]
    fn s1_attach_edit_card_play_interact_twice_stop_and_undo() {
        let mut studio = StudioState::new_with_sample();
        let rowan_id = studio.selected_entity.expect("Rowan selected");
        let original_doc = studio.doc.clone();

        // 1. Attach `Talking character` template to Rowan -> undoable scene attachment!
        let path = studio
            .attach_behavior_template(rowan_id, BehaviorTemplateKind::TalkingCharacter, true)
            .expect("attach TalkingCharacter");
        assert_eq!(path, "behaviors/guide.pscript");
        studio.open_script_for_entity(rowan_id, &path);
        assert_eq!(studio.scripts.surface, WorkspaceSurface::Script);

        // 2. Edit the first `Say` card via the Cards projection (preserves `#` comments!).
        let say_span = studio
            .scripts
            .active_doc()
            .and_then(|d| {
                d.cards.first().and_then(|g| {
                    g.cards.iter().find_map(|c| match &c.kind {
                        engine_script::ScriptCardKind::If { then_cards, .. } => {
                            then_cards.iter().find_map(|tc| match &tc.kind {
                                engine_script::ScriptCardKind::Say { literal_span, .. } => {
                                    *literal_span
                                }
                                _ => None,
                            })
                        }
                        _ => None,
                    })
                })
            })
            .expect("found Say card literal span");

        studio.edit_active_script_card_say(say_span, "Hello from edited Studio card!");
        assert!(
            studio
                .scripts
                .active_doc()
                .unwrap()
                .source
                .starts_with("# Greets visitors once")
        );

        // 3. Play (F5) -> switches to live Map preview -> interact TWICE with Rowan!
        studio.start_play().expect("valid script starts Play");
        assert_eq!(studio.scripts.surface, WorkspaceSurface::Map);

        let first = studio
            .interact_with_entity_in_play(rowan_id)
            .expect("first interaction");
        assert_eq!(
            first,
            (
                "Rowan".to_owned(),
                "Hello from edited Studio card!".to_owned()
            )
        );

        let second = studio
            .interact_with_entity_in_play(rowan_id)
            .expect("second interaction");
        assert_eq!(
            second,
            (
                "Rowan".to_owned(),
                "Take care near the tall grass north of the path!".to_owned()
            )
        );

        // 4. Stop (Esc) -> discards `greeted == true` runtime state & returns to Script surface!
        studio.stop_play();
        assert_eq!(studio.scripts.surface, WorkspaceSurface::Script);

        // Starting Play again starts fresh (`greeted == false` -> shows welcome line again!).
        studio.start_play().unwrap();
        let fresh_first = studio.interact_with_entity_in_play(rowan_id).unwrap();
        assert_eq!(fresh_first.1, "Hello from edited Studio card!");
        studio.stop_play();

        // 5. Undo script edit + Undo scene attachment restores original scene & script!
        assert!(studio.undo_script());
        assert!(
            studio
                .scripts
                .active_doc()
                .unwrap()
                .source
                .contains("Welcome to Meadowbrook!")
        );
        studio.undo().unwrap();
        assert_eq!(studio.doc, original_doc);
    }

    #[test]
    fn s1_broken_draft_blocks_cold_play_survives_save_reopen_and_quick_fixes() {
        let mut studio = StudioState::new_with_sample();
        let rowan_id = studio.selected_entity.expect("Rowan selected");
        let path = studio
            .attach_behavior_template(rowan_id, BehaviorTemplateKind::TalkingCharacter, true)
            .unwrap();
        studio.open_script_for_entity(rowan_id, &path);

        // Introduce typo `playr` (`PS0102`) -> cold Play must refuse to start, focus error, and keep draft safe!
        let broken =
            studio
                .scripts
                .active_doc()
                .unwrap()
                .source
                .replacen("to player", "to playr", 1);
        studio.update_active_script_source(broken.clone());

        assert!(studio.start_play().is_err());
        assert!(studio.pie.is_none());
        assert!(studio.scripts.blocked_play_banner.is_some());
        assert_eq!(studio.scripts.selected_diagnostic, Some(0));
        assert_eq!(studio.scripts.active_doc().unwrap().source, broken);

        // Save & Reopen on disk must preserve even an invalid/incomplete `.pscript` draft!
        #[cfg(not(target_family = "wasm"))]
        {
            let dir =
                std::env::temp_dir().join(format!("patina_s1_broken_draft_{}", std::process::id()));
            let scene_file = dir.join("scenes").join("meadow.scene.json");
            std::fs::create_dir_all(scene_file.parent().unwrap()).unwrap();
            studio.save_scene_to(&scene_file).unwrap();

            let mut reopened = StudioState::new_with_sample();
            reopened.open_scene_from(&scene_file).unwrap();
            let loaded_doc = reopened
                .scripts
                .drafts
                .documents
                .get("behaviors/guide.pscript")
                .unwrap();
            assert_eq!(loaded_doc.source, broken);
            assert_eq!(loaded_doc.error_count(), 1);
            let _ = std::fs::remove_dir_all(&dir);
        }

        // Apply 1-key QuickFix (`playr` -> `player`) -> error clears and Play starts cleanly!
        assert!(studio.apply_selected_script_quick_fix());
        assert!(studio.scripts.blocked_play_banner.is_none());
        assert!(studio.start_play().is_ok());
        studio.stop_play();
    }

    #[test]
    fn s1_live_preview_keeps_running_rev_on_error_and_offline_manual_is_isolated() {
        let mut studio = StudioState::new_with_sample();
        let rowan_id = studio.selected_entity.unwrap();

        // 1. Offline F1 manual `Run example` executes in a throwaway sandbox without dirtying project!
        let doc_before = studio.doc.clone();
        studio.scripts.selected_manual_symbol = "say".to_owned();
        studio.scripts.run_selected_manual_example().unwrap();
        assert_eq!(
            studio
                .scripts
                .example_preview
                .as_ref()
                .and_then(|p| p.latest_line.as_deref()),
            Some("Lovely weather for a walk!")
        );
        assert_eq!(studio.doc, doc_before);
        assert!(!studio.undo.is_dirty());
        assert!(!studio.scripts.has_dirty_scripts());

        // 2. Start live preview at rev 1, then introduce a broken edit at rev 2 while running:
        //    running preview keeps rev 1 alive!
        studio
            .attach_behavior_template(rowan_id, BehaviorTemplateKind::TalkingCharacter, true)
            .unwrap();
        studio.start_play().unwrap();
        // Revisions come from one process-wide clock, so read the one Play started with.
        let started = studio.scripts.active_doc().unwrap().draft_rev;
        assert_eq!(
            studio
                .pie
                .as_ref()
                .unwrap()
                .running_script_revs
                .get("behaviors/guide.pscript"),
            Some(&started)
        );

        studio.update_active_script_source(
            "object Broken\n  on interact(player)\n    say \"oops\" to nobody\n  end\nend\n"
                .to_owned(),
        );
        assert!(studio.scripts.active_doc().unwrap().draft_rev > started);
        assert_eq!(
            studio
                .pie
                .as_ref()
                .unwrap()
                .running_script_revs
                .get("behaviors/guide.pscript"),
            Some(&started)
        );

        let cue = studio.interact_with_entity_in_play(rowan_id).unwrap();
        assert!(cue.1.contains("Welcome to Meadowbrook!"));
        studio.stop_play();
    }

    #[test]
    fn t35_project_files_filter_restore_deduped_tabs_dirty_close_guard_and_missing_resilience() {
        let mut studio = StudioState::new_with_sample();
        let rowan_id = studio.selected_entity.unwrap();
        let path = studio
            .attach_behavior_template(rowan_id, BehaviorTemplateKind::TalkingCharacter, true)
            .unwrap();

        // 1. Paint a tile and set cursor_tile BEFORE opening a script tab -> Map state & undo must survive!
        studio.selected_tile_id = 7;
        studio.paint_tile_at(IVec2::new(2, -1), None).unwrap();
        studio.cursor_tile = IVec2::new(2, -1);
        let undo_before = studio.undo.undo_len();

        // 2. Open `behaviors/guide.pscript` TWICE -> only ONE tab per canonical path!
        studio.open_project_file(&path);
        studio.open_project_file(&path);
        assert_eq!(studio.files.open_tabs.len(), 2);
        assert_eq!(studio.scripts.surface, WorkspaceSurface::Script);

        // 3. Duplicate basenames (`behaviors/north/gate.pscript` vs `behaviors/south/gate.pscript`) disambiguate!
        studio
            .files
            .register_script_entry("behaviors/north/gate.pscript", false);
        studio
            .files
            .register_script_entry("behaviors/south/gate.pscript", false);
        studio.open_project_file("behaviors/north/gate.pscript");
        studio.open_project_file("behaviors/south/gate.pscript");
        let titles = studio.files.disambiguated_tab_titles();
        assert!(titles.iter().any(|t| t == "north/gate.pscript"));
        assert!(titles.iter().any(|t| t == "south/gate.pscript"));

        // 4. Filter `Files` tree, then clear filter -> restores prior folder expansion & selection!
        studio.files.expanded_folders.remove("Prefabs");
        studio.files.selected_row_key = Some("file:behaviors/guide.pscript".to_owned());
        studio.files.set_filter("cottage".to_owned());
        let filtered_rows = studio.build_project_tree_rows();
        assert!(filtered_rows.iter().any(|r| r.label.contains("cottage")));
        studio.files.set_filter(String::new());
        assert!(!studio.files.expanded_folders.contains("Prefabs"));
        assert_eq!(
            studio.files.selected_row_key.as_deref(),
            Some("file:behaviors/guide.pscript")
        );

        // 5. Edit `guide.pscript` so it is dirty, then attempt to close its tab -> guarded by `pending_close_dirty_tab`!
        studio.open_project_file("behaviors/guide.pscript");
        studio.update_active_script_source(studio.scripts.active_doc().unwrap().source.replacen(
            "Welcome to Meadowbrook!",
            "Edited in tab!",
            1,
        ));
        let guide_tab_idx = studio
            .files
            .open_tabs
            .iter()
            .position(|t| t.canonical_path() == "behaviors/guide.pscript")
            .unwrap();
        let tab_count_before_close = studio.files.open_tabs.len();
        studio.request_close_tab(guide_tab_idx);
        assert_eq!(studio.files.pending_close_dirty_tab, Some(guide_tab_idx));
        assert_eq!(studio.files.open_tabs.len(), tab_count_before_close);
        // Cancel close -> draft stays intact!
        studio.files.pending_close_dirty_tab = None;
        assert!(
            studio.scripts.drafts.documents["behaviors/guide.pscript"]
                .source
                .contains("Edited in tab!")
        );

        // 6. Switch back to Map tab (`index 0`) -> `cursor_tile` and `UndoStack` are 100% preserved!
        studio.activate_open_tab(0);
        assert_eq!(studio.scripts.surface, WorkspaceSurface::Map);
        assert_eq!(studio.cursor_tile, IVec2::new(2, -1));
        assert_eq!(studio.undo.undo_len(), undo_before);

        // 7. Missing file entry surfaces `Missing` marker without crashing or dropping drafts!
        studio.files.entries.insert(
            "behaviors/missing_quest.pscript".to_owned(),
            ProjectFileEntry {
                rel_path: "behaviors/missing_quest.pscript".to_owned(),
                display_name: "missing_quest.pscript".to_owned(),
                kind: ProjectItemKind::Script,
                parent_folder: "Scripts".to_owned(),
                is_missing: true,
                library_version: None,
                placeable_prefab: None,
            },
        );
        let rows_with_missing = studio.build_project_tree_rows();
        assert!(
            rows_with_missing
                .iter()
                .any(|r| r.target_path == "behaviors/missing_quest.pscript" && r.is_missing)
        );
        studio.open_project_file("behaviors/missing_quest.pscript");
        assert!(matches!(
            studio.files.open_tabs.get(studio.files.active_tab),
            Some(OpenTabKind::AssetPreview {
                is_missing: true,
                ..
            })
        ));
        assert!(
            studio.scripts.drafts.documents["behaviors/guide.pscript"]
                .source
                .contains("Edited in tab!")
        );
    }
}
