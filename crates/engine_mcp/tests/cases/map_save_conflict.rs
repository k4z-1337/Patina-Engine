//! A map saved by another host after Studio loaded it is never silently overwritten by Studio:
//! Studio's saves (Ctrl+S on the map's tab, `save_scene`, Save As onto the same file, Save All
//! for the active map and for a map held in another tab, and "Save & Continue") refuse, as MCP's
//! `scene_save` refuses a map Studio saved after MCP opened it. The newer bytes on disk stay,
//! Studio keeps its unsaved edits and their crash-recovery copy, and the banner says what
//! happened and what to do. A map whose file did not change still saves, to the same bytes as
//! before.
use super::Client;
use super::meadowbrook::{meadowbrook_copy, open};
use engine_editor::{CommandAction, PendingDestructiveAction, StudioModal, StudioState};
use engine_scene::SceneEntityId;
use engine_scene::document::{MAP_CHANGED_ON_DISK, autosave_path_for};
use serde_json::json;
use std::path::{Path, PathBuf};

const MAIN: &str = "scenes/meadowbrook.scene.json";
const SECOND: &str = "scenes/second.scene.json";

fn project() -> (tempfile::TempDir, PathBuf) {
    let project = meadowbrook_copy();
    let root = project.path().canonicalize().unwrap();
    std::fs::copy(root.join(MAIN), root.join(SECOND)).unwrap();
    (project, root)
}

fn studio(root: &Path) -> StudioState {
    let mut s = StudioState::new_with_sample();
    s.open_project_directory(root).unwrap();
    s.open_project_file(MAIN);
    s
}

fn rename_in_studio(s: &mut StudioState, name: &str) {
    s.set_entity_property(
        SceneEntityId(2),
        "sample.npc",
        "display_name",
        json!(name),
        None,
    )
    .unwrap();
}

/// An MCP session on `scene` that renames the guide and saves.
fn save_over_mcp(root: &Path, scene: &str, name: &str) -> Client {
    let mut c = Client::launch(super::command(root, scene, true));
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Rename the guide","dry_run":false,"edits":[{
            "op":"component.set","entity":"2","component":"sample.npc",
            "field":"display_name","value":name}]}),
        true,
    );
    c.call("scene_save", json!({"expected_revision":"1"}), true);
    c
}

fn bytes(root: &Path, rel: &str) -> Vec<u8> {
    std::fs::read(root.join(rel)).unwrap()
}

/// The guide's name in the map Studio holds as its active document.
fn held_name(s: &StudioState) -> String {
    let record = &s.doc.entities[&SceneEntityId(2)];
    record.components["sample.npc"]["display_name"]
        .as_str()
        .unwrap()
        .to_owned()
}

/// Asserts Studio refused to save over the map MCP saved: the file holds MCP's bytes, Studio
/// still holds its unsaved edit and the banner names the change on disk.
fn refused(s: &StudioState, root: &Path, rel: &str, on_disk: &[u8], how: &str) {
    assert_eq!(bytes(root, rel), on_disk, "{how}: MCP's save stays on disk");
    let banner = s.last_error_banner.clone().unwrap_or_default();
    assert!(
        banner.contains(MAP_CHANGED_ON_DISK) && banner.contains("Save Scene As"),
        "{how}: the banner says why and what to do: {banner:?}"
    );
}

/// Every way Studio saves the active map refuses once MCP saved that map after Studio loaded it.
#[test]
fn studio_does_not_save_over_a_map_mcp_saved_after_it_loaded() {
    type Save = fn(&mut StudioState);
    let ways: [(&str, Save); 6] = [
        ("Ctrl+S", |s| {
            s.execute_command_action(CommandAction::SaveScene);
        }),
        ("save_scene", |s| {
            let _ = s.save_scene();
        }),
        ("Save As onto the same file", |s| {
            let path = s.scene_path.clone();
            let _ = s.save_scene_to(&path);
        }),
        ("Save All", |s| {
            s.execute_command_action(CommandAction::SaveAll);
        }),
        ("Save & Continue", |s| {
            assert!(!s.request_close_window());
            let _ = s.confirm_save_and_continue();
        }),
        ("Save & Continue before recovering the autosave", |s| {
            s.request_recover_autosave().unwrap();
            let _ = s.confirm_save_and_continue();
        }),
    ];
    for (how, save) in ways {
        let (_p, root) = project();
        let mut s = studio(&root);
        rename_in_studio(&mut s, "Rowan of Studio");
        let copy = autosave_path_for(&root.join(MAIN));
        let _c = save_over_mcp(&root, MAIN, "Rowan of MCP");
        // MCP's save clears the map's recovery copy, as any save does (ADR-0012); Studio's
        // autosave writes its unsaved edits there again.
        assert!(!copy.exists(), "{how}: MCP's save cleared the copy");
        s.tick_autosave(61.0);
        let recovery = std::fs::read(&copy).expect("Studio's autosave copy");
        assert!(String::from_utf8_lossy(&recovery).contains("Rowan of Studio"));
        let on_disk = bytes(&root, MAIN);

        save(&mut s);
        refused(&s, &root, MAIN, &on_disk, how);
        assert_eq!(held_name(&s), "Rowan of Studio", "{how}: edit kept");
        assert!(s.undo.is_dirty(), "{how}: still unsaved");
        assert_eq!(std::fs::read(&copy).unwrap(), recovery, "{how}: copy kept");
        assert!(!s.should_exit_app, "{how}: Studio stays open");
        if how == "Save & Continue" {
            assert!(
                matches!(
                    s.modal,
                    Some(StudioModal::UnsavedChangesPrompt {
                        pending: PendingDestructiveAction::CloseWindow
                    })
                ),
                "{how}: the prompt stays"
            );
        }
    }
}

/// A map held in another tab, saved over MCP after Studio loaded it, is not overwritten by Save
/// All; the active map, unchanged on disk, is not saved either (Save All stops at the refusal).
#[test]
fn save_all_does_not_save_over_a_held_map_mcp_saved() {
    let (_p, root) = project();
    let mut s = studio(&root);
    s.open_project_file(SECOND);
    rename_in_studio(&mut s, "Rowan of Studio");
    s.open_project_file(MAIN);
    let _c = save_over_mcp(&root, SECOND, "Rowan of MCP");
    let on_disk = bytes(&root, SECOND);
    s.execute_command_action(CommandAction::SaveAll);
    refused(&s, &root, SECOND, &on_disk, "Save All");
    assert!(s.is_project_path_dirty(SECOND), "still unsaved");
}

/// The reverse already holds: MCP's save refuses a map Studio saved after MCP opened it.
#[test]
fn mcp_does_not_save_over_a_map_studio_saved_after_it_opened() {
    let (_p, root) = project();
    let mut c = open(&root, true);
    let mut s = studio(&root);
    rename_in_studio(&mut s, "Rowan of Studio");
    s.save_scene().unwrap();
    let on_disk = bytes(&root, MAIN);
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Rename the guide","dry_run":false,"edits":[{
            "op":"component.set","entity":"2","component":"sample.npc",
            "field":"display_name","value":"Rowan of MCP"}]}),
        true,
    );
    let got = c.call("scene_save", json!({"expected_revision":"1"}), false);
    assert_eq!(got["code"], "external_change", "{got}");
    // In the words Studio's refusal uses.
    assert!(
        got["message"]
            .as_str()
            .unwrap()
            .contains(MAP_CHANGED_ON_DISK),
        "{got}"
    );
    assert_eq!(bytes(&root, MAIN), on_disk);
}

/// A map whose content did not change saves, every way, to the bytes the one serializer writes:
/// saving twice in a row, after Studio's own save, and after MCP saved the map unedited (the same
/// map, which is not a change) all work.
#[test]
fn an_unchanged_map_still_saves_byte_for_byte() {
    let (_p, root) = project();
    let mut s = studio(&root);
    let mut c = open(&root, true);
    c.call("scene_save", json!({"expected_revision":"0"}), true);
    rename_in_studio(&mut s, "Rowan of Studio");
    s.save_scene().unwrap();
    assert_eq!(
        bytes(&root, MAIN),
        s.doc.to_json_pretty().unwrap().into_bytes()
    );
    rename_in_studio(&mut s, "Rowan again");
    s.execute_command_action(CommandAction::SaveScene);
    assert_eq!(s.last_error_banner, None);
    rename_in_studio(&mut s, "Rowan thrice");
    s.execute_command_action(CommandAction::SaveAll);
    assert_eq!(s.last_error_banner, None);
    assert_eq!(
        bytes(&root, MAIN),
        s.doc.to_json_pretty().unwrap().into_bytes()
    );
    assert!(!s.undo.is_dirty());
    assert!(!autosave_path_for(&root.join(MAIN)).exists());
}

/// The next steps the refusal names work: Save Scene As keeps Studio's edits in another file,
/// and reopening the map, discarding Studio's edits, loads MCP's save, which then saves again.
#[test]
fn the_named_next_steps_keep_the_edits_or_load_the_newer_map() {
    let (_p, root) = project();
    let mut s = studio(&root);
    rename_in_studio(&mut s, "Rowan of Studio");
    let _c = save_over_mcp(&root, MAIN, "Rowan of MCP");
    let on_disk = bytes(&root, MAIN);
    s.execute_command_action(CommandAction::SaveScene);
    refused(&s, &root, MAIN, &on_disk, "Ctrl+S");

    let kept = root.join("scenes/kept.scene.json");
    s.save_scene_to(&kept).unwrap();
    let saved: serde_json::Value = serde_json::from_slice(&std::fs::read(&kept).unwrap()).unwrap();
    assert_eq!(
        saved["entities"]["2"]["components"]["sample.npc"]["display_name"],
        "Rowan of Studio"
    );
    assert_eq!(bytes(&root, MAIN), on_disk, "Save As left MCP's map alone");

    s.open_project_file(MAIN);
    rename_in_studio(&mut s, "Rowan of Studio");
    s.request_open_scene(root.join(MAIN).display().to_string())
        .unwrap();
    s.confirm_discard_and_continue().unwrap();
    assert_eq!(held_name(&s), "Rowan of MCP", "the newer map is loaded");
    rename_in_studio(&mut s, "Rowan of both");
    s.execute_command_action(CommandAction::SaveScene);
    assert_eq!(s.last_error_banner, None);
    assert_eq!(
        bytes(&root, MAIN),
        s.doc.to_json_pretty().unwrap().into_bytes()
    );
}

/// A refused save writes Studio's unsaved edits to the map's recovery copy, which MCP's save
/// had cleared, so the banner's "kept … in its recovery copy" holds before any autosave runs.
#[test]
fn a_refused_save_writes_the_recovery_copy_mcp_cleared() {
    let (_p, root) = project();
    let mut s = studio(&root);
    rename_in_studio(&mut s, "Rowan of Studio");
    let copy = autosave_path_for(&root.join(MAIN));
    let _c = save_over_mcp(&root, MAIN, "Rowan of MCP");
    assert!(!copy.exists());
    let on_disk = bytes(&root, MAIN);
    s.execute_command_action(CommandAction::SaveScene);
    refused(&s, &root, MAIN, &on_disk, "Ctrl+S");
    let kept = std::fs::read_to_string(&copy).expect("the recovery copy");
    assert!(kept.contains("Rowan of Studio"), "{kept}");
    assert!(
        s.last_error_banner
            .as_deref()
            .unwrap()
            .contains("in its recovery copy")
    );
}

/// What Studio knows of a map moves with it through a Files rename and its undo: an MCP save at
/// the new name is not overwritten, and Studio's own save there, moved back by Undo File Action,
/// is not taken for another host's.
#[test]
fn a_renamed_map_is_still_checked_and_its_own_save_still_known() {
    let (_p, root) = project();
    let mut s = studio(&root);
    let renamed = s.rename_project_file(MAIN, "town").unwrap();
    assert_eq!(renamed, "scenes/town.scene.json");
    rename_in_studio(&mut s, "Rowan of Studio");
    let _c = save_over_mcp(&root, &renamed, "Rowan of MCP");
    let on_disk = bytes(&root, &renamed);
    s.execute_command_action(CommandAction::SaveScene);
    refused(&s, &root, &renamed, &on_disk, "Ctrl+S after a rename");

    let (_p, root) = project();
    let mut s = studio(&root);
    let renamed = s.rename_project_file(MAIN, "town").unwrap();
    rename_in_studio(&mut s, "Rowan of Studio");
    s.execute_command_action(CommandAction::SaveScene);
    assert_eq!(s.last_error_banner, None);
    s.undo_file_operation().unwrap();
    assert!(root.join(MAIN).is_file() && !root.join(&renamed).exists());
    rename_in_studio(&mut s, "Rowan again");
    s.execute_command_action(CommandAction::SaveScene);
    assert_eq!(s.last_error_banner, None, "its own save, moved back");
    assert_eq!(
        bytes(&root, MAIN),
        s.doc.to_json_pretty().unwrap().into_bytes()
    );
}

/// A new map's file, picked from its name, is not overwritten when an agent makes a map there
/// before Studio saves it.
#[test]
fn a_new_map_does_not_save_over_a_map_an_agent_made_at_its_path() {
    let (_p, root) = project();
    let mut s = studio(&root);
    s.new_blank_scene("Level 2", 32);
    let target = "scenes/level_2.scene.json";
    assert!(s.scene_path.ends_with(target) && !root.join(target).exists());
    std::fs::copy(root.join(MAIN), root.join(target)).unwrap();
    let _c = save_over_mcp(&root, target, "Rowan of MCP");
    let on_disk = bytes(&root, target);
    let _ = s.save_scene();
    refused(&s, &root, target, &on_disk, "save of a new map");
}

#[test]
fn save_reporting_recovery_returns_digest_only_when_recovery_write_succeeds() {
    let (_p, root) = project();
    let scene_path = root.join(MAIN);
    let mut known = engine_scene::document::KnownMapFiles::default();
    let mut local_doc = known.load(&scene_path).unwrap();
    local_doc.name = "Local Unsaved".into();

    let mut external_doc = engine_scene::SceneDocument::load_from_path(&scene_path).unwrap();
    external_doc.name = "External Saved".into();
    external_doc.write_snapshot_to(&scene_path).unwrap();

    let obstacle_path = autosave_path_for(&scene_path);
    std::fs::create_dir(&obstacle_path).unwrap();
    let (dir_err, dir_digest) = known
        .save_reporting_recovery(&local_doc, &scene_path)
        .unwrap_err();
    assert!(
        dir_err.to_string().contains(MAP_CHANGED_ON_DISK),
        "{dir_err}"
    );
    assert!(
        dir_err
            .to_string()
            .contains("recovery copy could not be written"),
        "{dir_err}"
    );
    assert_eq!(dir_digest, None);
    std::fs::remove_dir(&obstacle_path).unwrap();

    let mut foreign = engine_scene::SceneDocument::new_template("Foreign", 32);
    foreign.name = "Foreign Recovery".into();
    let (autosave_path, foreign_sha) = foreign.write_autosave_with_digest(&scene_path).unwrap();

    let mut ro = std::fs::metadata(&autosave_path).unwrap().permissions();
    ro.set_readonly(true);
    std::fs::set_permissions(&autosave_path, ro).unwrap();

    if std::fs::OpenOptions::new()
        .write(true)
        .open(&autosave_path)
        .is_err()
    {
        let (err, digest) = known
            .save_reporting_recovery(&local_doc, &scene_path)
            .unwrap_err();
        assert!(err.to_string().contains(MAP_CHANGED_ON_DISK), "{err}");
        assert!(
            err.to_string()
                .contains("recovery copy could not be written"),
            "{err}"
        );
        assert_eq!(digest, None);
    }

    let mut rw = std::fs::metadata(&autosave_path).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    rw.set_readonly(false);
    std::fs::set_permissions(&autosave_path, rw).unwrap();

    let (err, digest) = known
        .save_reporting_recovery(&local_doc, &scene_path)
        .unwrap_err();
    assert!(err.to_string().contains(MAP_CHANGED_ON_DISK), "{err}");
    assert_eq!(
        digest,
        engine_scene::document::map_recovery_digest(&scene_path)
    );
    assert_ne!(digest, Some(foreign_sha));
}
