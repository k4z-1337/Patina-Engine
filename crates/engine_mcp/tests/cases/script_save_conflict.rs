//! A script another program or an agent changed on disk after Studio read it is never silently
//! overwritten by Studio. Every Studio save of a held script (Ctrl+S on its tab, Save All, Save
//! Scene on the map that uses it, "Save & Close" on its tab and "Save & Continue" on quitting)
//! refuses when the script has unsaved edits, and skips the write when it has none. The newer
//! bytes stay, Studio keeps the edits unsaved and writes them to the script's crash-recovery
//! copy, the other documents still save, and the banner says what happened and what to do:
//! Discard lets Studio's older copy go, so opening the script again loads the newer file. MCP's
//! `script_edit` saves through the same check the other way round: its save is refused over a
//! script Studio saved after MCP read it, and Studio's over one MCP saved; MCP also refuses to
//! create or rename over it. A script whose file did not change saves as before, byte for byte.
use super::Client;
use super::meadowbrook::meadowbrook_copy;
use engine_editor::{BehaviorTemplateKind, CommandAction, EDITABLE_LIBRARY_COPY, StudioState};
use engine_scene::SceneEntityId;
use engine_scene::document::{MAP_CHANGED_ON_DISK, read_script_recovery};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const MAIN: &str = "scenes/meadowbrook.scene.json";
const GUIDE: &str = "behaviors/guide.pscript";
/// What another program writes over the guide script after Studio read it.
const NEWER: &str = "# saved by another program\nobject Guide\nend\n";
const EDITED: &str = "object Guide\n  # Studio's unsaved edit\nend\n";

fn project() -> (tempfile::TempDir, PathBuf) {
    let project = meadowbrook_copy();
    let root = project.path().canonicalize().unwrap();
    (project, root)
}

fn studio(root: &Path) -> StudioState {
    let mut s = StudioState::new_with_sample();
    s.open_project_directory(root).unwrap();
    s.open_project_file(MAIN);
    assert!(
        s.scripts.drafts.documents.contains_key(GUIDE),
        "the map's script is held"
    );
    s
}

fn edit(s: &mut StudioState, rel: &str, text: &str) {
    let scripts = &mut s.scripts;
    let doc = scripts
        .drafts
        .documents
        .get_mut(rel)
        .expect("a held script");
    doc.set_source(text.to_owned(), &scripts.drafts.behavior_registry);
}

fn text(root: &Path, rel: &str) -> String {
    String::from_utf8(std::fs::read(root.join(rel)).unwrap()).unwrap()
}

fn tab(s: &StudioState, rel: &str) -> usize {
    s.files
        .open_tabs
        .iter()
        .position(|t| t.canonical_path() == rel)
        .expect("an open tab")
}

/// Asserts Studio refused to save `rel` over the newer `on_disk` text: the file keeps it,
/// Studio still holds `edit` unsaved and in the recovery copy, and the banner says why and what
/// to do.
fn refused(s: &StudioState, root: &Path, rel: &str, on_disk: &str, edit: &str, how: &str) {
    assert_eq!(
        text(root, rel),
        on_disk,
        "{how}: the newer script stays on disk"
    );
    let doc = &s.scripts.drafts.documents[rel];
    assert_eq!(doc.source, edit, "{how}: the edit is kept");
    assert!(doc.is_dirty(), "{how}: still unsaved");
    assert_eq!(
        read_script_recovery(root, rel, Some(on_disk)).as_deref(),
        Some(edit),
        "{how}: the recovery copy holds the edit"
    );
    let banner = s.last_error_banner.clone().unwrap_or_default();
    assert!(
        banner.contains(MAP_CHANGED_ON_DISK)
            && banner.contains("so it was not written")
            && banner.contains("recovery copy")
            && banner.contains("choosing Discard"),
        "{how}: the banner says why and what to do: {banner:?}"
    );
}

fn logged(s: &StudioState, text: &str) -> bool {
    s.console.iter().any(|entry| entry.text.contains(text))
}

/// Every Studio save of a held script with unsaved edits refuses once another program saved the
/// file after Studio read it. No autosave has run, so the refusal itself writes the copy.
#[test]
fn studio_does_not_save_over_a_script_changed_after_it_loaded() {
    type Save = fn(&mut StudioState);
    let ways: [(&str, Save); 5] = [
        ("Ctrl+S on the script's tab", |s| {
            s.open_project_file(GUIDE);
            s.execute_command_action(CommandAction::SaveScene);
        }),
        ("Save All", |s| {
            s.execute_command_action(CommandAction::SaveAll)
        }),
        ("Save Scene on the map", |s| {
            s.open_project_file(MAIN);
            let _ = s.save_scene();
        }),
        ("Save & Close on the script's tab", |s| {
            s.open_project_file(GUIDE);
            let at = tab(s, GUIDE);
            s.request_close_tab(at);
            assert!(s.confirm_save_and_close_tab(at).is_err());
            assert_eq!(tab(s, GUIDE), at, "the tab stays open");
        }),
        ("Save & Continue on quitting", |s| {
            assert!(!s.request_close_window());
            assert!(s.confirm_save_and_continue().is_err());
            assert!(!s.should_exit_app, "Studio stays open");
        }),
    ];
    for (how, save) in ways {
        let (_p, root) = project();
        let mut s = studio(&root);
        edit(&mut s, GUIDE, EDITED);
        std::fs::write(root.join(GUIDE), NEWER).unwrap();
        save(&mut s);
        refused(&s, &root, GUIDE, NEWER, EDITED, how);
    }
}

/// A held script with no unsaved edits is older than a file changed since: Studio's saves leave
/// the file alone (before, Save Scene and Ctrl+S on its tab wrote Studio's older copy over it),
/// and the log names it and says how to load it: close its tab and open it again.
#[test]
fn a_clean_copy_is_not_written_over_a_newer_script() {
    type Save = fn(&mut StudioState);
    let ways: [(&str, Save); 3] = [
        ("Save Scene on the map", |s| {
            s.save_scene().unwrap();
        }),
        ("Save All", |s| {
            s.execute_command_action(CommandAction::SaveAll)
        }),
        ("Ctrl+S on the script's tab", |s| {
            s.execute_command_action(CommandAction::SaveScene);
        }),
    ];
    for (how, save) in ways {
        let (_p, root) = project();
        let mut s = studio(&root);
        // The script's tab is active before the file changes: opening it after would load the
        // newer file (below).
        s.open_project_file(GUIDE);
        s.set_entity_property(
            SceneEntityId(2),
            "sample.npc",
            "display_name",
            json!("Ash"),
            None,
        )
        .unwrap();
        std::fs::write(root.join(GUIDE), NEWER).unwrap();
        save(&mut s);
        assert_eq!(text(&root, GUIDE), NEWER, "{how}");
        assert_eq!(s.last_error_banner, None, "{how}");
        if how != "Save All" {
            s.tick_autosave(0.0);
            assert!(
                logged(&s, "was not saved"),
                "{how}: the log names the script"
            );
        }
        // Opening the script again keeps Studio's copy (no reload); closing its tab and opening
        // it again, as the log says, loads the newer file, which then saves.
        s.open_project_file(GUIDE);
        assert_ne!(s.scripts.drafts.documents[GUIDE].source, NEWER, "{how}");
        s.request_close_tab(tab(&s, GUIDE));
        s.open_project_file(GUIDE);
        assert_eq!(s.scripts.drafts.documents[GUIDE].source, NEWER, "{how}");
        edit(&mut s, GUIDE, EDITED);
        s.execute_command_action(CommandAction::SaveAll);
        assert_eq!(s.last_error_banner, None, "{how}");
        assert_eq!(text(&root, GUIDE), EDITED, "{how}");
    }
}

/// A refused script does not stop the rest of a save: Save Scene's map is written and marked
/// saved, and Save All writes every other script, saying which one it refused.
#[test]
fn a_refused_script_does_not_stop_the_other_saves() {
    let (_p, root) = project();
    let mut s = studio(&root);
    s.set_entity_property(
        SceneEntityId(2),
        "sample.npc",
        "display_name",
        json!("Ash"),
        None,
    )
    .unwrap();
    edit(&mut s, GUIDE, EDITED);
    std::fs::write(root.join(GUIDE), NEWER).unwrap();
    assert!(s.save_scene().is_err());
    refused(&s, &root, GUIDE, NEWER, EDITED, "Save Scene");
    assert!(text(&root, MAIN).contains("Ash"), "the map is written");
    assert!(!s.undo.is_dirty(), "and marked saved");

    let made = s.create_project_script("made").unwrap();
    edit(&mut s, &made, EDITED);
    s.execute_command_action(CommandAction::SaveAll);
    refused(&s, &root, GUIDE, NEWER, EDITED, "Save All");
    assert_eq!(text(&root, &made), EDITED, "the other script is saved");
    assert!(!s.scripts.drafts.documents[&made].is_dirty());
}

/// A starter draft Studio made where there was no file is not saved over a script an agent
/// created there before Studio saved it: Files' editable copy and an attached template.
#[test]
fn a_new_draft_is_not_saved_over_a_script_mcp_created_at_its_path() {
    type Make = fn(&mut StudioState) -> String;
    let ways: [(&str, Make); 4] = [
        ("Files' editable copy", |s| {
            s.make_editable_library_copy();
            EDITABLE_LIBRARY_COPY.to_owned()
        }),
        ("a new script opened by path", |s| {
            s.open_project_file("behaviors/new_one.pscript");
            "behaviors/new_one.pscript".to_owned()
        }),
        ("the manual's example imported", |s| {
            s.scripts.request_copy_manual_example_to_project();
            s.scripts.confirm_copy_manual_example().unwrap()
        }),
        ("an attached template", |s| {
            s.attach_behavior_template(
                SceneEntityId(2),
                BehaviorTemplateKind::TalkingCharacter,
                false,
            )
            .unwrap()
        }),
    ];
    for (how, make) in ways {
        let (_p, root) = project();
        let mut s = studio(&root);
        let rel = make(&mut s);
        assert!(!root.join(&rel).exists(), "{how}: a draft, not yet on disk");
        let mut c = Client::launch(super::command(&root, MAIN, true));
        c.call(
            "project_file_edit",
            json!({"expected_revision":"0","dry_run":false,"op":"create","path":rel}),
            true,
        );
        let created = text(&root, &rel);
        edit(&mut s, &rel, EDITED);
        s.execute_command_action(CommandAction::SaveAll);
        refused(&s, &root, &rel, &created, EDITED, how);
        let banner = s.last_error_banner.clone().unwrap();
        assert!(
            banner.contains("made it where Studio's new draft had no file"),
            "{how}"
        );
    }
}

/// Neither host writes over a script the other saved after it read it: MCP's save is refused
/// over Studio's, and after MCP reloads and saves, Studio's is refused over MCP's. MCP also
/// refuses to create or move a script over it.
#[test]
fn neither_host_writes_over_a_script_the_other_saved() {
    let (_p, root) = project();
    let mut s = studio(&root);
    let other = s.create_project_script("other").unwrap();
    let mut c = Client::launch(super::command(&root, MAIN, true));
    let read = c.call("script_read", json!({"path": GUIDE}), true);
    edit(&mut s, GUIDE, EDITED);
    s.execute_command_action(CommandAction::SaveAll);
    assert_eq!(s.last_error_banner, None);
    assert_eq!(text(&root, GUIDE), EDITED);

    let agent = "object Guide\n  # the agent's edit\nend\n";
    let script_edit = |c: &mut Client, revision: &Value, op: &str, more: Value, ok: bool| {
        let mut args =
            json!({"path": GUIDE, "expected_revision": revision, "dry_run": false, "op": op});
        for (k, v) in more.as_object().unwrap() {
            args[k] = v.clone();
        }
        c.call("script_edit", args, ok)
    };
    let mine = script_edit(
        &mut c,
        &read["draft"]["revision"],
        "text",
        json!({"text": agent}),
        true,
    );
    let refused = script_edit(&mut c, &mine["revision"], "save", json!({}), false);
    assert_eq!(refused["code"], "script_changed_on_disk", "{refused}");
    assert!(
        refused["message"]
            .as_str()
            .unwrap()
            .contains(MAP_CHANGED_ON_DISK)
    );
    assert_eq!(text(&root, GUIDE), EDITED, "Studio's save stays");
    assert_eq!(
        c.call("script_read", json!({"path": GUIDE}), true)["text"],
        EDITED
    );
    let reloaded = script_edit(&mut c, &mine["revision"], "reload", json!({}), true);
    let again = script_edit(&mut c, &reloaded["revision"], "undo", json!({}), true);
    let saved = script_edit(&mut c, &again["revision"], "save", json!({}), true);
    assert_eq!(saved["saved_as"], "written");
    assert_eq!(text(&root, GUIDE), agent);

    edit(
        &mut s,
        GUIDE,
        "object Guide\n  # Studio's second edit\nend\n",
    );
    s.execute_command_action(CommandAction::SaveAll);
    let banner = s
        .last_error_banner
        .clone()
        .expect("Studio's save is refused");
    assert!(banner.contains(MAP_CHANGED_ON_DISK), "{banner}");
    assert_eq!(text(&root, GUIDE), agent, "the agent's save stays");

    for op in [
        json!({"op":"create","path":GUIDE}),
        json!({"op":"rename","path":other,"new_name":"guide"}),
    ] {
        let mut args = op;
        args["expected_revision"] = json!("0");
        args["dry_run"] = json!(false);
        let out = c.call("project_file_edit", args, false);
        assert_eq!(out["code"], "file_operation_refused", "{out}");
        let message = out["message"].as_str().unwrap();
        assert!(message.contains("already exists"), "{message}");
    }
    assert!(root.join(&other).is_file());
    assert_eq!(text(&root, GUIDE), agent);
}

/// A script whose file did not change saves as before, byte for byte (a byte-order mark and
/// CRLF line endings kept), save after save, after Studio creates it, and after a Files rename
/// and its undo, which move the file with Studio's copy.
#[test]
fn an_unchanged_script_still_saves_byte_for_byte() {
    let (_p, root) = project();
    let crlf = "\u{feff}object Guide\r\n  # one\r\nend\r\n";
    std::fs::write(root.join(GUIDE), crlf).unwrap();
    let mut s = studio(&root);
    assert_eq!(s.scripts.drafts.documents[GUIDE].source, crlf);
    s.set_entity_property(
        SceneEntityId(2),
        "sample.npc",
        "display_name",
        json!("Ash"),
        None,
    )
    .unwrap();
    s.save_scene().unwrap();
    assert_eq!(
        text(&root, GUIDE),
        crlf,
        "a clean copy rewrites the same bytes"
    );
    for (n, how) in ["Ctrl+S", "Save All", "Save Scene"].iter().enumerate() {
        let next = format!("\u{feff}object Guide\r\n  # {n}\r\nend\r\n");
        edit(&mut s, GUIDE, &next);
        match n {
            0 => {
                s.open_project_file(GUIDE);
                s.execute_command_action(CommandAction::SaveScene);
            }
            1 => s.execute_command_action(CommandAction::SaveAll),
            _ => {
                s.open_project_file(MAIN);
                s.save_scene().unwrap();
            }
        }
        assert_eq!(s.last_error_banner, None, "{how}");
        assert_eq!(text(&root, GUIDE), next, "{how}");
        assert!(!s.scripts.drafts.documents[GUIDE].is_dirty(), "{how}");
    }

    let made = s.create_project_script("made").unwrap();
    edit(&mut s, &made, EDITED);
    s.execute_command_action(CommandAction::SaveAll);
    assert_eq!(s.last_error_banner, None, "a script Studio created");
    assert_eq!(text(&root, &made), EDITED);

    let moved = s.rename_project_file(&made, "kept").unwrap();
    edit(&mut s, &moved, NEWER);
    s.execute_command_action(CommandAction::SaveAll);
    assert_eq!(s.last_error_banner, None, "after a rename");
    assert_eq!(text(&root, &moved), NEWER);
    s.undo_file_operation().unwrap();
    edit(&mut s, &made, crlf);
    s.execute_command_action(CommandAction::SaveAll);
    assert_eq!(s.last_error_banner, None, "after its undo");
    assert_eq!(text(&root, &made), crlf);
}

/// The named next step works: closing the script's tab with Discard lets Studio's older copy
/// go, opening it again from Files loads the newer script, and that saves.
#[test]
fn discard_then_open_again_loads_the_newer_script() {
    let (_p, root) = project();
    let mut s = studio(&root);
    edit(&mut s, GUIDE, EDITED);
    std::fs::write(root.join(GUIDE), NEWER).unwrap();
    s.open_project_file(GUIDE);
    s.execute_command_action(CommandAction::SaveScene);
    refused(&s, &root, GUIDE, NEWER, EDITED, "Ctrl+S");
    let at = tab(&s, GUIDE);
    s.request_close_tab(at);
    s.force_discard_and_close_tab(at);
    assert_eq!(read_script_recovery(&root, GUIDE, Some(NEWER)), None);
    s.open_project_file(GUIDE);
    assert_eq!(s.scripts.drafts.documents[GUIDE].source, NEWER);
    assert!(!s.scripts.drafts.documents[GUIDE].is_dirty());
    edit(&mut s, GUIDE, EDITED);
    s.execute_command_action(CommandAction::SaveScene);
    assert_eq!(s.last_error_banner, None);
    assert_eq!(text(&root, GUIDE), EDITED);

    // A script whose file did not change still returns to Studio's saved copy on Discard.
    edit(&mut s, GUIDE, NEWER);
    let at = tab(&s, GUIDE);
    s.request_close_tab(at);
    s.force_discard_and_close_tab(at);
    assert_eq!(s.scripts.drafts.documents[GUIDE].source, EDITED);
}

/// With no project open, Save Scene As into another folder takes the map's scripts with it, and
/// what it wrote there is the scripts' own: their next save there is not refused.
#[test]
fn a_loose_map_saved_into_another_folder_keeps_saving_its_scripts() {
    let (_p, root) = project();
    let there = tempfile::tempdir().unwrap();
    let there = there.path().canonicalize().unwrap();
    let mut s = StudioState::new_with_sample();
    s.open_scene_from(&root.join(MAIN)).unwrap();
    assert!(s.files.project_root.is_none());
    edit(&mut s, GUIDE, EDITED);
    s.save_scene_to(&there.join(MAIN)).unwrap();
    assert_eq!(text(&there, GUIDE), EDITED);
    edit(&mut s, GUIDE, NEWER);
    s.save_scene().unwrap();
    assert_eq!(s.last_error_banner, None);
    assert_eq!(text(&there, GUIDE), NEWER);
    assert_eq!(text(&root, GUIDE), text(meadowbrook_copy().path(), GUIDE));
}
