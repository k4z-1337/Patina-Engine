//! A created map is a Files action. Only a later explicit open changes the shared map.
use super::studio_hosts::{MAIN, agent, pump_while, revision, studio_sharing_meadowbrook};
use super::{Client, command};
use engine_session::SESSION_DIR_ENV;
use glam::IVec2;
use serde_json::{Value, json};
use std::fs;

const CABIN: &str = "scenes/cabin.scene.json";

fn new_scene() -> Value {
    json!({"op":"new_scene","new_name":"Cabin","tile_size":32})
}

fn edit(c: &mut Client, mut args: Value, dry: bool, ok: bool) -> Value {
    args["expected_revision"] = revision(c);
    args["dry_run"] = json!(dry);
    c.call("project_file_edit", args, ok)
}

#[test]
fn hosted_creation_checks_the_callers_grant_map_revision_and_lease() {
    let (_p, sessions, root, mut studio, writer) = studio_sharing_meadowbrook();
    let mut cmd = command(&root, MAIN, false);
    cmd.env(SESSION_DIR_ENV, sessions.path().join("s"));
    let reader = pump_while(&mut studio, || Client::launch_as(cmd, "reader"));
    let (reader, ()) = agent(&mut studio, reader, |c| {
        assert_eq!(edit(c, new_scene(), true, true)["path"], CABIN);
        assert_eq!(
            edit(c, new_scene(), false, false)["code"],
            "permission_denied"
        );
    });
    drop(reader);
    let held = studio.lease_command("acquire", None, false).unwrap();
    let (writer, ()) = agent(&mut studio, writer, |c| {
        assert_eq!(edit(c, new_scene(), false, false)["code"], "lease_held");
    });
    studio
        .lease_command("release", held["lease"]["lease_id"].as_str(), false)
        .unwrap();
    let before = studio.doc.clone();
    let rev = studio.undo.revision();
    let (_writer, ()) = agent(&mut studio, writer, |c| {
        let mut stale = new_scene();
        stale["expected_revision"] = json!(u64::MAX.to_string());
        stale["dry_run"] = json!(false);
        assert_eq!(
            c.call("project_file_edit", stale, false)["code"],
            "revision_conflict"
        );
        assert!(!root.join(CABIN).exists());
        let made = edit(c, new_scene(), false, true);
        assert_eq!(made["path"], CABIN);
        assert_eq!(made["scene"], MAIN);
        assert_eq!(made["revision"], rev.to_string());
        let history = c.call("history_list", json!({}), true);
        let action = history["actions"].as_array().unwrap().last().unwrap();
        assert_eq!(action["tool"], "project_file_edit");
        assert_eq!(action["actor"], "stdio:test-studio");
        assert_eq!(action["revision"], made["revision"]);
    });
    assert!(root.join(CABIN).is_file());
    assert_eq!(studio.doc, before);
    assert_eq!(studio.undo.revision(), rev);
    assert!(!studio.undo.is_dirty());
    assert!(studio.undo_file_operation().unwrap().is_some());
    assert!(!root.join(CABIN).exists());
}

#[test]
fn new_scene_reports_document_busy_for_a_parked_map_removed_on_disk() {
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    let north = "scenes/north.scene.json";
    studio.open_project_file(north);
    studio
        .paint_specific_tile_at("Ground", IVec2::splat(40), 4, None)
        .unwrap();
    let edited = studio.doc.clone();
    let rev = studio.undo.revision();
    studio.open_project_file(MAIN);
    assert!(studio.is_project_path_dirty(north));
    fs::remove_file(root.join(north)).unwrap();
    studio.last_error_banner = Some("Existing Studio message".into());
    let (_c, refusals) = agent(&mut studio, c, |c| {
        let before = c.call("history_list", json!({}), true);
        [true, false].map(|dry| {
            let op = json!({"op":"new_scene","new_name":"North","tile_size":32});
            let error = edit(c, op, dry, false);
            assert!(!root.join(north).exists());
            assert_eq!(c.call("history_list", json!({}), true), before);
            error
        })
    });
    for error in refusals {
        assert_eq!(error["code"], "document_busy", "{error}");
        assert_eq!(error["path"], north);
    }
    assert_eq!(
        studio.last_error_banner.as_deref(),
        Some("Existing Studio message")
    );
    assert!(studio.files.file_undo_stack.is_empty());
    studio.open_project_file(north);
    assert_eq!(studio.doc, edited);
    assert_eq!(studio.undo.revision(), rev);
    assert!(studio.undo.is_dirty());
}

#[test]
fn shared_then_parked_map_cannot_be_unlinked_by_undoing_creation() {
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    let (c, ()) = agent(&mut studio, c, |c| {
        edit(c, new_scene(), false, true);
        let opened = edit(c, json!({"op":"open","path":CABIN}), false, true);
        assert_eq!(opened["scene"], CABIN);
        edit(c, json!({"op":"undo"}), false, false);
        edit(c, json!({"op":"open","path":MAIN}), false, true);
    });
    let disk = fs::read(root.join(CABIN)).unwrap();
    studio.open_project_file(CABIN);
    assert!(studio.scene_path.ends_with(CABIN));
    studio
        .paint_specific_tile_at("Ground", IVec2::ZERO, 4, None)
        .unwrap();
    let edited = studio.doc.clone();
    let rev = studio.undo.revision();
    studio.open_project_file(MAIN);
    assert!(studio.is_project_path_dirty(CABIN));
    let (_c, ()) = agent(&mut studio, c, |c| {
        edit(c, new_scene(), false, false);
        edit(c, json!({"op":"undo"}), false, false);
    });
    assert!(studio.undo_file_operation().is_err());
    assert_eq!(fs::read(root.join(CABIN)).unwrap(), disk);
    studio.open_project_file(CABIN);
    assert_eq!(studio.doc, edited);
    assert_eq!(studio.undo.revision(), rev);
    assert!(studio.undo.is_dirty());
}

#[test]
fn hosted_sample_open_is_playable_when_studio_activates_the_parked_tab() {
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    let map = "scenes/trial_courtyard.scene.json";
    let (_c, ()) = agent(&mut studio, c, |c| {
        let sample = json!({"op":"sample","template":"trial_courtyard"});
        assert_eq!(edit(c, sample, false, true)["path"], map);
        let opened = edit(c, json!({"op":"open","path":map}), false, true);
        assert_eq!(opened["scene"], map);
    });
    assert!(studio.scene_path.ends_with(MAIN));
    studio.open_project_file(map);
    assert!(studio.scene_path.ends_with(map));
    studio.start_play().unwrap();
    let running = &studio.pie.as_ref().unwrap().running_script_revs;
    for script in [
        "behaviors/steward_trial.pscript",
        "behaviors/milestone_ledger.pscript",
    ] {
        let draft = &studio.scripts.drafts.documents[script];
        assert_eq!(draft.source, fs::read_to_string(root.join(script)).unwrap());
        assert_eq!(running[script], draft.draft_rev);
    }
    studio.stop_play();
}

#[test]
fn studio_and_agent_share_one_undo_for_the_whole_sample() {
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    let paths = [
        "scenes/trial_courtyard.scene.json",
        "behaviors/steward_trial.pscript",
        "behaviors/milestone_ledger.pscript",
    ]
    .map(|p| root.join(p));
    let (c, ()) = agent(&mut studio, c, |c| {
        let sample = json!({"op":"sample","template":"trial_courtyard"});
        edit(c, sample.clone(), true, true);
        assert!(paths.iter().all(|p| !p.exists()));
        edit(c, sample, false, true);
    });
    assert!(paths.iter().all(|p| p.is_file()));
    let original = fs::read(&paths[2]).unwrap();
    fs::write(&paths[2], b"changed externally").unwrap();
    studio.last_error_banner = Some("Existing Studio message".into());
    let (c, ()) = agent(&mut studio, c, |c| {
        edit(c, json!({"op":"undo"}), false, false);
    });
    assert_eq!(
        studio.last_error_banner.as_deref(),
        Some("Existing Studio message")
    );
    studio.last_error_banner = None;
    assert!(studio.undo_file_operation().is_err());
    assert!(
        studio
            .last_error_banner
            .as_deref()
            .is_some_and(|banner| { banner.contains("behaviors/milestone_ledger.pscript") }),
        "Studio must explain which file blocked Undo: {:?}",
        studio.last_error_banner
    );
    assert!(paths.iter().all(|p| p.is_file()));
    assert_eq!(fs::read(&paths[2]).unwrap(), b"changed externally");
    fs::write(&paths[2], original).unwrap();
    let (_c, ()) = agent(&mut studio, c, |c| {
        edit(c, json!({"op":"undo"}), false, true);
    });
    assert!(paths.iter().all(|p| !p.exists()));
    assert!(studio.files.file_undo_stack.is_empty());
}

#[test]
fn hosted_ldtk_import_preserves_the_source_and_the_dirty_authoring_tab() {
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    let source = json!({"defaultGridSize":32,"levels":[
        {"identifier":"East","layerInstances":[]},{"identifier":"West","layerInstances":[]}
    ]})
    .to_string();
    fs::write(root.join("world.ldtk"), &source).unwrap();
    studio.open_project_file("scenes/north.scene.json");
    studio
        .paint_specific_tile_at("Ground", IVec2::splat(40), 4, None)
        .unwrap();
    let dirty = studio.doc.clone();
    let (_c, ()) = agent(&mut studio, c, |c| {
        #[cfg(unix)]
        {
            let outside = tempfile::tempdir().unwrap();
            let external = outside.path().join("other.ldtk");
            fs::write(&external, &source).unwrap();
            std::os::unix::fs::symlink(external, root.join("link.ldtk")).unwrap();
            edit(
                c,
                json!({"op":"import_ldtk","path":"link.ldtk"}),
                false,
                false,
            );
            assert!(!root.join("scenes/east.scene.json").exists());
        }
        let imported = edit(
            c,
            json!({"op":"import_ldtk","path":"world.ldtk","level":"West"}),
            false,
            true,
        );
        assert_eq!(imported["scene"], MAIN);
        assert_eq!(imported["path"], "scenes/west.scene.json");
    });
    let target = root.join("scenes/west.scene.json");
    assert_eq!(
        engine_scene::SceneDocument::load_from_path(&target)
            .unwrap()
            .name,
        "West"
    );
    assert!(studio.undo_file_operation().unwrap().is_some());
    assert!(!target.exists());
    assert_eq!(fs::read_to_string(root.join("world.ldtk")).unwrap(), source);
    assert_eq!(studio.doc, dirty);
    assert!(studio.undo.is_dirty());
}

#[test]
fn hosted_undo_and_studio_name_the_unreadable_map_and_allow_retry() {
    let south = "scenes/south.scene.json";
    let (_p, _s, root, mut studio, c) =
        super::studio_hosts::studio_sharing_meadowbrook_with(|root| {
            fs::copy(root.join(MAIN), root.join(south)).unwrap();
        });
    let (c, ()) = agent(&mut studio, c, |c| {
        let sample = json!({"op":"sample","template":"trial_courtyard"});
        for dry in [true, false] {
            let report = edit(c, sample.clone(), dry, true);
            assert_eq!(report["created_scripts"], report["scripts"]);
            assert_eq!(report["reused_scripts"], json!([]));
        }
    });
    fs::write(root.join(south), [0xff]).unwrap();
    let (_c, ()) = agent(&mut studio, c, |c| {
        for dry in [true, false] {
            let error = edit(c, json!({"op":"undo"}), dry, false);
            assert_eq!(
                error["code"], "project.references.map_unreadable",
                "{error}"
            );
            assert_eq!(error["path"], south);
        }
    });
    assert!(studio.undo_file_operation().is_err());
    let banner = studio.last_error_banner.as_deref().unwrap();
    assert!(
        banner.contains(south) && banner.contains("retry Undo"),
        "{banner}"
    );
    let script = root.join("behaviors/steward_trial.pscript");
    assert!(script.is_file());
    assert_eq!(studio.files.file_undo_stack.len(), 1);
    fs::copy(root.join(MAIN), root.join(south)).unwrap();
    studio.undo_file_operation().unwrap();
    assert!(!script.exists());
    assert!(studio.files.file_undo_stack.is_empty());
}
