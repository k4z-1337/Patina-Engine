//! A headless host keeps the history of the map an agent can return to.
use super::{Client, initial, meadowbrook, paint, project_upgrade, rename_references::tree};
use serde_json::{Value, json};
use std::fs;

const A: &str = "scenes/meadowbrook.scene.json";
const B: &str = "scenes/north.scene.json";
const C: &str = "scenes/south.scene.json";

fn history(c: &mut Client) -> Value {
    c.call("history_list", json!({}), true)
}

fn switch(c: &mut Client, path: &str) -> Value {
    let before = history(c)["revision"].clone();
    let reply = c.call(
        "project_file_edit",
        json!({"op":"open","path":path,"expected_revision":before,"dry_run":false}),
        true,
    );
    assert_eq!(reply["scene"], path);
    assert_eq!(reply["dirty"], false);
    assert_eq!(reply["dry_run"], false);
    assert_eq!(reply["changed"], true);
    let number = |v: &Value| v.as_str().unwrap().parse::<u64>().unwrap();
    assert!(number(&reply["revision"]) > number(&before));
    assert_eq!(history(c)["revision"], reply["revision"]);
    reply["revision"].clone()
}

/// Undo to the saved state. A check of just the dirty flag or undo count
/// would now miss all the history that needs preserving.
fn parked_redo(c: &mut Client) -> Value {
    let before = history(c)["revision"].clone();
    let edit = c.call(
        "transaction_apply",
        json!({"expected_revision":before,"label":"Paint","dry_run":false,"edits":[paint("Ground")]}),
        true,
    );
    c.call("undo", json!({"expected_revision":edit["revision"]}), true);
    assert_eq!(c.call("session_info", json!({}), true)["dirty"], false);
    let a = history(c);
    assert_eq!(a["redo_entries"]["listed"][0]["entry"], edit["entry"]);
    switch(c, B);
    assert_eq!(history(c)["redo_count"], 0);
    a
}

fn return_and_redo(c: &mut Client, a: &Value) {
    let revision = switch(c, A);
    assert_eq!(history(c)["redo_entries"], a["redo_entries"]);
    let stale = c.call("redo", json!({"expected_revision":a["revision"]}), false);
    assert_eq!(stale["code"], "revision_conflict");
    let redo = c.call("redo", json!({"expected_revision":revision}), true);
    assert_eq!(redo["entry"], a["redo_entries"]["listed"][0]["entry"]);
    let tile = c.call("tile_get", json!({"layer":"Ground","cell":[-17,3]}), true);
    assert_eq!(tile["tile"], 7);
}

#[test]
fn document_open_preserves_both_histories_and_refuses_eviction_for_a_third() {
    let project = meadowbrook::meadowbrook_copy();
    let root = project.path();
    for map in [B, C] {
        initial().save_to_path(&root.join(map)).unwrap();
    }
    let mut c = meadowbrook::open(root, true);
    let a = parked_redo(&mut c);
    let rev = history(&mut c)["revision"].clone();
    let b = c.call(
        "transaction_apply",
        json!({"expected_revision":rev,"label":"North","dry_run":false,"edits":[paint("Ground")]}),
        true,
    );
    c.call(
        "scene_save",
        json!({"expected_revision":b["revision"]}),
        true,
    );
    let before = history(&mut c);
    for dry in [true, false] {
        let refused = c.call(
            "project_file_edit",
            json!({"op":"open","path":C,"expected_revision":b["revision"],"dry_run":dry}),
            false,
        );
        assert_eq!(refused["code"], "document_busy");
        assert_eq!(history(&mut c), before);
    }
    return_and_redo(&mut c, &a);
    let rev = history(&mut c)["revision"].clone();
    c.call("undo", json!({"expected_revision":rev}), true);
    let rev = switch(&mut c, B);
    let undone = c.call("undo", json!({"expected_revision":rev}), true);
    assert_eq!(undone["entry"], b["entry"]);
    assert_eq!(c.call("session_info", json!({}), true)["dirty"], true);
}

#[test]
fn document_open_refuses_dirty_or_externally_changed_outgoing_map() {
    let project = meadowbrook::meadowbrook_copy();
    let root = project.path();
    initial().save_to_path(&root.join(B)).unwrap();
    let mut c = meadowbrook::open(root, true);
    let original = fs::read(root.join(A)).unwrap();
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Paint","dry_run":false,"edits":[paint("Ground")]}),
        true,
    );
    for code in ["document_dirty", "external_change"] {
        let before = history(&mut c);
        let disk = tree(root);
        for dry in [true, false] {
            let refused = c.call(
                "project_file_edit",
                json!({"op":"open","path":B,"expected_revision":before["revision"],"dry_run":dry}),
                false,
            );
            assert_eq!(refused["code"], code, "{refused}");
            assert_eq!(c.call("session_info", json!({}), true)["scene"], A);
            assert_eq!(history(&mut c), before);
            assert_eq!(tree(root), disk);
        }
        if code == "document_dirty" {
            c.call(
                "undo",
                json!({"expected_revision":before["revision"]}),
                true,
            );
            initial().save_to_path(&root.join(A)).unwrap();
        }
    }
    fs::write(root.join(A), original).unwrap();
    let a = history(&mut c);
    switch(&mut c, B);
    return_and_redo(&mut c, &a);
}

#[test]
fn document_open_rechecks_retained_disk_baseline_without_refreshing_it_on_refusal() {
    let project = meadowbrook::meadowbrook_copy();
    let root = project.path();
    initial().save_to_path(&root.join(B)).unwrap();
    let mut c = meadowbrook::open(root, true);
    let a = parked_redo(&mut c);
    let before = history(&mut c);
    let original = fs::read(root.join(A)).unwrap();
    initial().save_to_path(&root.join(A)).unwrap();
    let changed = tree(root);
    for dry in [true, false] {
        let refused = c.call(
            "project_file_edit",
            json!({"op":"open","path":A,"expected_revision":before["revision"],"dry_run":dry}),
            false,
        );
        assert_eq!(refused["code"], "external_change");
        assert_eq!(c.call("session_info", json!({}), true)["scene"], B);
        assert_eq!(history(&mut c), before);
        assert_eq!(tree(root), changed);
    }
    fs::write(root.join(A), original).unwrap();
    return_and_redo(&mut c, &a);
}

#[test]
fn document_open_preserves_file_undo_until_its_renamed_map_is_active_again() {
    let project = meadowbrook::meadowbrook_copy();
    let root = project.path();
    initial().save_to_path(&root.join(B)).unwrap();
    let mut c = meadowbrook::open(root, true);
    let moved = c.call(
        "project_file_edit",
        json!({"op":"rename","path":A,"new_name":"village","expected_revision":"0","dry_run":false}),
        true,
    );
    let village = "scenes/village.scene.json";
    assert_eq!(moved["scene"], village);
    let a = parked_redo(&mut c);
    let before = c.call("project_files", json!({}), true);
    assert!(!before["undo"].is_null());
    let disk = tree(root);
    for dry in [true, false] {
        let refused = c.call(
            "project_file_edit",
            json!({"op":"undo","expected_revision":before["revision"],"dry_run":dry}),
            false,
        );
        assert_eq!(refused["code"], "document_busy");
        assert_eq!(c.call("project_files", json!({}), true), before);
        assert_eq!(tree(root), disk);
    }
    let rev = switch(&mut c, village);
    let restored = c.call(
        "project_file_edit",
        json!({"op":"undo","expected_revision":rev,"dry_run":false}),
        true,
    );
    assert_eq!(restored["scene"], A);
    assert!(root.join(A).is_file());
    assert!(!root.join(village).exists());
    assert_eq!(history(&mut c)["redo_entries"], a["redo_entries"]);
}

#[test]
fn document_open_protects_retained_redo_from_file_actions_and_upgrade() {
    let project = project_upgrade::preview_meadowbrook();
    let root = project.path();
    initial().save_to_path(&root.join(B)).unwrap();
    let mut c = meadowbrook::open(root, true);
    let a = parked_redo(&mut c);
    let before = history(&mut c);
    let files = c.call("project_files", json!({}), true);
    let original = tree(root);
    for mut args in [
        json!({"op":"rename","path":A,"new_name":"village"}),
        json!({"op":"trash","path":A}),
        json!({"op":"rename","path":"behaviors/guide.pscript","new_name":"mentor"}),
    ] {
        args["expected_revision"] = before["revision"].clone();
        args["dry_run"] = json!(false);
        let refused = c.call("project_file_edit", args, false);
        assert_eq!(refused["code"], "document_busy", "{refused}");
        assert_eq!(c.call("project_files", json!({}), true), files);
        assert_eq!(tree(root), original);
    }
    let plan = c.call("project_upgrade", json!({"operation":"dry_run"}), true);
    assert!(plan["plan"]["plan_id"].is_string());
    let refused = c.call(
        "project_upgrade",
        json!({"operation":"apply","plan_id":plan["plan"]["plan_id"]}),
        false,
    );
    assert_eq!(refused["code"], "document_busy");
    assert_eq!(tree(root), original);
    assert_eq!(history(&mut c), before);
    return_and_redo(&mut c, &a);
}

#[test]
fn document_open_keeps_a_distinct_origin_for_each_history() {
    let project = meadowbrook::meadowbrook_copy();
    initial().save_to_path(&project.path().join(B)).unwrap();
    let mut c = meadowbrook::open(project.path(), true);
    let mut open = |path| {
        let revision = history(&mut c)["revision"].clone();
        let result = c.call(
            "project_file_edit",
            json!({"op":"open","path":path,"expected_revision":revision,"dry_run":false}),
            true,
        );
        result["origin"].as_str().unwrap().parse::<u64>().unwrap()
    };
    let first = open(A);
    let second = open(B);
    assert_ne!(first, second);
    assert_eq!(open(A), first);
    assert_eq!(open(B), second);
}

#[test]
fn document_open_reports_resets_only_on_switch_and_retires_old_run_ids() {
    let root = tempfile::tempdir().unwrap();
    let data = tempfile::tempdir().unwrap();
    for path in ["map.scene.json", "other.scene.json"] {
        initial().save_to_path(&root.path().join(path)).unwrap();
    }
    let mut cmd = super::command(root.path(), "map.scene.json", true);
    cmd.arg("--execute")
        .env("PATINA_DEBUG_DATA_ROOT", data.path());
    let mut c = Client::launch(cmd);
    let run = json!({"scenario":"trigger-corridor","profile":true});
    let ai = json!({"role":"guard","ticks":1});
    let profile = c.call("playtest_bot_run", run.clone(), true);
    let simulation = c.call("ai_simulate", ai.clone(), true);
    let page = json!({"run_id":profile["run_id"]});
    let explain = json!({"run_id":simulation["run_id"],"tick":1});
    c.call("debug_session", json!({"op":"start"}), true);
    let open = |path: &str, dry_run| json!({"op":"open","path":path,"expected_revision":"0","dry_run":dry_run});
    let same = c.call("project_file_edit", open("map.scene.json", false), true);
    let preview = c.call("project_file_edit", open("other.scene.json", true), true);
    assert!(same.get("reset").is_none() && preview.get("reset").is_none());
    c.call("debug_session", json!({"op":"freeze"}), true);
    c.call("profile_get", page.clone(), true);
    c.call("ai_explain", explain.clone(), true);
    let switched = c.call("project_file_edit", open("other.scene.json", false), true);
    assert_eq!(
        c.call("debug_session", json!({"op":"stop"}), true)["stopped"],
        false
    );
    for fresh in [false, true] {
        if fresh {
            c.call("playtest_bot_run", run.clone(), true);
            c.call("ai_simulate", ai.clone(), true);
        }
        assert_eq!(
            c.call("profile_get", page.clone(), false)["code"],
            "no_capture"
        );
        assert_eq!(
            c.call("ai_explain", explain.clone(), false)["code"],
            "run_not_found"
        );
    }
    assert_eq!(switched["reset"], json!(["debugger", "playtest", "ai"]));
    assert_eq!(preview["would_reset"], switched["reset"]);
}
