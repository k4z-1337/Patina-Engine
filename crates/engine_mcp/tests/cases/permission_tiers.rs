//! The destructive permission tier (ADR-0014 (e)) over MCP: which tools can run a destructive
//! command, the tier each call reports in its dry run and its result, the audit entry, docs,
//! and that a destructive change is still undone like any other.
use super::{Client, command, meadowbrook::meadowbrook_copy};
use serde_json::{Value, json};

const MAP: &str = "scenes/meadowbrook.scene.json";

fn annotations(c: &mut Client) -> Vec<(String, bool, bool)> {
    c.rpc("tools/list", json!({}))["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| {
            (
                t["name"].as_str().unwrap().to_owned(),
                // Left out when they do not apply or are MCP's default: readOnlyHint false;
                // destructiveHint on a read-only tool.
                t["annotations"]["readOnlyHint"].as_bool().unwrap_or(false),
                t["annotations"]["destructiveHint"]
                    .as_bool()
                    .unwrap_or(false),
            )
        })
        .collect()
}

fn revision(c: &mut Client) -> String {
    c.call("history_list", json!({}), true)["revision"]
        .as_str()
        .unwrap()
        .to_owned()
}

/// Every tool says it touches no outside world, and a writable tool always says whether it
/// is destructive (MCP's default would be yes); a read-only tool leaves that out.
#[test]
fn annotations_differ_from_mcp_defaults_only_where_they_must() {
    let project = meadowbrook_copy();
    let mut writer = Client::launch(command(project.path(), MAP, true));
    for tool in writer.rpc("tools/list", json!({}))["result"]["tools"]
        .as_array()
        .unwrap()
    {
        let a = &tool["annotations"];
        assert_eq!(a["openWorldHint"], false, "{tool}");
        if a["readOnlyHint"] == true {
            assert!(a.get("destructiveHint").is_none(), "{tool}");
        } else {
            assert!(a.get("readOnlyHint").is_none(), "{tool}");
            assert!(a["destructiveHint"].is_boolean(), "{tool}");
        }
    }
}

#[test]
fn destructive_tools_are_advertised_only_to_a_writer() {
    let project = meadowbrook_copy();
    let mut writer = Client::launch(command(project.path(), MAP, true));
    let destructive: Vec<String> = annotations(&mut writer)
        .into_iter()
        .filter(|(_, _, d)| *d)
        .map(|(n, ..)| n)
        .collect();
    let mut sorted = destructive.clone();
    sorted.sort();
    assert_eq!(
        sorted,
        [
            "debug_pins",
            "project_file_edit",
            "project_upgrade",
            "session_lease",
            "sound_loop",
            "transaction_apply"
        ]
    );
    drop(writer);
    // A read-only session can only preview: nothing it lists is destructive.
    let mut reader = Client::launch(command(project.path(), MAP, false));
    let tools = annotations(&mut reader);
    assert!(tools.iter().any(|(name, ..)| name == "session_lease"));
    for (name, read_only, destructive) in tools {
        assert!(!destructive, "{name}");
        if matches!(name.as_str(), "transaction_apply" | "session_lease") {
            assert!(read_only);
        }
    }
}

#[test]
fn a_delete_reports_and_audits_the_destructive_tier_and_undoes() {
    let project = meadowbrook_copy();
    let mut c = Client::launch(command(project.path(), MAP, true));
    let rev = revision(&mut c);
    let spawned = c.call(
        "transaction_apply",
        json!({"expected_revision":rev,"label":"Add a rock","dry_run":false,"edits":[
            {"op":"entity.spawn","position":[3.0,4.0],"name":"Rock"}]}),
        true,
    );
    assert_eq!(spawned["tier"], "write");
    let rock = spawned["created_entities"][0].as_str().unwrap().to_owned();

    let rev = revision(&mut c);
    let edits = json!([{"op":"entity.delete","entity":rock}]);
    let preview = c.call(
        "transaction_apply",
        json!({"expected_revision":rev,"label":"Remove the rock","dry_run":true,"edits":edits}),
        true,
    );
    assert_eq!(preview["tier"], "destructive", "{preview}");
    assert!(c.call("entity_get", json!({"entity":rock}), true)["entity"] == rock);
    let applied = c.call(
        "transaction_apply",
        json!({"expected_revision":rev,"label":"Remove the rock","dry_run":false,"edits":edits}),
        true,
    );
    assert_eq!(applied["tier"], "destructive");
    c.call("entity_get", json!({"entity":rock}), false);

    let history = c.call("history_list", json!({}), true);
    let audit: Vec<(Value, Value)> = history["actions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| (e["label"].clone(), e["tier"].clone()))
        .collect();
    assert_eq!(
        audit,
        [
            (json!("Add a rock"), json!("write")),
            (json!("Remove the rock"), json!("destructive"))
        ],
        "{history}"
    );

    let undone = c.call(
        "undo",
        json!({"expected_revision":history["revision"]}),
        true,
    );
    assert_eq!(undone["label"], "Remove the rock");
    assert_eq!(
        c.call("entity_get", json!({"entity":rock}), true)["entity"],
        rock
    );
    let history = c.call("history_list", json!({}), true);
    assert_eq!(
        history["actions"].as_array().unwrap().last().unwrap()["tier"],
        "write",
        "an undo is a write"
    );
}

#[test]
fn trash_is_destructive_and_rename_is_a_write() {
    let project = meadowbrook_copy();
    let mut c = Client::launch(command(project.path(), MAP, true));
    let rev = revision(&mut c);
    let preview = c.call(
        "project_file_edit",
        json!({"expected_revision":rev,"dry_run":true,"op":"trash","path":"behaviors/guide.pscript"}),
        true,
    );
    assert_eq!(preview["tier"], "destructive");
    let renamed = c.call(
        "project_file_edit",
        json!({"expected_revision":rev,"dry_run":true,"op":"rename","path":"behaviors/guide.pscript","new_name":"helper.pscript"}),
        true,
    );
    assert_eq!(renamed["tier"], "write");
}

#[test]
fn docs_search_lists_the_destructive_commands() {
    let project = meadowbrook_copy();
    let mut c = Client::launch(command(project.path(), MAP, false));
    let hits = c.call("docs_search", json!({"query":"destructive"}), true)["matches"].clone();
    let commands: Vec<(&str, &str)> = hits
        .as_array()
        .unwrap()
        .iter()
        .filter(|h| h["tier"] == "destructive")
        .map(|h| (h["command"].as_str().unwrap(), h["tool"].as_str().unwrap()))
        .collect();
    assert_eq!(
        commands,
        [
            ("debug_pin.trash", "debug_pins"),
            ("entity.delete", "transaction_apply"),
            ("file.trash", "project_file_edit"),
            ("project.upgrade.apply", "project_upgrade"),
            ("project.upgrade.restore", "project_upgrade"),
            ("session.lease.break", "session_lease"),
            ("sound_loop.discard", "sound_loop")
        ]
    );
    let trash = c.call("docs_search", json!({"query":"trash"}), true)["matches"].clone();
    assert!(
        trash
            .as_array()
            .unwrap()
            .iter()
            .any(|h| h["command"] == "file.trash")
    );
}

/// Moving a pin to Trash is destructive in its dry run, its result and the audit, under the
/// same --write grant (Peter, hub #4836); restore, undo and redo are writes.
#[test]
fn pin_trash_is_destructive_and_restore_undo_redo_are_writes() {
    let project = meadowbrook_copy();
    let data = tempfile::tempdir().unwrap();
    let mut cmd = command(project.path(), MAP, true);
    cmd.env("PATINA_DEBUG_DATA_ROOT", data.path());
    let mut c = Client::launch(cmd);
    let created = c.call(
        "debug_pins",
        json!({"op":"create","note":"Fence gap"}),
        true,
    );
    assert_eq!(created["tier"], "write", "{created}");
    let id = created["id"].as_str().unwrap().to_owned();
    let actor = created["actor"].as_str().unwrap().to_owned();
    let change = |c: &mut Client, op: &str, revision: &str, dry_run: bool| {
        let mut args = json!({"op":op,"expected_pins_revision":revision,"dry_run":dry_run});
        if matches!(op, "trash" | "restore") {
            args["id"] = json!(id);
        }
        c.call("debug_pins", args, true)
    };
    let preview = change(&mut c, "trash", "1", true);
    assert_eq!(
        (&preview["tier"], &preview["mutated"], &preview["command"]),
        (
            &json!("destructive"),
            &json!(false),
            &json!("debug_pin.trash")
        ),
        "{preview}"
    );
    let trashed = change(&mut c, "trash", "1", false);
    assert_eq!(trashed["tier"], "destructive", "{trashed}");
    assert_eq!(trashed["trashed"], true);
    for (op, revision) in [("restore", "2"), ("undo", "3"), ("redo", "4")] {
        let preview = change(&mut c, op, revision, true);
        assert_eq!(preview["tier"], "write", "{op} preview: {preview}");
        let done = change(&mut c, op, revision, false);
        assert_eq!(done["tier"], "write", "{op}: {done}");
        assert_eq!(done["pins_revision"].as_str().unwrap(), {
            let next: u64 = revision.parse().unwrap();
            (next + 1).to_string()
        });
    }
    let history = c.call("history_list", json!({}), true);
    let audit: Vec<_> = history["actions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|a| a["tool"] == "debug_pins")
        .map(|a| {
            assert_eq!(a["actor"], actor.as_str(), "{a}");
            assert_eq!(a["id"], id.as_str(), "{a}");
            (
                a["tier"].as_str().unwrap().to_owned(),
                a["command"].as_str().unwrap().to_owned(),
                a["pins_revision"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    let expected = [
        ("write", "debug_pin.create", "1"),
        ("destructive", "debug_pin.trash", "2"),
        ("write", "debug_pin.restore", "3"),
        ("write", "debug_pin.undo", "4"),
        ("write", "debug_pin.redo", "5"),
    ]
    .map(|(t, c, r)| (t.to_owned(), c.to_owned(), r.to_owned()));
    assert_eq!(audit, expected, "{history}");
}
