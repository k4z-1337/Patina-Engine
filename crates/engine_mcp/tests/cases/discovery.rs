//! Real stdio sessions, using an ordinary initialize request unless a test
//! explicitly opts in to a different catalogue.
use super::{Client, batch, command, initial, paint};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::Path};

fn client(root: &Path, write: bool, execute: bool, archive: bool, mode: Option<&str>) -> Client {
    let mut cmd = command(root, "map.scene.json", write);
    if execute {
        cmd.arg("--execute");
    }
    if archive {
        cmd.args(["--save-archive", "open.sav"]);
    }
    let capabilities = mode.map_or_else(
        || json!({}),
        |mode| json!({"experimental":{"patina":{"toolSurface":mode}}}),
    );
    Client::with_capabilities(cmd, "catalogue", capabilities)
}

fn tools(page: &Value) -> &[Value] {
    assert!(
        page.to_string().len() < 32768,
        "tools/list exceeds one frame"
    );
    page["result"]["tools"].as_array().unwrap()
}

#[test]
fn workflow_is_one_small_page_and_every_specialist_is_callable_by_name() {
    let root = tempfile::tempdir().unwrap();
    initial()
        .save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    let mut c = client(root.path(), true, true, false, None);
    let page = c.rpc("tools/list", json!({}));
    let names = tools(&page)
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        [
            "session_info",
            "scene_summary",
            "schema_describe",
            "transaction_apply",
            "scene_validate",
            "game_frame",
            "playtest_bot_run",
            "scene_save",
            "docs_search",
            "tool_search"
        ]
    );
    assert!(page["result"].get("nextCursor").is_none());
    let hit = c.call("tool_search", json!({"name":"tile_get"}), true);
    assert_eq!(hit["total"], 1);
    let tool = &hit["matches"][0];
    assert_eq!(tool["name"], "tile_get");
    assert_eq!(tool["inputSchema"]["properties"]["layer"]["type"], "string");
    assert_eq!(tool["annotations"]["readOnlyHint"], true);
    let args = json!({"layer":"Ground","cell":[-17,3]});
    let name = tool["name"].as_str().unwrap();
    assert_eq!(c.call(name, args.clone(), true)["tile"], 0);
    let mut edit = batch(json!([paint("Ground")]));
    edit["dry_run"] = json!(true);
    edit.as_object_mut().unwrap().remove("idempotency_key");
    c.call("transaction_apply", edit.clone(), true);
    assert_eq!(c.call(name, args.clone(), true)["tile"], 0);
    edit["dry_run"] = json!(false);
    c.call("transaction_apply", edit, true);
    assert_eq!(c.call(name, args.clone(), true)["tile"], 7);
    let undo = c.call("tool_search", json!({"name":"undo"}), true);
    c.call(
        undo["matches"][0]["name"].as_str().unwrap(),
        json!({"expected_revision":"1"}),
        true,
    );
    assert_eq!(c.call(name, args, true)["tile"], 0);
    let op = c.call("tool_search", json!({"query":"tile.paint"}), true);
    assert!(
        op["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["name"] == "transaction_apply")
    );
}

#[test]
fn all_grants_and_archives_match_across_search_and_paged_catalogue() {
    for archive in [false, true] {
        for (write, execute) in [(false, false), (false, true), (true, false), (true, true)] {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            initial()
                .save_to_path(&root.join("map.scene.json"))
                .unwrap();
            if archive {
                fs::write(
                    root.join("open.sav"),
                    include_bytes!("../../../engine_save/tests/fixtures/town-v1.sav"),
                )
                .unwrap();
            }
            let mut full = client(root, write, execute, archive, Some("full"));
            let mut found = BTreeMap::new();
            let mut params = json!({});
            let mut pages = 0u32;
            loop {
                let page = full.rpc("tools/list", params);
                pages += 1;
                assert!(pages < 32);
                assert!(!tools(&page).is_empty());
                for entry in tools(&page) {
                    assert_eq!(entry["inputSchema"]["type"], "object");
                    let name = entry["name"].as_str().unwrap().to_owned();
                    assert!(found.insert(name, entry.clone()).is_none());
                }
                let Some(cursor) = page["result"].get("nextCursor") else {
                    break;
                };
                params = json!({"cursor":cursor});
            }
            assert!(pages > 1);
            assert_eq!(found.contains_key("scene_save"), write);
            assert_eq!(found.contains_key("debug_session"), execute);
            assert_eq!(found.contains_key("save_archive_edit"), archive);
            assert_eq!(found.contains_key("save_archive_undo"), archive && write);
            assert_eq!(
                full.rpc("tools/list", json!({"cursor":"invalid"}))["error"]["code"],
                -32602
            );
            drop(full);
            let mut c = client(root, write, execute, archive, None);
            let page = c.rpc("tools/list", json!({}));
            assert_eq!(
                tools(&page).len(),
                8 + usize::from(write) + usize::from(execute)
            );
            for entry in tools(&page) {
                assert_eq!(found[entry["name"].as_str().unwrap()], *entry);
            }
            let mut params = json!({"limit":16});
            loop {
                let r = c.rpc(
                    "tools/call",
                    json!({"name":"tool_search","arguments":params}),
                );
                assert!(r.to_string().len() < 65536);
                let hit = &r["result"]["structuredContent"];
                let matches = hit["matches"].as_array().unwrap();
                assert!(!matches.is_empty() && matches.len() <= 16);
                for entry in matches {
                    let name = entry["name"].as_str().unwrap();
                    assert_eq!(found.remove(name).as_ref(), Some(entry));
                }
                let Some(cursor) = hit.get("nextCursor") else {
                    break;
                };
                params = json!({"limit":16,"cursor":cursor});
            }
            assert!(found.is_empty());
        }
    }
}

#[test]
fn filtering_and_cursor_errors_leave_permissions_and_revision_alone() {
    let dir = tempfile::tempdir().unwrap();
    initial()
        .save_to_path(&dir.path().join("map.scene.json"))
        .unwrap();
    let mut c = client(dir.path(), false, false, false, None);
    for tool in ["scene_save", "debug_session", "playtest_bot_run"] {
        assert_eq!(
            c.call("tool_search", json!({"name":tool}), true)["total"],
            0
        );
        assert_eq!(c.call(tool, json!({}), false)["code"], "permission_denied");
    }
    let first = c.call("tool_search", json!({"limit":1}), true);
    let cursor = &first["nextCursor"];
    assert!(cursor.is_string());
    assert_eq!(
        c.call(
            "tool_search",
            json!({"cursor":cursor,"query":"undo"}),
            false
        )["code"],
        "invalid_cursor"
    );
    for bad in [
        json!({"limit":0}),
        json!({"limit":17}),
        json!({"name":"undo","query":"redo"}),
        json!({"query":"x".repeat(257)}),
        json!({"write":true}),
    ] {
        c.call("tool_search", bad, false);
    }
    assert_eq!(c.call("scene_summary", json!({}), true)["revision"], "0");
}

#[test]
fn batch_discovers_and_calls_the_same_specialists() {
    let dir = tempfile::tempdir().unwrap();
    initial()
        .save_to_path(&dir.path().join("map.scene.json"))
        .unwrap();
    let calls = json!([
        {"name":"tool_search","arguments":{"name":"history_list"}},
        {"name":"history_list","arguments":{}}
    ]);
    let mut response = Vec::new();
    engine_mcp::run_batch(
        dir.path(),
        Path::new("map.scene.json"),
        Default::default(),
        calls.to_string().as_bytes(),
        &mut response,
    )
    .unwrap();
    let output: Value = serde_json::from_slice(&response).unwrap();
    assert_eq!(output[0]["matches"][0]["name"], "history_list");
    assert_eq!(output[1]["revision"], "0");
}
