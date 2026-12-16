//! A tool's full description stays findable after tools/list carries a short one: each phrase
//! below was cut from a tool's tools/list description to keep within the 32 KiB budget, and
//! `docs_search` finds the tool by it and returns the full text as `details`.

use super::*;

/// (tool, a phrase now only in its `docs_search` details).
const MOVED: &[(&str, &str)] = &[
    ("ai_explain", "sight/hearing/damage memory"),
    ("ai_simulate", "engine.brain.definition"),
    ("animator_sample", "pixel digest"),
    ("debug_session", "cpu_schematic_2d"),
    ("destruction", "weak points"),
    ("history_list", "touched paths"),
    ("net_preset", "origin guards"),
    ("playtest_bot_run", "jammed gate"),
    ("project_file_edit", "re-points every map"),
    ("project_file_edit", "only attached agent"),
    ("project_upgrade", "plan_id"),
    ("scene_export", "even read-only"),
    ("scene_recover", "recover crash autosave"),
    ("scene_save", "external-change check"),
    ("session_info", "session scope"),
    ("session_lease", "lease_held"),
    ("sound_loop", "sample frames"),
    ("sprite_import_stage", "ordered project pngs"),
    ("transaction_apply", "idempotency key"),
];

#[test]
fn a_tool_s_full_description_is_found_by_docs_search() {
    let root = tempfile::tempdir().unwrap();
    SceneDocument::new_template("Docs", 16)
        .save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    let mut c = Client::with_permissions(root.path(), true, true);
    let listed = c.rpc("tools/list", json!({}));
    let tools = listed["result"]["tools"].as_array().unwrap();
    let lease = tools.iter().find(|t| t["name"] == "session_lease").unwrap();
    let input = &lease["inputSchema"];
    assert_eq!(input["required"], json!(["op", "dry_run"]));
    assert_eq!(
        input["properties"]["op"]["enum"],
        json!(["acquire", "release", "break"])
    );
    assert_eq!(input["properties"]["lease_id"]["type"], "string");
    assert_eq!(input["properties"]["dry_run"]["type"], "boolean");
    assert_eq!(input["additionalProperties"], false);
    let found = c.call("docs_search", json!({"query":"expires_in_ms"}), true);
    assert!(found["matches"].as_array().unwrap().iter().any(|m| {
        m["tool"] == "session_info"
            && m["output"] == "lease"
            && m["description"]
                .as_str()
                .is_some_and(|s| s.contains("lease_id"))
    }));
    for (tool, phrase) in MOVED {
        let entry = tools
            .iter()
            .find(|t| t["name"] == *tool)
            .unwrap_or_else(|| panic!("{tool} is listed"));
        let short = entry["description"].as_str().unwrap().to_lowercase();
        assert!(
            !short.contains(phrase),
            "{tool}: `{phrase}` is not in tools/list"
        );
        let found = c.call("docs_search", json!({ "query": phrase }), true);
        let hit = found["matches"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["tool"] == *tool)
            .unwrap_or_else(|| panic!("docs_search({phrase}) finds {tool}: {found}"));
        assert_eq!(hit["description"], entry["description"], "{tool}");
        let details = hit["details"].as_str().unwrap().to_lowercase();
        assert!(details.contains(phrase), "{tool}: details hold `{phrase}`");
        assert!(details.len() > short.len(), "{tool}: details say more");
    }
    assert!(
        listed.to_string().len() < 32768,
        "tools/list stays within its budget"
    );
}

#[test]
fn document_open_is_discoverable_within_writer_budget() {
    let root = tempfile::tempdir().unwrap();
    SceneDocument::new_template("Docs", 16)
        .save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    let mut c = Client::with_permissions(root.path(), true, true);
    let listed = c.rpc("tools/list", json!({}));
    let size = serde_json::to_vec(&listed).unwrap().len();
    println!("full tools/list response {size} bytes");
    assert!(size < 32768);
    let edit = listed["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "project_file_edit")
        .unwrap();
    assert!(
        edit["inputSchema"]["properties"]["op"]["enum"]
            .as_array()
            .unwrap()
            .contains(&json!("open"))
    );
    let found = c.call("docs_search", json!({"query":"document.open"}), true);
    assert!(
        found["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["tool"] == "project_file_edit")
    );
}
