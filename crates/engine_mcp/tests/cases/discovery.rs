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

#[test]
fn installed_guides_and_live_schemas_match_the_running_catalogue() {
    let dir = tempfile::tempdir().unwrap();
    initial()
        .save_to_path(&dir.path().join("map.scene.json"))
        .unwrap();
    // Unreviewed project material cannot masquerade as an installed skill.
    fs::write(
        dir.path().join("SKILL.md"),
        "Some other build says run missing_tool.",
    )
    .unwrap();
    let mut c = client(dir.path(), true, true, false, None);
    let game = c.call("tool_search", json!({"name":"game_frame"}), true);
    let build = &game["build"];
    assert!(
        build
            .as_str()
            .unwrap()
            .starts_with(env!("CARGO_PKG_VERSION"))
    );
    let fields = &game["matches"][0]["inputSchema"]["properties"];
    assert_eq!(fields["crop"]["maxItems"], 4);
    assert_eq!(fields["state"]["type"], "boolean");
    assert_eq!(fields["entity"]["type"], "string");
    let tx = c.call("tool_search", json!({"name":"transaction_apply"}), true);
    assert_eq!(
        tx["matches"][0]["inputSchema"]["properties"]["review"]["properties"]["diff"]["type"],
        "boolean"
    );
    let docs = c.call(
        "docs_search",
        json!({"query":"capture_game","kind":"skill","expected_build":build}),
        true,
    );
    assert_eq!(docs["build"], *build);
    assert_eq!(docs["matches"][0]["skill"], "capture_game");
    assert_eq!(docs["matches"][0]["steps"][1]["tool"], "game_frame");
    for (system, id) in [
        ("crafting", "inventory"),
        ("branching", "dialogue"),
        ("combat", "boss"),
        ("jumping", "platformer"),
        ("dodging", "combat"),
        ("quest", "isometric"),
    ] {
        let results = c.call(
            "docs_search",
            json!({"query":system,"kind":"skill","expected_build":build}),
            true,
        );
        let skill = format!("recipe_{id}");
        let row = results["matches"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["skill"] == skill)
            .unwrap_or_else(|| panic!("Missing {skill} in {results}"));
        let path = format!("tools/distribution/recipes/{id}/recipe.json");
        assert_eq!(row["recipe"], path);
        let bytes = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../..")
                .join(path),
        )
        .unwrap();
        let game: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(game["title"], row["title"]);
        assert_eq!(game["systems"], row["systems"]);
        let mut endings = game["journeys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|j| &j["ending"])
            .collect::<Vec<_>>();
        endings.dedup();
        assert_eq!(row["endings"], json!(endings));
    }
    assert_eq!(
        c.call(
            "docs_search",
            json!({"query":"missing_tool","kind":"skill"}),
            true
        )["total"],
        0
    );
    let stale = c.call(
        "docs_search",
        json!({"query":"capture_game","expected_build":"old"}),
        false,
    );
    assert_eq!(stale["code"], "docs.build_mismatch");
    assert_eq!(stale["expected"], *build);
    assert!(stale.get("matches").is_none());
    let page = c.call(
        "docs_search",
        json!({"query":"","kind":"schema","limit":1}),
        true,
    );
    assert_eq!(page["matches"].as_array().unwrap().len(), 1);
    let cursor = &page["nextCursor"];
    assert!(cursor.is_string());
    assert_eq!(
        c.call(
            "docs_search",
            json!({"query":"","kind":"tool","cursor":cursor}),
            false
        )["code"],
        "invalid_cursor"
    );
    let next = c.call(
        "docs_search",
        json!({"query":"","kind":"schema","cursor":cursor,"limit":1}),
        true,
    );
    assert_ne!(page["matches"], next["matches"]);
    assert_eq!(next["build"], *build);
    let rerun = c.call(
        "docs_search",
        json!({"query":"","kind":"schema","cursor":cursor,"limit":1}),
        true,
    );
    assert_eq!(next, rerun);
}

#[test]
fn current_specialist_tools_share_the_installed_manifest_schema() {
    let root = tempfile::tempdir().unwrap();
    initial()
        .save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    let mut c = client(root.path(), false, false, false, None);
    let mut schema = |name: &str| {
        c.call("tool_search", json!({"name":name}), true)["matches"][0]["inputSchema"].clone()
    };
    assert_eq!(
        schema("sprite_import_schema")["properties"]["format"]["enum"],
        json!(["native", "png", "manifest"])
    );
    let stage = schema("sprite_import_stage");
    let manifest = &stage["properties"]["manifest"];
    assert_eq!(manifest["type"], "object");
    for name in ["sprite_import_edit", "sprite_reimport"] {
        assert_eq!(schema(name)["properties"]["manifest"], *manifest);
    }
    let guide = c.call(
        "docs_search",
        json!({"kind":"skill","query":"review_sprite_art"}),
        true,
    );
    assert_eq!(
        guide["matches"][0]["steps"][0]["arguments"]["format"],
        "manifest"
    );
}

#[test]
fn diagnostics_preserve_reflected_alternatives_and_explain_repair_before_any_retry() {
    let project = tempfile::tempdir().unwrap();
    initial()
        .save_to_path(&project.path().join("map.scene.json"))
        .unwrap();
    let mut c = client(project.path(), true, false, false, None);
    let bad =
        batch(json!([{"op":"scene.property.set","field":"game_projection","value":"diamond"}]));
    let issue = c.call("transaction_apply", bad, false);
    assert_eq!(issue["code"], "invalid_edit");
    assert_eq!(
        issue["offender"],
        "edits[0].scene.properties.game_projection"
    );
    assert_eq!(issue["got"], "diamond");
    assert_eq!(issue["mutated"], false);
    assert_eq!(
        issue["alternatives"],
        json!(["orthogonal", "isometric_2_to_1"])
    );
    assert_eq!(issue["alternatives"], issue["expected"]["enum"]);
    let action = &issue["repair"];
    assert_eq!(action["tool"], "scene_properties");
    let spec = c.call(
        action["tool"].as_str().unwrap(),
        action["arguments"].clone(),
        true,
    );
    assert_eq!(spec["revision"], "0");
    let wrong = c.call("entity_get", json!({"entity":14}), false);
    assert_eq!(wrong["offender"], "entity");
    assert_eq!(wrong["expected"]["type"], "string");
    assert_eq!(wrong["got"], 14);
    assert_eq!(
        wrong["repair"],
        json!({"tool":"tool_search","arguments":{"name":"entity_get"}})
    );

    let applied = c.call("transaction_apply", batch(json!([paint("Ground")])), true);
    let stale = c.call("scene_save", json!({"expected_revision":"0"}), false);
    assert_eq!(stale["code"], "revision_conflict");
    assert_eq!(stale["expected"], "0");
    assert_eq!(stale["actual"], applied["revision"]);
    assert_eq!(stale["got"], stale["actual"]);
    assert_eq!(stale["alternatives"], json!(["1"]));
    assert_eq!(stale["repair"]["tool"], "session_info");
    assert_eq!(stale["mutated"], false);
}

#[test]
fn repair_suggestions_never_grant_permission_or_submit_an_edit() {
    let project = tempfile::tempdir().unwrap();
    initial()
        .save_to_path(&project.path().join("map.scene.json"))
        .unwrap();
    let mut c = client(project.path(), false, false, false, None);
    for (name, args, grant) in [
        (
            "transaction_apply",
            batch(json!([paint("Ground")])),
            "write",
        ),
        (
            "playtest_bot_run",
            json!({"scenario":"town-gate-closed"}),
            "execute",
        ),
    ] {
        let error = c.call(name, args, false);
        assert_eq!(error["expected"], grant);
        assert_eq!(error["got"], json!({"write":false,"execute":false}));
        assert_eq!(error["repair"]["tool"], "session_info");
        assert_eq!(error["mutated"], false);
        if grant == "write" {
            assert_eq!(error["alternatives"], json!([{"dry_run":true}]));
        }
    }
    assert_eq!(c.call("history_list", json!({}), true)["revision"], "0");
}

#[test]
fn malformed_search_options_cannot_bypass_the_page_budget_or_silently_widen_a_search() {
    let project = tempfile::tempdir().unwrap();
    initial()
        .save_to_path(&project.path().join("map.scene.json"))
        .unwrap();
    let mut c = client(project.path(), false, false, false, None);
    for (name, options) in [
        ("tool_search", json!({"name":null})),
        ("docs_search", json!({"query":"","kind":null})),
        ("tool_search", json!({"query":123})),
        ("docs_search", json!({"query":"","expected_build":null})),
        ("tool_search", json!({("bad".repeat(40000)):true})),
        (
            "docs_search",
            json!({"query":"",("bad".repeat(40000)):true}),
        ),
    ] {
        let r = c.rpc("tools/call", json!({"name":name,"arguments":options}));
        assert!(r.to_string().len() < 65536);
        assert_eq!(r["result"]["isError"], true);
        let error = &r["result"]["structuredContent"];
        assert_eq!(error["code"], "invalid_arguments");
        assert_eq!(error["mutated"], false);
        assert!(error.get("matches").is_none());
    }
}

#[test]
fn empty_and_upgrade_only_projects_use_the_same_verified_manual_build() {
    let mut previous = Value::Null;
    for (project, needle) in [
        (tempfile::tempdir().unwrap(), "project_create"),
        (
            super::project_upgrade::preview_meadowbrook(),
            "project_upgrade",
        ),
    ] {
        let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_patina-mcp"));
        cmd.args(["--stdio", "--project"]).arg(project.path());
        let mut c = Client::with_capabilities(cmd, "cold", json!({}));
        let docs = c.call("docs_search", json!({"query":needle}), true);
        assert_eq!(docs["hits"][0]["tool"], needle);
        assert!(docs["build"].is_string());
        if !previous.is_null() {
            assert_eq!(docs["build"], previous);
        }
        previous = docs["build"].clone();
        let again = c.call(
            "docs_search",
            json!({"query":needle,"expected_build":previous}),
            true,
        );
        assert_eq!(again, docs);
        let stale = c.call(
            "docs_search",
            json!({"query":needle,"expected_build":"not-this-build"}),
            false,
        );
        assert_eq!(stale["code"], "docs.build_mismatch");
        assert_eq!(stale["mutated"], false);
        assert!(stale.get("hits").is_none());
    }
}

#[test]
fn a_misspelled_tool_points_back_to_the_granted_catalogue_over_stdio_and_batch() {
    let dir = tempfile::tempdir().unwrap();
    let scene = Path::new("map.scene.json");
    initial().save_to_path(&dir.path().join(scene)).unwrap();
    let mut c = client(dir.path(), false, false, false, None);
    for (args, code) in [
        (json!({"name":"tile_raed","arguments":{}}), "unknown_tool"),
        (
            json!({"name":"tile_get","arguments":[]}),
            "invalid_arguments",
        ),
    ] {
        let response = c.rpc("tools/call", args.clone());
        let failure = &response["error"];
        assert_eq!(failure["code"], -32602);
        let issue = &failure["data"];
        assert_eq!(issue["code"], code);
        assert_eq!(issue["mutated"], false);
        assert_eq!(issue["repair"]["tool"], "tool_search");
        assert!(
            !issue["alternatives"]
                .as_array()
                .unwrap()
                .contains(&json!("scene_save"))
        );
        let retry = c.call("tool_search", issue["repair"]["arguments"].clone(), true);
        assert!(retry["total"].as_u64().unwrap() > 0);
        let err = engine_mcp::run_batch(
            dir.path(),
            scene,
            Default::default(),
            json!([args]).to_string().as_bytes(),
            Vec::new(),
        )
        .unwrap_err();
        let error = err.to_string();
        let details: Value = serde_json::from_str(error.split_once(": ").unwrap().1).unwrap();
        assert_eq!(&details, issue);
    }
}

/// The field-kind vocabulary that build_id covers is searchable with this
/// build, and each entry's schema is what schema_describe publishes for a
/// registered field of that kind.
#[test]
fn docs_search_finds_the_field_kind_vocabulary_of_this_build() {
    let dir = tempfile::tempdir().unwrap();
    initial()
        .save_to_path(&dir.path().join("map.scene.json"))
        .unwrap();
    let mut c = client(dir.path(), false, false, false, None);
    let build = c.call("tool_search", json!({"name":"docs_search"}), true)["build"].clone();
    let mut published = |component: &str, key: &str| {
        let described = c.call("schema_describe", json!({"component":component}), true);
        described["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["key"] == key)
            .unwrap_or_else(|| panic!("{component}.{key} in {described}"))["schema"]
            .clone()
    };
    let pairs = [
        ("vec2", published("engine.transform", "xy")),
        ("string", published("engine.name", "value")),
    ];
    for (kind, schema) in pairs {
        let docs = c.call(
            "docs_search",
            json!({"query":kind,"kind":"schema","expected_build":build}),
            true,
        );
        assert_eq!(docs["build"], build);
        let hit = &docs["matches"][0];
        assert_eq!(hit["field_kind"], kind, "{docs}");
        assert_eq!(hit["schema_version"], 1);
        assert_eq!(hit["schema"], schema);
    }
    // The kind itself, then docs_search's own output docs, which list it.
    let bounded = c.call("docs_search", json!({"query":"float_bounded"}), true);
    assert_eq!(bounded["total"], 2, "{bounded}");
    assert_eq!(bounded["matches"][0]["field_kind"], "float_bounded");
    assert_eq!(
        bounded["matches"][0]["schema"],
        json!({"type":"number","minimum":0.0,"maximum":1.0})
    );
    // Other kinds of search never return the vocabulary.
    let tools = c.call(
        "docs_search",
        json!({"query":"float_bounded","kind":"tool"}),
        true,
    );
    assert_eq!(tools["total"], 1, "{tools}");
    assert!(tools["matches"][0].get("field_kind").is_none(), "{tools}");
}
