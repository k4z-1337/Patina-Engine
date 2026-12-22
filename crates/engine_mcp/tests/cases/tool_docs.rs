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
    ("project_file_edit", "file_open_in_studio"),
    ("project_upgrade", "plan_id"),
    ("scene_export", "even read-only"),
    ("scene_recover", "recover crash autosave"),
    ("scene_save", "external-change check"),
    ("session_info", "session scope"),
    ("session_lease", "lease_held"),
    ("sound_loop", "sample frames"),
    ("sound_loop", "sound_loop.reload"),
    ("sprite_import_stage", "ordered project pngs"),
    ("transaction_apply", "idempotency key"),
    ("viewport", "spline_gizmos"),
    ("viewport", "files_focus"),
    ("viewport", "window.title"),
    ("viewport", "comment_paused"),
    ("viewport", "hidden_layers"),
    ("viewport", "locked_layers"),
    ("viewport", "studio stats"),
    ("transaction_apply", "layer_locked"),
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
    let sound = tools.iter().find(|t| t["name"] == "sound_loop").unwrap();
    assert!(
        sound["inputSchema"]["properties"]["op"]["enum"]
            .as_array()
            .unwrap()
            .contains(&json!("reload"))
    );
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

fn discovery_client(root: &Path, archive: bool, write: bool, execute: bool) -> Client {
    initial()
        .save_to_path(&root.join("map.scene.json"))
        .unwrap();
    let mut cmd = command(root, "map.scene.json", write);
    if execute {
        cmd.arg("--execute");
    }
    if archive {
        fs::write(
            root.join("open.sav"),
            include_bytes!("../../../engine_save/tests/fixtures/town-v1.sav"),
        )
        .unwrap();
        cmd.args(["--save-archive", "open.sav"]);
    }
    Client::launch(cmd)
}

#[test]
fn every_grant_and_archive_combination_fits_one_tools_list_response() {
    let mut over = Vec::new();
    for archive in [false, true] {
        for (write, execute) in [(false, false), (true, false), (false, true), (true, true)] {
            let root = tempfile::tempdir().unwrap();
            let mut c = discovery_client(root.path(), archive, write, execute);
            let listed = c.rpc("tools/list", json!({}));
            assert_eq!(listed["id"], 2);
            assert!(listed["result"].get("nextCursor").is_none());
            let tools = listed["result"]["tools"].as_array().unwrap();
            let names: std::collections::BTreeSet<_> =
                tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
            assert_eq!(names.len(), tools.len());
            assert_eq!(names.contains("scene_save"), write);
            assert_eq!(names.contains("debug_session"), execute);
            assert_eq!(names.contains("save_archive_edit"), archive);
            assert_eq!(names.contains("save_archive_undo"), archive && write);
            let bytes = serde_json::to_vec(&listed).unwrap().len();
            let row = format!(
                "archive={archive} write={write} execute={execute} tools={} bytes={bytes}",
                tools.len()
            );
            println!("{row}");
            if bytes >= 32768 {
                over.push(row);
            }
        }
    }
    assert!(over.is_empty(), "oversize tools/list responses: {over:?}");
}

/// The limit counts the request's id, and clients may send a UUID or a large number.
#[test]
fn the_largest_tools_list_answers_long_request_ids() {
    let root = tempfile::tempdir().unwrap();
    let mut c = discovery_client(root.path(), true, true, true);
    for id in [
        json!(1000),
        json!(u64::MAX),
        json!("123e4567-e89b-12d3-a456-426614174000"),
    ] {
        c.send(&json!({"jsonrpc":"2.0","id":id,"method":"tools/list","params":{}}));
        let mut line = String::new();
        assert_ne!(c.output.read_line(&mut line).unwrap(), 0, "server closed");
        let listed: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(listed["id"], id);
        let error = &listed["error"];
        assert!(listed["result"]["tools"].is_array(), "id {id}: {error}");
        // The line ends with a newline.
        assert!(line.len() <= 32768, "id {id}: {} bytes", line.len());
    }
}

// Independent copies of the previous summaries and input help. A removed word can
// break a substring search even when a paraphrase has the same meaning.
const ORIGINAL_HELP: &[(&str, &str)] = &[
    (
        "animator_sample",
        "Optional [x,y,width,height] crop. At most 65536 pixels.",
    ),
    (
        "destruction",
        "kind (melee|bullet|explosive|impact|debris|{custom:n}), amount J, position/direction [x,y,z] m, piece, source",
    ),
    (
        "crash_inspect",
        "List crash captures, or inspect one by debugger ID.",
    ),
    (
        "animator_sample",
        "Replay a sprite animator with tick-scheduled parameters.",
    ),
    (
        "scene_export_targets",
        "List the export targets (web, windows, macos, linux) and which this host OS can build.",
    ),
    (
        "scene_export",
        "Export the scene as a standalone web or desktop build.",
    ),
    (
        "scene_export_web",
        "Alias for scene_export with target=\"web\".",
    ),
    (
        "session_info",
        "Read map, grants, revision, lease and recovery.",
    ),
    (
        "session_lease",
        "Lease a shared map. Release or break needs lease_id.",
    ),
    (
        "scene_properties",
        "Read scene metadata and its registered property schemas, including save identity.",
    ),
    (
        "project_files",
        "List project files as Studio's Files panel does.",
    ),
    (
        "project_file_edit",
        "Studio's Files-panel operations. Supports dry_run.",
    ),
    (
        "script_read",
        "A script's file text and the draft script_edit changes, as Studio's Script view opens them.",
    ),
    (
        "scene_validate",
        "The open scene's problems, unsaved edits included, as Studio's Problems panel lists them.",
    ),
    (
        "scene_summary",
        "Read the scene name, layer names, entity count and first page of IDs.",
    ),
    (
        "schema_describe",
        "List registered components or return the authoritative Inspector field schemas of one component.",
    ),
    (
        "docs_search",
        "Search live component, property and field-kind docs by substring.",
    ),
    (
        "entity_get",
        "Read stored component overrides and prefab ID on one scene entity.",
    ),
    (
        "timeline_sample",
        "Scrub the selected cutscene to a fixed tick.",
    ),
    ("nav_path", "Find a bounded path over authored collision."),
    ("tile_get", "Read a signed tile value at a grid cell."),
    (
        "transaction_apply",
        "Preview or commit a labeled, atomic batch of Studio edits.",
    ),
    (
        "playtest_bot_run",
        "Run a registered fixed-tick 2D playtest scene.",
    ),
    (
        "profile_get",
        "Read CPU timing of the latest captured bot run.",
    ),
    (
        "history_list",
        "Read audit, undo and redo by entry and actor.",
    ),
    (
        "undo",
        "Undo your newest entry, or entry (any actor's); cascade adds dependents.",
    ),
    (
        "redo",
        "Redo your newest undone entry, or entry; cascade adds what it needs.",
    ),
    ("scene_recover", "Preview or recover the map autosave."),
    (
        "scene_save",
        "Save atomically if revision and file still match.",
    ),
    (
        "ui_accessibility",
        "Read UI accessibility after optional UI actions.",
    ),
    (
        "net_preset",
        "Network presets, checks and two-player preview. Read pair_status for command schemas.",
    ),
    (
        "ai_simulate",
        "Run a fixed-tick AI preview: actions, perception, movement.",
    ),
    ("ai_explain", "Inspect an exact tick of a retained AI run."),
    (
        "debug_session",
        "Drive an isolated fixed-tick debugger; never edits the scene.",
    ),
    (
        "debug_pins",
        "Local DBG-* world-comment pins shared with Studio.",
    ),
    (
        "destruction",
        "Validate, report or preview destructibles; never edits.",
    ),
    (
        "material_list",
        "List material assets at the project root and under Materials/ and Assets/.",
    ),
    (
        "material_read",
        "Read a 2D material, its shader and its revision.",
    ),
    (
        "material_edit",
        "Create or replace a 2D material; its WGSL is checked.",
    ),
    ("material_undo", "Undo a material asset edit."),
    ("material_redo", "Redo a material asset edit."),
    (
        "unsaved_drafts",
        "This session's unsaved drafts, as Studio's unsaved-changes prompt reads them.",
    ),
    (
        "material_persist",
        "Atomically save the current material definition with an external-change check.",
    ),
    (
        "prefab_read",
        "Open a prefab as Studio's prefab tab does and read its draft.",
    ),
    (
        "prefab_edit",
        "Edit, undo, save or reload a prefab opened with prefab_read, as Studio's tab does.",
    ),
    (
        "script_edit",
        "Edit, undo, save or reload a script read with script_read, as Studio's Script view does.",
    ),
    ("sprite_place", "Place a saved sprite clip on the canvas."),
    (
        "sprite_tilemap",
        "Inspect a native tilemap's layers, tileset pixels and a bounded page of cells.",
    ),
    (
        "sprite_place_tilemap",
        "Place a validated native tilemap frame with its authored layer grids on the canvas.",
    ),
    (
        "sprite_import_stage",
        "Stage source images as a new sprite bundle.",
    ),
    (
        "sprite_bind",
        "Validate a saved sprite sheet/clip and preview or commit one scene entity binding.",
    ),
    (
        "sprite_import_schema",
        "Get the complete native Aseprite settings or PNG recipe schema.",
    ),
    (
        "sprite_import_read",
        "Read authoritative sprite settings and the current revision.",
    ),
    ("sprite_reimport", "Re-cook a sprite's source images."),
    (
        "sprite_import_edit",
        "Preview or commit sprite import settings.",
    ),
    (
        "sprite_import_history",
        "Undo, redo or atomically persist the current import document.",
    ),
    (
        "sound_loop",
        "Read or edit loops. Studio drafts require save.",
    ),
    (
        "project_upgrade",
        "Upgrade an older Patina project, backed up and undoable.",
    ),
    (
        "save_archive_read",
        "Inspect the opened progress archive, integrity-checked metadata, snapshot digest and undo history.",
    ),
    (
        "save_archive_edit",
        "Preview or atomically import a save snapshot and edit its label.",
    ),
    ("save_archive_undo", "Undo a save archive transaction."),
    ("save_archive_redo", "Redo a save archive transaction."),
    (
        "save_archive_persist",
        "Atomically export the current progress to the owner-selected archive and keep the previous copy.",
    ),
    (
        "animator_sample",
        "Optional validated draft animator definition.",
    ),
    ("material_read", "Project-relative .material.json filename."),
    ("material_edit", "Project-relative .material.json filename."),
    ("material_undo", "Project-relative .material.json filename."),
    ("material_redo", "Project-relative .material.json filename."),
    (
        "material_persist",
        "Project-relative .material.json filename.",
    ),
    (
        "save_archive_edit",
        "A .sav file relative to the selected project.",
    ),
];

#[test]
fn docs_search_keeps_every_original_summary_and_field_description() {
    let root = tempfile::tempdir().unwrap();
    let mut c = discovery_client(root.path(), true, true, true);
    let listed = c.rpc("tools/list", json!({}));
    let tools = listed["result"]["tools"].as_array().unwrap();
    for &(name, phrase) in ORIGINAL_HELP {
        let entry = tools
            .iter()
            .find(|t| t["name"] == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        assert!(!entry["description"].as_str().unwrap().is_empty());
        let found = c.call("docs_search", json!({"query":phrase}), true);
        let hit = found["matches"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["tool"] == name && m.get("details").is_some())
            .unwrap_or_else(|| panic!("{name} missing details for {phrase}"));
        assert_eq!(hit["description"], entry["description"], "{name}");
        assert!(
            hit["details"].as_str().unwrap().contains(phrase),
            "{name}: {phrase}"
        );
    }
}

#[test]
fn event_cursor_is_discoverable_and_validates_both_fields() {
    let root = tempfile::tempdir().unwrap();
    let mut c = discovery_client(root.path(), false, false, false);
    let listed = c.rpc("tools/list", json!({}));
    let tools = listed["result"]["tools"].as_array().unwrap();
    let schema = &tools.iter().find(|t| t["name"] == "session_info").unwrap()["inputSchema"];
    for field in ["epoch", "since"] {
        assert_eq!(schema["properties"][field]["type"], "string");
    }
    assert_eq!(
        schema["dependentRequired"],
        json!({"since":["epoch"],"epoch":["since"]})
    );
    let found = c.call("docs_search", json!({"query":"epoch_changed"}), true);
    assert!(
        found["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["tool"] == "session_info" && m["output"] == "events")
    );
    let start = c.call("session_info", json!({}), true)["events"].clone();
    let epoch = &start["epoch"];
    for bad in [
        json!({"since":"0"}),
        json!({"epoch":epoch}),
        json!({"epoch":null,"since":"0"}),
        json!({"epoch":"short","since":"0"}),
        json!({"epoch":epoch,"since":0}),
        json!({"epoch":epoch,"since":"0","limit":5}),
    ] {
        let error = c.call("session_info", bad, false);
        assert_eq!(error["code"], "invalid_arguments");
    }
    for bad in ["", "-1", "00", "18446744073709551616"] {
        let error = c.call("session_info", json!({"epoch":epoch,"since":bad}), false);
        assert_eq!(error["code"], "invalid_id");
        assert_eq!(error["path"], "since");
    }
    let ahead = c.call(
        "session_info",
        json!({"epoch":epoch,"since":u64::MAX.to_string()}),
        true,
    );
    assert_eq!(ahead["events"]["gap"], "ahead");
    assert_eq!(ahead["events"]["entries"], json!([]));
    assert_eq!(c.call("session_info", json!({}), true)["events"], start);
}
