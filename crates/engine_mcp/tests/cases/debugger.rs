use super::*;
use engine_debug::debug_pins::store::list_project_pins;

fn debugger_scene() -> SceneDocument {
    let mut doc = SceneDocument::new_template("GateYard", 16);
    let id = SceneEntityId(1);
    let mut components = std::collections::BTreeMap::new();
    components.insert("engine.transform".to_owned(), json!({"xy": [16.0, 16.0]}));
    components.insert("engine.name".to_owned(), json!({"value": "Runner"}));
    doc.entities.insert(
        id,
        EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            components,
        },
    );
    doc.next_entity_id = 2;
    // Solid wall blocking eastward movement at tile (3, 1) -> x=48..64, y=16..32.
    let col = doc.layer_mut("Collision").expect("collision layer");
    col.set_tile(glam::IVec2::new(3, 1), 1).unwrap();
    doc
}

/// The debugger's capture of `doc`, from a fresh write-and-execute session.
fn capture_sha(doc: &SceneDocument) -> Value {
    let root = tempfile::tempdir().unwrap();
    let data_root = tempfile::tempdir().unwrap();
    doc.save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    let mut cmd = command(root.path(), "map.scene.json", true);
    cmd.arg("--execute")
        .env("PATINA_DEBUG_DATA_ROOT", data_root.path());
    let mut c = Client::launch(cmd);
    c.call("debug_session", json!({"op": "start", "hz": 20}), true);
    let captured = c.call(
        "debug_session",
        json!({"op": "capture", "entity": "1"}),
        true,
    );
    captured["sha256"].clone()
}

#[test]
fn a_chunk_no_tile_coordinate_reaches_draws_nothing_in_a_capture() {
    let plain = debugger_scene();
    let mut far = plain.clone();
    let mut cells = vec![0; 256];
    cells[0] = 1;
    // One past the last chunk a tile coordinate writes; `load_map` checks only its length.
    far.layer_mut("Ground")
        .unwrap()
        .chunks
        .insert("134217728,0".into(), cells);
    assert_eq!(capture_sha(&far), capture_sha(&plain));
}

#[test]
fn debugger_session_controls_pins_zip_export_and_fix_replay_work_over_stdio() {
    let root = tempfile::tempdir().unwrap();
    let data_root = tempfile::tempdir().unwrap();
    debugger_scene()
        .save_to_path(&root.path().join("map.scene.json"))
        .unwrap();

    // Read-only client can discover debugger tools & list pins, but cannot execute or create pins.
    let mut ro_cmd = command(root.path(), "map.scene.json", false);
    ro_cmd.env("PATINA_DEBUG_DATA_ROOT", data_root.path());
    let mut reader = Client::launch(ro_cmd);

    let tools = reader.rpc("tools/list", json!({}));
    assert!(
        tools.to_string().len() < 32768,
        "tools/list exceeded 32 KiB budget: {}",
        tools.to_string().len()
    );
    let docs = reader.call("docs_search", json!({"query": "debug"}), true);
    let hits = docs["matches"].as_array().unwrap();
    assert!(hits.iter().any(|m| m["tool"] == "debug_session"));
    assert!(hits.iter().any(|m| m["tool"] == "debug_pins"));

    assert_eq!(
        reader.call("debug_session", json!({"op": "start"}), false)["code"],
        "permission_denied"
    );
    assert_eq!(
        reader.call(
            "debug_pins",
            json!({"op": "create", "note": "Blocked"}),
            false
        )["code"],
        "permission_denied"
    );
    assert_eq!(
        reader.call("debug_pins", json!({"op": "list"}), true)["pins"],
        json!([])
    );

    // Full write + execute debugger client.
    let mut cmd = command(root.path(), "map.scene.json", true);
    cmd.arg("--execute")
        .env("PATINA_DEBUG_DATA_ROOT", data_root.path());
    let mut c = Client::launch(cmd);

    // 1. Start isolated 20 Hz session and step_until entity enters [24..40, 10..24].
    let started = c.call("debug_session", json!({"op": "start", "hz": 20}), true);
    assert_eq!(started["tick"], 0);
    assert_eq!(started["frozen"], false);

    let mid = c.call(
        "debug_session",
        json!({
            "op": "step_until",
            "max_ticks": 30,
            "entity": "1",
            "movement": [1.0, 0.0],
            "condition": {
                "kind": "enter_region",
                "entity": "1",
                "min": [24.0, 10.0],
                "max": [40.0, 24.0]
            }
        }),
        true,
    );
    assert_eq!(mid["matched"], true);
    assert_eq!(mid["frozen"], true);
    let mid_tick = mid["tick"].as_u64().unwrap();
    assert!(mid_tick > 0 && mid_tick < 60);
    let mid_digest = mid["state_digest"].as_str().unwrap().to_owned();

    // 2. Resume and step_until hitting the collision wall (`event: collision_blocked`), then finish tick 60.
    let resumed = c.call("debug_session", json!({"op": "resume"}), true);
    assert_eq!(resumed["frozen"], false);
    let hit = c.call(
        "debug_session",
        json!({
            "op": "step_until",
            "max_ticks": 60 - mid_tick,
            "entity": "1",
            "movement": [1.0, 0.0],
            "condition": {
                "kind": "event",
                "event_kind": "collision_blocked"
            }
        }),
        true,
    );
    assert_eq!(hit["matched"], true);
    assert_eq!(hit["frozen"], true);
    let hit_tick = hit["tick"].as_u64().unwrap();
    assert!(hit_tick > mid_tick && hit_tick < 60);

    let at_60 = c.call(
        "debug_session",
        json!({
            "op": "step",
            "ticks": 60 - hit_tick,
            "entity": "1",
            "movement": [1.0, 0.0]
        }),
        true,
    );
    assert_eq!(at_60["tick"], 60);
    let digest_60 = at_60["state_digest"].as_str().unwrap().to_owned();
    assert!(
        at_60["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["kind"] == "collision_blocked"),
        "expected collision_blocked event when hitting tile wall: {at_60}"
    );
    let x_blocked = at_60["entities"][0]["position"][0].as_f64().unwrap();
    assert!(
        x_blocked < 48.0,
        "runner should be blocked before x=48, got {x_blocked}"
    );

    // 3. Freeze and pin a world-space comment at tick 60 -> receives copied DBG-* bug ID.
    let frozen = c.call("debug_session", json!({"op": "freeze"}), true);
    assert_eq!(frozen["frozen"], true);

    let created = c.call(
        "debug_pins",
        json!({
            "op": "create",
            "entity": "1",
            "category": "collision",
            "note": "Runner blocked at east gate"
        }),
        true,
    );
    let bug_id = created["id"].as_str().unwrap().to_owned();
    assert!(bug_id.starts_with("DBG-"));
    assert_eq!(created["tick"], 60);
    assert_eq!(created["has_replay"], true);

    // 4. Scrub back in the rolling replay to `mid_tick` and confirm bit-identical state digest.
    let scrubbed = c.call(
        "debug_session",
        json!({"op": "scrub", "tick": mid_tick}),
        true,
    );
    assert_eq!(scrubbed["tick"], mid_tick);
    assert_eq!(scrubbed["frozen"], true);
    assert_eq!(scrubbed["state_digest"], mid_digest);

    // Inspect live ECS entity components and capture an annotated PNG at the scrubbed tick.
    let inspected = c.call(
        "debug_session",
        json!({"op": "inspect", "entity": "1", "log_limit": 10}),
        true,
    );
    assert_eq!(
        inspected["entity_detail"]["components"]["engine.name"]["value"],
        "Runner"
    );
    let captured = c.call(
        "debug_session",
        json!({"op": "capture", "entity": "1"}),
        true,
    );
    assert_eq!(captured["tick"], mid_tick);
    assert_eq!(captured["capture_mode"], "cpu_schematic_2d");
    assert_eq!(captured["image"]["mimeType"], "image/png");
    assert!(!captured["image"]["data"].as_str().unwrap().is_empty());
    assert_eq!(captured["sha256"].as_str().unwrap().len(), 64);

    // 5. Stop debug session and verify the authored scene document stayed 100% untouched.
    let stopped = c.call("debug_session", json!({"op": "stop"}), true);
    assert_eq!(stopped["stopped"], true);
    assert_eq!(stopped["scene_revision"], "0");
    let authored = c.call("entity_get", json!({"entity": "1"}), true);
    assert_eq!(
        authored["components"]["engine.transform"]["xy"],
        json!([16.0, 16.0])
    );

    // 6. List, read, edit, export allow-listed ZIP, and verify replay by copied bug ID.
    let listed = reader.call("debug_pins", json!({"op": "list"}), true);
    assert_eq!(listed["pins"][0]["id"], bug_id);

    let edited = c.call(
        "debug_pins",
        json!({
            "op": "edit",
            "id": bug_id,
            "category": "gameplay",
            "note": "Edited: gate blocks east path at tile (3,1)"
        }),
        true,
    );
    assert_eq!(edited["category"], "gameplay");
    assert_eq!(
        edited["note"],
        "Edited: gate blocks east path at tile (3,1)"
    );

    // Shared store used by Studio Comments dock reads the exact edited pin.
    let shared_pins = list_project_pins(data_root.path(), root.path()).unwrap();
    assert_eq!(shared_pins.len(), 1);
    assert_eq!(shared_pins[0].comment.comment_id, bug_id);
    assert_eq!(
        shared_pins[0].comment.note,
        "Edited: gate blocks east path at tile (3,1)"
    );

    let read_pin = reader.call("debug_pins", json!({"op": "read", "id": bug_id}), true);
    assert_eq!(read_pin["comment"]["comment_id"], bug_id);

    let zip = c.call(
        "debug_pins",
        json!({"op": "export_zip", "id": bug_id}),
        true,
    );
    assert!(std::path::Path::new(zip["zip_path"].as_str().unwrap()).is_file());
    let files = zip["included_files"].as_array().unwrap();
    assert!(files.iter().any(|f| f == "comment.json"));
    assert!(files.iter().any(|f| f == "session_journal.jsonl"));
    assert!(files.iter().any(|f| f == "frame_annotated.png"));

    let verified = reader.call(
        "debug_pins",
        json!({"op": "verify_replay", "id": bug_id}),
        true,
    );
    assert_eq!(verified["verified"], true);
    assert_eq!(verified["simulated_ticks"], 60);
    assert_eq!(verified["verified_checkpoints"], 1);
    assert_eq!(verified["state_digest"], digest_60);
    assert_eq!(verified["screenshot_diff"]["identical"], true);
    assert_eq!(verified["screenshot_diff"]["changed_pixels"], 0);

    // 7. Apply a scene fix (remove the blocking collision tile at (3, 1)) and verify the fix
    //    via first divergent tick against the original bug ID's recorded input journal!
    c.call(
        "transaction_apply",
        json!({
            "expected_revision": "0",
            "label": "Open east gate",
            "dry_run": false,
            "edits": [{"op": "tile.paint", "layer": "Collision", "cell": [3, 1], "tile": 0}]
        }),
        true,
    );
    let strict_after_fix = c.call(
        "debug_pins",
        json!({"op": "verify_replay", "id": bug_id}),
        true,
    );
    assert_eq!(strict_after_fix["verified"], false);
    assert!(
        strict_after_fix["reason"]
            .as_str()
            .unwrap()
            .contains("Scene fingerprint changed")
    );

    let fix_check = c.call(
        "debug_pins",
        json!({"op": "verify_replay", "id": bug_id, "ignore_scene_fingerprint": true}),
        true,
    );
    assert_eq!(fix_check["verified"], false);
    assert_eq!(fix_check["first_divergent_tick"], 60);
    assert_eq!(fix_check["adapter"], "isolated_preview_v1");
    assert_eq!(fix_check["screenshot_diff"]["identical"], false);
    assert!(
        fix_check["screenshot_diff"]["changed_pixels"]
            .as_u64()
            .unwrap()
            > 0
    );
}

#[test]
fn studio_play_f9_pin_is_discoverable_replay_verified_editable_and_exportable_over_mcp() {
    use engine_debug::{
        BuildProvenanceV1, CameraSnapshotV1, MemoryClipboard, PinCategory, RgbaImage,
        debug_pins::{
            WritePinBundleArgs,
            bundle::{StudioSceneRef, write_studio_pin_bundle},
            store::studio_project_prefix,
            unproject::unproject_2d_pin,
        },
        replay::{ReplayGame, SessionHeader},
    };
    use engine_editor::{
        StudioState,
        replay::{record_tick, start_recording},
    };

    let root = tempfile::tempdir().unwrap();
    let data_root = tempfile::tempdir().unwrap();
    let scene_rel = "scenes/meadowbrook.scene.json";
    let scene_path = root.path().join(scene_rel);
    std::fs::create_dir_all(scene_path.parent().unwrap()).unwrap();

    // Create a genuine Studio Play pin on the project exactly like Studio's F9 Comments dock.
    let mut studio = StudioState::new_with_sample();
    studio.doc.save_to_path(&scene_path).unwrap();
    studio.open_project_directory(root.path()).unwrap();
    studio.open_scene_from(&scene_path).unwrap();

    let session_id = format!("{}100-1", studio_project_prefix(root.path()));
    let session_dir = data_root.path().join("debug-sessions").join(&session_id);
    let header = SessionHeader {
        schema_version: 1,
        fixed_hz: 20,
        session_seed: 0,
        encounter_seed: 0,
        starting_area: studio.doc.name.clone(),
        starting_unix_secs: 1_700_000_000,
        build: BuildProvenanceV1::default(),
    };
    let mut writer = start_recording(&session_dir, &studio, header).unwrap();
    studio.start_play().unwrap();
    for tick in 1..=60 {
        let input = json!({"movement": [1.0, 0.0]});
        studio.step(tick, &input, &[]).unwrap();
        record_tick(&mut writer, &studio, tick, glam::Vec2::X, &[]).unwrap();
    }
    drop(writer);

    let resolved = unproject_2d_pin(
        &engine_core::World::new(),
        &engine_core::Resources::new(),
        &Default::default(),
        glam::Vec2::new(32.0, 32.0),
        None,
    );
    let pin = write_studio_pin_bundle(
        WritePinBundleArgs {
            session_dir: &session_dir,
            session_id: &session_id,
            build: BuildProvenanceV1::default(),
            paused_at_frame: 60,
            paused_at_fixed_tick: 60,
            resolved_pin: &resolved,
            camera: CameraSnapshotV1 {
                position: [0.0, 0.0],
                zoom: 1,
                zoom_steps: 0,
                viewport_logical_size: [320, 180],
                viewport_surface_size: [320, 180],
                viewport_scale: 1,
                scene_density: 1,
                rig_look_at_xyh: None,
            },
            category: PinCategory::Visual,
            note: "Human F9 pin from Studio Play",
            clean_frame: &RgbaImage::solid(64, 32, [20, 60, 40, 255]),
            clipboard: &MemoryClipboard::default(),
        },
        StudioSceneRef {
            map: scene_rel.to_owned(),
            scene_entity_id: studio.selected_entity.map(|id| id.0),
            replay_unavailable: None,
        },
    )
    .unwrap();
    let studio_bug_id = pin.comment_id;

    // An MCP agent given only the copied Studio bug ID can inspect, verify replay, edit, and export it.
    let mut cmd = command(root.path(), scene_rel, true);
    cmd.env("PATINA_DEBUG_DATA_ROOT", data_root.path());
    let mut c = Client::launch(cmd);

    let listed = c.call("debug_pins", json!({"op": "list"}), true);
    assert_eq!(listed["pins"][0]["id"], studio_bug_id);
    assert_eq!(listed["pins"][0]["note"], "Human F9 pin from Studio Play");

    let read = c.call(
        "debug_pins",
        json!({"op": "read", "id": studio_bug_id}),
        true,
    );
    assert_eq!(read["comment"]["comment_id"], studio_bug_id);
    assert_eq!(read["comment"]["paused_at_fixed_tick"], 60);

    let studio_exe_name = format!("patina-studio{}", std::env::consts::EXE_SUFFIX);
    let studio_bin = Path::new(env!("CARGO_BIN_EXE_patina-mcp"))
        .parent()
        .map(|d| d.join(&studio_exe_name))
        .filter(|p| p.is_file());
    if studio_bin.is_some() {
        let verified = c.call(
            "debug_pins",
            json!({"op": "verify_replay", "id": studio_bug_id}),
            true,
        );
        assert_eq!(verified["adapter"], "studio_play_v1");
        assert_eq!(verified["verified"], true);
        assert_eq!(verified["simulated_ticks"], 60);
        assert_eq!(verified["verified_checkpoints"], 1);
    } else {
        let missing = c.call(
            "debug_pins",
            json!({"op": "verify_replay", "id": studio_bug_id}),
            false,
        );
        assert_eq!(missing["code"], "studio_binary_missing");
    }
    let (_, report) = engine_editor::replay::verify_studio_pin_with_options(
        &pin.comment_dir,
        Some(root.path()),
        Some(&scene_path),
        false,
    )
    .unwrap();
    assert_eq!(report.simulated_ticks, 60);
    assert_eq!(report.verified_checkpoints, 1);

    let edited = c.call(
        "debug_pins",
        json!({
            "op": "edit",
            "id": studio_bug_id,
            "category": "collision",
            "note": "Triaged by MCP agent"
        }),
        true,
    );
    assert_eq!(edited["category"], "collision");
    assert_eq!(edited["note"], "Triaged by MCP agent");

    let zip = c.call(
        "debug_pins",
        json!({"op": "export_zip", "id": studio_bug_id}),
        true,
    );
    assert!(std::path::Path::new(zip["zip_path"].as_str().unwrap()).is_file());
    let shared = list_project_pins(data_root.path(), root.path()).unwrap();
    assert_eq!(shared[0].comment.note, "Triaged by MCP agent");
}

/// Without Studio there is no Play to pin: a standalone agent is told so, its old create still
/// pins the isolated debugger, a dry run writes nothing, and reads are audited as reads.
#[test]
fn standalone_pins_name_their_source_and_preview_without_writing() {
    let root = tempfile::tempdir().unwrap();
    let data_root = tempfile::tempdir().unwrap();
    debugger_scene()
        .save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    let mut cmd = command(root.path(), "map.scene.json", true);
    cmd.env("PATINA_DEBUG_DATA_ROOT", data_root.path());
    let mut c = Client::launch(cmd);
    let listing = |data: &Path| {
        let mut all = Vec::new();
        let mut stack = vec![data.to_owned()];
        while let Some(dir) = stack.pop() {
            for e in fs::read_dir(dir).unwrap() {
                let path = e.unwrap().path();
                if path.is_dir() {
                    stack.push(path.clone());
                }
                all.push(path);
            }
        }
        all.sort();
        all
    };

    let found = c.call("tool_search", json!({"name": "debug_pins"}), true);
    let properties = &found["matches"][0]["inputSchema"]["properties"];
    assert_eq!(
        properties["source"]["enum"],
        json!(["studio_play", "debug_session"])
    );
    assert_eq!(properties["dry_run"]["type"], "boolean");
    assert_eq!(properties["expected_tick"]["type"], "string");
    let docs = c.call(
        "docs_search",
        json!({"query": "pin paused studio play"}),
        true,
    );
    assert!(
        docs["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["tool"] == "debug_pins"),
        "{docs}"
    );

    let refused = c.call(
        "debug_pins",
        json!({"op": "create", "note": "door", "source": "studio_play"}),
        false,
    );
    assert_eq!(refused["code"], "studio_play_unavailable", "{refused}");
    assert_eq!(refused["path"], "source");
    assert_eq!(refused["got"], "standalone");
    assert_eq!(refused["mutated"], false);
    for (args, path) in [
        (
            json!({"op":"create","note":"door","source":"studio_play","position":[1.0,2.0]}),
            "position",
        ),
        (
            json!({"op":"create","note":"door","source":"studio_play","expected_tick":"6x"}),
            "expected_tick",
        ),
        (
            json!({"op":"create","note":"door","expected_tick":"6"}),
            "expected_tick",
        ),
        (json!({"op":"list","source":"debug_session"}), "source"),
        (json!({"op":"list","dry_run":true}), "dry_run"),
        (json!({"op":"create","note":" \n "}), "note"),
        (json!({"op":"create","note":"x".repeat(4097)}), "note"),
        (
            json!({"op":"create","source":"studio_play","note":"x".repeat(4097)}),
            "note",
        ),
    ] {
        let refused = c.call("debug_pins", args.clone(), false);
        assert_eq!(refused["code"], "invalid_arguments", "{args}: {refused}");
        assert_eq!(refused["path"], path, "{args}: {refused}");
    }

    let refused = c.call(
        "debug_pins",
        json!({"op":"create","note":"door","source":"studio_play","entity":"x"}),
        false,
    );
    assert_eq!(
        (&refused["code"], &refused["path"]),
        (&json!("invalid_id"), &json!("entity"))
    );

    // A dry run checks and reports the pin, and writes nothing.
    let before = listing(data_root.path());
    let preview = c.call(
        "debug_pins",
        json!({"op":"create","note":"  door  ","entity":"1","dry_run":true}),
        true,
    );
    assert_eq!(preview["mutated"], false, "{preview}");
    assert_eq!(preview["dry_run"], true);
    assert_eq!(preview["source"], "debug_session");
    assert_eq!(preview["id"], Value::Null);
    assert_eq!(preview["note"], "door");
    assert_eq!(preview["tick"], 0);
    assert_eq!(preview["plane_xy"], json!([16.0, 16.0]));
    assert_eq!(listing(data_root.path()), before);

    // An agent from before `source` existed pins the isolated debugger, as it always did.
    let created = c.call(
        "debug_pins",
        json!({"op":"create","note":"door","entity":"1"}),
        true,
    );
    assert_eq!(created["tick"], 0);
    assert_eq!(created["has_replay"], false);
    let id = created["id"].as_str().unwrap().to_owned();
    let edit = json!({"op":"edit","id":id,"note":"  gate ","dry_run":true});
    let previewed = c.call("debug_pins", edit, true);
    assert_eq!(previewed["mutated"], false, "{previewed}");
    assert_eq!(previewed["note"], "gate");
    let shared = list_project_pins(data_root.path(), root.path()).unwrap();
    assert_eq!(shared[0].comment.note, "door");

    c.call("debug_pins", json!({"op":"list"}), true);
    c.call("debug_pins", json!({"op":"read","id":id}), true);
    let history = c.call("history_list", json!({}), true);
    let tiers: Vec<_> = history["actions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|a| a["tool"] == "debug_pins")
        .map(|a| a["tier"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(tiers, ["write", "read", "read"], "{history}");
}
