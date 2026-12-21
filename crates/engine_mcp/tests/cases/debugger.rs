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

/// `verify_replay` of a Studio Play pin replays the map the pin was recorded on, as the Comments
/// dock's Verify replay does, not the map this session is attached to: a pin from map B checked
/// by a session on map A gets the dock's verdict. A stand-in Studio echoes its arguments.
#[cfg(unix)]
#[test]
fn verify_replay_replays_a_studio_play_pin_against_its_own_map() {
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
    use std::os::unix::fs::PermissionsExt;

    let root = tempfile::tempdir().unwrap();
    let data_root = tempfile::tempdir().unwrap();
    let tools = tempfile::tempdir().unwrap();
    let mut studio = StudioState::new_with_sample();
    for map in ["scenes/a.scene.json", "scenes/b.scene.json"] {
        let path = root.path().join(map);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        studio.doc.save_to_path(&path).unwrap();
    }
    studio.open_project_directory(root.path()).unwrap();
    studio
        .open_scene_from(&root.path().join("scenes/b.scene.json"))
        .unwrap();
    let session_id = format!("{}200-1", studio_project_prefix(root.path()));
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
    for tick in 1..=3 {
        studio
            .step(tick, &json!({"movement": [1.0, 0.0]}), &[])
            .unwrap();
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
            paused_at_frame: 3,
            paused_at_fixed_tick: 3,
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
            note: "Pinned on map B",
            clean_frame: &RgbaImage::solid(64, 32, [20, 60, 40, 255]),
            clipboard: &MemoryClipboard::default(),
        },
        StudioSceneRef {
            map: "scenes/b.scene.json".to_owned(),
            scene_entity_id: None,
            replay_unavailable: None,
        },
    )
    .unwrap();
    // A stand-in patina-studio that reports the arguments it was given.
    let fake = tools.path().join("patina-studio");
    std::fs::write(
        &fake,
        "#!/bin/sh\nprintf '{\"verified\":true,\"argv\":\"%s\"}\\n' \"$*\"\n",
    )
    .unwrap();
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();

    let mut cmd = command(root.path(), "scenes/a.scene.json", false);
    cmd.env("PATINA_DEBUG_DATA_ROOT", data_root.path())
        .env("PATINA_STUDIO_BIN", &fake);
    let mut c = Client::launch(cmd);
    let verified = c.call(
        "debug_pins",
        json!({"op": "verify_replay", "id": pin.comment_id}),
        true,
    );
    assert_eq!(verified["adapter"], "studio_play_v1", "{verified}");
    let argv = verified["argv"].as_str().unwrap();
    // The server opens the project at its canonical path, which differs from the temporary
    // directory's own path where that is a symlink (macOS `/var` is `/private/var`).
    let scene = root
        .path()
        .canonicalize()
        .unwrap()
        .join("scenes/b.scene.json");
    assert!(
        argv.contains(&format!("--scene {}", scene.display())),
        "{argv}"
    );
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
    assert_eq!(
        properties["op"]["enum"],
        json!([
            "list",
            "read",
            "create",
            "edit",
            "export_zip",
            "verify_replay",
            "trash",
            "restore",
            "undo",
            "redo"
        ])
    );
    assert_eq!(properties["include_trashed"]["type"], "boolean");
    for decimal in ["expected_pins_revision", "entry"] {
        assert_eq!(properties[decimal]["type"], "string", "{decimal}");
    }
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
    // A create's result has the fields every change result has, as TOOL_DOCS says.
    let common = |v: &Value| {
        for key in [
            "mutated",
            "dry_run",
            "op",
            "command",
            "tier",
            "entry",
            "actor",
            "pins_revision",
            "trashed",
            "label",
        ] {
            assert!(v.get(key).is_some(), "{key}: {v}");
        }
        assert_eq!((&v["op"], &v["trashed"]), (&json!("create"), &json!(false)));
    };
    common(&preview);
    assert_eq!(
        (&preview["entry"], &preview["label"]),
        (&Value::Null, &Value::Null)
    );

    // An agent from before `source` existed pins the isolated debugger, as it always did.
    let created = c.call(
        "debug_pins",
        json!({"op":"create","note":"door","entity":"1"}),
        true,
    );
    assert_eq!(created["tick"], 0);
    assert_eq!(created["has_replay"], false);
    let id = created["id"].as_str().unwrap().to_owned();
    common(&created);
    assert_eq!(created["label"], format!("pinned {id} at tick 0"));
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

/// `debug_pins` `op` with `args` at `revision`, as one JSON object.
fn pin_op(op: &str, revision: &str, extra: Value) -> Value {
    let mut args = json!({"op": op, "expected_pins_revision": revision});
    for (k, v) in extra.as_object().unwrap() {
        args[k] = v.clone();
    }
    args
}

/// A standalone writer and reader sharing one pin store, and the writer's first pin.
fn pin_pair(root: &Path, data: &Path) -> (Client, Client, String) {
    debugger_scene()
        .save_to_path(&root.join("map.scene.json"))
        .unwrap();
    let mut cmd = command(root, "map.scene.json", true);
    cmd.env("PATINA_DEBUG_DATA_ROOT", data);
    let mut c = Client::launch(cmd);
    let mut cmd = command(root, "map.scene.json", false);
    cmd.env("PATINA_DEBUG_DATA_ROOT", data);
    let reader = Client::launch(cmd);
    let created = c.call(
        "debug_pins",
        json!({"op":"create","note":"Gate","category":"gameplay","entity":"1"}),
        true,
    );
    let id = created["id"].as_str().unwrap().to_owned();
    (c, reader, id)
}

/// Trash, restore, undo and redo over stdio: one history with its revision, steps named by
/// entry, the same-pin rules, a Trash every read but `read` skips, and every refusal with its
/// code and path.
#[test]
fn standalone_pins_trash_restore_undo_and_redo_through_one_history() {
    let root = tempfile::tempdir().unwrap();
    let data = tempfile::tempdir().unwrap();
    let (mut c, mut reader, id) = pin_pair(root.path(), data.path());
    let listed = c.call("debug_pins", json!({"op":"list"}), true);
    assert_eq!(listed["pins_revision"], "1", "{listed}");
    assert_eq!(listed["redo"], json!([]));
    let actor = listed["undo"][0]["actor"].as_str().unwrap().to_owned();
    assert_eq!(
        listed["undo"],
        json!([{"entry":"1","actor":actor,"command":"debug_pin.create","id":id,
            "label":"pinned ".to_owned() + &id + " at tick 0"}])
    );
    assert_eq!(listed["pins"][0]["trashed"], false);
    assert!(listed.get("trashed").is_none(), "{listed}");

    // An edit is a step that remembers the text it replaced, and a stale revision refuses.
    let edited = c.call(
        "debug_pins",
        pin_op("edit", "1", json!({"id":id,"note":"Gate shut"})),
        true,
    );
    assert_eq!(
        edited["before"],
        json!({"note":"Gate","category":"gameplay"})
    );
    assert_eq!(
        (
            &edited["entry"],
            &edited["pins_revision"],
            &edited["command"]
        ),
        (&json!("2"), &json!("2"), &json!("debug_pin.edit"))
    );
    let stale = c.call(
        "debug_pins",
        pin_op("edit", "1", json!({"id":id,"note":"Late"})),
        false,
    );
    assert_eq!(
        (
            &stale["code"],
            &stale["path"],
            &stale["expected"],
            &stale["got"]
        ),
        (
            &json!("revision_conflict"),
            &json!("expected_pins_revision"),
            &json!("1"),
            &json!("2")
        ),
        "{stale}"
    );
    assert_eq!(stale["mutated"], false);
    let undone = c.call("debug_pins", pin_op("undo", "2", json!({})), true);
    assert_eq!(undone["note"], "Gate", "{undone}");
    assert_eq!(undone["undone"]["entry"], "2");
    assert_eq!(undone["tier"], "write");
    let redone = c.call("debug_pins", pin_op("redo", "3", json!({})), true);
    assert_eq!(redone["note"], "Gate shut", "{redone}");
    assert_eq!(redone["redone"]["command"], "debug_pin.edit");

    // A reader previews a trash; only a writer moves it. The reader is another process, with
    // a history of its own.
    let preview = reader.call(
        "debug_pins",
        pin_op("trash", "0", json!({"id":id,"dry_run":true})),
        true,
    );
    assert_eq!(
        (&preview["mutated"], &preview["trashed"], &preview["entry"]),
        (&json!(false), &json!(true), &Value::Null),
        "{preview}"
    );
    assert_eq!(preview["tier"], "destructive");
    assert_eq!(
        list_project_pins(data.path(), root.path()).unwrap().len(),
        1
    );
    let denied = reader.call("debug_pins", pin_op("trash", "0", json!({"id":id})), false);
    assert_eq!(
        (&denied["code"], &denied["path"]),
        (&json!("permission_denied"), &json!("op"))
    );
    let trashed = c.call("debug_pins", pin_op("trash", "4", json!({"id":id})), true);
    assert_eq!(
        (
            &trashed["trashed"],
            &trashed["entry"],
            &trashed["pins_revision"]
        ),
        (&json!(true), &json!("3"), &json!("5")),
        "{trashed}"
    );
    let listed = c.call(
        "debug_pins",
        json!({"op":"list","include_trashed":true}),
        true,
    );
    assert_eq!(listed["pins"], json!([]));
    assert_eq!(listed["trashed"][0]["id"], id.as_str());
    assert_eq!(listed["trashed"][0]["trashed"], true);
    let read = reader.call("debug_pins", json!({"op":"read","id":id}), true);
    assert_eq!(read["trashed"], true, "{read}");
    for args in [
        pin_op("edit", "5", json!({"id":id,"note":"No"})),
        pin_op("trash", "5", json!({"id":id})),
        json!({"op":"export_zip","id":id}),
        json!({"op":"verify_replay","id":id}),
    ] {
        let refused = c.call("debug_pins", args.clone(), false);
        assert_eq!(
            (&refused["code"], &refused["path"], &refused["mutated"]),
            (&json!("pin_trashed"), &json!("id"), &json!(false)),
            "{args}: {refused}"
        );
    }

    // Undo the trash; a restore of a live pin refuses; steps on one pin undo newest first.
    let back = c.call("debug_pins", pin_op("undo", "5", json!({})), true);
    assert_eq!(back["trashed"], false, "{back}");
    let exists = c.call(
        "debug_pins",
        pin_op("restore", "6", json!({"id":id})),
        false,
    );
    assert_eq!(
        (&exists["code"], &exists["path"]),
        (&json!("pin_exists"), &json!("id"))
    );
    let conflict = c.call(
        "debug_pins",
        pin_op("undo", "6", json!({"entry":"1"})),
        false,
    );
    assert_eq!(
        (&conflict["code"], &conflict["path"], &conflict["entry"]),
        (&json!("undo_conflict"), &json!("entry"), &json!("1")),
        "{conflict}"
    );
    assert_eq!(conflict["dependents"][0]["entry"], "2");
    c.call(
        "debug_pins",
        pin_op("undo", "6", json!({"entry":"2"})),
        true,
    );
    // Undo of a create moves the pin to Trash, with its ID.
    let uncreated = c.call(
        "debug_pins",
        pin_op("undo", "7", json!({"entry":"1"})),
        true,
    );
    assert_eq!(
        (&uncreated["trashed"], &uncreated["id"]),
        (&json!(true), &json!(id)),
        "{uncreated}"
    );
    let listed = c.call("debug_pins", json!({"op":"list"}), true);
    let redo: Vec<_> = listed["redo"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["entry"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(redo, ["1", "2", "3"], "newest first: {listed}");
    let needs = c.call(
        "debug_pins",
        pin_op("redo", "8", json!({"entry":"3"})),
        false,
    );
    assert_eq!(
        (&needs["code"], &needs["path"]),
        (&json!("redo_conflict"), &json!("entry")),
        "{needs}"
    );
    assert_eq!(needs["needs"].as_array().unwrap().len(), 2);
    let recreated = c.call("debug_pins", pin_op("redo", "8", json!({})), true);
    assert_eq!(recreated["trashed"], false, "{recreated}");
    assert_eq!(recreated["note"], "Gate");
    let unknown = c.call(
        "debug_pins",
        pin_op("undo", "9", json!({"entry":"99"})),
        false,
    );
    assert_eq!(
        (&unknown["code"], &unknown["path"]),
        (&json!("unknown_entry"), &json!("entry"))
    );
    // The reader's own history is empty; a dry run needs only read.
    let empty = reader.call(
        "debug_pins",
        pin_op("undo", "0", json!({"dry_run":true})),
        false,
    );
    assert_eq!(
        (&empty["code"], &empty["path"]),
        (&json!("empty_history"), &json!("op")),
        "{empty}"
    );

    // Every misplaced or malformed argument refuses with its path, and nothing moves.
    let missing = c.call("debug_pins", json!({"op":"trash","id":id}), false);
    assert_eq!(
        (&missing["path"], &missing["expected"], &missing["got"]),
        (
            &json!("expected_pins_revision"),
            &json!("decimal pins_revision from list"),
            &json!("omitted")
        ),
        "{missing}"
    );
    for (args, path) in [
        (
            pin_op("trash", "01", json!({"id":id})),
            "expected_pins_revision",
        ),
        (
            pin_op("trash", "x", json!({"id":id})),
            "expected_pins_revision",
        ),
        (pin_op("restore", "9", json!({})), "id"),
        (pin_op("undo", "9", json!({"id":id})), "id"),
        (pin_op("trash", "9", json!({"id":id,"note":"n"})), "note"),
        (
            pin_op("trash", "9", json!({"id":id,"category":"ui"})),
            "category",
        ),
        (pin_op("undo", "9", json!({"entity":"1"})), "entity"),
        (
            pin_op("redo", "9", json!({"position":[1.0,2.0]})),
            "position",
        ),
        (json!({"op":"list","entry":"1"}), "entry"),
        (json!({"op":"edit","id":id,"note":"n","entry":"1"}), "entry"),
        (
            json!({"op":"read","id":id,"include_trashed":true}),
            "include_trashed",
        ),
        (
            json!({"op":"list","expected_pins_revision":"9"}),
            "expected_pins_revision",
        ),
        (json!({"op":"list","dry_run":true}), "dry_run"),
        (pin_op("trash", "9", json!({"id":"DBG-nope"})), "id"),
    ] {
        let refused = c.call("debug_pins", args.clone(), false);
        assert_eq!(refused["code"], "invalid_arguments", "{args}: {refused}");
        assert_eq!(refused["path"], path, "{args}: {refused}");
        assert_eq!(refused["mutated"], false, "{args}: {refused}");
    }
    // An entry is a decimal ID, refused as `entity` is.
    let bad = c.call(
        "debug_pins",
        pin_op("undo", "9", json!({"entry":"x"})),
        false,
    );
    assert_eq!(
        (&bad["code"], &bad["path"]),
        (&json!("invalid_id"), &json!("entry"))
    );
    let absent = c.call(
        "debug_pins",
        pin_op("trash", "9", json!({"id":"DBG-20261219-7K3M9Q"})),
        false,
    );
    assert_eq!(
        (&absent["code"], &absent["path"]),
        (&json!("pin_not_found"), &json!("id"))
    );
    let listed = c.call("debug_pins", json!({"op":"list"}), true);
    assert_eq!(
        listed["pins_revision"], "9",
        "refusals move nothing: {listed}"
    );
}

/// Another program sharing the data root changes a pin (two writable `patina-mcp` cannot hold
/// one project, so here it is this test process, through the shared store): this session's
/// undo of its step is refused with the pin's location and digest, nothing moves and the step
/// stays; once the pin is byte for byte as the step left it again, the step undoes.
#[test]
fn a_pin_changed_by_another_program_refuses_undo() {
    use engine_debug::debug_pins::store::edit_project_pin;
    let root = tempfile::tempdir().unwrap();
    let data = tempfile::tempdir().unwrap();
    let (mut c, mut reader, id) = pin_pair(root.path(), data.path());
    let comment = list_project_pins(data.path(), root.path()).unwrap()[0]
        .comment_dir
        .join("comment.json");
    let original = fs::read(&comment).unwrap();
    edit_project_pin(
        data.path(),
        root.path(),
        &id,
        Some("Changed elsewhere"),
        None,
    )
    .unwrap();

    // The reader is another process, with a history of its own.
    let empty = reader.call(
        "debug_pins",
        pin_op("undo", "0", json!({"dry_run":true})),
        false,
    );
    assert_eq!(empty["code"], "empty_history", "{empty}");
    for args in [
        pin_op("undo", "1", json!({"dry_run":true})),
        pin_op("undo", "1", json!({})),
    ] {
        let refused = c.call("debug_pins", args.clone(), false);
        assert_eq!(
            (&refused["code"], &refused["path"], &refused["entry"]),
            (&json!("pin_changed_elsewhere"), &json!("id"), &json!("1")),
            "{args}: {refused}"
        );
        assert_eq!(refused["mutated"], false);
        let (expected, got) = (
            refused["expected"].as_str().unwrap(),
            refused["got"].as_str().unwrap(),
        );
        assert!(expected.starts_with("live with sha256 "), "{expected}");
        assert!(got.starts_with("live with sha256 "), "{got}");
        assert_ne!(expected, got);
    }
    let listed = c.call("debug_pins", json!({"op":"list"}), true);
    assert_eq!(listed["pins_revision"], "1", "{listed}");
    assert_eq!(listed["undo"][0]["entry"], "1", "the step stays: {listed}");
    assert_eq!(listed["pins"][0]["note"], "Changed elsewhere");

    // The other program puts back the bytes it found.
    fs::write(&comment, &original).unwrap();
    let undone = c.call("debug_pins", pin_op("undo", "1", json!({})), true);
    assert_eq!(undone["trashed"], true, "{undone}");
}

#[test]
fn debug_session_matches_studio_player_spawn_selection_and_tile_scaled_speed() {
    for (tile_size, expected_px_per_sec) in [(16_u32, 72.0_f64), (32_u32, 144.0_f64)] {
        let root = tempfile::tempdir().unwrap();
        let data = tempfile::tempdir().unwrap();
        let mut doc = SceneDocument::new_template("SpawnParity", tile_size);

        let mut prop = std::collections::BTreeMap::new();
        prop.insert("engine.transform".to_owned(), json!({"xy": [16.0, 16.0]}));
        prop.insert("sample.prop".to_owned(), json!({"sprite_kind": "signpost"}));
        doc.entities.insert(
            SceneEntityId(1),
            EntityRecord {
                extra: Default::default(),
                id: SceneEntityId(1),
                prefab: None,
                components: prop,
            },
        );

        let mut npc = std::collections::BTreeMap::new();
        npc.insert("engine.transform".to_owned(), json!({"xy": [32.0, 32.0]}));
        npc.insert("sample.npc".to_owned(), json!({"display_name": "Rowan"}));
        doc.entities.insert(
            SceneEntityId(2),
            EntityRecord {
                extra: Default::default(),
                id: SceneEntityId(2),
                prefab: None,
                components: npc,
            },
        );

        let mut kin = std::collections::BTreeMap::new();
        kin.insert("engine.transform".to_owned(), json!({"xy": [48.0, 48.0]}));
        kin.insert(
            "engine.rigid_body_2d".to_owned(),
            json!({"settings": {"id": "kin", "kind": "kinematic"}}),
        );
        doc.entities.insert(
            SceneEntityId(3),
            EntityRecord {
                extra: Default::default(),
                id: SceneEntityId(3),
                prefab: None,
                components: kin,
            },
        );

        let mut player = std::collections::BTreeMap::new();
        player.insert("engine.transform".to_owned(), json!({"xy": [128.0, 128.0]}));
        player.insert("sample.player_spawn".to_owned(), json!({"move_speed": 4.5}));
        doc.entities.insert(
            SceneEntityId(4),
            EntityRecord {
                extra: Default::default(),
                id: SceneEntityId(4),
                prefab: None,
                components: player,
            },
        );
        doc.next_entity_id = 5;
        doc.save_to_path(&root.path().join("map.scene.json"))
            .unwrap();

        let mut cmd = command(root.path(), "map.scene.json", true);
        cmd.arg("--execute")
            .env("PATINA_DEBUG_DATA_ROOT", data.path());
        let mut c = Client::launch(cmd);

        let docs = c.call("docs_search", json!({"query": "sample.player_spawn"}), true);
        assert!(
            docs["matches"]
                .as_array()
                .unwrap()
                .iter()
                .any(|m| m["tool"] == "debug_session"),
            "{docs}"
        );

        c.call("debug_session", json!({"op": "start", "hz": 20}), true);
        let stepped = c.call(
            "debug_session",
            json!({"op": "step", "ticks": 10, "movement": [1.0, 0.0]}),
            true,
        );
        let entities = stepped["entities"].as_array().unwrap();
        let pos_of = |id: &str| -> [f64; 2] {
            let row = entities
                .iter()
                .find(|e| e["entity"] == id)
                .unwrap_or_else(|| panic!("missing entity {id} in {stepped}"));
            [
                row["position"][0].as_f64().unwrap(),
                row["position"][1].as_f64().unwrap(),
            ]
        };
        assert_eq!(pos_of("1"), [16.0, 16.0]);
        assert_eq!(pos_of("2"), [32.0, 32.0]);
        assert_eq!(pos_of("3"), [48.0, 48.0]);
        let p4 = pos_of("4");
        assert!(
            (p4[0] - (128.0 + expected_px_per_sec * 0.5)).abs() < 0.05
                && (p4[1] - 128.0).abs() < 1e-3,
            "tile_size={tile_size}: got {p4:?}"
        );

        // Diagonal [1.0, 1.0] normalizes to unit length, not sqrt(2).
        let diag = c.call(
            "debug_session",
            json!({"op": "step", "ticks": 10, "movement": [1.0, 1.0]}),
            true,
        );
        let diag_entities = diag["entities"].as_array().unwrap();
        let d4 = diag_entities.iter().find(|e| e["entity"] == "4").unwrap();
        let dx = d4["position"][0].as_f64().unwrap() - p4[0];
        let dy = d4["position"][1].as_f64().unwrap() - p4[1];
        let dist = (dx * dx + dy * dy).sqrt();
        assert!(
            (dist - expected_px_per_sec * 0.5).abs() < 0.05,
            "diagonal dist={dist}, expected={}",
            expected_px_per_sec * 0.5
        );

        // Omitted-entity capture & pin creation focus on entity 4 (`sample.player_spawn`), and verify_replay passes.
        let captured = c.call("debug_session", json!({"op": "capture"}), true);
        assert!(
            (captured["focus"][0].as_f64().unwrap() - d4["position"][0].as_f64().unwrap()).abs()
                < 1e-3,
            "{captured}"
        );
        let pinned = c.call(
            "debug_pins",
            json!({
                "op": "create",
                "source": "debug_session",
                "category": "gameplay",
                "note": "PlayerSpawn focus pin"
            }),
            true,
        );
        let pin_id = pinned["id"].as_str().unwrap();
        let verified = c.call(
            "debug_pins",
            json!({"op": "verify_replay", "id": pin_id}),
            true,
        );
        assert_eq!(verified["verified"], true, "{verified}");
        assert_eq!(
            verified["screenshot_diff"]["changed_pixels"], 0,
            "{verified}"
        );
        c.call("debug_session", json!({"op": "stop"}), true);

        // Custom `move_speed: 6.0` via `transaction_apply` scales by `tile_size`.
        c.call(
            "transaction_apply",
            json!({
                "expected_revision": "0",
                "label": "Faster player",
                "dry_run": false,
                "edits": [{
                    "op": "component.set",
                    "entity": "4",
                    "component": "sample.player_spawn",
                    "field": "move_speed",
                    "value": 6.0
                }]
            }),
            true,
        );
        c.call("debug_session", json!({"op": "start", "hz": 20}), true);
        let custom = c.call(
            "debug_session",
            json!({"op": "step", "ticks": 10, "movement": [0.0, 1.0]}),
            true,
        );
        let c4 = custom["entities"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["entity"] == "4")
            .unwrap();
        let expected_custom = 6.0 * f64::from(tile_size) * 0.5;
        assert!(
            (c4["position"][1].as_f64().unwrap() - (128.0 + expected_custom)).abs() < 0.05,
            "tile_size={tile_size}: {c4}"
        );
        c.call("debug_session", json!({"op": "stop"}), true);
    }

    // Isometric2to1 without `PlayerSpawn` selects `engine.sprite_source` at Studio's 96.0 px/s fallback.
    let iso_root = tempfile::tempdir().unwrap();
    let iso_data = tempfile::tempdir().unwrap();
    let mut iso = SceneDocument::new_template("IsoSprite", 32);
    iso.properties
        .insert("game_projection".to_owned(), json!("isometric_2_to_1"));
    let mut fixed_body = std::collections::BTreeMap::new();
    fixed_body.insert("engine.transform".to_owned(), json!({"xy": [0.0, 0.0]}));
    fixed_body.insert(
        "engine.rigid_body_2d".to_owned(),
        json!({"settings": {"id": "wall", "kind": "fixed"}}),
    );
    iso.entities.insert(
        SceneEntityId(1),
        EntityRecord {
            extra: Default::default(),
            id: SceneEntityId(1),
            prefab: None,
            components: fixed_body,
        },
    );
    let mut sprite_actor = std::collections::BTreeMap::new();
    sprite_actor.insert("engine.transform".to_owned(), json!({"xy": [64.0, 64.0]}));
    sprite_actor.insert(
        "engine.sprite_source".to_owned(),
        json!({"source": "sprites/hero.sprite.json"}),
    );
    iso.entities.insert(
        SceneEntityId(2),
        EntityRecord {
            extra: Default::default(),
            id: SceneEntityId(2),
            prefab: None,
            components: sprite_actor,
        },
    );
    iso.next_entity_id = 3;
    iso.save_to_path(&iso_root.path().join("iso.scene.json"))
        .unwrap();

    let mut iso_cmd = command(iso_root.path(), "iso.scene.json", true);
    iso_cmd
        .arg("--execute")
        .env("PATINA_DEBUG_DATA_ROOT", iso_data.path());
    let mut iso_c = Client::launch(iso_cmd);
    iso_c.call("debug_session", json!({"op": "start", "hz": 20}), true);
    let iso_step = iso_c.call(
        "debug_session",
        json!({"op": "step", "ticks": 10, "movement": [1.0, 0.0]}),
        true,
    );
    let iso_entities = iso_step["entities"].as_array().unwrap();
    let i1 = iso_entities.iter().find(|e| e["entity"] == "1").unwrap();
    let i2 = iso_entities.iter().find(|e| e["entity"] == "2").unwrap();
    assert_eq!(
        [
            i1["position"][0].as_f64().unwrap(),
            i1["position"][1].as_f64().unwrap()
        ],
        [0.0, 0.0]
    );
    let idx = i2["position"][0].as_f64().unwrap() - 64.0;
    let idy = i2["position"][1].as_f64().unwrap() - 64.0;
    let idist = (idx * idx + idy * idy).sqrt();
    assert!(
        (idist - 48.0).abs() < 0.05 && idx > 0.0 && idy < 0.0,
        "iso sprite moved ({idx}, {idy}), dist={idist}"
    );
    iso_c.call("debug_session", json!({"op": "stop"}), true);

    // Isometric2to1 with only a spriteless kinematic body selects no default actor (matching
    // Studio Play's hidden Preview Explorer), so omitted-entity steps leave the body unmoved and
    // verify_replay holds.
    let no_player_root = tempfile::tempdir().unwrap();
    let no_player_data = tempfile::tempdir().unwrap();
    let mut no_player_iso = SceneDocument::new_template("IsoSpritelessPlatform", 32);
    no_player_iso
        .properties
        .insert("game_projection".to_owned(), json!("isometric_2_to_1"));
    let mut kin_platform = std::collections::BTreeMap::new();
    kin_platform.insert("engine.transform".to_owned(), json!({"xy": [32.0, 48.0]}));
    kin_platform.insert(
        "engine.rigid_body_2d".to_owned(),
        json!({"settings": {"id": "moving_ledge", "kind": "kinematic"}}),
    );
    no_player_iso.entities.insert(
        SceneEntityId(1),
        EntityRecord {
            extra: Default::default(),
            id: SceneEntityId(1),
            prefab: None,
            components: kin_platform,
        },
    );
    no_player_iso.next_entity_id = 2;
    no_player_iso
        .save_to_path(&no_player_root.path().join("spriteless.scene.json"))
        .unwrap();

    let mut np_cmd = command(no_player_root.path(), "spriteless.scene.json", true);
    np_cmd
        .arg("--execute")
        .env("PATINA_DEBUG_DATA_ROOT", no_player_data.path());
    let mut np_c = Client::launch(np_cmd);
    np_c.call("debug_session", json!({"op": "start", "hz": 20}), true);
    let np_step = np_c.call(
        "debug_session",
        json!({"op": "step", "ticks": 10, "movement": [1.0, 0.0]}),
        true,
    );
    let np_until = np_c.call(
        "debug_session",
        json!({
            "op": "step_until",
            "max_ticks": 10,
            "movement": [1.0, 1.0],
            "condition": {"kind": "tick", "tick": 15}
        }),
        true,
    );
    assert_eq!(np_until["matched"], true, "{np_until}");
    for reply in [&np_step, &np_until] {
        let e1 = &reply["entities"][0];
        assert_eq!(e1["entity"], "1");
        assert_eq!(
            [
                e1["position"][0].as_f64().unwrap(),
                e1["position"][1].as_f64().unwrap()
            ],
            [32.0, 48.0],
            "spriteless kinematic body must not move when entity is omitted: {reply}"
        );
    }
    let np_capture = np_c.call("debug_session", json!({"op": "capture"}), true);
    assert_eq!(np_capture["focus"], json!([32.0, 48.0]), "{np_capture}");
    let np_pin = np_c.call(
        "debug_pins",
        json!({
            "op": "create",
            "source": "debug_session",
            "category": "gameplay",
            "note": "Playerless isometric platform check"
        }),
        true,
    );
    assert_eq!(np_pin["plane_xy"], json!([32.0, 48.0]), "{np_pin}");
    assert_eq!(np_pin["tile_coord"], json!([1, 1]), "{np_pin}");
    let np_verified = np_c.call(
        "debug_pins",
        json!({"op": "verify_replay", "id": np_pin["id"]}),
        true,
    );
    assert_eq!(np_verified["verified"], true, "{np_verified}");
    np_c.call("debug_session", json!({"op": "stop"}), true);
}
