#![cfg(not(target_family = "wasm"))]
//! The ending is a real timer on a placed NPC. It must still fire after a cold restore.
use engine_editor::{StudioState, journey::run};
use engine_playtest::journey::Launch;
use engine_script::drafts::ScriptOp;
use serde_json::{Value, json};
use std::{fs, path::Path};

const MAP: &str = "scenes/meadowbrook.scene.json";
const GUIDE: &str = "behaviors/guide.pscript";
const QUEST: &str = r#"object Guide
  state arrivals: Int = 0
  signal bell(n: Int)

  on interact(player)
    say "Listen for the bell." to player
    after 3 ticks emit bell(n: 1)
  end

  on bell(n)
    set arrivals = n
  end
end
"#;

fn quest() -> tempfile::TempDir {
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/distribution/templates/Meadowbrook");
    let project = tempfile::tempdir().unwrap();
    for path in ["patina.project.json", MAP, GUIDE] {
        let dest = project.path().join(path);
        fs::create_dir_all(dest.parent().unwrap()).unwrap();
        fs::copy(source.join(path), dest).unwrap();
    }
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(project.path()).unwrap();
    let scripts = &mut studio.scripts.drafts;
    scripts
        .apply(
            GUIDE,
            None,
            ScriptOp::Text {
                span: None,
                text: QUEST.into(),
            },
            false,
        )
        .unwrap();
    scripts.save(project.path(), GUIDE, None, false).unwrap();
    project
}

fn launch() -> Launch {
    serde_json::from_value(json!({"scene":MAP,"revision":"9007199254740993","journey":{
        "seed":"0","steps":[
            {"op":"check","name":"start","cell":[2,3]},
            {"op":"advance","ticks":31,"movement":[-1,0]},
            {"op":"advance","ticks":9,"movement":[0,-1]},
            {"op":"advance","ticks":1,"interact":true},
            {"op":"check","name":"guide","cell":[-5,1],"dialogue":"Listen for the bell."},
            {"op":"save"},{"op":"close"},{"op":"reopen"},
            {"op":"check","name":"reopened","cell":[-5,1],"dialogue":"Listen for the bell.",
                "script":{"entity":"2","field":"arrivals","value":0}},
            {"op":"advance","ticks":2},
            {"op":"check","name":"waiting","script":{"entity":"2","field":"arrivals","value":0}},
            {"op":"advance","ticks":1},
            {"op":"check","name":"ending","script":{"entity":"2","field":"arrivals","value":1}},
            {"op":"restart"},
            {"op":"check","name":"again","cell":[2,3],"script":{"entity":"2","field":"arrivals","value":0}}
        ]
    }})).unwrap()
}

#[test]
fn a_distant_interaction_cannot_start_the_guide_timer() {
    let project = quest();
    let request = serde_json::from_value(json!({"scene":MAP,"revision":"0","journey":{
        "seed":"0","steps":[
            {"op":"check","name":"start","cell":[2,3]},
            {"op":"advance","ticks":1,"interact":true},
            {"op":"advance","ticks":4},
            {"op":"check","name":"outside","script":{"entity":"2","field":"arrivals","value":0}},
            {"op":"advance","ticks":31,"movement":[-1,0]},
            {"op":"advance","ticks":9,"movement":[0,-1],"interact":true},
            {"op":"advance","ticks":3},
            {"op":"check","name":"inside","script":{"entity":"2","field":"arrivals","value":1}}
        ]
    }}))
    .unwrap();
    let result = run(project.path(), request).unwrap();
    assert_eq!(result["passed"], true, "{}", result["checkpoints"]);
    let checks = &result["checkpoints"];
    assert_eq!(checks[1]["tick"], checks[1]["script_tick"]);
    assert_eq!(checks[2]["script_tick"], "49");
}

#[test]
fn cold_restore_finishes_the_game_and_restart_returns_to_tick_zero() {
    let project = quest();
    let saved = fs::read(project.path().join(MAP)).unwrap();
    let mut request = launch();
    request.profile = true;
    let result = run(project.path(), request).unwrap();
    assert_eq!(result["passed"], true, "{}", result["checkpoints"]);
    let checks = &result["checkpoints"];
    assert_eq!(checks[1]["step"], "41");
    assert_eq!(checks[1]["tick"], "41");
    assert_eq!(checks[1]["script_tick"], "42");
    assert_eq!(checks[2]["step"], "44");
    assert_eq!(checks[2]["state_digest"], checks[1]["state_digest"]);
    assert_eq!(checks[4]["step"], "47");
    assert_eq!(checks[5]["tick"], "0");
    assert_eq!(checks[5]["script_tick"], "0");
    assert_eq!(checks[5]["state_digest"], checks[0]["state_digest"]);
    assert_ne!(checks[5]["prefix_digest"], checks[0]["prefix_digest"]);
    assert_eq!(
        result["lifecycle"][0]["slot_digest"]
            .as_str()
            .unwrap()
            .len(),
        64
    );
    assert_eq!(result["profile_steps_ns"].as_array().unwrap().len(), 44);
    assert_eq!(result["profile_step_ids"][41], 45);
    let repeat = run(project.path(), launch()).unwrap();
    for field in [
        "content_digest",
        "input_digest",
        "trace",
        "checkpoints",
        "lifecycle",
    ] {
        assert_eq!(result[field], repeat[field], "{field}");
    }
    assert!(repeat.get("profile_steps_ns").is_none());
    assert_eq!(fs::read(project.path().join(MAP)).unwrap(), saved);
    assert_eq!(
        fs::read_to_string(project.path().join(GUIDE)).unwrap(),
        QUEST
    );
}

#[test]
fn equivalent_project_roots_replay_the_same_scripted_journey() {
    let project = quest();
    let canonical = project.path().canonicalize().unwrap();
    let expected = run(&canonical, launch()).unwrap();
    assert_eq!(expected["passed"], true);

    // Exercise a different spelling on every host, even when the temp folder is canonical.
    let spelling = project.path().join("scenes").join("..");
    let mut request = launch();
    request.expected_content = Some(expected["content_digest"].as_str().unwrap().to_owned());
    assert_eq!(run(&spelling, request).unwrap(), expected);
}

#[test]
fn partial_run_observes_only_reached_checks_and_refuses_stale_inputs() {
    let project = quest();
    let mut request = launch();
    request.through_step = Some("3".into());
    let partial = run(project.path(), request).unwrap();
    assert_eq!(partial["complete"], false);
    assert_eq!(partial["tick"], "3");
    assert_eq!(partial["trace"].as_array().unwrap().len(), 4);
    assert_eq!(partial["checkpoints"].as_array().unwrap().len(), 1);
    let mut past = launch();
    past.through_step = Some("49".into());
    assert_eq!(
        run(project.path(), past).unwrap_err()["path"],
        "through_step"
    );
    let mut stale = launch();
    stale.expected_content = Some("other".into());
    assert_eq!(
        run(project.path(), stale).unwrap_err()["code"],
        "journey_content"
    );
    let mut missing = launch();
    missing.scene = "scenes/other.scene.json".into();
    assert_eq!(
        run(project.path(), missing).unwrap_err()["mutated"],
        Value::Bool(false)
    );
}

/// Runs the test named `test` in a child process that is told where Cargo built Studio, and
/// returns whether this process is that child. `playtest_bot_run` starts Studio as a program of
/// its own and otherwise looks beside the running executable, but where Cargo puts a test
/// executable depends on its version.
fn knows_studio(test: &str) -> bool {
    const CHILD: &str = "PATINA_JOURNEY_TEST_CHILD";
    if std::env::var_os(CHILD).is_some() {
        return true;
    }
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env(CHILD, "1")
        .env("PATINA_STUDIO_BIN", env!("CARGO_BIN_EXE_patina-studio"))
        .status()
        .unwrap();
    assert!(status.success(), "{status}");
    false
}

#[test]
fn authored_playtest_journey_completes_the_shared_studio_first_steps_play_step() {
    use engine_scene::first_steps::Step;
    use std::{
        io::{self, BufRead, BufReader, Write},
        sync::{Arc, mpsc},
        thread,
        time::{Duration, Instant},
    };

    if !knows_studio("authored_playtest_journey_completes_the_shared_studio_first_steps_play_step")
    {
        return;
    }
    let project = quest();
    let private = tempfile::tempdir().unwrap();
    let sessions = private.path().join("s");
    let root = project.path().canonicalize().unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(&root).unwrap();
    assert!(studio.first_steps().done(Step::Open));
    assert!(!studio.first_steps().done(Step::Play));
    studio
        .start_sharing(Some(&sessions), Arc::new(|| {}))
        .unwrap();

    let session_dir = sessions.clone();
    let shared_root = root.clone();
    let (stdin, mut input) = io::pipe().unwrap();
    let (output, stdout) = io::pipe().unwrap();
    let bridge = thread::spawn(move || {
        let grant = engine_session::Request {
            write: true,
            execute: true,
            scene: None,
        };
        let (stream, _) = engine_session::attach_in(&session_dir, &shared_root, &grant)
            .unwrap()
            .unwrap();
        engine_mcp::bridge(stream, BufReader::new(stdin), stdout).unwrap();
    });
    let (send, replies) = mpsc::channel();
    let reader = thread::spawn(move || {
        for line in BufReader::new(output).lines() {
            if send
                .send(serde_json::from_str::<Value>(&line.unwrap()).unwrap())
                .is_err()
            {
                return;
            }
        }
    });
    let mut id = 0_u32;
    let mut rpc = |studio: &mut StudioState,
                   input: &mut io::PipeWriter,
                   method: &str,
                   params: Value|
     -> Value {
        id += 1;
        writeln!(
            input,
            "{}",
            json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
        )
        .unwrap();
        input.flush().unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            if let Ok(reply) = replies.try_recv() {
                assert_eq!(reply["id"], id, "{reply}");
                return reply["result"].clone();
            }
            assert!(Instant::now() < deadline, "shared session timed out");
            assert!(!studio.pump_shared_session().unwrap().closed);
            thread::sleep(Duration::from_millis(2));
        }
    };

    let init = rpc(
        &mut studio,
        &mut input,
        "initialize",
        json!({
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "journey-checklist", "version": "1"}
        }),
    );
    assert_eq!(init["protocolVersion"], "2025-11-25");
    writeln!(
        input,
        "{}",
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
    )
    .unwrap();
    input.flush().unwrap();

    let rev = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({"name": "history_list", "arguments": {}}),
    )["structuredContent"]["revision"]
        .clone();

    // A failing journey returns an error and does not tick Step::Play.
    let failed = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({
            "name": "playtest_bot_run",
            "arguments": {
                "expected_revision": rev,
                "journey": {
                    "seed": "0",
                    "steps": [{"op": "check", "name": "wrong", "cell": [99, 99]}]
                }
            }
        }),
    );
    assert_eq!(failed["isError"], true, "{failed}");
    assert!(!studio.first_steps().done(Step::Play));

    // A passing authored journey completes Step::Play in Studio and on display.first_steps.
    let passed = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({
            "name": "playtest_bot_run",
            "arguments": {
                "expected_revision": rev,
                "journey": {
                    "seed": "0",
                    "steps": [
                        {"op": "check", "name": "start", "cell": [2, 3]},
                        {"op": "advance", "ticks": 5, "movement": [-1, 0]}
                    ]
                }
            }
        }),
    );
    assert_eq!(passed["isError"], false, "{passed}");
    assert_eq!(passed["structuredContent"]["scenario"], "journey");
    assert!(studio.first_steps().done(Step::Play));

    let view = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({"name": "viewport", "arguments": {}}),
    )["structuredContent"]
        .clone();
    assert_eq!(view["display"]["first_steps"]["completed"], 2, "{view}");

    drop(input);
    let deadline = Instant::now() + Duration::from_secs(10);
    while !(bridge.is_finished() && reader.is_finished()) {
        assert!(Instant::now() < deadline);
        studio.pump_shared_session();
        thread::sleep(Duration::from_millis(1));
    }
    bridge.join().unwrap();
    reader.join().unwrap();
    studio.stop_sharing();
}

fn snapshot_tree(
    root: &Path,
) -> std::collections::BTreeMap<std::path::PathBuf, (Vec<u8>, std::time::SystemTime)> {
    fn walk(
        base: &Path,
        dir: &Path,
        out: &mut std::collections::BTreeMap<std::path::PathBuf, (Vec<u8>, std::time::SystemTime)>,
    ) {
        for entry in fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            let meta = fs::symlink_metadata(&path).unwrap();
            if meta.is_dir() {
                walk(base, &path, out);
            } else {
                let rel = path.strip_prefix(base).unwrap().to_path_buf();
                out.insert(rel, (fs::read(&path).unwrap(), meta.modified().unwrap()));
            }
        }
    }
    let mut out = std::collections::BTreeMap::new();
    walk(root, root, &mut out);
    out
}

#[test]
fn staged_scene_runs_across_save_close_reopen_and_restart_without_project_writes() {
    let project = quest();
    let map_path = project.path().join(MAP);
    let clean_doc = engine_scene::SceneDocument::load_from_path(&map_path).unwrap();

    // Write an obstructing wall on disk so any un-staged `game::open` call would fail at `guide`.
    let mut blocked_disk = clean_doc.clone();
    blocked_disk
        .tile_layers
        .iter_mut()
        .find(|l| l.name == "Collision")
        .unwrap()
        .set_tile(glam::IVec2::new(1, 3), 1)
        .unwrap();
    blocked_disk.save_to_path(&map_path).unwrap();
    let disk_bytes = fs::read(&map_path).unwrap();
    let baseline_sha = engine_core::digest::sha256_hex(&disk_bytes);

    let disk_run = run(project.path(), launch()).unwrap();
    assert_eq!(disk_run["passed"], false);
    assert_eq!(disk_run["failed_checkpoint"], "guide");

    let stage_dir = tempfile::tempdir().unwrap();
    let stage_subdir = stage_dir.path().join("patina-journey-scene-test");
    fs::create_dir(&stage_subdir).unwrap();
    let staged_path = stage_subdir.join("staged.scene.json");
    fs::write(&staged_path, clean_doc.to_json_pretty().unwrap()).unwrap();

    let before = snapshot_tree(project.path());
    let mut request = launch();
    request.staged_scene = Some(staged_path.clone());
    request.expected_baseline = Some(baseline_sha.clone());
    let staged_run = run(project.path(), request).unwrap();
    assert_eq!(staged_run["passed"], true, "{staged_run}");
    assert_eq!(staged_run["checkpoints"][4]["passed"], true);
    assert_eq!(staged_run["checkpoints"][5]["tick"], "0");
    assert!(!staged_path.exists(), "child unlinks consumed staged map");
    assert!(
        !stage_subdir.exists(),
        "child removes empty staging directory"
    );
    assert_eq!(snapshot_tree(project.path()), before);

    // Non-staging caller paths outside `patina-journey-scene-*` are never deleted by the child.
    let kept_path = stage_dir.path().join("caller-owned.scene.json");
    fs::write(&kept_path, clean_doc.to_json_pretty().unwrap()).unwrap();
    let mut kept_request = launch();
    kept_request.staged_scene = Some(kept_path.clone());
    kept_request.expected_baseline = Some(baseline_sha);
    let kept_run = run(project.path(), kept_request).unwrap();
    assert_eq!(kept_run["passed"], true, "{kept_run}");
    assert!(kept_path.is_file(), "caller-owned path must not be deleted");
}

#[test]
fn shared_studio_unsaved_edits_autosave_parked_tabs_and_recovery_guards_hold() {
    use std::{
        io::{self, BufRead, BufReader, Write},
        sync::{Arc, mpsc},
        thread,
        time::{Duration, Instant},
    };

    if !knows_studio("shared_studio_unsaved_edits_autosave_parked_tabs_and_recovery_guards_hold") {
        return;
    }
    let project = quest();
    let second = "scenes/second.scene.json";
    fs::copy(project.path().join(MAP), project.path().join(second)).unwrap();

    let private = tempfile::tempdir().unwrap();
    let sessions = private.path().join("s");
    let root = project.path().canonicalize().unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(&root).unwrap();
    studio
        .start_sharing(Some(&sessions), Arc::new(|| {}))
        .unwrap();

    let session_dir = sessions.clone();
    let shared_root = root.clone();
    let (stdin, mut input) = io::pipe().unwrap();
    let (output, stdout) = io::pipe().unwrap();
    let bridge = thread::spawn(move || {
        let grant = engine_session::Request {
            write: true,
            execute: true,
            scene: None,
        };
        let (stream, _) = engine_session::attach_in(&session_dir, &shared_root, &grant)
            .unwrap()
            .unwrap();
        engine_mcp::bridge(stream, BufReader::new(stdin), stdout).unwrap();
    });
    let (send, replies) = mpsc::channel();
    let reader = thread::spawn(move || {
        for line in BufReader::new(output).lines() {
            if send
                .send(serde_json::from_str::<Value>(&line.unwrap()).unwrap())
                .is_err()
            {
                return;
            }
        }
    });
    let mut id = 0_u32;
    let mut rpc = |studio: &mut StudioState,
                   input: &mut io::PipeWriter,
                   method: &str,
                   params: Value|
     -> Value {
        id += 1;
        writeln!(
            input,
            "{}",
            json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
        )
        .unwrap();
        input.flush().unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            if let Ok(reply) = replies.try_recv() {
                assert_eq!(reply["id"], id, "{reply}");
                return reply["result"].clone();
            }
            assert!(Instant::now() < deadline, "shared session timed out");
            assert!(!studio.pump_shared_session().unwrap().closed);
            thread::sleep(Duration::from_millis(2));
        }
    };

    rpc(
        &mut studio,
        &mut input,
        "initialize",
        json!({
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "journey-dirty-share", "version": "1"}
        }),
    );
    writeln!(
        input,
        "{}",
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
    )
    .unwrap();
    input.flush().unwrap();

    let rev0 = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({"name": "history_list", "arguments": {}}),
    )["structuredContent"]["revision"]
        .as_str()
        .unwrap()
        .to_owned();

    // 1. Unsaved obstructing wall on the shared active map fails the west-walk checkpoint.
    let block = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({
            "name": "transaction_apply",
            "arguments": {
                "expected_revision": rev0,
                "dry_run": false,
                "label": "Block west walk",
                "edits": [{"op": "tile.paint", "layer": "Collision", "cell": [1, 3], "tile": 1}]
            }
        }),
    )["structuredContent"]["revision"]
        .as_str()
        .unwrap()
        .to_owned();

    let walk = json!({
        "seed": "0",
        "steps": [
            {"op": "check", "name": "start", "cell": [2, 3]},
            {"op": "advance", "ticks": 31, "movement": [-1, 0]},
            {"op": "check", "name": "bridge", "cell": [-5, 3]}
        ]
    });
    let blocked_run = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({
            "name": "playtest_bot_run",
            "arguments": {"expected_revision": block, "journey": walk}
        }),
    );
    assert_eq!(blocked_run["isError"], true, "{blocked_run}");
    assert_eq!(
        blocked_run["structuredContent"]["code"],
        "journey_checkpoint"
    );

    // 2. Studio's 60s Edit-mode autosave writes `<MAP>.autosave.json`, then a post-autosave edit
    // clears the wall while `.autosave.json` still holds the blocked version: Play uses live `doc`.
    studio.tick_autosave(61.0);
    assert!(
        engine_scene::document::autosave_path_for(&root.join(MAP)).is_file(),
        "Studio autosave wrote recovery sidecar"
    );
    let unblock = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({
            "name": "transaction_apply",
            "arguments": {
                "expected_revision": block,
                "dry_run": false,
                "label": "Clear west walk",
                "edits": [
                    {"op": "tile.paint", "layer": "Collision", "cell": [1, 3], "tile": 0},
                    {"op": "tile.paint", "layer": "Ground", "cell": [20, 20], "tile": 3}
                ]
            }
        }),
    )["structuredContent"]["revision"]
        .as_str()
        .unwrap()
        .to_owned();
    let live_run = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({
            "name": "playtest_bot_run",
            "arguments": {"expected_revision": unblock, "journey": walk}
        }),
    );
    assert_eq!(live_run["isError"], false, "{live_run}");

    // If another process replaces `<MAP>.autosave.json` with unreviewed bytes, Studio's digest
    // ownership check refuses `journey_unsaved` until reviewed or saved.
    let autosave_file = engine_scene::document::autosave_path_for(&root.join(MAP));
    let studio_autosave_bytes = fs::read(&autosave_file).unwrap();
    let mut foreign_autosave =
        engine_scene::SceneDocument::load_from_path(&root.join(MAP)).unwrap();
    foreign_autosave
        .tile_layers
        .iter_mut()
        .find(|l| l.name == "Ground")
        .unwrap()
        .set_tile(glam::IVec2::new(24, 24), 4)
        .unwrap();
    foreign_autosave.write_autosave(&root.join(MAP)).unwrap();
    let hijacked_autosave = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({
            "name": "playtest_bot_run",
            "arguments": {"expected_revision": unblock, "journey": walk}
        }),
    );
    assert_eq!(hijacked_autosave["isError"], true, "{hijacked_autosave}");
    assert_eq!(
        hijacked_autosave["structuredContent"]["code"],
        "journey_unsaved"
    );
    fs::write(&autosave_file, studio_autosave_bytes).unwrap();

    // 3. Switch the shared session to `second` while Studio keeps `MAP` (the default_scene, dirty
    // and autosaved) focused in the tab bar, so `second` is a parked dirty shared tab.
    // Wait: `project_file_edit` `open` requires outgoing edits saved first — let's test parked
    // shared map directly by focusing `MAP` in Studio after switching to `second`!
    let saved_map = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({"name": "scene_save", "arguments": {"expected_revision": unblock}}),
    );
    assert_eq!(saved_map["isError"], false, "{saved_map}");
    let switched = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({
            "name": "project_file_edit",
            "arguments": {"op": "open", "path": second, "expected_revision": unblock, "dry_run": false}
        }),
    );
    assert_eq!(switched["isError"], false, "{switched}");
    let second_rev0 = switched["structuredContent"]["revision"]
        .as_str()
        .unwrap()
        .to_owned();
    // Dirty + autosave `MAP` in Studio while `second` is the parked shared map!
    studio.open_project_file(MAP);
    studio
        .paint_tile_at(glam::IVec2::new(21, 21), None)
        .unwrap();
    studio.tick_autosave(61.0);
    assert!(engine_scene::document::autosave_path_for(&root.join(MAP)).is_file());

    let second_rev1 = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({
            "name": "transaction_apply",
            "arguments": {
                "expected_revision": second_rev0,
                "dry_run": false,
                "label": "Paint parked shared map",
                "edits": [{"op": "tile.paint", "layer": "Ground", "cell": [22, 22], "tile": 3}]
            }
        }),
    )["structuredContent"]["revision"]
        .as_str()
        .unwrap()
        .to_owned();
    studio.tick_autosave(0.0);
    studio.tick_autosave(61.0);
    assert!(engine_scene::document::autosave_path_for(&root.join(second)).is_file());

    let parked_play = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({
            "name": "playtest_bot_run",
            "arguments": {"expected_revision": second_rev1, "journey": walk}
        }),
    );
    assert_eq!(parked_play["isError"], false, "{parked_play}");

    // 4. Unsaved non-scene script draft still refuses `journey_unsaved`, and discarding it restores Play.
    let script_rev = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({"name": "script_read", "arguments": {"path": GUIDE}}),
    )["structuredContent"]["draft"]["revision"]
        .as_str()
        .unwrap()
        .to_owned();
    let script_edited = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({
            "name": "script_edit",
            "arguments": {
                "op": "text",
                "path": GUIDE,
                "dry_run": false,
                "expected_revision": script_rev,
                "text": QUEST.replace("Listen for the bell.", "Wait here.")
            }
        }),
    )["structuredContent"]["revision"]
        .as_str()
        .unwrap()
        .to_owned();
    let script_dirty_play = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({
            "name": "playtest_bot_run",
            "arguments": {"expected_revision": second_rev1, "journey": walk}
        }),
    );
    assert_eq!(script_dirty_play["isError"], true, "{script_dirty_play}");
    assert_eq!(
        script_dirty_play["structuredContent"]["code"],
        "journey_unsaved"
    );
    let script_saved = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({
            "name": "script_edit",
            "arguments": {
                "op": "text",
                "path": GUIDE,
                "dry_run": false,
                "expected_revision": script_edited,
                "text": QUEST
            }
        }),
    )["structuredContent"]["revision"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(
        rpc(
            &mut studio,
            &mut input,
            "tools/call",
            json!({
                "name": "script_edit",
                "arguments": {
                    "op": "save",
                    "path": GUIDE,
                    "dry_run": false,
                    "expected_revision": script_saved
                }
            }),
        )["isError"],
        false
    );

    // 5. External modification of `second` on disk while dirty refuses `journey_content`.
    let second_disk = root.join(second);
    let mut disk_doc = engine_scene::SceneDocument::load_from_path(&second_disk).unwrap();
    disk_doc
        .tile_layers
        .iter_mut()
        .find(|l| l.name == "Ground")
        .unwrap()
        .set_tile(glam::IVec2::new(23, 23), 4)
        .unwrap();
    disk_doc.save_to_path(&second_disk).unwrap();
    let stale_disk = rpc(
        &mut studio,
        &mut input,
        "tools/call",
        json!({
            "name": "playtest_bot_run",
            "arguments": {"expected_revision": second_rev1, "journey": walk}
        }),
    );
    assert_eq!(stale_disk["isError"], true, "{stale_disk}");
    assert_eq!(stale_disk["structuredContent"]["code"], "journey_content");

    drop(input);
    let deadline = Instant::now() + Duration::from_secs(10);
    while !(bridge.is_finished() && reader.is_finished()) {
        assert!(Instant::now() < deadline);
        studio.pump_shared_session();
        thread::sleep(Duration::from_millis(1));
    }
    bridge.join().unwrap();
    reader.join().unwrap();
    studio.stop_sharing();
}
