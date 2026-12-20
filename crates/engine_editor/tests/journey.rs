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
