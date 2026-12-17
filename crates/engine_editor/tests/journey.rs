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
