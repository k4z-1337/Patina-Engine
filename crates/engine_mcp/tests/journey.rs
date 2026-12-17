#![cfg(not(target_family = "wasm"))]
//! Actual JSON-RPC across patina-mcp --stdio and the separately built Studio sibling.
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

const MAP: &str = "scenes/meadowbrook.scene.json";
const PLAY: &str = "playtest_bot_run";

struct Host {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    id: u32,
    project: tempfile::TempDir,
}

impl Host {
    fn open(execute: bool) -> Self {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/distribution/templates/Meadowbrook");
        let project = tempfile::tempdir().unwrap();
        for path in ["patina.project.json", MAP, "behaviors/guide.pscript"] {
            let dest = project.path().join(path);
            fs::create_dir_all(dest.parent().unwrap()).unwrap();
            fs::copy(source.join(path), dest).unwrap();
        }
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_patina-mcp"));
        cmd.arg("--stdio")
            .arg("--write")
            .arg("--project")
            .arg(project.path())
            .args(["--scene", MAP]);
        if execute {
            cmd.arg("--execute");
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut host = Self {
            input: child.stdin.take().unwrap(),
            output: BufReader::new(child.stdout.take().unwrap()),
            child,
            id: 0,
            project,
        };
        let hello = host.rpc(
            "initialize",
            json!({"protocolVersion":"2025-11-25","capabilities":{},
            "clientInfo":{"name":"journey-test","version":"1"}}),
        );
        assert_eq!(hello["protocolVersion"], "2025-11-25");
        writeln!(
            host.input,
            "{}",
            json!({"jsonrpc":"2.0","method":"notifications/initialized"})
        )
        .unwrap();
        host
    }

    fn rpc(&mut self, method: &str, params: Value) -> Value {
        self.id += 1;
        writeln!(
            self.input,
            "{}",
            json!({"jsonrpc":"2.0","id":self.id,"method":method,"params":params})
        )
        .unwrap();
        self.input.flush().unwrap();
        let mut line = String::new();
        assert_ne!(self.output.read_line(&mut line).unwrap(), 0);
        let response: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(response["id"], self.id, "{response}");
        response["result"].clone()
    }

    fn call(&mut self, name: &str, args: Value, ok: bool) -> Value {
        let result = self.rpc("tools/call", json!({"name":name,"arguments":args}));
        assert_eq!(result["isError"], !ok, "{result}");
        let value = result["structuredContent"].clone();
        for private in ["trace", "profile_steps_ns", "profile_step_ids"] {
            assert!(value.get(private).is_none(), "leaked {private}");
        }
        value
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn journey() -> Value {
    json!({"expected_revision":"0","journey":{"seed":"0","steps":[
        {"op":"check","name":"start","cell":[2,3]},
        {"op":"advance","ticks":31,"movement":[-1,0]},
        {"op":"check","name":"bridge","cell":[-5,3]},
        {"op":"advance","ticks":9,"movement":[0,-1],"interact":true},
        {"op":"save"},{"op":"close"},{"op":"reopen"},
        {"op":"advance","ticks":1},
        {"op":"check","name":"ending","cell":[-5,1],"script":{"entity":"2","field":"greeted","value":true}},
        {"op":"restart"},
        {"op":"check","name":"again","cell":[2,3],"script":{"entity":"2","field":"greeted","value":false}}
    ]}})
}

fn obstruction(dry: bool) -> Value {
    json!({"expected_revision":"0","dry_run":dry,"label":"Block the west path",
        "edits":[{"op":"tile.paint","layer":"Collision","cell":[1,3],"tile":1}]})
}

#[test]
fn revision_permission_and_drafts_are_checked_before_launch() {
    assert_eq!(
        Host::open(false).call(PLAY, journey(), false)["code"],
        "permission_denied"
    );
    let mut host = Host::open(true);
    let mut unsupported = journey();
    unsupported["journey"]["seed"] = json!("1");
    assert_eq!(
        host.call(PLAY, unsupported, false)["code"],
        "unsupported_seed"
    );
    host.call("transaction_apply", obstruction(false), true);
    assert_eq!(
        host.call(PLAY, journey(), false)["code"],
        "revision_conflict"
    );
    let mut current = journey();
    current["expected_revision"] = json!("1");
    assert_eq!(host.call(PLAY, current, false)["code"], "journey_unsaved");
    assert_eq!(host.call("session_info", json!({}), true)["dirty"], true);
}

#[test]
fn real_studio_finds_the_first_blocked_tick_and_the_repaired_transaction() {
    // A host-only Cargo build has no Studio executable. The cross-binary gate
    // supplies an explicit sibling, so a missing or broken installation fails it.
    let Some(exe) = std::env::var_os("PATINA_STUDIO_BIN") else {
        eprintln!("Set PATINA_STUDIO_BIN to exercise the Studio subprocess.");
        return;
    };
    assert!(Path::new(&exe).is_file());
    let mut host = Host::open(true);
    let path = host.project.path().join(MAP);
    let original = fs::read(&path).unwrap();
    let mut first = journey();
    first["profile"] = json!(true);
    let good = host.call(PLAY, first, true);
    assert_eq!(good["run_id"], "1");
    assert_eq!(good["complete"], true);
    assert_eq!(good["checkpoints"][2]["name"], "ending");
    assert_eq!(good["checkpoints"][2]["passed"], true);
    assert_eq!(good["checkpoints"][3]["tick"], "0");
    assert_eq!(fs::read(&path).unwrap(), original);
    host.call("transaction_apply", obstruction(true), true);
    let edit = host.call("transaction_apply", obstruction(false), true);
    host.call("scene_save", json!({"expected_revision":"1"}), true);
    let strict = host.call(PLAY, json!({"expected_revision":"1","replay":"1"}), false);
    assert_eq!(strict["code"], "journey_content");
    let bad = host.call(
        PLAY,
        json!({"expected_revision":"1","replay":"1","compare":true}),
        false,
    );
    assert_eq!(bad["code"], "journey_checkpoint");
    assert_eq!(bad["failed_checkpoint"], "bridge");
    assert_eq!(bad["run_id"], "2");
    assert_eq!(bad["transaction"]["entry"], edit["entry"]);
    assert_eq!(bad["transaction"]["label"], "Block the west path");
    assert!(
        bad["transaction"]["paths"]
            .to_string()
            .contains("Collision")
    );
    // 4.5 tiles/s at 20 Hz crosses the half-tile boundary on tick 3.
    // The two worlds reconverge on restart, so a final-state check alone misses it.
    assert_eq!(bad["first_divergent_step"], "3");
    assert_eq!(bad["state_digest"], good["state_digest"]);
    assert_ne!(bad["prefix_digest"], good["prefix_digest"]);
    let at = host.call(
        PLAY,
        json!({"expected_revision":"1","replay":"1","compare":true,"through_step":"3"}),
        true,
    );
    assert_eq!(at["complete"], false);
    assert_eq!(at["state_digest"], bad["difference"]["got"]);
    host.call("undo", json!({"expected_revision":"1"}), true);
    host.call("scene_save", json!({"expected_revision":"2"}), true);
    let fixed = host.call(PLAY, json!({"expected_revision":"2","replay":"1"}), true);
    assert_eq!(fixed["run_id"], "4");
    assert_eq!(fixed["prefix_digest"], good["prefix_digest"]);
    assert_eq!(fixed["content_digest"], good["content_digest"]);
    assert_eq!(fixed["revision"], "2");
    let report = host.call(
        PLAY,
        json!({"expected_revision":"2","bisect":["1","2","4"],"compare":true}),
        true,
    );
    let transitions = &report["transitions"];
    assert_eq!(transitions[0]["kind"], "regression");
    assert_eq!(transitions[0]["first_divergent_step"], "3");
    assert_eq!(transitions[0]["after"], transitions[1]["before"]);
    assert_eq!(transitions[1]["kind"], "repair");
    assert_eq!(transitions[1]["after"]["run_id"], "4");
    for invalid in [json!(["2", "1"]), json!(["1", "3"]), json!(["1", "1"])] {
        let error = host.call(
            PLAY,
            json!({"expected_revision":"2","bisect":invalid,"compare":true}),
            false,
        );
        assert_eq!(error["code"], "invalid_journey");
    }
    let history = host.call("history_list", json!({}), true);
    assert_eq!(history["revision"], "2");
    assert!(
        history["actions"]
            .as_array()
            .unwrap()
            .iter()
            .any(|a| a["tool"] == PLAY && a["actor"] == "stdio:journey-test")
    );
}
