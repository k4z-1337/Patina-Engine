#![cfg(not(target_family = "wasm"))]
//! Actual JSON-RPC across patina-mcp --stdio and the separately built Studio sibling.
use base64::Engine;
use engine_debug::RgbaImage;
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
        Self::from_template(execute, "Meadowbrook", MAP, &["behaviors/guide.pscript"])
    }

    fn from_template(execute: bool, template: &str, scene: &str, extra: &[&str]) -> Self {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/distribution/templates")
            .join(template);
        let project = tempfile::tempdir().unwrap();
        for path in ["patina.project.json", scene]
            .into_iter()
            .chain(extra.iter().copied())
        {
            let dest = project.path().join(path);
            fs::create_dir_all(dest.parent().unwrap()).unwrap();
            fs::copy(source.join(path), dest).unwrap();
        }
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_patina-mcp"));
        cmd.arg("--stdio")
            .arg("--write")
            .arg("--project")
            .arg(project.path())
            .args(["--scene", scene]);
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

    fn capture(&mut self, args: Value, ok: bool) -> (Value, RgbaImage) {
        let reply = self.rpc("tools/call", json!({"name":PLAY,"arguments":args}));
        let data = reply["structuredContent"].clone();
        assert_eq!(reply["isError"], !ok, "{data}");
        assert_eq!(reply["content"].as_array().unwrap().len(), 2);
        assert_eq!(
            serde_json::from_str::<Value>(reply["content"][0]["text"].as_str().unwrap()).unwrap(),
            data
        );
        for private in ["trace", "profile_steps_ns", "profile_step_ids", "image"] {
            assert!(data.get(private).is_none(), "leaked {private}");
        }
        let image = &reply["content"][1];
        assert_eq!(image["type"], "image");
        assert_eq!(image["mimeType"], "image/png");
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(image["data"].as_str().unwrap())
            .unwrap();
        assert!(u64::try_from(bytes.len()).unwrap() <= engine_mcp::embed::MAX_GAME_FRAME_PNG_BYTES);
        (data, RgbaImage::decode_png(&bytes).unwrap())
    }

    fn budget(&mut self, id: &str, limit: u64) -> Value {
        self.call(
            "scene_validate",
            json!({"budget":{"run_id":id,"frame_max_us":limit,
            "systems":{"studio.play.step":limit}}}),
            true,
        )
    }

    fn verify_cost(&mut self, run: &Value) {
        let cost = &run["cost"];
        assert_eq!(cost["profile"], "studio_play");
        assert_eq!(cost["samples"], 41);
        let frame = &cost["frame"];
        let peak = frame["max_us"].as_u64().unwrap();
        assert!(peak >= frame["p95_us"].as_u64().unwrap());
        let step = frame["step"].as_str().unwrap().parse::<u64>().unwrap();
        assert!(matches!(step, 1..=40 | 44), "a lifecycle step was timed");
        let id = run["run_id"].as_str().unwrap();
        let report = self.budget(id, peak.max(1));
        for key in ["run_id", "revision", "scene", "content_digest", "build"] {
            assert_eq!(cost[key], run[key], "{key}");
            assert_eq!(report["budget"][key], run[key], "{key}");
        }
        let checks = &report["budget"]["checks"];
        assert_eq!(checks[0]["offender"], "frame");
        assert_eq!(checks[1]["offender"], "studio.play.step");
        for check in checks.as_array().unwrap() {
            assert_eq!(check["status"], "within_limit");
            for key in ["step", "max_us", "p95_us"] {
                assert_eq!(check[key], frame[key]);
            }
        }
        // A microsecond is the smallest legal limit. Do not prescribe host speed.
        if peak > 1 {
            let exceeded = self.budget(id, peak - 1);
            let issue = &exceeded["problems"][1];
            assert_eq!(issue["code"], "budget.exceeded");
            assert_eq!(issue["offender"], "studio.play.step");
            assert_eq!(issue["step"], frame["step"]);
        }
        assert_eq!(
            self.budget("999", 1)["problems"][0]["code"],
            "budget.profile_stale"
        );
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
fn diagonal_bridge_walk_keeps_subpixel_motion_after_a_cold_reopen() {
    if std::env::var_os("PATINA_STUDIO_BIN").is_none() {
        return;
    }
    let mut host = Host::from_template(true, "FireflyCrossing", "scenes/main.scene.json", &[]);
    let request = json!({"expected_revision":"0","journey":{"seed":"0","steps":[
        {"op":"advance","ticks":5,"movement":[-1,0]},
        {"op":"advance","ticks":44,"movement":[-1,1]},
        {"op":"check","name":"over_bridge","cell":[1,6]},
        {"op":"save"},{"op":"close"},{"op":"reopen"},
        {"op":"advance","ticks":20,"movement":[-1,1]},
        {"op":"check","name":"orchard","cell":[2,8]}
    ]}});
    // The runner compares every resumed step with a second uninterrupted
    // world. An error of one collision-grid unit still lands in the same cell.
    let report = host.call(PLAY, request, true);
    assert_eq!(report["complete"], true);
    assert_eq!(report["checkpoints"][1]["passed"], true);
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
    // Non-scene drafts still refuse pre-launch with journey_unsaved even when the map is dirty.
    let path = "behaviors/guide.pscript";
    let script = host.call("script_read", json!({"path": path}), true);
    let source = fs::read_to_string(host.project.path().join(path)).unwrap();
    host.call(
        "script_edit",
        json!({
            "op": "text",
            "path": path,
            "dry_run": false,
            "expected_revision": script["draft"]["revision"],
            "text": source.replace("Welcome to Meadowbrook!", "Hold on!")
        }),
        true,
    );
    let mut current = journey();
    current["expected_revision"] = json!("1");
    assert_eq!(host.call(PLAY, current, false)["code"], "journey_unsaved");
    assert_eq!(host.call("session_info", json!({}), true)["dirty"], true);

    // An unreviewed cold crash-recovery `.autosave.json` refuses both before and after edits.
    let mut unrecovered = Host::open(true);
    let map_path = unrecovered.project.path().join(MAP);
    let cold_doc = engine_scene::SceneDocument::load_from_path(&map_path).unwrap();
    cold_doc.write_autosave(&map_path).unwrap();
    assert_eq!(
        unrecovered.call(PLAY, journey(), false)["code"],
        "journey_unsaved"
    );
    unrecovered.call("transaction_apply", obstruction(false), true);
    let mut dirty_unrecovered = journey();
    dirty_unrecovered["expected_revision"] = json!("1");
    assert_eq!(
        unrecovered.call(PLAY, dirty_unrecovered, false)["code"],
        "journey_unsaved"
    );

    // Semantic external on-disk modification of the open map while `history.is_dirty()` refuses pre-launch.
    let mut external = Host::open(true);
    external.call("transaction_apply", obstruction(false), true);
    let disk_path = external.project.path().join(MAP);
    let mut disk_doc = engine_scene::SceneDocument::load_from_path(&disk_path).unwrap();
    disk_doc
        .tile_layers
        .iter_mut()
        .find(|l| l.name == "Ground")
        .unwrap()
        .set_tile(glam::IVec2::new(23, 23), 4)
        .unwrap();
    disk_doc.save_to_path(&disk_path).unwrap();
    let mut dirty_external = journey();
    dirty_external["expected_revision"] = json!("1");
    assert_eq!(
        external.call(PLAY, dirty_external, false)["code"],
        "journey_content"
    );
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
    host.verify_cost(&good);
    assert_eq!(good["run_id"], "1");
    assert_eq!(good["complete"], true);
    assert_eq!(good["checkpoints"][2]["name"], "ending");
    assert_eq!(good["checkpoints"][2]["passed"], true);
    assert_eq!(good["checkpoints"][3]["tick"], "0");
    assert_eq!(fs::read(&path).unwrap(), original);
    host.call("transaction_apply", obstruction(true), true);
    let edit = host.call("transaction_apply", obstruction(false), true);
    host.call("scene_save", json!({"expected_revision":"1"}), true);
    assert_eq!(
        host.budget("1", 1)["problems"][0]["code"],
        "budget.profile_missing"
    );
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
    let fixed = host.call(
        PLAY,
        json!({"expected_revision":"2","replay":"1","profile":true}),
        true,
    );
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
    // A script has its own revision. Saving an edit invalidates the profile
    // even while the map stays clean on revision 2.
    host.verify_cost(&fixed);
    let path = "behaviors/guide.pscript";
    let script = host.call("script_read", json!({"path":path}), true);
    let source = fs::read_to_string(host.project.path().join(path)).unwrap();
    let changed=host.call("script_edit",json!({"op":"text","path":path,"dry_run":false,
        "expected_revision":script["draft"]["revision"],"text":source.replace("Welcome to Meadowbrook!", "Welcome home!")}),true);
    host.call(
        "script_edit",
        json!({"op":"save","path":path,"dry_run":false,"expected_revision":changed["revision"]}),
        true,
    );
    assert_eq!(
        host.budget("4", 1)["problems"][0]["code"],
        "budget.profile_missing"
    );
    assert_eq!(
        host.call(PLAY, json!({"expected_revision":"2","replay":"4"}), false)["code"],
        "journey_content"
    );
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

#[test]
fn real_studio_strip_matches_each_full_frame_and_keeps_the_failed_check_image() {
    if std::env::var("PATINA_TEST_GPU").as_deref() != Ok("1") {
        return;
    }
    let expected = std::env::var("PATINA_EXPECT_GPU_BACKEND").expect("choose vulkan or gl");
    let exe = std::env::var_os("PATINA_STUDIO_BIN").expect("provide the Studio sibling");
    assert!(Path::new(&exe).is_file());
    let mut host = Host::open(true);
    let names = ["start", "bridge", "ending", "again"];
    let mut request = journey();
    request["profile"] = json!(true);
    request["journey"]["captures"] = json!(names);
    request["journey"]["entity"] = json!("2");
    request["journey"]["crop"] = json!([200, 100, 240, 160]);
    let (run, strip) = host.capture(request, true);
    assert_eq!(run["backend"], expected);
    assert_eq!((strip.width, strip.height), (960, 160));
    assert_eq!(run["frames"].as_array().unwrap().len(), names.len());
    host.verify_cost(&run);
    let plain = host.call(PLAY, journey(), true);
    for key in [
        "input_digest",
        "content_digest",
        "prefix_digest",
        "state_digest",
        "checkpoints",
    ] {
        assert_eq!(plain[key], run[key], "{key}");
    }
    for (index, name) in names.iter().enumerate() {
        let frame = &run["frames"][index];
        let check = &run["checkpoints"][index];
        assert_eq!(frame["checkpoint"], *name);
        assert_eq!(frame["play_revision"], run["revision"]);
        assert_eq!(frame["player"]["id"], "3");
        assert_eq!(frame["entities"][0]["id"], "2");
        for field in ["step", "tick", "script_tick", "state_digest"] {
            assert_eq!(frame[field], check[field], "{field}");
        }
        let mut separate = journey();
        separate["journey"]["captures"] = json!([name]);
        separate["through_step"] = check["step"].clone();
        let (again, full) = host.capture(separate, true);
        assert_eq!(again["backend"], expected);
        assert_eq!(again["state_digest"], check["state_digest"]);
        assert_eq!((full.width, full.height), (640, 360));
        // Fixed presentation and verified crop above. Only local pixel slices
        // use host indices, and all four strips fit within one 960-pixel row.
        for (out, src) in strip
            .rgba8
            .as_chunks::<{ 960 * 4 }>()
            .0
            .iter()
            .zip(full.rgba8.as_chunks::<{ 640 * 4 }>().0.iter().skip(100))
        {
            assert_eq!(
                &out[index * 240 * 4..(index + 1) * 240 * 4],
                &src[200 * 4..440 * 4],
                "{name}"
            );
        }
    }
    host.call("transaction_apply", obstruction(false), true);
    host.call("scene_save", json!({"expected_revision":"1"}), true);
    let (bad, blocked) = host.capture(
        json!({"expected_revision":"1","replay":run["run_id"],"compare":true,"profile":true}),
        false,
    );
    assert_eq!(bad["failed_checkpoint"], "bridge");
    assert_eq!(bad["frames"][1]["play_revision"], "1");
    assert_eq!(
        bad["frames"][1]["state_digest"],
        bad["checkpoints"][1]["state_digest"]
    );
    assert!(strip.rgba8 != blocked.rgba8);
    assert!(bad.get("cost").is_none());
    assert_eq!(
        host.budget("1", 1)["problems"][0]["code"],
        "budget.profile_missing"
    );
}

#[test]
fn an_external_prefab_shadow_cannot_reuse_held_content() {
    let mut host = Host::open(true);
    // Simulate a file appearing outside this session, after it resolved
    // player.spawn from the starter registry. The map itself stays untouched.
    let prefab = engine_scene::PrefabDocument::new("player.spawn", "Alternate start", "Fixture")
        .with_component("sample.player_spawn", json!({"move_speed":2.0}));
    let supplied = tempfile::tempdir().unwrap();
    let source = supplied.path().join("override.prefab.json");
    prefab.save_to_path(&source).unwrap();
    let directory = host.project.path().join("prefabs");
    fs::create_dir_all(&directory).unwrap();
    fs::copy(&source, directory.join("override.prefab.json")).unwrap();
    let refused = host.call(PLAY, journey(), false);
    assert_eq!(refused["code"], "journey_content");
    assert!(refused["got"].as_str().unwrap().contains("player.spawn"));
    assert_eq!(host.call("session_info", json!({}), true)["revision"], "0");
}

fn snapshot_project_tree(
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
fn unsaved_scene_edits_and_recovered_maps_play_profile_replay_and_bisect_without_project_writes() {
    let Some(exe) = std::env::var_os("PATINA_STUDIO_BIN") else {
        return;
    };
    assert!(Path::new(&exe).is_file());

    let mut host = Host::open(true);
    let before = snapshot_project_tree(host.project.path());

    let mut first = journey();
    first["profile"] = json!(true);
    let good = host.call(PLAY, first, true);
    host.verify_cost(&good);

    // Apply an unsaved obstruction edit without `scene_save`.
    let edit = host.call("transaction_apply", obstruction(false), true);
    assert_eq!(host.call("session_info", json!({}), true)["dirty"], true);
    assert_eq!(
        host.budget("1", 1)["problems"][0]["code"],
        "budget.profile_missing"
    );
    assert_eq!(
        host.call(
            PLAY,
            json!({"expected_revision": "1", "replay": "1"}),
            false
        )["code"],
        "journey_content"
    );

    let bad = host.call(
        PLAY,
        json!({"expected_revision": "1", "replay": "1", "compare": true}),
        false,
    );
    assert_eq!(bad["code"], "journey_checkpoint");
    assert_eq!(bad["failed_checkpoint"], "bridge");
    assert_eq!(bad["run_id"], "2");
    assert_eq!(bad["transaction"]["entry"], edit["entry"]);
    assert_eq!(bad["first_divergent_step"], "3");

    let partial = host.call(
        PLAY,
        json!({"expected_revision": "1", "replay": "1", "compare": true, "through_step": "3"}),
        true,
    );
    assert_eq!(partial["complete"], false);
    assert_eq!(partial["state_digest"], bad["difference"]["got"]);

    // Undo the wall and apply a non-blocking unsaved Ground edit, then profile and budget-check.
    host.call("undo", json!({"expected_revision": "1"}), true);
    host.call(
        "transaction_apply",
        json!({
            "expected_revision": "2",
            "dry_run": false,
            "label": "Paint meadow path",
            "edits": [{"op": "tile.paint", "layer": "Ground", "cell": [20, 20], "tile": 3}]
        }),
        true,
    );
    let mut dirty_profiled = journey();
    dirty_profiled["expected_revision"] = json!("3");
    dirty_profiled["profile"] = json!(true);
    let dirty_good = host.call(PLAY, dirty_profiled, true);
    assert_eq!(dirty_good["run_id"], "4");
    host.verify_cost(&dirty_good);
    assert_eq!(host.call("session_info", json!({}), true)["dirty"], true);

    // Undo the Ground paint back to baseline content and run strict replay + bisect.
    host.call("undo", json!({"expected_revision": "3"}), true);
    let restored = host.call(
        PLAY,
        json!({"expected_revision": "4", "replay": "1", "profile": true}),
        true,
    );
    assert_eq!(restored["run_id"], "5");
    assert_eq!(restored["content_digest"], good["content_digest"]);
    let bisected = host.call(
        PLAY,
        json!({"expected_revision": "4", "bisect": ["1", "2", "5"], "compare": true}),
        true,
    );
    assert_eq!(bisected["transitions"][0]["kind"], "regression");
    assert_eq!(bisected["transitions"][1]["kind"], "repair");

    // Zero project files, bytes or timestamps changed across all unsaved journey runs.
    assert_eq!(snapshot_project_tree(host.project.path()), before);

    // A cold crash-recovery `.autosave.json` plays once explicitly accepted via `scene_recover`,
    // but any newer external recovery copy (before or after save) or undone recovery is refused.
    let mut recovered_host = Host::open(true);
    let map_path = recovered_host.project.path().join(MAP);
    let mut crash_doc = engine_scene::SceneDocument::load_from_path(&map_path).unwrap();
    crash_doc
        .tile_layers
        .iter_mut()
        .find(|l| l.name == "Ground")
        .unwrap()
        .set_tile(glam::IVec2::new(20, 20), 3)
        .unwrap();
    crash_doc.write_autosave(&map_path).unwrap();
    assert_eq!(
        recovered_host.call(PLAY, journey(), false)["code"],
        "journey_unsaved"
    );
    recovered_host.call(
        "scene_recover",
        json!({"expected_revision": "0", "dry_run": false}),
        true,
    );
    let mut after_recover = journey();
    after_recover["expected_revision"] = json!("1");
    let played = recovered_host.call(PLAY, after_recover.clone(), true);
    assert_eq!(played["passed"], true);
    assert_eq!(
        recovered_host.call("session_info", json!({}), true)["dirty"],
        true
    );

    // Overwriting `.autosave.json` before saving invalidates the accepted digest -> `journey_unsaved`.
    let mut newer_crash = crash_doc.clone();
    newer_crash
        .tile_layers
        .iter_mut()
        .find(|l| l.name == "Ground")
        .unwrap()
        .set_tile(glam::IVec2::new(21, 20), 3)
        .unwrap();
    newer_crash.write_autosave(&map_path).unwrap();
    assert_eq!(
        recovered_host.call(PLAY, after_recover, false)["code"],
        "journey_unsaved"
    );

    // Restoring the accepted copy, saving, making a new edit, and having another process write a
    // recovery copy (even with identical bytes) must refuse `journey_unsaved` (#5269 Item 2).
    crash_doc.write_autosave(&map_path).unwrap();
    recovered_host.call("scene_save", json!({"expected_revision": "1"}), true);
    recovered_host.call(
        "transaction_apply",
        json!({
            "expected_revision": "1",
            "dry_run": false,
            "label": "Post-save meadow edit",
            "edits": [{"op": "tile.paint", "layer": "Ground", "cell": [22, 20], "tile": 3}]
        }),
        true,
    );
    newer_crash.write_autosave(&map_path).unwrap();
    let mut post_save_play = journey();
    post_save_play["expected_revision"] = json!("2");
    assert_eq!(
        recovered_host.call(PLAY, post_save_play.clone(), false)["code"],
        "journey_unsaved"
    );
    crash_doc.write_autosave(&map_path).unwrap();
    assert_eq!(
        recovered_host.call(PLAY, post_save_play, false)["code"],
        "journey_unsaved"
    );

    // Standalone session with no edits accepts a formatting-only rewrite of the map on disk, as
    // Studio-hosted sessions do, while still catching semantic external edits.
    let mut clean_host = Host::open(true);
    let clean_map = clean_host.project.path().join(MAP);
    let raw_text = fs::read_to_string(&clean_map).unwrap();
    let parsed_json: Value = serde_json::from_str(&raw_text).unwrap();
    let compact_text = format!("{}\n\n", serde_json::to_string(&parsed_json).unwrap());
    assert_ne!(compact_text, raw_text);
    fs::write(&clean_map, &compact_text).unwrap();
    let mut formatted_run = journey();
    formatted_run["profile"] = json!(true);
    let played_formatted = clean_host.call(PLAY, formatted_run, true);
    assert_eq!(played_formatted["passed"], true);
    clean_host.verify_cost(&played_formatted);
}

#[test]
fn recovery_digest_and_formatting_only_rewrite_guards_hold_before_studio_spawn() {
    // Runs even when `PATINA_STUDIO_BIN` is unset: verifies pre-launch `journey_unsaved` and
    // `journey_content` vs reaching Studio execution so CI host-only passes prove Session guards.
    let mut host = Host::open(true);
    let map_path = host.project.path().join(MAP);

    // 1. Formatting-only rewrite on disk does not fail `journey_content`, whereas a semantic
    // disk edit does.
    let raw_text = fs::read_to_string(&map_path).unwrap();
    let parsed_json: Value = serde_json::from_str(&raw_text).unwrap();
    let compact_text = format!("{}\n\n", serde_json::to_string(&parsed_json).unwrap());
    fs::write(&map_path, &compact_text).unwrap();
    let fmt_attempt = host.rpc("tools/call", json!({"name": PLAY, "arguments": journey()}));
    assert_ne!(
        fmt_attempt["structuredContent"]["code"], "journey_content",
        "{fmt_attempt}"
    );
    assert_ne!(
        fmt_attempt["structuredContent"]["code"], "journey_unsaved",
        "{fmt_attempt}"
    );

    let mut semantic_doc = engine_scene::SceneDocument::load_from_path(&map_path).unwrap();
    semantic_doc
        .tile_layers
        .iter_mut()
        .find(|l| l.name == "Ground")
        .unwrap()
        .set_tile(glam::IVec2::new(19, 20), 4)
        .unwrap();
    semantic_doc.save_to_path(&map_path).unwrap();
    assert_eq!(host.call(PLAY, journey(), false)["code"], "journey_content");
    fs::write(&map_path, &raw_text).unwrap();

    // 2. `transaction_apply` -> `scene_recover` -> `undo` leaves `history.is_dirty() == true`
    // while `RecoverMapCommand` is undone, so `.autosave.json` is unreviewed (`journey_unsaved`).
    host.call(
        "transaction_apply",
        json!({
            "expected_revision": "0",
            "dry_run": false,
            "label": "Initial edit",
            "edits": [{"op": "tile.paint", "layer": "Ground", "cell": [18, 20], "tile": 3}]
        }),
        true,
    );
    let mut crash_doc = engine_scene::SceneDocument::load_from_path(&map_path).unwrap();
    crash_doc
        .tile_layers
        .iter_mut()
        .find(|l| l.name == "Ground")
        .unwrap()
        .set_tile(glam::IVec2::new(20, 20), 3)
        .unwrap();
    crash_doc.write_autosave(&map_path).unwrap();
    host.call(
        "scene_recover",
        json!({"expected_revision": "1", "dry_run": false}),
        true,
    );
    host.call("undo", json!({"expected_revision": "2"}), true);
    assert_eq!(host.call("session_info", json!({}), true)["dirty"], true);
    let mut undone_req = journey();
    undone_req["expected_revision"] = json!("3");
    assert_eq!(
        host.call(PLAY, undone_req, false)["code"],
        "journey_unsaved"
    );
    host.call("redo", json!({"expected_revision": "3"}), true);

    // 3. `scene_save` -> new edit -> new `.autosave.json` (even identical bytes) refuses `journey_unsaved`.
    host.call("scene_save", json!({"expected_revision": "4"}), true);
    host.call(
        "transaction_apply",
        json!({
            "expected_revision": "4",
            "dry_run": false,
            "label": "Dirty after save",
            "edits": [{"op": "tile.paint", "layer": "Ground", "cell": [21, 20], "tile": 3}]
        }),
        true,
    );
    crash_doc.write_autosave(&map_path).unwrap();
    let mut req = journey();
    req["expected_revision"] = json!("5");
    assert_eq!(host.call(PLAY, req, false)["code"], "journey_unsaved");
}
