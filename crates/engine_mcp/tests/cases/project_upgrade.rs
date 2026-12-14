//! `project_upgrade`: a real Preview 1 project upgraded over MCP alone, then opened, validated,
//! played and exported; the permission, unsaved-work and undo paths; and Studio parity.
use super::{Client, command};
use serde_json::{Value, json};
use std::{
    fs,
    io::BufRead,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/upgrade/preview1")
        .join(name)
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let dest = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &dest);
        } else {
            fs::copy(entry.path(), dest).unwrap();
        }
    }
}

/// A fresh copy of Preview 1's Meadowbrook project: a map and a script, no manifest.
fn preview_meadowbrook() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    copy_dir(&fixture("meadowbrook"), dir.path());
    dir
}

/// The MCP server on `root` without `--scene`, as an agent starts it on a project folder.
fn on_folder(root: &Path, write: bool, execute: bool, players: Option<&Path>) -> Client {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_patina-mcp"));
    cmd.arg("--stdio").arg("--project").arg(root);
    if write {
        cmd.arg("--write");
    }
    if execute {
        cmd.arg("--execute");
    }
    if let Some(dir) = players {
        for (key, path) in super::destruction::stub_players(dir) {
            cmd.env(key, path);
        }
    }
    Client::launch(cmd)
}

fn tool_names(c: &mut Client) -> Vec<String> {
    c.rpc("tools/list", json!({}))["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_owned())
        .collect()
}

fn upgrade(c: &mut Client, args: Value, success: bool) -> Value {
    c.call("project_upgrade", args, success)
}

/// Reads the notification an upgrade-only session sends when the upgrade opens its map.
fn tools_changed(c: &mut Client) {
    let mut line = String::new();
    c.output.read_line(&mut line).unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&line).unwrap()["method"],
        "notifications/tools/list_changed"
    );
}

#[test]
fn a_preview_1_project_upgrades_over_mcp_then_opens_validates_plays_and_exports() {
    let project = preview_meadowbrook();
    let root = project.path();
    let map_before = fs::read(root.join("scenes/meadowbrook.scene.json")).unwrap();
    let players = tempfile::tempdir().unwrap();
    let mut c = on_folder(root, true, true, Some(players.path()));

    // An older project with no manifest opens for its upgrade only.
    assert_eq!(tool_names(&mut c), ["project_upgrade", "docs_search"]);
    let refused = c.rpc(
        "tools/call",
        json!({"name": "scene_summary", "arguments": {}}),
    );
    assert_eq!(refused["error"]["message"], "Unknown tool name");
    let hits = c.call("docs_search", json!({"query": "upgrade"}), true)["hits"].clone();
    assert_eq!(hits[0]["tool"], "project_upgrade");
    let status = upgrade(&mut c, json!({"operation": "status"}), true);
    assert_eq!(status["status"], "ready");
    assert_eq!(
        status["counts"],
        json!({"current": 1, "upgrade": 1, "blocked": 0})
    );

    let dry = upgrade(&mut c, json!({"operation": "dry_run"}), true);
    let plan_id = dry["plan"]["plan_id"].as_str().unwrap().to_owned();
    let manifest = &dry["plan"]["files"][0];
    assert_eq!(
        (manifest["path"].as_str(), manifest["creates"].as_bool()),
        (Some("patina.project.json"), Some(true))
    );
    assert!(
        dry["report_text"]
            .as_str()
            .unwrap()
            .contains("Created patina.project.json")
    );
    assert!(
        dry["formats"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f["id"] == "patina.scene")
    );
    assert!(
        !root.join("patina.project.json").exists(),
        "a dry run writes nothing"
    );

    let wrong = "0".repeat(64);
    let stale = upgrade(
        &mut c,
        json!({"operation": "apply", "plan_id": wrong}),
        false,
    );
    assert_eq!(stale["code"], "upgrade.stale_plan");

    let applied = upgrade(
        &mut c,
        json!({"operation": "apply", "plan_id": plan_id}),
        true,
    );
    tools_changed(&mut c);
    assert_eq!(applied["status"], "applied");
    assert_eq!(applied["record"], "1");
    assert_eq!(applied["files"], json!(["patina.project.json"]));
    assert_eq!(
        (applied["workspace"].as_str(), applied["scene"].as_str()),
        (Some("scene"), Some("scenes/meadowbrook.scene.json")),
        "the upgraded manifest names the map, so the session opens it"
    );
    assert_eq!(
        fs::read(root.join("scenes/meadowbrook.scene.json")).unwrap(),
        map_before
    );
    assert!(tool_names(&mut c).iter().any(|t| t == "scene_validate"));

    // The upgraded project validates with its script, plays in a fixed-tick session, and
    // exports with the same shared commands Studio uses.
    let problems = c.call("scene_validate", json!({}), true)["problems"].clone();
    assert_eq!(problems, json!([]), "{problems}");
    let started = c.call("debug_session", json!({"op": "start", "hz": 20}), true);
    assert_eq!(started["tick"], 0);
    let stepped = c.call("debug_session", json!({"op": "step", "ticks": 30}), true);
    assert_eq!(stepped["tick"], 30);
    c.call("debug_session", json!({"op": "stop"}), true);
    let exported = c.call(
        "scene_export",
        json!({"expected_revision": "0", "target": "web", "dry_run": false}),
        true,
    );
    let dir = root.join(exported["directory"].as_str().unwrap());
    assert!(dir.join("assets/scene.json").is_file(), "{exported}");
    drop(c);

    // A fresh server on the folder now opens the map straight away, without --scene.
    let mut again = on_folder(root, false, false, None);
    assert!(tool_names(&mut again).iter().any(|t| t == "scene_summary"));
    let rerun = upgrade(&mut again, json!({"operation": "status"}), true);
    assert_eq!(rerun["status"], "current");
    let history = upgrade(&mut again, json!({"operation": "history"}), true);
    assert_eq!(history["upgrades"][0]["record"], "1");
    assert_eq!(history["upgrades"][0]["status"], "applied");
    assert!(
        history["upgrades"][0]["actor"]
            .as_str()
            .unwrap()
            .starts_with("stdio:")
    );
    let report = upgrade(
        &mut again,
        json!({"operation": "report", "record": "1"}),
        true,
    );
    assert_eq!(report["report"]["plan_id"], json!(plan_id));
    assert_eq!(report["files"][0]["existed"], false);
}

#[test]
fn applying_and_restoring_need_write_and_saved_work_and_restore_undoes_it() {
    let project = preview_meadowbrook();
    let root = project.path();
    let mut reader = Client::launch(command(root, "scenes/meadowbrook.scene.json", false));
    let plan =
        upgrade(&mut reader, json!({"operation": "dry_run"}), true)["plan"]["plan_id"].clone();
    let denied = upgrade(
        &mut reader,
        json!({"operation": "apply", "plan_id": plan}),
        false,
    );
    assert_eq!(denied["code"], "permission_denied");
    drop(reader);

    let mut c = Client::launch(command(root, "scenes/meadowbrook.scene.json", true));
    let paint = json!({"expected_revision": "0", "label": "Paint", "dry_run": false,
        "edits": [{"op": "tile.paint", "layer": "Ground", "cell": [3, 3], "tile": 5}]});
    c.call("transaction_apply", paint, true);
    let unsaved = upgrade(
        &mut c,
        json!({"operation": "apply", "plan_id": plan}),
        false,
    );
    assert_eq!(unsaved["code"], "unsaved_changes");
    assert!(
        unsaved["message"]
            .as_str()
            .unwrap()
            .contains("the map's unsaved edits")
    );
    assert!(!root.join("patina.project.json").exists());
    c.call("scene_save", json!({"expected_revision": "1"}), true);
    let plan = upgrade(&mut c, json!({"operation": "dry_run"}), true)["plan"]["plan_id"].clone();
    let applied = upgrade(&mut c, json!({"operation": "apply", "plan_id": plan}), true);
    assert_eq!(applied["workspace"], "scene");
    let tile = c.call("tile_get", json!({"layer": "Ground", "cell": [3, 3]}), true);
    assert_eq!(tile["tile"], 5, "the reopened session reads the saved map");
    assert_eq!(c.call("scene_summary", json!({}), true)["revision"], "0");
    assert!(root.join("patina.project.json").exists());

    let missing = upgrade(&mut c, json!({"operation": "restore"}), false);
    assert_eq!(missing["code"], "invalid_record");
    let restored = upgrade(&mut c, json!({"operation": "restore", "record": "1"}), true);
    assert_eq!(restored["status"], "restored");
    assert_eq!(restored["removed"], json!(["patina.project.json"]));
    assert!(
        !root.join("patina.project.json").exists(),
        "undo removes what the upgrade made"
    );
    let again = upgrade(
        &mut c,
        json!({"operation": "restore", "record": "1"}),
        false,
    );
    assert_eq!(again["code"], "upgrade.nothing_to_restore");
    let redo = upgrade(&mut c, json!({"operation": "status"}), true);
    assert_eq!(redo["status"], "ready", "the upgrade can be applied again");
}

/// Studio's upgrade of the same Preview 1 project writes the same bytes MCP's does, and each
/// reads the other's record.
#[test]
fn studio_and_mcp_upgrade_a_preview_project_to_the_same_files() {
    let by_mcp = preview_meadowbrook();
    let mut c = on_folder(by_mcp.path(), true, false, None);
    let plan = upgrade(&mut c, json!({"operation": "dry_run"}), true)["plan"]["plan_id"].clone();
    upgrade(&mut c, json!({"operation": "apply", "plan_id": plan}), true);
    tools_changed(&mut c);
    drop(c);

    let by_studio = preview_meadowbrook();
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(by_studio.path()).unwrap();
    let offer = studio
        .project_upgrade_offer()
        .expect("Studio offers the upgrade on open");
    let studio_plan = offer.plan.plan_id.clone();
    assert_eq!(studio_plan, plan.as_str().unwrap(), "the same plan in both");
    studio.apply_project_upgrade(&studio_plan).unwrap();
    for rel in ["patina.project.json", "scenes/meadowbrook.scene.json"] {
        assert_eq!(
            fs::read(by_mcp.path().join(rel)).unwrap(),
            fs::read(by_studio.path().join(rel)).unwrap(),
            "{rel}"
        );
    }
    let mut reads = on_folder(by_studio.path(), false, false, None);
    let history = upgrade(&mut reads, json!({"operation": "history"}), true);
    assert_eq!(history["upgrades"][0]["actor"], "studio");
}

/// Preview 1's Meadowbrook with Preview 1's materials (at the project root, where their hooks
/// resolve) and the constructed Preview-era loop sidecar beside a generated track.
fn preview_with_older_assets() -> tempfile::TempDir {
    let project = preview_meadowbrook();
    copy_dir(&fixture("materials"), project.path());
    fs::create_dir_all(project.path().join("sounds")).unwrap();
    fs::copy(
        fixture("../constructed/sound-loop-v0/sounds/bell.wav.meta.json"),
        project.path().join("sounds/bell.wav.meta.json"),
    )
    .unwrap();
    fs::write(
        project.path().join("sounds/bell.wav"),
        super::sound_loop::wav(20_000),
    )
    .unwrap();
    project
}

/// Preview 1 materials and an unversioned loop sidecar upgrade to the same bytes over MCP and
/// in Studio, and MCP's material and loop tools read the upgraded files.
#[test]
fn older_materials_and_loop_sidecars_upgrade_alike_in_mcp_and_studio() {
    let assets = [
        "damage.material.json",
        "heat.material.json",
        "water.material.json",
        "sounds/bell.wav.meta.json",
    ];
    let by_mcp = preview_with_older_assets();
    let mut c = on_folder(by_mcp.path(), true, false, None);
    let status = upgrade(&mut c, json!({"operation": "status"}), true);
    assert_eq!(
        status["counts"],
        json!({"current": 1, "upgrade": 5, "blocked": 0})
    );
    let dry = upgrade(&mut c, json!({"operation": "dry_run"}), true);
    let plan = dry["plan"]["plan_id"].clone();
    let text = dry["report_text"].as_str().unwrap();
    assert!(text.contains("Recorded material version 1."), "{text}");
    assert!(
        text.contains("Recorded audio loop sidecar version 1."),
        "{text}"
    );
    let applied = upgrade(&mut c, json!({"operation": "apply", "plan_id": plan}), true);
    tools_changed(&mut c);
    for rel in assets {
        assert!(
            applied["files"].as_array().unwrap().contains(&json!(rel)),
            "{rel}"
        );
    }
    let water = c.call(
        "material_read",
        json!({"path": "water.material.json"}),
        true,
    );
    assert_eq!(water["definition"]["id"], "water");
    assert_eq!(water["definition"]["vertex_hook"], true);
    assert!(water["definition"].get("version").is_none(), "{water}");
    let track = c.call(
        "sound_loop",
        json!({"op": "read", "path": "sounds/bell.wav"}),
        true,
    );
    assert_eq!(track["loop"], json!([2000, 18000]), "{track}");
    drop(c);

    let by_studio = preview_with_older_assets();
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(by_studio.path()).unwrap();
    let offer = studio
        .project_upgrade_offer()
        .expect("Studio offers the upgrade on open");
    assert_eq!(
        offer.plan.plan_id,
        plan.as_str().unwrap(),
        "the same plan in both"
    );
    let studio_plan = offer.plan.plan_id.clone();
    studio.apply_project_upgrade(&studio_plan).unwrap();
    for rel in assets.iter().chain(&["patina.project.json"]) {
        assert_eq!(
            fs::read(by_mcp.path().join(rel)).unwrap(),
            fs::read(by_studio.path().join(rel)).unwrap(),
            "{rel}"
        );
    }
}

/// A writable upgrade-only session holds the project's writer lock, so no other writer edits
/// the files it is about to upgrade; a read-only one does not.
#[test]
fn a_writable_upgrade_only_session_holds_the_writer_lock() {
    let project = preview_meadowbrook();
    let root = project.path();
    let second = |write: bool| {
        command(root, "scenes/meadowbrook.scene.json", write)
            .stdin(Stdio::null())
            .output()
            .unwrap()
    };
    let reader = on_folder(root, false, false, None);
    assert!(
        second(true).status.success(),
        "a read-only session takes no lock"
    );
    drop(reader);
    let writer = on_folder(root, true, false, None);
    let refused = second(true);
    assert!(!refused.status.success());
    assert!(
        String::from_utf8_lossy(&refused.stderr).contains("could not acquire project writer lock"),
        "{}",
        String::from_utf8_lossy(&refused.stderr)
    );
    drop(writer);
}

/// A project whose upgraded manifest still names no map stays upgrade-only and says why.
#[test]
fn an_upgrade_that_leaves_no_map_to_open_says_why() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    fs::write(root.join("patina.project.json"), r#"{"name": "Mapless"}"#).unwrap();
    let mut c = on_folder(root, true, false, None);
    assert_eq!(tool_names(&mut c), ["project_upgrade", "docs_search"]);
    let plan = upgrade(&mut c, json!({"operation": "dry_run"}), true)["plan"]["plan_id"].clone();
    let applied = upgrade(&mut c, json!({"operation": "apply", "plan_id": plan}), true);
    assert_eq!(applied["workspace"], "upgrade");
    assert_eq!(
        applied["scene_error"]["message"],
        "Project manifest has no default_scene. Supply --scene."
    );
    assert_eq!(
        upgrade(&mut c, json!({"operation": "status"}), true)["status"],
        "current"
    );
    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(root.join("patina.project.json")).unwrap())
            .unwrap();
    assert_eq!(
        (
            manifest["name"].as_str(),
            manifest["format_version"].as_u64()
        ),
        (Some("Mapless"), Some(1))
    );
}

/// A sprite file from a newer Patina blocks the upgrade, read the same way by MCP and Studio
/// through the shared registry, and nothing is written.
#[test]
fn a_newer_sprite_file_blocks_the_upgrade_in_mcp_and_studio() {
    let project = preview_meadowbrook();
    let root = project.path();
    let recipe = r#"{"version": 2, "id": "hero", "name": "Hero", "sources": [], "layout": {"kind": "images"}}"#;
    fs::create_dir_all(root.join("sprites")).unwrap();
    fs::write(root.join("sprites/hero.sprite.json"), recipe).unwrap();
    let mut c = on_folder(root, true, false, None);
    let dry = upgrade(&mut c, json!({"operation": "dry_run"}), true);
    assert_eq!(dry["plan"]["status"], "blocked");
    let file = dry["plan"]["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["path"] == "sprites/hero.sprite.json")
        .unwrap()
        .clone();
    assert_eq!(file["format"], "patina.sprite_recipe");
    assert_eq!(file["issue"]["code"], "upgrade.future_version");
    let plan = dry["plan"]["plan_id"].clone();
    let refused = upgrade(
        &mut c,
        json!({"operation": "apply", "plan_id": plan}),
        false,
    );
    assert_eq!(refused["code"], "upgrade.blocked");
    drop(c);
    assert!(!root.join("patina.project.json").exists());
    assert_eq!(
        fs::read_to_string(root.join("sprites/hero.sprite.json")).unwrap(),
        recipe
    );

    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    let offer = studio.project_upgrade_offer().unwrap();
    assert_eq!(offer.plan.status, engine_upgrade::PlanStatus::Blocked);
    assert_eq!(offer.plan.plan_id, plan.as_str().unwrap());
}
