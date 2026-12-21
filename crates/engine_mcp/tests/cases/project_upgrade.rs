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
pub(crate) fn preview_meadowbrook() -> tempfile::TempDir {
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

fn assert_unchanged(source: &Path, copy: &Path) {
    assert!(
        super::holds_the_same(source, copy),
        "changed or missing source file"
    );
    assert!(super::holds_the_same(copy, source), "unexpected new file");
    assert!(!copy.join(engine_upgrade::fs::UPGRADE_DIR).exists());
}

fn report_for<'a>(reports: &'a [Value], key: &str, value: &str) -> &'a Value {
    reports
        .iter()
        .find(|r| r[key] == value)
        .unwrap_or_else(|| panic!("missing {key} {value}"))
}

fn byte_report(bytes: &[u8]) -> Value {
    json!({
        "bytes": u64::try_from(bytes.len()).unwrap(),
        "sha256": engine_core::digest::sha256_hex(bytes)
    })
}

#[test]
fn dry_run_reports_every_format_and_only_the_steps_each_file_needs() {
    const SETTINGS: &str = "hero.aseprite.import.json";
    const LIGHTING: &str = "lamp.lighting.json";
    const LOOP: &str = "sounds/bell.wav.meta.json";

    // One file per format. The old map and prefab start a step later than the registry does.
    let source = tempfile::tempdir().unwrap();
    let root = source.path();
    copy_dir(&fixture("floodgate"), root);
    copy_dir(
        &fixture("../constructed/tile-filter-v1/prefabs"),
        &root.join("prefabs"),
    );
    copy_dir(&fixture("../constructed/sound-loop-v0"), root);
    for path in [
        "materials/heat.material.json",
        "../../animator/courier.sprite.json",
    ] {
        let file = fixture(path);
        fs::copy(&file, root.join(file.file_name().unwrap())).unwrap();
    }
    fs::write(root.join(SETTINGS), r#"{"schema_version":1}"#).unwrap();
    let lights = r#"{"version":1,"units":"world_px","objects":{}}"#;
    fs::write(root.join(LIGHTING), lights).unwrap();

    let project = tempfile::tempdir().unwrap();
    copy_dir(root, project.path());
    let mut c = on_folder(project.path(), false, false, None);
    let dry = upgrade(&mut c, json!({"operation":"dry_run"}), true);
    assert_eq!(dry["plan"]["status"], "ready", "{}", dry["report_text"]);
    assert_eq!(
        dry["plan"]["counts"],
        json!({"current":3,"upgrade":5,"blocked":0})
    );
    let formats = dry["formats"].as_array().unwrap();
    let files = dry["plan"]["files"].as_array().unwrap();
    let expected = [
        // Format, path, oldest supported version, version on disk, current version.
        ("patina.project", "patina.project.json", 0_u64, 0_u64, 1_u64),
        ("patina.scene", "Maps/gatehouse.scene.json", 0, 1, 4),
        ("patina.prefab", LOOM_PREFAB, 0, 1, 3),
        ("patina.sprite_recipe", "courier.sprite.json", 1, 1, 1),
        ("patina.sprite_import_settings", SETTINGS, 1, 1, 1),
        ("patina.lighting_sidecar", LIGHTING, 1, 1, 1),
        ("patina.material", "heat.material.json", 0, 0, 1),
        ("patina.audio_loop_sidecar", LOOP, 0, 0, 1),
    ];
    assert_eq!(formats.len(), expected.len());
    assert_eq!(files.len(), expected.len());
    for (id, path, oldest, found, current) in expected {
        let format = report_for(formats, "id", id);
        let file = report_for(files, "path", path);
        assert_eq!(file["format"], id, "{path}");
        assert_eq!(format["oldest_upgradable"], oldest, "{id}");
        assert_eq!(file["found"], found, "{path}");
        for (report, start) in [(format, oldest), (file, found)] {
            assert_eq!(report["current"], current, "{id}");
            let steps: Vec<_> = report["steps"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| (s["from"].as_u64().unwrap(), s["to"].as_u64().unwrap()))
                .collect();
            assert_eq!(
                steps,
                (start..current).map(|v| (v, v + 1)).collect::<Vec<_>>(),
                "{id}"
            );
        }
    }
    drop(c);
    assert_unchanged(root, project.path());
}

#[test]
fn preview_2_starters_open_unchanged_and_offer_only_the_scene_step() {
    for (name, scene, projection) in [
        ("Meadowbrook", "scenes/meadowbrook.scene.json", None),
        (
            "FireflyCrossing",
            "scenes/main.scene.json",
            Some(json!("isometric_2_to_1")),
        ),
    ] {
        let source = fixture("../preview2").join(name);
        let project = tempfile::tempdir().unwrap();
        let root = project.path();
        copy_dir(&source, root);
        let mut c = on_folder(root, false, false, None);
        let dry = upgrade(&mut c, json!({"operation":"dry_run"}), true);
        let plan = &dry["plan"];
        assert_eq!(plan["status"], "ready", "{name}");
        assert_eq!(plan["counts"], json!({"current":1,"upgrade":1,"blocked":0}));
        assert_eq!(plan["outputs"].as_array().unwrap().len(), 1);
        assert_eq!(dry["interrupted"], json!([]));
        assert_eq!(dry["skipped_count"], 0);
        for (path, found, current) in [("patina.project.json", 1, 1), (scene, 3, 4)] {
            let input = report_for(plan["inputs"].as_array().unwrap(), "path", path);
            assert_eq!(
                input["before"],
                byte_report(&fs::read(source.join(path)).unwrap())
            );
            let file = report_for(plan["files"].as_array().unwrap(), "path", path);
            assert_eq!(file["found"], found);
            assert_eq!(file["current"], current);
            assert_eq!(file["steps"].as_array().unwrap().len(), current - found);
        }

        let properties = c.call("scene_properties", json!({}), true);
        assert_eq!(
            properties["properties"].get("game_projection"),
            projection.as_ref()
        );
        if name == "Meadowbrook" {
            let script = "behaviors/guide.pscript";
            let read = c.call("script_read", json!({"path":script}), true);
            assert_eq!(
                read["text"],
                fs::read_to_string(source.join(script)).unwrap()
            );
        }
        let validation = c.call("scene_validate", json!({}), true);
        assert_eq!(validation["problems"], json!([]), "{name}");
        let info = c.call("session_info", json!({}), true);
        assert_eq!(info["scene"], scene);
        assert_eq!(info["dirty"], false);
        assert_eq!(info["revision"], "0");
        drop(c);
        assert_unchanged(&source, root);

        let mut reopened = on_folder(root, false, false, None);
        let again = upgrade(&mut reopened, json!({"operation":"dry_run"}), true);
        assert_eq!(again, dry, "{name}");
        drop(reopened);
        assert_unchanged(&source, root);
    }
}

/// The space steps over MCP: previewed without a write, applied with a backup, reopened as the
/// same map, and restored byte for byte. The prefab is the constructed version 2 one.
#[test]
fn the_space_steps_preview_apply_and_restore_over_mcp() {
    const SCENE: &str = "scenes/meadowbrook.scene.json";
    const LAMP: &str = "prefabs/river_lamp.prefab.json";
    let source = tempfile::tempdir().unwrap();
    copy_dir(&fixture("../preview2/Meadowbrook"), source.path());
    fs::create_dir_all(source.path().join("prefabs")).unwrap();
    fs::copy(
        fixture("../constructed/space-v2/prefab.json"),
        source.path().join(LAMP),
    )
    .unwrap();
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    copy_dir(source.path(), root);

    let mut c = on_folder(root, true, false, None);
    let before = c.call("scene_summary", json!({}), true);
    let review = upgrade(&mut c, json!({"operation":"dry_run"}), true);
    let plan = &review["plan"];
    assert_eq!(plan["status"], "ready", "{}", review["report_text"]);
    for (path, from, to) in [(SCENE, 3, 4), (LAMP, 2, 3)] {
        let steps = &report_for(plan["files"].as_array().unwrap(), "path", path)["steps"];
        assert_eq!(steps.as_array().unwrap().len(), 1, "{path}");
        assert_eq!(
            (&steps[0]["from"], &steps[0]["to"]),
            (&json!(from), &json!(to))
        );
    }
    for path in [SCENE, LAMP] {
        assert_eq!(
            fs::read(root.join(path)).unwrap(),
            fs::read(source.path().join(path)).unwrap(),
            "{path}: a dry run writes nothing"
        );
    }

    let done = upgrade(
        &mut c,
        json!({"operation":"apply","plan_id":plan["plan_id"]}),
        true,
    );
    for (path, to) in [(SCENE, 4), (LAMP, 3)] {
        let mut old: Value =
            serde_json::from_slice(&fs::read(source.path().join(path)).unwrap()).unwrap();
        old["schema_version"] = json!(to);
        let new: Value = serde_json::from_slice(&fs::read(root.join(path)).unwrap()).unwrap();
        assert_eq!(new, old, "{path}: only the version changes");
    }
    assert_eq!(c.call("scene_summary", json!({}), true), before);
    assert_eq!(
        upgrade(&mut c, json!({"operation":"dry_run"}), true)["plan"]["status"],
        "current"
    );

    upgrade(
        &mut c,
        json!({"operation":"restore","record":done["record"]}),
        true,
    );
    for path in [SCENE, LAMP] {
        assert_eq!(
            fs::read(root.join(path)).unwrap(),
            fs::read(source.path().join(path)).unwrap(),
            "{path}"
        );
    }
}

/// The starter projects a download carries need no upgrade.
#[test]
fn the_shipped_templates_open_current() {
    let templates =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/distribution/templates");
    for name in ["Meadowbrook", "FireflyCrossing"] {
        let project = tempfile::tempdir().unwrap();
        copy_dir(&templates.join(name), project.path());
        let mut c = on_folder(project.path(), false, false, None);
        let plan = upgrade(&mut c, json!({"operation":"dry_run"}), true)["plan"].take();
        assert_eq!(plan["status"], "current", "{name}");
        assert_eq!(plan["counts"], json!({"current":2,"upgrade":0,"blocked":0}));
        assert_eq!(plan["outputs"], json!([]));
        assert_eq!(
            c.call("scene_validate", json!({}), true)["problems"],
            json!([])
        );
        drop(c);
        assert_unchanged(&templates.join(name), project.path());
    }
}

const LOOM_MAP: &str = "scenes/loom.scene.json";
const LOOM_PREFAB: &str = "prefabs/loom.prefab.json";
const LOOM_MATERIAL: &str = "materials/ink.material.json";

fn loom_project() -> tempfile::TempDir {
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    copy_dir(&fixture("../constructed/tile-filter-v1"), root);
    super::tile_filter_export::write_assets(root);
    fs::write(
        root.join("patina.project.json"),
        json!({"format_version":1,"default_scene":LOOM_MAP,"include_sample_assets":false})
            .to_string(),
    )
    .unwrap();
    project
}

fn assert_disconnected(error: &Value) {
    assert_eq!(error["code"], "upgrade.project_missing", "{error}");
    assert_eq!(error["path"], ".");
    assert_eq!(
        error["expected"],
        "the open project folder at its original path"
    );
    assert_eq!(error["got"], "project folder missing");
    assert!(error["hint"].as_str().unwrap().contains("Reconnect"));
    assert_eq!(error["mutated"], false);
    assert!(error.get("plan").is_none() && error.get("record").is_none());
    assert_eq!(
        error["repair"],
        json!({"tool":"project_upgrade","arguments":{"operation":"status"}})
    );
}

#[test]
fn disconnected_project_refuses_reads_and_resumes_after_reconnection() {
    let parent = tempfile::tempdir().unwrap();
    let root = parent.path().join("project");
    let offline = parent.path().join("offline");
    copy_dir(loom_project().path(), &root);
    let mut reader = on_folder(&root, false, false, None);
    let summary = reader.call("scene_summary", json!({}), true);
    let discovery = reader.call(
        "docs_search",
        json!({"query":"upgrade.project_missing"}),
        true,
    );
    assert!(
        discovery["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|hit| hit["tool"] == "project_upgrade"
                && hit["details"]
                    .as_str()
                    .is_some_and(|text| text.contains("upgrade.generation_changed")
                        && text.contains("--scene")))
    );
    let review = upgrade(&mut reader, json!({"operation":"dry_run"}), true);
    fs::rename(&root, &offline).unwrap();
    for tool in ["session_info", "scene_summary"] {
        assert_disconnected(&reader.call(tool, json!({}), false));
    }
    for args in [
        json!({"operation":"status"}),
        json!({"operation":"dry_run"}),
        json!({"operation":"history"}),
        json!({"operation":"report","record":"1"}),
    ] {
        assert_disconnected(&upgrade(&mut reader, args, false));
    }
    let denied = upgrade(
        &mut reader,
        json!({"operation":"apply","plan_id":review["plan"]["plan_id"]}),
        false,
    );
    assert_eq!(denied["code"], "permission_denied");
    assert!(!root.try_exists().unwrap());
    fs::rename(&offline, &root).unwrap();
    assert_eq!(reader.call("scene_summary", json!({}), true), summary);
    assert_eq!(
        upgrade(&mut reader, json!({"operation":"dry_run"}), true),
        review
    );
}

// A writable session holds an open writer lock. Unix allows the move while it is held.
#[cfg(unix)]
#[test]
fn disconnected_project_refuses_upgrade_writes_before_lock_creation() {
    let parent = tempfile::tempdir().unwrap();
    let root = parent.path().join("project");
    let offline = parent.path().join("offline");
    copy_dir(loom_project().path(), &root);
    let mut writer = on_folder(&root, true, false, None);
    let review = upgrade(&mut writer, json!({"operation":"dry_run"}), true);
    fs::rename(&root, &offline).unwrap();
    for args in [
        json!({"operation":"apply","plan_id":review["plan"]["plan_id"]}),
        json!({"operation":"restore","record":"1"}),
    ] {
        let error = upgrade(&mut writer, args, false);
        assert_disconnected(&error);
        assert!(!root.try_exists().unwrap());
    }
    fs::rename(&offline, &root).unwrap();
    let status = upgrade(&mut writer, json!({"operation":"status"}), true);
    assert_eq!(status["plan_id"], review["plan"]["plan_id"]);
    assert!(!root.join(".patina-upgrade").exists());
}

#[test]
fn a_current_manifest_edit_invalidates_the_same_review_in_both_hosts() {
    let project = loom_project();
    let root = project.path();
    let manifest = root.join("patina.project.json");
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    let mut c = Client::with_capabilities(command(root, LOOM_MAP, true), "review", json!({}));
    let tool = c.call("tool_search", json!({"name":"project_upgrade"}), true);
    let schema = &tool["matches"][0]["inputSchema"];
    assert_eq!(
        schema["properties"]["operation"]["enum"],
        json!(["status", "dry_run", "apply", "restore", "history", "report"])
    );
    let docs = c.call("docs_search", json!({"query":"staging bytes"}), true);
    assert!(
        docs["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|h| h["tool"] == "project_upgrade"
                && h["details"].as_str().is_some_and(|d| d.contains("SHA-256")))
    );
    let dry = upgrade(&mut c, json!({"operation":"dry_run"}), true);
    let reviewed = studio.inspect_project_upgrade().unwrap().plan;
    assert_eq!(dry["plan"], reviewed.to_json());
    let map = fs::read(root.join(LOOM_MAP)).unwrap();
    let mut edited = fs::read(&manifest).unwrap();
    edited.extend_from_slice(b" \n");
    fs::write(&manifest, &edited).unwrap();
    let stale = upgrade(
        &mut c,
        json!({"operation":"apply","plan_id":reviewed.plan_id}),
        false,
    );
    assert_eq!(stale["code"], "upgrade.stale_plan");
    assert_eq!(stale["mutated"], false);
    assert_eq!(stale["got"], reviewed.plan_id);
    assert_eq!(
        stale["repair"],
        json!({"tool":"project_upgrade","arguments":{"operation":"dry_run"}})
    );
    let fresh = upgrade(&mut c, stale["repair"]["arguments"].clone(), true);
    assert_ne!(fresh["plan"]["plan_id"], reviewed.plan_id);
    assert_eq!(fresh["plan"]["outputs"], dry["plan"]["outputs"]);
    let manifest_input = report_for(
        fresh["plan"]["inputs"].as_array().unwrap(),
        "path",
        "patina.project.json",
    );
    assert_eq!(manifest_input["before"], byte_report(&edited));
    drop(c);
    let refused = studio.apply_project_upgrade(&reviewed.plan_id).unwrap_err();
    assert!(refused.contains("upgrade.stale_plan"), "{refused}");
    assert_eq!(
        studio.inspect_project_upgrade().unwrap().plan.to_json(),
        fresh["plan"]
    );
    assert_eq!(fs::read(root.join(LOOM_MAP)).unwrap(), map);
    assert_eq!(fs::read(&manifest).unwrap(), edited);
    assert!(studio.project_upgrade_history().unwrap().is_empty());
}

#[test]
fn restore_conflicts_identify_the_failed_path_and_both_hashes() {
    use engine_core::digest::sha256_hex;
    let project = loom_project();
    let root = project.path();
    let mut writer = on_folder(root, true, false, None);
    let map = root.join(LOOM_MAP);
    let before = fs::read(&map).unwrap();
    let review = upgrade(&mut writer, json!({"operation":"dry_run"}), true);
    let done = upgrade(
        &mut writer,
        json!({"operation":"apply","plan_id":review["plan"]["plan_id"]}),
        true,
    );
    let restore = json!({"operation":"restore","record":done["record"]});
    let published = fs::read(&map).unwrap();
    let edited = [published.as_slice(), b"\n"].concat();
    fs::write(&map, &edited).unwrap();
    let conflict = upgrade(&mut writer, restore.clone(), false);
    assert_eq!(conflict["code"], "upgrade.changed_since_upgrade");
    assert_eq!(conflict["path"], LOOM_MAP);
    assert_eq!(conflict["expected"], sha256_hex(&published));
    assert_eq!(conflict["got"], sha256_hex(&edited));
    assert_eq!(conflict["mutated"], false);
    assert_eq!(fs::read(&map).unwrap(), edited);
    fs::write(&map, &published).unwrap();
    let backup = root.join(".patina-upgrade/1/before").join(LOOM_MAP);
    assert_eq!(fs::read(&backup).unwrap(), before);
    fs::write(&backup, b"damaged").unwrap();
    let damaged = upgrade(&mut writer, restore.clone(), false);
    assert_eq!(damaged["code"], "upgrade.backup_damaged");
    assert_eq!(damaged["path"], LOOM_MAP);
    assert_eq!(damaged["expected"], sha256_hex(&before));
    assert_eq!(damaged["got"], sha256_hex(b"damaged"));
    assert_eq!(fs::read(&map).unwrap(), published);
    fs::write(backup, &before).unwrap();
    upgrade(&mut writer, restore, true);
    assert_eq!(fs::read(map).unwrap(), before);
}

#[test]
fn an_open_reader_refuses_stale_documents_after_both_apply_and_restore() {
    let project = loom_project();
    let root = project.path();
    let mut old = on_folder(root, false, false, None);
    let mut untouched = on_folder(root, false, false, None);
    let original = untouched.call("scene_summary", json!({}), true);
    let mut writer = on_folder(root, true, false, None);
    let plan_id =
        upgrade(&mut old, json!({"operation":"dry_run"}), true)["plan"]["plan_id"].clone();
    old.call("scene_summary", json!({}), true);
    upgrade(
        &mut writer,
        json!({"operation":"apply","plan_id":plan_id}),
        true,
    );
    let stale = old.call("scene_summary", json!({}), false);
    assert_eq!(stale["code"], "upgrade.generation_changed");
    assert_eq!(stale["mutated"], false);
    assert_ne!(stale["expected"], stale["got"]);
    assert_eq!(
        stale["repair"],
        json!({"tool":"project_upgrade","arguments":{"operation":"status"}})
    );
    let refreshed = upgrade(&mut old, stale["repair"]["arguments"].clone(), true);
    assert_eq!(refreshed["status"], "current");
    assert_eq!(refreshed["scene"], LOOM_MAP);
    let mut current = on_folder(root, false, false, None);
    assert_eq!(
        old.call("scene_summary", json!({}), true),
        current.call("scene_summary", json!({}), true)
    );
    let denied = upgrade(&mut old, json!({"operation":"restore","record":"1"}), false);
    assert_eq!(denied["code"], "permission_denied");
    upgrade(
        &mut writer,
        json!({"operation":"restore","record":"1"}),
        true,
    );
    let stale_current = current.call("scene_summary", json!({}), false);
    assert_eq!(
        old.call("scene_summary", json!({}), false)["got"],
        stale_current["got"]
    );
    assert_eq!(stale_current["code"], "upgrade.generation_changed");
    assert_eq!(stale_current["got"], stale["expected"]);
    assert_eq!(stale_current["expected"], stale["got"]);
    assert_eq!(
        upgrade(&mut current, json!({"operation":"status"}), true)["plan_id"],
        plan_id
    );
    // The refreshed reader has exactly the map that an untouched reader pinned.
    assert_eq!(current.call("scene_summary", json!({}), true), original);
    assert_eq!(untouched.call("scene_summary", json!({}), true), original);
    writer.call("scene_summary", json!({}), true);
}

#[test]
fn a_failed_refresh_does_not_lose_the_reader_or_change_permissions() {
    let project = loom_project();
    let root = project.path();
    let mut old = on_folder(root, false, false, None);
    let mut writer = on_folder(root, true, false, None);
    let review = upgrade(&mut old, json!({"operation":"dry_run"}), true);
    upgrade(
        &mut writer,
        json!({"operation":"apply","plan_id":review["plan"]["plan_id"]}),
        true,
    );
    let map = root.join(LOOM_MAP);
    let current = fs::read(&map).unwrap();
    fs::write(&map, b"unreadable map").unwrap();
    let error = upgrade(&mut old, json!({"operation":"status"}), false);
    assert_eq!(error["code"], "upgrade.refresh_failed");
    assert_eq!(error["path"], LOOM_MAP);
    assert_eq!(error["mutated"], false);
    assert_eq!(
        old.call("scene_summary", json!({}), false)["code"],
        "upgrade.generation_changed"
    );
    fs::write(&map, current).unwrap();
    let result = upgrade(&mut old, error["repair"]["arguments"].clone(), true);
    assert_eq!(result["scene"], LOOM_MAP);
    old.call("scene_summary", json!({}), true);
    assert!(!tool_names(&mut old).iter().any(|name| name == "scene_save"));
}

fn newer_manifest_keeps_the_reader_in_recovery(root: &Path, reader: &mut Client) {
    let manifest = root.join("patina.project.json");
    let before = fs::read(&manifest).unwrap();
    let future = json!({"format_version":u32::MAX}).to_string();
    fs::write(&manifest, &future).unwrap();
    let error = upgrade(reader, json!({"operation":"status"}), false);
    assert_eq!(error["code"], "upgrade.refresh_failed");
    assert_eq!(error["path"], "patina.project.json");
    assert!(error["got"].as_str().unwrap().contains("newer Patina"));
    assert_eq!(error["mutated"], false);
    assert_eq!(tool_names(reader), ["project_upgrade", "docs_search"]);
    assert_eq!(fs::read_to_string(&manifest).unwrap(), future);
    fs::write(manifest, before).unwrap();
}

#[test]
fn interrupted_upgrade_restores_the_requested_scene_for_reader_and_writer() {
    use engine_upgrade::fs::{Fault, apply_with_fault, inspect};
    let project = loom_project();
    let root = project.path();
    let other = "scenes/other.scene.json";
    fs::copy(root.join(LOOM_MAP), root.join(other)).unwrap();
    let registry = engine_sprite::upgrade::project_registry().unwrap();
    let plan = inspect(root, &registry).unwrap().plan;
    apply_with_fault(
        root,
        &registry,
        &plan.plan_id,
        "test",
        Fault::StopAfterRenames(1),
    )
    .unwrap();
    let requested = format!("./{other}");
    let mut reader = Client::launch(command(root, &requested, false));
    let mut writer = Client::launch(command(root, &requested, true));
    assert_eq!(tool_names(&mut reader), ["project_upgrade", "docs_search"]);
    let interrupted = upgrade(&mut reader, json!({"operation":"status"}), true);
    assert_eq!(interrupted["interrupted"][0]["record"], "1");
    let restored = upgrade(
        &mut writer,
        json!({"operation":"restore","record":"1"}),
        true,
    );
    tools_changed(&mut writer);
    assert_eq!(restored["scene"], other);
    newer_manifest_keeps_the_reader_in_recovery(root, &mut reader);
    let reopened = upgrade(&mut reader, json!({"operation":"status"}), true);
    tools_changed(&mut reader);
    assert_eq!(reopened["scene"], other);
    for session in [&mut reader, &mut writer] {
        assert_eq!(
            session.call("session_info", json!({}), true)["scene"],
            other
        );
    }
    assert_eq!(
        reader.call("scene_summary", json!({}), true),
        writer.call("scene_summary", json!({}), true)
    );
    assert!(
        !tool_names(&mut reader)
            .iter()
            .any(|name| name == "scene_save")
    );
}

#[test]
fn interrupted_publication_only_offers_recovery_even_with_an_explicit_scene() {
    use engine_upgrade::fs::{Fault, apply_with_fault, inspect};
    let project = loom_project();
    let root = project.path();
    let originals = [LOOM_MAP, LOOM_PREFAB, LOOM_MATERIAL]
        .map(|path| (path, fs::read(root.join(path)).unwrap()));
    let registry = engine_sprite::upgrade::project_registry().unwrap();
    let plan = inspect(root, &registry).unwrap().plan;
    let mut existing = on_folder(root, false, false, None);
    let original = existing.call("scene_summary", json!({}), true);
    apply_with_fault(
        root,
        &registry,
        &plan.plan_id,
        "test",
        Fault::StopAfterRenames(1),
    )
    .unwrap();
    let blocked = existing.call("scene_summary", json!({}), false);
    assert_eq!(blocked["code"], "upgrade.interrupted");
    assert_eq!(blocked["repair"]["tool"], "project_upgrade");
    let recovery = upgrade(&mut existing, json!({"operation":"status"}), true);
    assert_eq!(recovery["interrupted"][0]["record"], "1");
    assert!(recovery.get("scene").is_none());
    assert_eq!(
        existing.call("scene_summary", json!({}), false)["code"],
        "upgrade.interrupted"
    );

    let mut reader = on_folder(root, false, false, None);
    assert_eq!(tool_names(&mut reader), ["project_upgrade", "docs_search"]);
    let dry = upgrade(&mut reader, json!({"operation":"dry_run"}), true);
    assert_eq!(dry["interrupted"][0]["record"], "1");
    assert_eq!(dry["interrupted"][0]["status"], "applying");
    assert_eq!(
        upgrade(
            &mut reader,
            json!({"operation":"restore","record":"1"}),
            false
        )["code"],
        "permission_denied"
    );
    drop(reader);

    let mut writer = Client::launch(command(root, LOOM_MAP, true));
    assert_eq!(tool_names(&mut writer), ["project_upgrade", "docs_search"]);
    let status = upgrade(&mut writer, json!({"operation":"status"}), true);
    assert_eq!(status["interrupted"], dry["interrupted"]);
    let record = upgrade(
        &mut writer,
        json!({"operation":"report","record":"1"}),
        true,
    );
    assert_eq!(record["report"], plan.to_json());
    let restored = upgrade(
        &mut writer,
        json!({"operation":"restore","record":"1"}),
        true,
    );
    tools_changed(&mut writer);
    assert_eq!(restored["scene"], LOOM_MAP);
    writer.call("scene_summary", json!({}), true);
    assert_eq!(existing.call("scene_summary", json!({}), true), original);
    let restored_plan = upgrade(&mut writer, json!({"operation":"dry_run"}), true);
    assert_eq!(restored_plan["plan"], plan.to_json());
    assert_eq!(restored_plan["interrupted"], json!([]));
    for (path, bytes) in originals {
        assert_eq!(fs::read(root.join(path)).unwrap(), bytes);
    }
}

#[test]
fn a_tile_target_requires_a_reviewed_upgrade_and_ordinary_saves_keep_v1() {
    let project = loom_project();
    let root = project.path();
    let mut c = Client::launch(command(root, LOOM_MAP, true));
    legacy_saves(&mut c, root);
}

#[test]
fn studio_and_its_shared_writer_keep_v1_maps_and_prefabs_until_review() {
    let project = loom_project();
    let root = project.path().canonicalize().unwrap();
    let sessions = tempfile::tempdir().unwrap();
    let dir = sessions.path().join("s");
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(&root).unwrap();
    studio
        .start_sharing(Some(&dir), std::sync::Arc::new(|| {}))
        .unwrap();
    let mut cmd = command(&root, LOOM_MAP, true);
    cmd.env(engine_session::SESSION_DIR_ENV, &dir);
    super::studio_hosts::pump_while(&mut studio, || {
        let mut c = Client::launch(cmd);
        assert_eq!(
            c.call("session_info", json!({}), true)["hosted_by"],
            "studio"
        );
        legacy_saves(&mut c, &root);
    });
    studio.stop_sharing();
    assert!(!studio.undo.is_dirty());
    assert_eq!(
        studio.doc.entities[&engine_scene::SceneEntityId(1)].components
            [engine_scene::material::TILE_FILTER]["tile_id"],
        2
    );
}

fn legacy_saves(c: &mut Client, root: &Path) {
    use engine_scene::material::TILE_FILTER;
    let original = fs::read(root.join(LOOM_MAP)).unwrap();
    let read = c.call("entity_get", json!({"entity":"1"}), true);
    assert_eq!(read["components"][TILE_FILTER]["target"], "entity");
    let change = |rev: &Value, field: &str, value: Value| {
        json!({
            "expected_revision":rev, "label":"Tile selection", "dry_run":false,
            "edits":[{"op":"component.set","entity":"1","component":TILE_FILTER,"field":field,"value":value}]
        })
    };
    let changed = c.call(
        "transaction_apply",
        change(&read["revision"], "target", json!("painted_map")),
        true,
    );
    let after_edit = json!({"expected_revision":changed["revision"]});
    let err = c.call("scene_save", after_edit.clone(), false);
    assert_eq!(err["code"], "upgrade_required", "{err}");
    assert_eq!(err["got"], 1);
    assert_eq!(
        err["path"],
        format!("/entities/1/components/{TILE_FILTER}/target")
    );
    assert!(err["hint"].as_str().unwrap().contains("project_upgrade"));
    assert_eq!(fs::read(root.join(LOOM_MAP)).unwrap(), original);
    let undone = c.call("undo", after_edit, true);
    let tile = c.call(
        "transaction_apply",
        change(&undone["revision"], "tile_id", json!(2)),
        true,
    );
    c.call(
        "scene_save",
        json!({"expected_revision":tile["revision"]}),
        true,
    );
    let saved: Value = serde_json::from_slice(&fs::read(root.join(LOOM_MAP)).unwrap()).unwrap();
    let mut wanted: Value = serde_json::from_slice(&original).unwrap();
    wanted["entities"]["1"]["components"][TILE_FILTER]["tile_id"] = json!(2);
    assert_eq!(saved, wanted);

    let before = fs::read(root.join(LOOM_PREFAB)).unwrap();
    let draft = c.call("prefab_read", json!({"path":LOOM_PREFAB}), true);
    let edit = c.call("prefab_edit", json!({
        "path":LOOM_PREFAB, "expected_revision":draft["revision"], "op":"field", "dry_run":false,
        "component":TILE_FILTER, "field":"target", "value":"painted_map"
    }), true);
    for preview in [true, false] {
        let err = c.call("prefab_edit", json!({
            "path":LOOM_PREFAB, "expected_revision":edit["revision"], "op":"save", "dry_run":preview
        }), false);
        assert_eq!(err["code"], "upgrade_required", "{err}");
        assert_eq!(err["path"], format!("/components/{TILE_FILTER}/target"));
        assert!(err["hint"].as_str().unwrap().contains("project_upgrade"));
    }
    let undone = c.call(
        "prefab_edit",
        json!({
            "path":LOOM_PREFAB, "expected_revision":edit["revision"], "op":"undo","dry_run":false
        }),
        true,
    );
    assert_eq!(undone["definition"], draft["definition"]);
    assert_eq!(fs::read(root.join(LOOM_PREFAB)).unwrap(), before);
    assert!(!root.join(".patina-upgrade").exists());
}

#[test]
fn a_legacy_map_cannot_silently_rebind_a_filter_inherited_from_a_newer_prefab() {
    use engine_scene::material::TILE_FILTER;
    let project = loom_project();
    let root = project.path();
    let original = fs::read(root.join(LOOM_MAP)).unwrap();
    let prefab = root.join(LOOM_PREFAB);
    // A newer prefab has been brought into an older project.
    let mut authored =
        engine_scene::PrefabDocument::from_json(&fs::read_to_string(&prefab).unwrap()).unwrap();
    authored.components.insert(
        TILE_FILTER.into(),
        json!({"target":"painted_map","layer":"Ground","tile_id":0}),
    );
    fs::write(prefab, authored.to_json_pretty().unwrap()).unwrap();
    let mut c = Client::launch(command(root, LOOM_MAP, true));
    let initial = c.call("entity_get", json!({"entity":"3"}), true);
    assert!(initial["components"].get(TILE_FILTER).is_none());
    let edit = c.call("transaction_apply",json!({
        "expected_revision":initial["revision"],"dry_run":false,"label":"Override only the tile",
        "edits":[{"op":"component.set","entity":"3","component":TILE_FILTER,"field":"tile_id","value":1}]
    }),true);
    let revision = json!({"expected_revision":edit["revision"]});
    let refusal = c.call("scene_save", revision.clone(), false);
    assert_eq!(refusal["code"], "upgrade_required", "{refusal}");
    assert_eq!(
        refusal["path"],
        format!("/entities/3/components/{TILE_FILTER}/target")
    );
    assert_eq!(fs::read(root.join(LOOM_MAP)).unwrap(), original);
    c.call("undo", revision, true);
    assert_eq!(
        c.call("entity_get", json!({"entity":"3"}), true)["components"],
        initial["components"]
    );
}

#[test]
fn studio_and_mcp_upgrade_map_prefab_and_override_then_restore_exact_bytes() {
    use engine_scene::material::{MaterialDef, TILE_FILTER};
    let project = loom_project();
    let root = project.path();
    let peer = loom_project();
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(peer.path()).unwrap();
    let mut c = Client::launch(command(root, LOOM_MAP, true));
    let before =
        [LOOM_MAP, LOOM_PREFAB, LOOM_MATERIAL].map(|p| (p, fs::read(root.join(p)).unwrap()));
    let dry = upgrade(&mut c, json!({"operation":"dry_run"}), true);
    let plan = dry["plan"]["plan_id"].as_str().unwrap();
    assert_eq!(plan, studio.project_upgrade_offer().unwrap().plan.plan_id);
    let report = dry["report_text"].as_str().unwrap();
    let reviewed = studio.inspect_project_upgrade().unwrap().plan;
    assert_eq!(dry["plan"], reviewed.to_json());
    assert_eq!(report, reviewed.to_text());
    assert!(
        !dry.to_string().contains("x_loom"),
        "no scene or prefab payloads"
    );
    let outputs = dry["plan"]["outputs"].as_array().unwrap();
    assert_eq!(outputs.len(), before.len());
    for phrase in [
        "target on entity 1",
        "target on entity 2",
        "prefab's tile surface filter target",
        "Recorded material version 1.",
    ] {
        assert!(report.contains(phrase), "{report}");
    }
    for (p, bytes) in &before {
        assert_eq!(fs::read(root.join(p)).unwrap(), *bytes);
    }
    let applied = upgrade(&mut c, json!({"operation":"apply","plan_id":plan}), true);
    assert_eq!(applied["status"], "applied");
    assert_eq!(applied["plan_id"], plan);
    assert_eq!(applied["storage"], dry["plan"]["storage"]);
    assert!(!applied.to_string().contains("x_loom"));
    studio.apply_project_upgrade(plan).unwrap();
    let record = upgrade(&mut c, json!({"operation":"report","record":"1"}), true);
    assert_eq!(record["report"], dry["plan"]);
    assert!(!record.to_string().contains("x_loom"));
    assert_eq!(
        studio.project_upgrade_report(1).unwrap()["report"],
        dry["plan"]
    );
    let (mut backup, mut staged) = (0_u64, 0_u64);
    for (p, bytes) in &before {
        let current = fs::read(root.join(p)).unwrap();
        assert_eq!(current, fs::read(peer.path().join(p)).unwrap());
        let output = report_for(outputs, "path", p);
        assert_eq!(
            *output,
            json!({
                "path":p, "owner":p, "action":"replace", "encoding":"text",
                "before":byte_report(bytes), "after":byte_report(&current)
            })
        );
        backup = backup
            .checked_add(u64::try_from(bytes.len()).unwrap())
            .unwrap();
        staged = staged
            .checked_add(u64::try_from(current.len()).unwrap())
            .unwrap();
        assert_eq!(
            fs::read(root.join(".patina-upgrade/1/before").join(p)).unwrap(),
            *bytes
        );
        let mut expected: Value = serde_json::from_slice(bytes).unwrap();
        if *p == LOOM_MATERIAL {
            // The v0 definition gains a version and the writer spells out default fields.
            assert!(expected.get("version").is_none());
            let def = MaterialDef::from_file_json(bytes).unwrap();
            assert_eq!(
                serde_json::from_slice::<Value>(&current).unwrap()["version"],
                1
            );
            assert_eq!(MaterialDef::from_file_json(&current).unwrap(), def);
            assert_eq!(current, def.file_json().unwrap().as_bytes());
            continue;
        }
        expected["schema_version"] = if *p == LOOM_MAP {
            json!(engine_scene::SCENE_SCHEMA_VERSION)
        } else {
            json!(engine_scene::PREFAB_SCHEMA_VERSION)
        };
        if *p == LOOM_MAP {
            for id in ["1", "2"] {
                expected["entities"][id]["components"][TILE_FILTER]["target"] = json!("entity");
            }
        } else {
            expected["components"][TILE_FILTER]["target"] = json!("entity");
        }
        assert_eq!(serde_json::from_slice::<Value>(&current).unwrap(), expected);
    }
    assert_eq!(
        dry["plan"]["storage"],
        json!({"backup_bytes":backup,"staged_bytes":staged})
    );
    for (id, tile) in [(1, 3), (2, 0), (3, -1)] {
        let effective = studio
            .resolve_effective_components(engine_scene::SceneEntityId(id))
            .unwrap();
        assert_eq!(effective[TILE_FILTER]["target"], "entity");
        assert_eq!(effective[TILE_FILTER]["tile_id"], tile);
    }
    let problems = c.call("scene_validate", json!({}), true);
    assert_eq!(problems["problems"], json!([]), "{problems}");
    assert_eq!(
        upgrade(&mut c, json!({"operation":"status"}), true)["status"],
        "current"
    );
    let restored = upgrade(&mut c, json!({"operation":"restore","record":"1"}), true);
    assert_eq!(restored["status"], "restored");
    studio.restore_project_upgrade(1).unwrap();
    assert_eq!(studio.inspect_project_upgrade().unwrap().plan, reviewed);
    assert_eq!(
        upgrade(&mut c, json!({"operation":"dry_run"}), true)["plan"],
        dry["plan"]
    );
    for (p, bytes) in before {
        for dir in [root, peer.path()] {
            assert_eq!(fs::read(dir.join(p)).unwrap(), bytes);
        }
    }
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
        json!({"current": 0, "upgrade": 2, "blocked": 0})
    );

    let dry = upgrade(&mut c, json!({"operation": "dry_run"}), true);
    let plan_id = dry["plan"]["plan_id"].as_str().unwrap().to_owned();
    assert_eq!(status["storage"], dry["plan"]["storage"]);
    let source = report_for(
        dry["plan"]["inputs"].as_array().unwrap(),
        "path",
        "patina.project.json",
    );
    assert_eq!(source.get("before"), Some(&Value::Null));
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
    assert_eq!(applied["tier"], "destructive");
    tools_changed(&mut c);
    assert_eq!(applied["status"], "applied");
    assert_eq!(applied["record"], "1");
    let created = report_for(
        dry["plan"]["outputs"].as_array().unwrap(),
        "path",
        "patina.project.json",
    );
    assert_eq!(
        *created,
        json!({
            "path":"patina.project.json", "owner":"patina.project.json", "action":"create",
            "encoding":"text", "before":null, "after":byte_report(&fs::read(root.join("patina.project.json")).unwrap())
        })
    );
    assert_eq!(
        applied["files"],
        json!(["patina.project.json", "scenes/meadowbrook.scene.json"])
    );
    assert_eq!(
        (applied["workspace"].as_str(), applied["scene"].as_str()),
        (Some("scene"), Some("scenes/meadowbrook.scene.json")),
        "the upgraded manifest names the map, so the session opens it"
    );
    assert_eq!(
        fs::read(root.join(".patina-upgrade/1/before/scenes/meadowbrook.scene.json")).unwrap(),
        map_before
    );
    let mut upgraded: Value = serde_json::from_slice(&map_before).unwrap();
    upgraded["schema_version"] = json!(engine_scene::SCENE_SCHEMA_VERSION);
    let on_disk: Value =
        serde_json::from_slice(&fs::read(root.join("scenes/meadowbrook.scene.json")).unwrap())
            .unwrap();
    assert_eq!(on_disk, upgraded, "no filters, so only the version changes");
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
        json!({"current": 0, "upgrade": 6, "blocked": 0})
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
    for rel in assets
        .iter()
        .chain(&["patina.project.json", "scenes/meadowbrook.scene.json"])
    {
        assert_eq!(
            fs::read(by_mcp.path().join(rel)).unwrap(),
            fs::read(by_studio.path().join(rel)).unwrap(),
            "{rel}"
        );
    }
}

fn startup_refusal(root: &Path, mode: &str, write: bool) -> Value {
    let sessions = tempfile::tempdir().unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_patina-mcp"));
    cmd.env(
        engine_session::SESSION_DIR_ENV,
        sessions.path().join("sessions"),
    );
    cmd.arg(mode).arg("--project").arg(root);
    if write {
        cmd.arg("--write");
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    if mode == "--batch" {
        use std::io::Write;
        child
            .stdin
            .take()
            .unwrap()
            .write_all(br#"[{"name":"project_upgrade","arguments":{"operation":"status"}}]"#)
            .unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(1), "{mode}: {out:?}");
    assert!(out.stdout.is_empty(), "{mode}: {out:?}");
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert_eq!(stderr.lines().count(), 1, "{mode}: {stderr}");
    let error: Value =
        serde_json::from_str(&stderr).unwrap_or_else(|e| panic!("{mode}: {e}: {stderr}"));
    for key in ["code", "path", "message", "hint"] {
        assert!(
            error[key].as_str().is_some_and(|s| !s.is_empty()),
            "{mode}: {error}"
        );
    }
    error
}

#[test]
fn startup_refuses_a_fresh_marker_with_one_diagnostic_and_no_protocol_output() {
    let project = preview_meadowbrook();
    let root = project.path();
    let dir = root.join(".patina-upgrade");
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("lock"), b"").unwrap();
    for mode in ["--stdio", "--batch", "--host"] {
        for write in [false, true] {
            if !write && mode == "--host" {
                continue;
            }
            let error = startup_refusal(root, mode, write);
            assert_eq!(error["code"], "upgrade.busy", "{error}");
            assert_eq!(error["path"], ".patina-upgrade/lock");
            assert!(error["hint"].as_str().unwrap().contains("600"));
        }
    }
    assert!(fs::read(dir.join("lock")).unwrap().is_empty());
    assert!(!dir.join("access").exists());
    assert!(!root.join(".patina-mcp.lock").exists());
}

#[test]
fn startup_names_the_writer_lock_for_upgrade_and_scene_sessions() {
    use engine_scene::project::{WRITER_LOCK, take_writer_lock};
    for project in [preview_meadowbrook(), loom_project()] {
        let root = project.path();
        let writer = take_writer_lock(root).unwrap();
        for mode in ["--stdio", "--batch", "--host"] {
            let error = startup_refusal(root, mode, true);
            assert_eq!(error["code"], "project.writer_lock_failed", "{error}");
            assert_eq!(error["path"], WRITER_LOCK);
            assert_eq!(error["got"], error["message"]);
            assert!(
                error["message"]
                    .as_str()
                    .unwrap()
                    .contains("could not acquire project writer lock")
            );
            assert!(error["expected"].as_str().unwrap().contains("exclusive"));
        }
        drop(writer);
        fs::remove_file(root.join(WRITER_LOCK)).unwrap();
        fs::create_dir(root.join(WRITER_LOCK)).unwrap();
        let error = startup_refusal(root, "--stdio", true);
        assert_eq!(error["code"], "project.writer_lock_failed", "{error}");
        assert_eq!(error["path"], WRITER_LOCK);
        assert!(error["message"].as_str().unwrap().contains("regular file"));
        assert!(root.join(WRITER_LOCK).is_dir());
    }
}

#[cfg(unix)]
#[test]
fn cold_history_separates_an_empty_undo_from_a_saved_project_that_cannot_open() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    let mut creator = on_folder(root, true, false, None);
    let undo = creator.call(
        "project_history",
        json!({"operation":"undo","expected_revision":"0"}),
        false,
    );
    assert_eq!(undo["code"], "project_error", "{undo}");
    assert_eq!(undo["mutated"], false);
    assert!(!undo["hint"].as_str().unwrap().contains("locking"));
    let draft = creator.call(
        "project_create",
        json!({"expected_revision":"0","project":{"name":"Sunrise","tile_size":12},"dry_run":false}),
        true,
    );
    assert_eq!(draft["tier"], "write");
    assert_eq!(draft["dry_run"], false);
    let before = creator.call("project_info", json!({}), true);
    let lock = fs::File::open(root).unwrap();
    lock.try_lock().unwrap();
    let saved = creator.call(
        "project_history",
        json!({"operation":"persist","expected_revision":draft["revision"]}),
        false,
    );
    assert_eq!(saved["code"], "upgrade.busy", "{saved}");
    assert_eq!(saved["path"], ".");
    assert_eq!(saved["mutated"], true);
    assert_eq!(
        saved["repair"],
        json!({"tool":"project_info","arguments":{}})
    );
    assert_eq!(creator.call("project_info", json!({}), true), before);
    drop(lock);
    drop(creator);
    assert!(root.join("patina.project.json").is_file());
    assert!(root.join("scenes/main.scene.json").is_file());
    let mut opened = on_folder(root, true, false, None);
    assert!(tool_names(&mut opened).contains(&"scene_save".into()));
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
    let mut reader = on_folder(root, false, false, None);
    let status = upgrade(&mut reader, json!({"operation":"status"}), true);
    assert_eq!(status["status"], "ready");
    assert!(status.get("scene").is_none());
    let mut c = on_folder(root, true, false, None);
    assert_eq!(tool_names(&mut c), ["project_upgrade", "docs_search"]);
    let plan = upgrade(&mut c, json!({"operation": "dry_run"}), true)["plan"]["plan_id"].clone();
    let applied = upgrade(&mut c, json!({"operation": "apply", "plan_id": plan}), true);
    assert_eq!(applied["workspace"], "upgrade");
    assert_eq!(
        applied["scene_error"]["message"],
        "Project manifest has no default_scene. Supply --scene."
    );
    let status = upgrade(&mut reader, json!({"operation":"status"}), true);
    assert_eq!(status["status"], "current");
    assert!(status.get("scene").is_none());
    assert_eq!(tool_names(&mut reader), ["project_upgrade", "docs_search"]);
    newer_manifest_keeps_the_reader_in_recovery(root, &mut reader);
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

/// The constructed map whose guide script path uses `\` (`testdata/upgrade/constructed/
/// backslash-asset-path`), laid over Preview 1's Meadowbrook.
fn preview_with_backslash_path() -> tempfile::TempDir {
    let project = preview_meadowbrook();
    fs::copy(
        fixture("../constructed/backslash-asset-path/scenes/meadowbrook.scene.json"),
        project.path().join("scenes/meadowbrook.scene.json"),
    )
    .unwrap();
    project
}

/// A map whose own asset path uses `\`: the upgrade brings it to the current version and points at the
/// fix; MCP discovers the fix on the problem, dry-runs it, applies it as one audited undo step,
/// refuses it read-only and when nothing is left, and undoes it; Studio's command does the same
/// and saves the same map.
#[test]
fn a_backslash_asset_path_is_fixed_by_one_shared_command_in_mcp_and_studio() {
    let project = preview_with_backslash_path();
    let root = project.path();
    let map = root.join("scenes/meadowbrook.scene.json");
    let original = fs::read(&map).unwrap();
    let mut c = on_folder(root, true, false, None);

    // The upgrade adds the manifest, preserves the path and says how to fix it.
    let dry = upgrade(&mut c, json!({"operation": "dry_run"}), true);
    let file = dry["plan"]["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["path"] == "scenes/meadowbrook.scene.json")
        .unwrap()
        .clone();
    assert_eq!(
        (file["status"].as_str(), file["found"].as_u64()),
        (Some("upgrade"), Some(1))
    );
    let warning = file["warnings"][0].as_str().unwrap();
    assert!(
        warning.starts_with("1 asset path(s) use `\\` between folders")
            && warning.contains("\"Use / in asset paths\"")
            && warning.contains("asset_paths.use_slash"),
        "{warning}"
    );
    assert!(dry["report_text"].as_str().unwrap().contains(warning));
    let plan = dry["plan"]["plan_id"].clone();
    upgrade(&mut c, json!({"operation": "apply", "plan_id": plan}), true);
    tools_changed(&mut c);
    let upgraded = fs::read(&map).unwrap();
    let mut expected: Value = serde_json::from_slice(&original).unwrap();
    expected["schema_version"] = json!(engine_scene::SCENE_SCHEMA_VERSION);
    assert_eq!(
        serde_json::from_slice::<Value>(&upgraded).unwrap(),
        expected
    );
    let reviewed = upgrade(&mut c, json!({"operation":"dry_run"}), true);
    let current = reviewed["plan"]["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["path"] == "scenes/meadowbrook.scene.json")
        .unwrap();
    assert_eq!(current["warnings"][0], warning);
    let after = upgrade(&mut c, json!({"operation": "status"}), true);
    assert_eq!(after["status"], "current");

    // Discover: the problem names the path and carries the call that fixes it.
    let coded = |c: &mut Client| -> Vec<Value> {
        c.call("scene_validate", json!({}), true)["problems"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["code"] == "scene.asset_path_backslash")
            .cloned()
            .collect()
    };
    let problems = coded(&mut c);
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert_eq!(problems[0]["asset_ref"], "behaviors\\guide.pscript");
    assert_eq!(
        problems[0]["fix"],
        json!({"tool": "transaction_apply", "label": "Use / in asset paths",
            "edits": [{"op": "asset_paths.use_slash"}]})
    );
    let entity = problems[0]["entity"].clone();
    let hits = c.call("docs_search", json!({"query": "use_slash"}), true)["matches"].clone();
    assert!(
        hits.as_array()
            .unwrap()
            .iter()
            .any(|h| h["tool"] == "transaction_apply"),
        "{hits}"
    );
    let fix = |revision: &str, dry_run: bool| {
        json!({"expected_revision": revision, "label": "Use / in asset paths",
            "dry_run": dry_run, "edits": [{"op": "asset_paths.use_slash"}]})
    };

    // Read-only: a dry run is allowed, applying is not.
    let mut reader = on_folder(root, false, false, None);
    let preview = reader.call("transaction_apply", fix("0", true), true);
    assert_eq!(
        preview["changes"][0]["before"],
        json!({"fixes": [{"entity": entity, "component": "patina.behavior", "field": "asset",
            "from": "behaviors\\guide.pscript", "to": "behaviors/guide.pscript"}], "left": []})
    );
    let denied = reader.call("transaction_apply", fix("0", false), false);
    assert_eq!(denied["code"], "permission_denied");
    drop(reader);

    // Dry run, then write: one audited undo step that clears the problem.
    assert_eq!(c.call("transaction_apply", fix("0", true), true), preview);
    let applied = c.call("transaction_apply", fix("0", false), true);
    assert_eq!(
        (applied["applied"].as_u64(), applied["revision"].as_str()),
        (Some(1), Some("1"))
    );
    assert!(coded(&mut c).is_empty());
    let refused = c.call("transaction_apply", fix("1", false), false);
    assert_eq!(refused["code"], "nothing_to_change");
    let history = c.call("history_list", json!({}), true);
    assert_eq!(history["undo_count"], 1);
    let audit = history["actions"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()
        .clone();
    assert_eq!(
        (audit["tool"].as_str(), audit["label"].as_str()),
        (Some("transaction_apply"), Some("Use / in asset paths"))
    );
    assert!(audit["actor"].as_str().unwrap().starts_with("stdio"));

    // Undo restores the path and the problem; redo fixes it again; saving writes `/`.
    c.call("undo", json!({"expected_revision": "1"}), true);
    assert_eq!(coded(&mut c).len(), 1);
    c.call("redo", json!({"expected_revision": "2"}), true);
    assert!(coded(&mut c).is_empty());
    c.call("scene_save", json!({"expected_revision": "3"}), true);
    drop(c);
    let saved_by_mcp = fs::read_to_string(&map).unwrap();
    assert!(saved_by_mcp.contains("\"asset\": \"behaviors/guide.pscript\""));
    assert!(!saved_by_mcp.contains("guide.pscript\\"));
    assert!(
        saved_by_mcp.contains(&format!(
            "\"schema_version\": {}",
            engine_scene::SCENE_SCHEMA_VERSION
        )),
        "the map keeps its version"
    );

    // Studio: the same problem, the same command, one undo step, the same saved map.
    fs::write(&map, &upgraded).unwrap();
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    let studio_coded = |s: &engine_editor::StudioState| {
        s.problems
            .iter()
            .filter(|p| p.code == Some(engine_scene::preview::ASSET_PATH_BACKSLASH))
            .count()
    };
    assert_eq!(studio_coded(&studio), 1);
    assert!(studio.can_use_slash_in_asset_paths());
    assert_eq!(studio.use_slash_in_asset_paths(), Ok(1));
    assert_eq!(studio_coded(&studio), 0);
    assert_eq!(studio.undo.history_labels(), ["Use / in asset paths"]);
    assert!(
        studio
            .use_slash_in_asset_paths()
            .unwrap_err()
            .contains("nothing to change")
    );
    studio.undo().unwrap();
    assert_eq!(studio_coded(&studio), 1);
    studio.redo().unwrap();
    studio.save_scene().unwrap();
    assert_eq!(fs::read_to_string(&map).unwrap(), saved_by_mcp);
}

/// Studio does not apply or restore an upgrade while an agent's writable MCP session is
/// attached to the project (it holds the project's writer lock): the upgrade would rewrite the
/// map that session holds, unsaved edits and all. Nothing is written, Studio says why and what
/// to do, and once the session closes the upgrade applies (and restores, likewise). A read-only
/// session does not block it.
#[test]
fn studio_does_not_upgrade_while_an_agent_can_write_the_project() {
    let project = preview_meadowbrook();
    let root = project.path();
    let reader = on_folder(root, false, false, None);
    let writer = on_folder(root, true, false, None);
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    let plan = studio.project_upgrade_offer().unwrap().plan.plan_id.clone();
    let refused = studio.apply_project_upgrade(&plan).unwrap_err();
    assert!(
        refused.contains("an agent's MCP session can write this project"),
        "{refused}"
    );
    assert!(
        !root.join("patina.project.json").exists(),
        "nothing written"
    );
    assert!(
        !root.join(".patina-upgrade").exists(),
        "no record or backup"
    );

    drop(writer);
    studio.apply_project_upgrade(&plan).unwrap();
    assert!(root.join("patina.project.json").exists());
    drop(reader);
    let history = studio.project_upgrade_history().unwrap();
    let record = history[0].id;
    let again = on_folder(root, true, false, None);
    let refused = studio.restore_project_upgrade(record).unwrap_err();
    assert!(refused.contains("can write this project"), "{refused}");
    drop(again);
    studio.restore_project_upgrade(record).unwrap();
    assert!(!root.join("patina.project.json").exists(), "restored");
}

/// An upgrade does not rewrite files under a Studio window's unsaved work (ADR-0014 Phase 0):
/// while Studio holds edits it has not saved, an agent's upgrade and another Studio window's
/// are refused with nothing written. Once the edits are undone, the window lets the lock go and
/// the agent's upgrade applies. A window that has just gone clean upgrades without waiting a
/// frame for its own lock to go.
#[test]
fn an_upgrade_waits_for_studio_s_unsaved_work() {
    let project = preview_meadowbrook();
    let root = project.path();
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    let plan = studio.project_upgrade_offer().unwrap().plan.plan_id.clone();
    studio.active_layer = "Ground".into();
    studio.selected_tile_id = 5;
    studio
        .paint_tile_at(glam::IVec2::new(900, 900), None)
        .unwrap();
    assert!(studio.has_any_unsaved_changes());
    studio.sync_unsaved_lock();
    let untouched = |why: &str| {
        assert!(
            !root.join("patina.project.json").exists(),
            "{why}: nothing written"
        );
        assert!(
            !root.join(".patina-upgrade").exists(),
            "{why}: no record or backup"
        );
    };

    let mut other = engine_editor::StudioState::new_with_sample();
    other.open_project_directory(root).unwrap();
    let refused = other.apply_project_upgrade(&plan).unwrap_err();
    assert!(
        refused.contains("Patina Studio has unsaved work"),
        "{refused}"
    );
    untouched("another Studio window");
    drop(other);

    let mut c = on_folder(root, true, false, None);
    let refused = upgrade(
        &mut c,
        json!({"operation": "apply", "plan_id": plan}),
        false,
    );
    assert_eq!(refused["code"], "studio_unsaved_changes", "{refused}");
    untouched("an agent");

    // Undone to as opened, the window lets the lock go and the agent's upgrade runs.
    studio.undo().unwrap();
    assert!(!studio.has_any_unsaved_changes());
    studio.sync_unsaved_lock();
    let applied = upgrade(&mut c, json!({"operation": "apply", "plan_id": plan}), true);
    assert!(root.join("patina.project.json").exists());
    drop(c);

    // The window edits and undoes again, with no frame between, and restores the upgrade
    // itself: its own lock, still held, does not refuse it.
    studio
        .paint_tile_at(glam::IVec2::new(901, 900), None)
        .unwrap();
    studio.sync_unsaved_lock();
    studio.undo().unwrap();
    let record = applied["record"].as_str().unwrap().parse().unwrap();
    studio.restore_project_upgrade(record).unwrap();
    assert!(!root.join("patina.project.json").exists(), "restored");
}

/// Applying and restoring an upgrade are both destructive (ADR-0014 (e); restoring writes the
/// backed-up originals over the project's files). The dry run says what applying would be, both
/// results report their tier, and the session's audit names both with their tier: the audit is
/// carried across the reopen each one makes, rather than lost with the session it replaced.
#[test]
fn applying_and_restoring_an_upgrade_are_destructive_and_audited() {
    let project = preview_meadowbrook();
    let mut c = on_folder(project.path(), true, false, None);
    let dry = upgrade(&mut c, json!({"operation": "dry_run"}), true);
    assert_eq!(dry["tier"], "destructive");
    let plan = dry["plan"]["plan_id"].clone();
    let applied = upgrade(&mut c, json!({"operation": "apply", "plan_id": plan}), true);
    tools_changed(&mut c);
    assert_eq!(applied["tier"], "destructive");
    let record = applied["record"].clone();
    let restored = upgrade(
        &mut c,
        json!({"operation": "restore", "record": record}),
        true,
    );
    assert_eq!(restored["tier"], "destructive", "{restored}");
    let audit: Vec<(Value, Value, Value)> = c.call("history_list", json!({}), true)["actions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| (a["tool"].clone(), a["label"].clone(), a["tier"].clone()))
        .collect();
    assert_eq!(
        audit,
        [
            (
                json!("project_upgrade"),
                json!("Apply upgrade 1"),
                json!("destructive")
            ),
            (
                json!("project_upgrade"),
                json!("Restore upgrade 1"),
                json!("destructive")
            )
        ]
    );
}
