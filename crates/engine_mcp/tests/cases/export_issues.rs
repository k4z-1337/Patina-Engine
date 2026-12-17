//! A writable agent gets the same actionable issue when planning and publishing.
use super::file_caps::{INK, NOISE, edit_json, fixture, put, sparse};
use super::meadowbrook::{meadowbrook_copy, open, stub_web_player};
use super::preflight_files::SHADER;
use super::rename_prefab_references::{GUIDE, MAIN};
use super::rename_references::{differ, tree};
use super::{Client, command};
use engine_script::scene_play::MAX_SCRIPT_BYTES;
use serde_json::{Value, json};
use std::{fs, path::Path};

fn web(client: &mut Client, dry_run: bool, success: bool) -> Value {
    client.call(
        "scene_export",
        json!({"expected_revision":"0", "target":"web", "dry_run":dry_run}),
        success,
    )
}

pub(super) fn check_issue(issue: &Value, code: &str) {
    assert_eq!(issue["code"], code, "{issue}");
    for key in ["path", "message", "hint", "expected", "got"] {
        assert!(
            issue[key].as_str().is_some_and(|s| !s.trim().is_empty()),
            "{key}: {issue}"
        );
    }
    for key in ["entity", "component", "asset"] {
        let value = issue
            .get(key)
            .unwrap_or_else(|| panic!("missing {key}: {issue}"));
        assert!(value.is_null() || value.is_string(), "{key}: {issue}");
    }
    if let Some(id) = issue["entity"].as_str() {
        assert_eq!(id.parse::<u64>().unwrap().to_string(), id);
        assert_eq!(issue["path"], format!("scene/entities/{id}"), "{issue}");
    }
}

pub(super) fn refusal(root: &Path, client: &mut Client, code: &str) -> Value {
    let plan = web(client, true, false);
    assert!(!root.join("exports").exists(), "{plan}");
    let actual = web(client, false, false);
    assert!(!root.join("exports").exists(), "{actual}");
    check_issue(&plan, code);
    assert_eq!(actual, plan);
    plan
}

#[test]
fn script_issues_distinguish_missing_large_non_text_and_bad_source() {
    let project = meadowbrook_copy();
    let root = project.path();
    let path = root.join(GUIDE);
    let source = fs::read(&path).unwrap();
    let mut client = open(root, true);
    fs::remove_file(&path).unwrap();
    let mut check = |code| {
        let issue = refusal(root, &mut client, code);
        assert_eq!(issue["entity"], "2", "{issue}");
        assert_eq!(issue["component"], "patina.behavior", "{issue}");
        assert_eq!(issue["asset"], GUIDE, "{issue}");
    };
    check("export_asset_missing");
    sparse(root, GUIDE, MAX_SCRIPT_BYTES + 1);
    check("export_asset_too_large");
    fs::write(&path, [0xff]).unwrap();
    check("export_script_encoding");
    fs::write(&path, "object Broken\n  on oops(\nend\n").unwrap();
    check("export_script_compile");

    fs::write(&path, source).unwrap();
    let before = tree(root);
    let plan = web(&mut client, true, true);
    assert_eq!(plan["ready"], true, "{plan}");
    assert!(!root.join("exports").exists());
    assert!(differ(&before, &tree(root)).is_empty());
    let receipt = web(&mut client, false, true);
    let dir = root.join(receipt["directory"].as_str().unwrap());
    assert!(dir.join("assets/scene.json").is_file());
}

#[test]
fn invalid_script_path_is_distinct_from_a_missing_file() {
    let project = meadowbrook_copy();
    let root = project.path();
    let bad = "../outside.pscript";
    put(root, "2", "patina.behavior", json!({"asset":bad}));
    let mut client = open(root, true);
    let issue = refusal(root, &mut client, "export_asset_bad_path");
    assert_eq!(issue["entity"], "2");
    assert_eq!(issue["component"], "patina.behavior");
    assert_eq!(issue["asset"], bad);
}

#[cfg(unix)]
#[test]
fn an_unreadable_script_is_present_but_cannot_be_opened() {
    use super::unreadable_files::{lock, unlock};
    let project = meadowbrook_copy();
    let root = project.path();
    let mut client = open(root, true);
    lock(root, GUIDE);
    let issue = refusal(root, &mut client, "export_asset_unreadable");
    unlock(root, GUIDE);
    assert_eq!(issue["entity"], "2");
    assert_eq!(issue["asset"], GUIDE);
}

#[cfg(unix)]
#[test]
fn symlinked_script_is_a_bad_path_even_if_its_target_is_readable() {
    let project = meadowbrook_copy();
    let root = project.path();
    let mut client = open(root, true);
    let guide = root.join(GUIDE);
    fs::rename(&guide, guide.with_file_name("original.pscript")).unwrap();
    std::os::unix::fs::symlink("original.pscript", &guide).unwrap();
    let issue = refusal(root, &mut client, "export_asset_bad_path");
    assert_eq!(issue["asset"], GUIDE);
    assert_eq!(issue["entity"], "2");
}

#[test]
fn missing_prefab_names_the_instance() {
    let project = meadowbrook_copy();
    let root = project.path();
    edit_json(root, MAIN, |map| {
        map["entities"]["2"]["prefab"] = json!("prop.absent")
    });
    let mut client = open(root, true);
    let issue = refusal(root, &mut client, "export_prefab_resolution");
    assert_eq!(issue["entity"], "2");
    assert_eq!(issue["got"], "prop.absent");
}

#[test]
fn invalid_starter_grid_is_refused_before_writing() {
    let project = meadowbrook_copy();
    let root = project.path();
    edit_json(root, MAIN, |map| map["tile_size"] = json!(24));
    let mut client = open(root, true);
    let issue = refusal(root, &mut client, "export_starter_tiles");
    assert!(issue["message"].as_str().unwrap().contains("24 px"));
}

#[test]
fn invalid_material_points_to_its_binding() {
    let (_project, root) = fixture();
    edit_json(&root, INK, |def| def["stage"] = json!("post_sparkle"));
    let mut client = open(&root, true);
    let issue = refusal(&root, &mut client, "export_material_invalid");
    assert_eq!(issue["entity"], "3");
    assert_eq!(issue["component"], "engine.material2d");
    assert_eq!(issue["asset"], INK);
}

#[test]
fn late_material_reads_keep_the_owner_and_identify_the_missing_dependency() {
    let (_project, root) = fixture();
    let mut client = open(&root, true);
    for file in [SHADER, NOISE] {
        let path = root.join(file);
        let bytes = fs::read(&path).unwrap();
        fs::remove_file(&path).unwrap();
        let before = tree(&root);
        let issue = web(&mut client, true, false);
        assert!(differ(&before, &tree(&root)).is_empty());
        check_issue(&issue, "export_asset_missing");
        assert_eq!(issue["entity"], "3");
        assert_eq!(issue["component"], "engine.material2d");
        assert_eq!(issue["asset"], file);
        // Publishing may have started staging files when the final copy fails.
        assert_eq!(web(&mut client, false, false), issue);
        let exports = root.join("exports");
        assert!(!exports.exists() || fs::read_dir(exports).unwrap().next().is_none());
        fs::write(path, bytes).unwrap();
    }
    let docs = client.call("docs_search", json!({"query":"export_asset_missing"}), true);
    assert!(
        docs["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|hit| hit["tool"] == "scene_export"),
        "{docs}"
    );
}

#[test]
fn empty_scene_has_no_entity_component_or_asset_to_repair() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    engine_scene::SceneDocument::new_template("Empty", 16)
        .save_to_path(&root.join("map.scene.json"))
        .unwrap();
    let mut client = Client::new(root, true);
    let issue = refusal(root, &mut client, "export_nothing_to_draw");
    assert_eq!(
        issue["repair"],
        json!({"tool":"scene_summary","arguments":{}})
    );
    assert_eq!(issue["mutated"], false);
    for key in ["entity", "component", "asset"] {
        assert!(issue[key].is_null(), "{issue}");
    }
    assert_eq!(
        client.call("scene_export_web", json!({"expected_revision":"0"}), false),
        issue
    );
    assert!(!root.join("exports").exists());
}

#[test]
fn invalid_sprite_and_missing_clip_keep_the_full_decimal_entity() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    let mut scene = super::initial();
    let record = scene.entities.values_mut().next().unwrap();
    let id = record.id.0.to_string();
    let name = "engine.sprite_source";
    let source = "bell.ase";
    record.components.insert(
        name.into(),
        json!({"source":source,"sheet":"merged","clip":"absent"}),
    );
    scene.save_to_path(&root.join("map.scene.json")).unwrap();
    let mut client = Client::new(root, true);
    let mut check = |code| {
        let issue = refusal(root, &mut client, code);
        assert_eq!(issue["entity"], id);
        assert_eq!(issue["component"], name);
        assert_eq!(issue["asset"], source);
    };
    fs::write(root.join(source), b"not an Aseprite file").unwrap();
    check("export_sprite_invalid");
    fs::write(
        root.join(source),
        include_bytes!("../../../engine_aseprite/tests/fixtures/current/indexed-opacity.ase"),
    )
    .unwrap();
    check("export_clip_missing");
}

#[test]
fn invalid_tileset_and_reserved_starter_path_are_distinct() {
    let project = meadowbrook_copy();
    let root = project.path();
    let atlas = engine_scene::starter::STARTER_ATLAS_ASSET;
    edit_json(root, MAIN, |map| {
        map["tile_layers"][0]["tileset_rel_path"] = json!(format!("../{atlas}"));
    });
    let path = root.join(atlas);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, b"broken PNG").unwrap();
    let mut client = open(root, true);
    let issue = refusal(root, &mut client, "export_tileset_invalid");
    assert_eq!(issue["asset"], atlas);
    assert!(issue["entity"].is_null());
    fs::write(path, engine_scene::starter_art::atlas_png().unwrap()).unwrap();
    let issue = refusal(root, &mut client, "export_path_reserved");
    assert_eq!(issue["asset"], atlas);
}

#[test]
fn a_bad_sprite_path_is_an_asset_issue() {
    let project = meadowbrook_copy();
    let root = project.path();
    put(
        root,
        "2",
        "engine.sprite_source",
        json!({"source":"../bell.ase"}),
    );
    let mut client = open(root, true);
    let issue = refusal(root, &mut client, "export_asset_bad_path");
    assert_eq!(issue["asset"], "../bell.ase");
    assert_eq!(issue["component"], "engine.sprite_source");
}

#[test]
fn too_many_distinct_sources_reports_the_actual_file_count() {
    let project = meadowbrook_copy();
    let root = project.path();
    edit_json(root, MAIN, |map| {
        for id in 100..4197u32 {
            let path = format!("particle-{id}.png");
            fs::write(root.join(&path), b"x").unwrap();
            map["entities"][id.to_string()] = json!({
                "id":id,
                "components":{"engine.particle_emitter_2d":{"image":path}}
            });
        }
        map["next_entity_id"] = json!(4197);
    });
    let mut client = open(root, true);
    let issue = refusal(root, &mut client, "export_file_count");
    assert_eq!(issue["path"], "assets");
    assert_eq!(issue["got"], "4097");
}

#[test]
fn escaped_scene_payload_exceeds_the_player_limit() {
    let project = meadowbrook_copy();
    let root = project.path();
    edit_json(root, MAIN, |map| map["name"] = json!("\t".repeat(4 << 20)));
    let mut client = open(root, true);
    let issue = refusal(root, &mut client, "export_scene_too_large");
    assert_eq!(issue["expected"], "at most 8388608 bytes");
}

#[test]
fn oversized_player_stops_planning_without_copying_the_player() {
    let project = meadowbrook_copy();
    let root = project.path();
    let player = tempfile::tempdir().unwrap();
    stub_web_player(player.path());
    sparse(player.path(), "authored_scene_bg.wasm", 768 << 20);
    let mut cmd = command(root, MAIN, true);
    cmd.env("PATINA_WEB_PLAYER", player.path());
    let mut client = Client::launch(cmd);
    let issue = web(&mut client, true, false);
    check_issue(&issue, "export_too_large");
    assert_eq!(issue["path"], "exports");
    assert!(!root.join("exports").exists());
}

#[test]
fn web_player_issues_distinguish_incomplete_mismatched_and_corrupt_builds() {
    let project = meadowbrook_copy();
    let root = project.path();
    let player = tempfile::tempdir().unwrap();
    let template = player.path();
    stub_web_player(template);
    let mut cmd = command(root, MAIN, true);
    cmd.env("PATINA_WEB_PLAYER", template);
    let mut client = Client::launch(cmd);
    let mut check = |code, ready| {
        let before = tree(root);
        let plan = web(&mut client, true, true);
        assert_eq!(plan["ready"], ready, "{plan}");
        assert_eq!(plan["warnings"].as_array().unwrap().is_empty(), ready);
        assert!(differ(&before, &tree(root)).is_empty());
        let issue = web(&mut client, false, false);
        check_issue(&issue, code);
        assert!(issue["entity"].is_null());
        assert!(issue["component"].is_null());
        let exports = root.join("exports");
        assert!(!exports.exists() || fs::read_dir(exports).unwrap().next().is_none());
    };
    fs::remove_file(template.join("index.html")).unwrap();
    check("export_player_unreadable", false);
    stub_web_player(template);
    let other = template.join("authored_scene_dynamics_bg.wasm");
    fs::copy(template.join("authored_scene_bg.wasm"), &other).unwrap();
    check("export_player_mismatch", false);
    fs::remove_file(other).unwrap();
    // Preflight measures the files. Publishing also checks the module signature.
    fs::write(template.join("authored_scene_bg.wasm"), b"invalid wasm").unwrap();
    check("export_player_invalid", true);
}

#[test]
fn missing_native_player_keeps_the_preflight_warning_and_refuses_publication() {
    let Some(target) = engine_sprite::project::export::ExportTarget::host_desktop() else {
        return;
    };
    let project = meadowbrook_copy();
    let root = project.path();
    let mut cmd = command(root, MAIN, true);
    cmd.env("PATINA_NATIVE_PLAYER", root.join("missing-player"));
    let mut client = Client::launch(cmd);
    let args = |dry| json!({"expected_revision":"0","target":target.as_str(),"dry_run":dry});
    let plan = client.call("scene_export", args(true), true);
    assert_eq!(plan["ready"], false, "{plan}");
    assert!(!plan["warnings"].as_array().unwrap().is_empty());
    assert!(!root.join("exports").exists());
    let issue = client.call("scene_export", args(false), false);
    check_issue(&issue, "player_unavailable");
    assert_eq!(issue["path"], "player");
    assert!(!root.join("exports").exists());
}

#[test]
fn publishing_protects_non_directory_destinations_and_locally_modified_files() {
    let project = meadowbrook_copy();
    let root = project.path();
    let mut client = open(root, true);
    let exports = root.join("exports");
    fs::write(&exports, b"keep this file").unwrap();
    let check = |client: &mut Client, code: &str| {
        // Preflight inspects the project and player without touching the destination.
        let before = tree(root);
        let plan = web(client, true, true);
        assert_eq!(plan["ready"], true, "{plan}");
        assert!(differ(&before, &tree(root)).is_empty());
        let issue = web(client, false, false);
        check_issue(&issue, code);
        assert!(issue["entity"].is_null());
        assert!(issue["component"].is_null());
    };
    check(&mut client, "export_destination");
    assert_eq!(fs::read(&exports).unwrap(), b"keep this file");

    fs::remove_file(exports).unwrap();
    let receipt = web(&mut client, false, true);
    let entry = root.join(receipt["entry"].as_str().unwrap());
    assert!(entry.is_file());
    fs::write(&entry, b"custom page").unwrap();
    let before = tree(root);
    check(&mut client, "export_previous_modified");
    assert!(differ(&before, &tree(root)).is_empty());
}

#[cfg(target_os = "linux")]
#[test]
fn staged_write_failure_never_publishes_an_incomplete_game() {
    // The Linux executable takes the game's slug. A game called Assets therefore
    // occupies the very path where the writer next needs to create a directory.
    let project = meadowbrook_copy();
    let root = project.path();
    edit_json(root, "patina.project.json", |project| {
        project["name"] = json!("Assets")
    });
    let mut client = open(root, true);
    let run = |c: &mut Client, dry| {
        c.call(
            "scene_export",
            json!({"target":"linux","expected_revision":"0","dry_run":dry}),
            dry,
        )
    };
    assert_eq!(run(&mut client, true)["slug"], "assets");
    assert!(!root.join("exports").exists());
    let issue = run(&mut client, false);
    check_issue(&issue, "export_write_failed");
    assert!(
        issue["path"]
            .as_str()
            .unwrap()
            .starts_with("exports/assets/")
    );
    assert!(fs::read_dir(root.join("exports")).unwrap().next().is_none());
}
