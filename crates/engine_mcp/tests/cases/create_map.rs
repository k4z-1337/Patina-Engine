//! Map creation saves a new file. Only an explicit Open changes the shared document.
use super::{Client, StudioState, meadowbrook, rename_references::tree};
use engine_scene::{SceneDocument, SceneSdkError};
use serde_json::{Value, json};
use std::{fs, path::Path};

const MAIN: &str = "scenes/meadowbrook.scene.json";
const BLANK: &str = "scenes/north_bank.scene.json";
const SAMPLE: &str = "scenes/meadowbrook_sample.scene.json";
const IMPORTED: &str = "scenes/canal_reach.scene.json";
const SOURCE: &str = "levels.ldtk";
const LDTK: &str = r#"{"levels":[{"identifier":"First"},{"identifier":"Canal_Reach",
    "worldX":32,"layerInstances":[{"__identifier":"Ground","__type":"Tiles",
    "__gridSize":16,"gridTiles":[{"px":[16,0],"t":3}]}]}]}"#;

fn project() -> tempfile::TempDir {
    let dir = meadowbrook::meadowbrook_copy();
    fs::write(dir.path().join(SOURCE), LDTK).unwrap();
    fs::write(
        dir.path().join("behaviors/guide.pscript"),
        engine_script::TALKING_CHARACTER_TEMPLATE,
    )
    .unwrap();
    dir
}

fn cases() -> [(&'static str, Value); 3] {
    [
        (
            BLANK,
            json!({"op":"new_scene","new_name":"North Bank","tile_size":32}),
        ),
        (
            SAMPLE,
            json!({"op":"sample","template":"meadowbrook_sample"}),
        ),
        (
            IMPORTED,
            json!({"op":"import_ldtk","path":SOURCE,"level":"Canal_Reach"}),
        ),
    ]
}

fn edit(c: &mut Client, mut args: Value, dry: bool, ok: bool) -> Value {
    args["expected_revision"] = c.call("history_list", json!({}), true)["revision"].clone();
    args["dry_run"] = json!(dry);
    c.call("project_file_edit", args, ok)
}

fn files(c: &mut Client) -> Value {
    c.call("project_files", json!({}), true)
}

fn create(c: &mut Client, root: &Path, op: Value, target: &str) {
    let before = tree(root);
    let listing = files(c);
    let history = c.call("history_list", json!({}), true);
    for dry in [true, false] {
        let result = edit(c, op.clone(), dry, true);
        assert_eq!(result["path"], target);
        if op["template"] == "trial_courtyard" {
            let steward = "behaviors/steward_trial.pscript";
            let ledger = "behaviors/milestone_ledger.pscript";
            assert_eq!(result["scripts"], json!([steward, ledger]));
            assert_eq!(result["created_scripts"], json!([steward]));
            assert_eq!(result["reused_scripts"], json!([ledger]));
        }
        assert_eq!(result["scene"], MAIN);
        assert_eq!(result["dry_run"], dry);
        assert_eq!(result["tier"], "write");
        assert_eq!(c.call("session_info", json!({}), true)["scene"], MAIN);
        let after = c.call("history_list", json!({}), true);
        if dry {
            assert_eq!(after, history);
            assert_eq!(files(c), listing);
            assert_eq!(tree(root), before);
        } else {
            for key in ["revision", "entries", "redo_entries"] {
                assert_eq!(after[key], history[key]);
            }
            let audit = after["actions"].as_array().unwrap().last().unwrap();
            assert_eq!(audit["actor"], after["you"]);
            assert_eq!(audit["tool"], "project_file_edit");
            assert_eq!(audit["tier"], "write");
            assert_eq!(
                audit["command"],
                format!("file.{}", op["op"].as_str().unwrap())
            );
            assert_eq!(audit["path"], target);
        }
    }
    assert!(root.join(target).is_file());
    assert_eq!(fs::read(root.join(MAIN)).unwrap(), before[MAIN]);
    let saved = files(c);
    assert!(!saved["undo"].is_null());
    assert!(
        saved["entries"].as_array().unwrap().iter().any(|row| {
            row["path"] == target && row["kind"] == "map" && row["missing"] == false
        })
    );
}

#[test]
fn created_maps_match_studio_and_undo_cannot_remove_active_or_retained_maps() {
    for (target, op) in cases() {
        let dir = project();
        let root = dir.path();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(root).unwrap();
        match target {
            BLANK => studio.new_blank_scene("North Bank", 32),
            SAMPLE => studio.open_sample_scene(),
            IMPORTED => studio
                .import_ldtk_from(&root.join(SOURCE), Some("Canal_Reach"))
                .unwrap(),
            _ => unreachable!(),
        }
        assert!(studio.scene_path.ends_with(target));
        let mut c = meadowbrook::open(root, true);
        create(&mut c, root, op, target);
        assert_eq!(
            SceneDocument::load_from_path(&root.join(target)).unwrap(),
            studio.doc
        );
        for path in [target, MAIN] {
            let opened = edit(&mut c, json!({"op":"open","path":path}), false, true);
            assert_eq!(opened["scene"], path);
            assert_eq!(opened["changed"], true);
            assert_eq!(opened["dirty"], false);
            let disk = tree(root);
            let listing = files(&mut c);
            assert!(!listing["undo"].is_null());
            for dry in [true, false] {
                let error = edit(&mut c, json!({"op":"undo"}), dry, false);
                if path == MAIN {
                    assert_eq!(error["code"], "document_busy");
                }
                assert_eq!(files(&mut c), listing);
                assert_eq!(tree(root), disk);
            }
        }
    }
}

fn occupied(c: &mut Client, root: &Path, op: &Value) {
    let disk = tree(root);
    let listing = files(c);
    for dry in [true, false] {
        let error = edit(c, op.clone(), dry, false);
        assert_eq!(error["code"], "scene_target_exists", "{error}");
        if op["op"] == "sample" {
            for field in ["hint", "message"] {
                assert!(
                    !error[field].as_str().unwrap().contains("another name"),
                    "{error}"
                );
            }
        }
        assert_eq!(tree(root), disk);
        assert_eq!(files(c), listing);
    }
}

fn refusal_at(root: &Path, op: Value, code: &str, path: &str, expected: Option<&str>) {
    let mut c = meadowbrook::open(root, true);
    let disk = tree(root);
    let listing = files(&mut c);
    let history = c.call("history_list", json!({}), true);
    for dry in [true, false] {
        let error = edit(&mut c, op.clone(), dry, false);
        assert_eq!(error["code"], code, "{error}");
        assert_eq!(error["path"], path, "{error}");
        for key in ["expected", "actual", "hint"] {
            assert!(
                error[key].as_str().is_some_and(|s| !s.trim().is_empty()),
                "{key} missing in {error}"
            );
        }
        if let Some(value) = expected {
            assert_eq!(error["expected"], value, "{error}");
        }
        assert_eq!(tree(root), disk);
        assert_eq!(files(&mut c), listing);
        assert_eq!(c.call("history_list", json!({}), true), history);
        assert_eq!(c.call("session_info", json!({}), true)["scene"], MAIN);
    }
}

#[test]
fn companion_script_conflict_identifies_the_existing_ledger() {
    let dir = project();
    let ledger = "behaviors/milestone_ledger.pscript";
    fs::write(
        dir.path().join(ledger),
        engine_script::EMPTY_SCRIPT_TEMPLATE,
    )
    .unwrap();
    refusal_at(
        dir.path(),
        json!({"op":"sample","template":"trial_courtyard"}),
        "companion_script_conflict",
        ledger,
        None,
    );
}

#[test]
fn recovery_present_identifies_the_companion_recovery_copy() {
    let dir = project();
    let recovery = "behaviors/milestone_ledger.pscript.autosave.json";
    let draft = json!({"asset":"behaviors/milestone_ledger.pscript","source":engine_script::EMPTY_SCRIPT_TEMPLATE});
    fs::write(dir.path().join(recovery), draft.to_string()).unwrap();
    refusal_at(
        dir.path(),
        json!({"op":"sample","template":"trial_courtyard"}),
        "recovery_present",
        recovery,
        None,
    );
}

#[test]
fn wrong_ldtk_extension_reports_the_required_suffix() {
    let dir = project();
    let source = "levels.json";
    fs::write(dir.path().join(source), LDTK).unwrap();
    refusal_at(
        dir.path(),
        json!({"op":"import_ldtk","path":source}),
        "invalid_arguments",
        source,
        Some(".ldtk"),
    );
}

#[test]
fn ldtk_source_and_level_errors_are_distinct_from_destination_errors() {
    let dir = project();
    refusal_at(
        dir.path(),
        json!({"op":"import_ldtk","path":SOURCE,"level":"NotInTheFile"}),
        "invalid_arguments",
        SOURCE,
        None,
    );
    refusal_at(
        dir.path(),
        json!({"op":"import_ldtk","path":"../other.ldtk"}),
        "path_outside_project",
        "../other.ldtk",
        None,
    );
}

#[test]
fn ldtk_source_requires_a_real_parent_folder() {
    let dir = project();
    fs::write(dir.path().join("blocked"), "keep this file").unwrap();
    let source = "blocked/levels.ldtk";
    refusal_at(
        dir.path(),
        json!({"op":"import_ldtk","path":source}),
        "invalid_arguments",
        source,
        None,
    );
}

#[test]
fn file_folder_or_broken_link_at_any_target_refuses_creation() {
    let dir = project();
    let root = dir.path();
    let mut c = meadowbrook::open(root, true);
    for (target, op) in cases() {
        let path = root.join(target);
        fs::write(&path, b"keep this").unwrap();
        occupied(&mut c, root, &op);
        fs::remove_file(&path).unwrap();
        fs::create_dir(&path).unwrap();
        occupied(&mut c, root, &op);
        assert!(path.is_dir());
        fs::remove_dir(&path).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("missing", &path).unwrap();
            occupied(&mut c, root, &op);
            assert_eq!(fs::read_link(&path).unwrap(), Path::new("missing"));
            assert!(!path.exists());
        }
    }
}

#[test]
fn hostile_ldtk_coordinates_refuse_preview_and_commit_before_writing() {
    let dir = project();
    let root = dir.path();
    let mut data: Value = serde_json::from_str(LDTK).unwrap();
    data["levels"][1]["worldX"] = json!(i32::MAX);
    fs::write(root.join(SOURCE), data.to_string()).unwrap();
    let mut c = meadowbrook::open(root, true);
    let disk = tree(root);
    let listing = files(&mut c);
    for dry in [true, false] {
        let error = edit(
            &mut c,
            json!({"op":"import_ldtk","path":SOURCE,"level":"Canal_Reach"}),
            dry,
            false,
        );
        assert_eq!(error["code"], "ldtk_out_of_range", "{error}");
        assert_eq!(tree(root), disk);
        assert_eq!(files(&mut c), listing);
    }
}

/// An LDtk level field named like a creation-only scene property (`space`) is chosen at import
/// and no edit can change it afterwards, so a value the property does not allow is refused on
/// both doors before anything is written. An allowed value imports, the same on both doors.
#[test]
fn ldtk_level_fields_cannot_lock_in_a_creation_only_property_on_either_door() {
    let dir = project();
    let root = dir.path();
    let mut data: Value = serde_json::from_str(LDTK).unwrap();
    let space = |data: &mut Value, value: Value| {
        data["levels"][1]["fieldInstances"] =
            json!([{"__identifier":"space","__type":"String","__value":value}]);
        fs::write(root.join(SOURCE), data.to_string()).unwrap();
    };
    space(&mut data, json!("interior"));
    let op = json!({"op":"import_ldtk","path":SOURCE,"level":"Canal_Reach"});
    let mut c = meadowbrook::open(root, true);
    let disk = tree(root);
    let listing = files(&mut c);
    let history = c.call("history_list", json!({}), true);
    // A level is 2D tiles, so it cannot import as a 3D map either.
    space(&mut data, json!("3d"));
    let error = edit(&mut c, op.clone(), false, false);
    assert_eq!(error["code"], "ldtk_property_invalid", "{error}");
    assert_eq!(error["actual"], "3d", "{error}");
    space(&mut data, json!("interior"));
    for dry in [true, false] {
        let error = edit(&mut c, op.clone(), dry, false);
        assert_eq!(error["code"], "ldtk_property_invalid", "{error}");
        assert_eq!(error["path"], SOURCE, "{error}");
        assert_eq!(error["level"], "Canal_Reach", "{error}");
        assert_eq!(error["field"], "space", "{error}");
        assert_eq!(error["actual"], "interior", "{error}");
        assert_eq!(
            error["expected"],
            json!({"type":"string","enum":["2d"],"readOnly":true,"x-patina-creation-only":true}),
            "{error}"
        );
        assert!(
            error["hint"].as_str().unwrap().contains("Rename"),
            "{error}"
        );
        assert_eq!(tree(root), disk);
        assert_eq!(files(&mut c), listing);
        assert_eq!(c.call("history_list", json!({}), true), history);
    }
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    let (doc, disk) = (studio.doc.clone(), tree(root));
    let refused = studio
        .import_ldtk_from(&root.join(SOURCE), Some("Canal_Reach"))
        .unwrap_err();
    assert!(refused.to_string().contains("`space`"), "{refused}");
    assert!(
        matches!(&refused, SceneSdkError::LdtkPropertyInvalid(r)
            if r.level == "Canal_Reach" && r.field == "space" && r.got == "interior"),
        "{refused:?}"
    );
    assert_eq!(studio.doc, doc);
    assert_eq!(tree(root), disk);

    space(&mut data, json!("2d"));
    studio
        .import_ldtk_from(&root.join(SOURCE), Some("Canal_Reach"))
        .unwrap();
    assert_eq!(studio.doc.properties["space"], "2d");
    create(&mut c, root, op, IMPORTED);
    assert_eq!(
        SceneDocument::load_from_path(&root.join(IMPORTED)).unwrap(),
        studio.doc
    );
}

#[test]
fn read_only_clients_can_discover_and_preview_each_creator() {
    let dir = project();
    let root = dir.path();
    let mut c = meadowbrook::open(root, false);
    let tools = c.rpc("tools/list", json!({}));
    let schema = &tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "project_file_edit")
        .unwrap()["inputSchema"];
    let disk = tree(root);
    for (target, op) in cases() {
        assert!(schema.to_string().contains(op["op"].as_str().unwrap()));
        assert_eq!(edit(&mut c, op.clone(), true, true)["path"], target);
        assert_eq!(edit(&mut c, op, false, false)["code"], "permission_denied");
        assert_eq!(tree(root), disk);
    }
}

#[test]
fn undo_checks_the_created_bytes_and_preserves_the_record_after_refusal() {
    let dir = project();
    let root = dir.path();
    let mut c = meadowbrook::open(root, true);
    for (target, op) in cases() {
        let original = tree(root);
        create(&mut c, root, op, target);
        let path = root.join(target);
        let saved = fs::read(&path).unwrap();
        let listing = files(&mut c);
        fs::write(&path, b"external changes").unwrap();
        let changed = tree(root);
        for dry in [true, false] {
            let error = edit(&mut c, json!({"op":"undo"}), dry, false);
            assert_eq!(error["code"], "file_changed", "{error}");
            assert_eq!(error["path"], target);
        }
        assert_eq!(tree(root), changed);
        assert_eq!(files(&mut c), listing);
        fs::write(&path, saved).unwrap();
        let before = tree(root);
        edit(&mut c, json!({"op":"undo"}), true, true);
        assert_eq!(files(&mut c), listing);
        assert_eq!(tree(root), before);
        edit(&mut c, json!({"op":"undo"}), false, true);
        assert_eq!(tree(root), original);
        assert!(files(&mut c)["undo"].is_null());
    }
}

#[test]
fn every_other_creator_template_matches_studio_and_undo_restores_the_project() {
    type Open = fn(&mut StudioState);
    let templates: [(&str, Open); 6] = [
        ("approach_road", StudioState::open_approach_template_scene),
        ("supply_waystation", StudioState::open_supply_template_scene),
        ("roster_gate", StudioState::open_roster_template_scene),
        ("reconnect_digest", StudioState::open_digest_template_scene),
        (
            "errand_notice_board",
            StudioState::open_errand_notice_board_scene,
        ),
        ("practice_trial", StudioState::open_practice_trial_scene),
    ];
    for (slug, open) in templates {
        let dir = project();
        let root = dir.path();
        let map = format!("scenes/{slug}.scene.json");
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(root).unwrap();
        open(&mut studio);
        assert!(studio.scene_path.ends_with(&map));
        let mut c = meadowbrook::open(root, true);
        let before = tree(root);
        create(&mut c, root, json!({"op":"sample","template":slug}), &map);
        assert_eq!(
            SceneDocument::load_from_path(&root.join(&map)).unwrap(),
            studio.doc
        );

        // Studio's actual script drafts are the authority for the companion files.
        let mut expected = before.clone();
        expected.insert(map.clone(), fs::read(root.join(&map)).unwrap());
        let assets: Vec<_> = studio
            .doc
            .entities
            .values()
            .filter_map(|e| e.components.get("patina.behavior")?["asset"].as_str())
            .collect();
        assert_eq!(assets.len(), 2, "{slug}");
        for asset in assets {
            let script = &studio.scripts.drafts.documents[asset];
            expected.insert(asset.to_owned(), script.source.as_bytes().to_vec());
        }
        assert_eq!(tree(root), expected, "{slug}");
        edit(&mut c, json!({"op":"undo"}), true, true);
        assert_eq!(tree(root), expected, "{slug}");
        edit(&mut c, json!({"op":"undo"}), false, true);
        assert_eq!(tree(root), before, "{slug}");
        assert!(files(&mut c)["undo"].is_null());
    }
}

#[test]
fn trial_template_reuses_only_identical_scripts_and_undo_removes_only_its_own() {
    let dir = project();
    let root = dir.path();
    let map = "scenes/trial_courtyard.scene.json";
    let steward = root.join("behaviors/steward_trial.pscript");
    let ledger = root.join("behaviors/milestone_ledger.pscript");
    let op = json!({"op":"sample","template":"trial_courtyard"});
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    studio.open_trial_template_scene();
    assert!(studio.scene_path.ends_with(map));
    fs::write(&ledger, "# existing project work\n").unwrap();
    let mut c = meadowbrook::open(root, true);
    let existing = tree(root);
    for dry in [true, false] {
        edit(&mut c, op.clone(), dry, false);
        assert_eq!(tree(root), existing);
    }
    fs::write(&ledger, engine_script::MILESTONE_LEDGER_TEMPLATE).unwrap();
    let original = tree(root);
    create(&mut c, root, op, map);
    assert_eq!(
        SceneDocument::load_from_path(&root.join(map)).unwrap(),
        studio.doc
    );
    assert_eq!(
        fs::read_to_string(&steward).unwrap(),
        engine_script::STEWARD_TRIAL_TEMPLATE
    );
    assert_eq!(
        fs::read_to_string(&ledger).unwrap(),
        engine_script::MILESTONE_LEDGER_TEMPLATE
    );
    fs::write(&steward, b"changed after creation").unwrap();
    let changed = tree(root);
    let error = edit(&mut c, json!({"op":"undo"}), false, false);
    assert_eq!(error["code"], "file_changed", "{error}");
    assert_eq!(error["path"], "behaviors/steward_trial.pscript");
    assert_eq!(tree(root), changed);
    fs::write(&steward, engine_script::STEWARD_TRIAL_TEMPLATE).unwrap();
    edit(&mut c, json!({"op":"undo"}), false, true);
    assert_eq!(tree(root), original);
}

#[test]
fn catalog_and_docs_explain_the_commands_and_only_matching_fields_are_accepted() {
    let dir = project();
    let root = dir.path();
    let mut c = meadowbrook::open(root, true);
    let before = tree(root);
    let listing = files(&mut c);
    let fields = &listing["map_creation"]["properties"];
    assert_eq!(fields["tile_size"]["default"], 32);
    assert_eq!(
        fields["template"]["enum"],
        json!([
            "meadowbrook_sample",
            "trial_courtyard",
            "approach_road",
            "supply_waystation",
            "roster_gate",
            "reconnect_digest",
            "errand_notice_board",
            "practice_trial"
        ])
    );
    for query in [
        "file.new_scene",
        "file.sample",
        "file.import_ldtk",
        "practice_trial",
        "ldtk_out_of_range",
        "ldtk_property_invalid",
        "companion_script_conflict",
        "recovery_present",
        "rollback_incomplete",
        "created_scripts",
        "reused_scripts",
        "project.references.map_unreadable",
    ] {
        let matches = c.call("docs_search", json!({"query":query}), true);
        assert!(
            matches["matches"]
                .as_array()
                .unwrap()
                .iter()
                .any(|m| m["tool"] == "project_file_edit"),
            "{query}"
        );
    }
    for bad in [
        json!({"op":"new_scene","new_name":"Tiny","tile_size":15}),
        json!({"op":"new_scene","new_name":"Big","tile_size":257}),
        json!({"op":"new_scene","new_name":"Elsewhere","path":MAIN}),
        json!({"op":"new_scene","new_name":"Yard","space":"3d","tile_size":32}),
        json!({"op":"new_scene","new_name":"Yard","space":"4d"}),
        json!({"op":"create","path":"lamp","space":"2d"}),
        json!({"op":"create","path":"lamp.prefab.json","template":"talking_character"}),
        json!({"op":"create","path":"scenes/lamp.prefab.json"}),
        json!({"op":"create","path":"prefabs/.prefab.json"}),
        json!({"op":"create","path":"prefabs/50%.prefab.json"}),
        json!({"op":"trash","path":BLANK,"space":"2d"}),
        json!({"op":"sample","template":"unknown"}),
        json!({"op":"sample","template":{"practice_trial":null}}),
        json!({"op":"sample","template":"practice_trial","level":"First"}),
        json!({"op":"import_ldtk","path":SOURCE,"level":null}),
        json!({"op":"import_ldtk","path":SOURCE,"tile_size":32}),
    ] {
        for dry in [true, false] {
            assert_eq!(
                edit(&mut c, bad.clone(), dry, false)["code"],
                "invalid_arguments",
                "{bad}"
            );
        }
    }
    assert_eq!(files(&mut c), listing);
    assert_eq!(tree(root), before);
}

#[test]
fn unreadable_map_identifies_what_blocks_undo_and_preserves_the_action() {
    let dir = project();
    let root = dir.path();
    let south = "scenes/south.scene.json";
    fs::copy(root.join(MAIN), root.join(south)).unwrap();
    let mut c = meadowbrook::open(root, true);
    let before = tree(root);
    let op = json!({"op":"sample","template":"trial_courtyard"});
    edit(&mut c, op, false, true);
    fs::write(root.join(south), [0xff]).unwrap();
    let disk = tree(root);
    let listing = files(&mut c);
    let history = c.call("history_list", json!({}), true);
    for dry in [true, false] {
        let error = edit(&mut c, json!({"op":"undo"}), dry, false);
        assert_eq!(
            error["code"], "project.references.map_unreadable",
            "{error}"
        );
        assert_eq!(error["map"], south);
        assert_eq!(error["path"], south, "{error}");
        assert!(
            error["expected"]
                .as_str()
                .unwrap()
                .contains("steward_trial.pscript")
        );
        assert!(!error["actual"].as_str().unwrap().is_empty());
        assert!(error["hint"].as_str().unwrap().contains("retry Undo"));
        assert!(!error["message"].as_str().unwrap().contains("moving"));
        assert_eq!(tree(root), disk);
        assert_eq!(files(&mut c), listing);
        assert_eq!(c.call("history_list", json!({}), true), history);
    }
    // A scene we cannot interpret might use an escaped path.
    fs::write(
        root.join(south),
        r#"{"asset":"behaviors\u002fsteward_trial.pscript"}"#,
    )
    .unwrap();
    let malformed = tree(root);
    let error = edit(&mut c, json!({"op":"undo"}), false, false);
    assert_eq!(
        error["code"], "project.references.map_unparseable",
        "{error}"
    );
    assert_eq!(error["path"], south);
    assert_eq!(tree(root), malformed);
    fs::write(root.join(south), &before[south]).unwrap();
    edit(&mut c, json!({"op":"undo"}), false, true);
    assert_eq!(tree(root), before);
}

#[test]
fn undo_only_removes_the_companion_folder_when_created_and_still_empty() {
    let dir = project();
    let root = dir.path();
    let folder = root.join("behaviors");
    fs::rename(&folder, root.join("saved")).unwrap();
    let mut c = meadowbrook::open(root, true);
    let sample = json!({"op":"sample", "template":"trial_courtyard"});
    for already_exists in [false, true] {
        if already_exists {
            fs::create_dir(&folder).unwrap();
        }
        edit(&mut c, sample.clone(), true, true);
        assert_eq!(folder.exists(), already_exists);
        edit(&mut c, sample.clone(), false, true);
        edit(&mut c, json!({"op":"undo"}), true, true);
        assert!(folder.join("steward_trial.pscript").is_file());
        edit(&mut c, json!({"op":"undo"}), false, true);
        assert_eq!(folder.exists(), already_exists);
        assert!(root.join("saved/guide.pscript").is_file());
    }
}

/// A new prefab is a file, a file-list entry and something maps can place at once. Its undo
/// takes all three away, and is refused, previewed or not, while it would lose anything.
#[test]
fn a_new_prefab_is_placed_at_once_and_undone_only_while_nothing_would_be_lost() {
    const LAMP: &str = "prefabs/old_lamp.prefab.json";
    let dir = project();
    let root = dir.path();
    let mut c = meadowbrook::open(root, true);
    let before = tree(root);
    let listing = files(&mut c);
    let op = json!({"op":"create","path":"old_lamp.prefab.json"});
    let spawn = |c: &mut Client, ok: bool| {
        let revision = c.call("history_list", json!({}), true)["revision"].clone();
        c.call(
            "transaction_apply",
            json!({"expected_revision":revision,"label":"Place a lamp","dry_run":false,"edits":[
                {"op":"entity.spawn","prefab":"old_lamp","position":[1.0,2.0]}]}),
            ok,
        )
    };
    let made = edit(&mut c, op.clone(), true, true);
    assert_eq!(made["path"], LAMP);
    assert_eq!(made["prefab_id"], "old_lamp");
    assert_eq!(made["space"], "2d");
    assert_eq!(tree(root), before);
    assert_eq!(files(&mut c), listing);
    spawn(&mut c, false);

    assert_eq!(edit(&mut c, op.clone(), false, true)["path"], LAMP);
    let text = fs::read_to_string(root.join(LAMP)).unwrap();
    let prefab = engine_scene::PrefabDocument::from_json(&text).unwrap();
    assert_eq!(prefab.display_name, "Old lamp");
    // Studio's + New writes the very same file.
    let by_hand = project();
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(by_hand.path()).unwrap();
    let path = studio.new_prefab_path(" Old LAMP ").unwrap();
    studio
        .create_project_prefab(&path, engine_scene::document::Space::TwoD)
        .unwrap();
    assert_eq!(fs::read_to_string(by_hand.path().join(LAMP)).unwrap(), text);
    assert_eq!(
        prefab.components.keys().collect::<Vec<_>>(),
        ["engine.name", "engine.transform"]
    );
    let listed = files(&mut c);
    let entry = listed["entries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["path"] == LAMP)
        .unwrap();
    assert_eq!(entry["prefab"], "old_lamp");
    // The path is taken, and so is the ID in any other folder.
    assert_eq!(
        edit(&mut c, op.clone(), true, false)["code"],
        "scene_target_exists"
    );
    let again = json!({"op":"create","path":"prefabs/more/old_lamp.prefab.json"});
    for dry in [true, false] {
        let error = edit(&mut c, again.clone(), dry, false);
        assert_eq!(error["code"], "prefab_id_duplicate", "{error}");
        assert!(error["actual"].as_str().unwrap().contains(LAMP), "{error}");
    }

    let undo = |c: &mut Client, code: &str| {
        let disk = tree(root);
        for dry in [true, false] {
            let error = edit(c, json!({"op":"undo"}), dry, false);
            assert_eq!(error["code"], code, "{error}");
            assert_eq!(error["path"], LAMP, "{error}");
            assert_eq!(tree(root), disk);
        }
    };
    // Used by the open map.
    spawn(&mut c, true);
    undo(&mut c, "file_in_use");
    let revision = c.call("history_list", json!({}), true)["revision"].clone();
    c.call("undo", json!({"expected_revision":revision}), true);
    // Used by a saved map, and by one's recovery copy.
    let other = "scenes/other.scene.json";
    let mut doc = SceneDocument::from_json(&fs::read_to_string(root.join(MAIN)).unwrap()).unwrap();
    doc.entities.values_mut().next().unwrap().prefab = Some("old_lamp".into());
    let using = doc.to_json_pretty().unwrap();
    drop(c);
    fs::remove_file(root.join(LAMP)).unwrap();
    fs::copy(root.join(MAIN), root.join(other)).unwrap();
    let mut c = meadowbrook::open(root, true);
    edit(&mut c, op, false, true);
    let saved = fs::read(root.join(other)).unwrap();
    for file in [other.to_owned(), format!("{other}.autosave.json")] {
        fs::write(root.join(&file), &using).unwrap();
        undo(&mut c, "file_in_use");
        fs::write(root.join(other), &saved).unwrap();
        if file != other {
            fs::remove_file(root.join(&file)).unwrap();
        }
    }
    // Edited in the draft, then on disk.
    let read = c.call("prefab_read", json!({"path":LAMP}), true);
    let edited = c.call(
        "prefab_edit",
        json!({"path":LAMP,"expected_revision":read["revision"],"dry_run":false,
            "op":"category","text":"Mine"}),
        true,
    );
    undo(&mut c, "file_changed");
    c.call(
        "prefab_edit",
        json!({"path":LAMP,"expected_revision":edited["revision"],"dry_run":false,"op":"undo"}),
        true,
    );
    fs::write(root.join(LAMP), format!("{text}\n")).unwrap();
    undo(&mut c, "file_changed");
    fs::write(root.join(LAMP), &text).unwrap();
    // Unsaved work left beside it by a crash, which goes with the prefab it belongs to.
    let copy = root.join(format!("{LAMP}.autosave.json"));
    fs::write(&copy, text.replace("Old lamp", "Tall lamp")).unwrap();
    for dry in [true, false] {
        let error = edit(&mut c, json!({"op":"undo"}), dry, false);
        assert_eq!(error["code"], "recovery_present", "{error}");
        assert!(root.join(LAMP).exists() && copy.exists());
    }
    fs::remove_file(&copy).unwrap();

    let undone = edit(&mut c, json!({"op":"undo"}), true, true);
    assert_eq!(undone["summary"], format!("Undo create `{LAMP}`"));
    assert!(root.join(LAMP).exists());
    edit(&mut c, json!({"op":"undo"}), false, true);
    assert!(!root.join(LAMP).exists());
    let revision = c.call("history_list", json!({}), true)["revision"].clone();
    let error = c.call(
        "transaction_apply",
        json!({"expected_revision":revision,"label":"Place a lamp","dry_run":true,"edits":[
            {"op":"entity.spawn","prefab":"old_lamp","position":[1.0,2.0]}]}),
        false,
    );
    assert!(
        error["message"].as_str().unwrap().contains("old_lamp"),
        "{error}"
    );
}

/// A script edited since it was created refuses its undo in a dry run too.
#[test]
fn a_dry_run_of_undoing_a_script_refuses_what_the_undo_refuses() {
    let dir = project();
    let root = dir.path();
    let mut c = meadowbrook::open(root, true);
    edit(&mut c, json!({"op":"create","path":"bell"}), false, true);
    let bell = root.join("behaviors/bell.pscript");
    let text = fs::read_to_string(&bell).unwrap();
    fs::write(&bell, format!("{text}\n")).unwrap();
    let errors = [true, false].map(|dry| edit(&mut c, json!({"op":"undo"}), dry, false));
    assert_eq!(errors[0], errors[1]);
    assert_eq!(errors[0]["code"], "file_operation_refused");
    assert!(
        errors[0]["message"]
            .as_str()
            .unwrap()
            .contains("changed on disk")
    );
    fs::write(&bell, &text).unwrap();
    edit(&mut c, json!({"op":"undo"}), false, true);
    assert!(!bell.exists());
}

/// A prefab in the Trash leaves its ID to a new file, in the same session as in a new one.
#[test]
fn a_trashed_prefabs_name_can_be_used_again() {
    const LAMP: &str = "prefabs/lamp.prefab.json";
    let dir = project();
    let root = dir.path();
    let mut c = meadowbrook::open(root, true);
    let make = json!({"op":"create","path":"lamp.prefab.json"});
    edit(&mut c, make.clone(), false, true);
    edit(&mut c, json!({"op":"trash","path":LAMP}), false, true);
    assert!(!root.join(LAMP).exists());
    edit(&mut c, make.clone(), true, true);
    edit(&mut c, make.clone(), false, true);
    assert!(root.join(LAMP).exists());
    // While it is there, the ID is its own.
    let other = json!({"op":"create","path":"prefabs/more/lamp.prefab.json"});
    let error = edit(&mut c, other, true, false);
    assert_eq!(error["code"], "prefab_id_duplicate", "{error}");
    // A built-in one's stays taken.
    let built_in = json!({"op":"create","path":"prop.cottage.prefab.json"});
    let error = edit(&mut c, built_in, true, false);
    assert_eq!(error["code"], "prefab_id_duplicate", "{error}");
}

/// A prefab file put back by another program has its ID again, before anything rescans.
#[test]
fn a_prefab_put_back_from_outside_keeps_its_id() {
    const LAMP: &str = "prefabs/lamp.prefab.json";
    const OTHER: &str = "prefabs/more/lamp.prefab.json";
    let dir = project();
    let root = dir.path();
    let mut c = meadowbrook::open(root, true);
    let make = json!({"op":"create","path":"lamp.prefab.json"});
    edit(&mut c, make, false, true);
    let text = fs::read(root.join(LAMP)).unwrap();
    edit(&mut c, json!({"op":"trash","path":LAMP}), false, true);
    let other = json!({"op":"create","path":OTHER});
    edit(&mut c, other.clone(), true, true);
    fs::write(root.join(LAMP), &text).unwrap();
    for dry in [true, false] {
        let error = edit(&mut c, other.clone(), dry, false);
        assert_eq!(error["code"], "prefab_id_duplicate", "{error}");
        assert!(error["actual"].as_str().unwrap().contains(LAMP), "{error}");
        assert!(!root.join(OTHER).exists());
    }
}
