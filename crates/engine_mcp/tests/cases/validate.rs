//! `scene_validate` reports exactly what Studio's Problems list shows for the same scene.
use super::meadowbrook::{meadowbrook_copy, open};
use super::{Client, command};
use engine_editor::StudioState;
use serde_json::{Value, json};
use std::{fs, path::Path};

/// Studio's Problems list for `scene` in `project`, in the shape `scene_validate` returns.
fn studio_problems(project: &Path, scene: &str) -> Vec<Value> {
    let mut studio = StudioState::new_with_sample();
    studio.open_scene_from(&project.join(scene)).unwrap();
    studio.refresh_validation();
    studio
        .problems
        .iter()
        .map(|p| {
            json!({
                "severity": p.severity.as_str(),
                "message": p.message,
                "entity": p.entity.map(|id| id.0.to_string()),
                "asset_ref": p.asset_ref,
            })
        })
        .collect()
}

fn mcp_problems(c: &mut Client) -> Value {
    let report = c.call("scene_validate", json!({}), true);
    assert_eq!(report["truncated"], false, "{report}");
    assert_eq!(
        report["total"].as_u64().unwrap(),
        report["errors"].as_u64().unwrap() + report["warnings"].as_u64().unwrap()
    );
    report["problems"].clone()
}

#[test]
fn a_clean_starter_scene_has_no_problems_in_studio_or_over_mcp() {
    let project = meadowbrook_copy();
    let root = project.path().canonicalize().unwrap();
    let mut c = open(&root, false);
    assert_eq!(mcp_problems(&mut c), json!([]));
    assert!(studio_problems(&root, "scenes/meadowbrook.scene.json").is_empty());
    let found = c.call("docs_search", json!({ "query": "problems" }), true);
    assert!(found.to_string().contains("scene_validate"), "{found}");
}

#[test]
fn a_broken_scene_lists_the_same_problems_over_mcp_as_in_studio() {
    let project = meadowbrook_copy();
    let root = project.path().canonicalize().unwrap();
    let scene = "scenes/meadowbrook.scene.json";
    let mut c = open(&root, true);
    let edits = json!({
        "expected_revision": "0",
        "label": "Break the scene",
        "dry_run": false,
        "edits": [
            {"op":"entity.spawn","position":[100000.0,0.0],"name":"Lost crate"},
            {"op":"entity.spawn","position":[64.0,64.0],"name":"Ghost","components":{
                "engine.sprite_source":{"source":"art/missing.aseprite","sheet":"main","clip":"idle"}}},
            {"op":"entity.spawn","position":[96.0,64.0],"name":"Statue","prefab":"npc.ranger","components":{
                "sample.npc":{"patrol_mode":"ping_pong","walk_speed":0.0}}},
        ],
    });
    c.call("transaction_apply", edits, true);
    // Unsaved edits are validated, as Studio validates its open document.
    let unsaved = mcp_problems(&mut c);
    let messages = unsaved.to_string();
    assert!(messages.contains("outside map bounds"), "{unsaved}");
    assert!(
        messages.contains("cannot draw `art/missing.aseprite`"),
        "{unsaved}"
    );
    assert!(messages.contains("Walk Speed is 0.0"), "{unsaved}");
    assert!(
        unsaved
            .as_array()
            .unwrap()
            .iter()
            .all(|p| p["entity"].is_string())
    );
    c.call("scene_save", json!({ "expected_revision": "1" }), true);
    assert_eq!(mcp_problems(&mut c), unsaved);
    assert_eq!(Value::from(studio_problems(&root, scene)), unsaved);
    // Undo restores a clean scene.
    c.call("undo", json!({ "expected_revision": "1" }), true);
    assert_eq!(mcp_problems(&mut c), json!([]));
}

#[test]
fn a_missing_prefab_is_the_same_error_over_mcp_as_in_studio() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path().canonicalize().unwrap();
    let mut doc = engine_scene::SceneDocument::new_template("Broken", 32);
    doc.entities.insert(
        engine_scene::SceneEntityId(7),
        engine_scene::EntityRecord {
            extra: Default::default(),
            id: engine_scene::SceneEntityId(7),
            prefab: Some("missing.prefab".into()),
            components: Default::default(),
        },
    );
    doc.next_entity_id = 8;
    doc.save_to_path(&root.join("broken.scene.json")).unwrap();
    let mut c = Client::launch(command(&root, "broken.scene.json", false));
    let problems = mcp_problems(&mut c);
    let errors: Vec<_> = problems
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["severity"] == "error")
        .collect();
    assert_eq!(errors.len(), 1, "{problems}");
    assert_eq!(errors[0]["entity"], "7");
    assert_eq!(
        Value::from(studio_problems(&root, "broken.scene.json")),
        problems
    );
    assert!(fs::read_to_string(root.join("broken.scene.json")).is_ok());
}

#[test]
fn routes_distinguish_a_wall_from_an_unfinished_search_before_and_after_a_repair() {
    let project = tempfile::tempdir().unwrap();
    engine_scene::SceneDocument::new_template("Gate", 8)
        .save_to_path(&project.path().join("map.scene.json"))
        .unwrap();
    let mut c = Client::new(project.path(), true);
    let query = json!({"from":[-1,0],"to":[1,0]});
    let args = json!({"routes":[query]});
    let missing = c.call("scene_validate", args.clone(), true);
    assert_eq!(missing["problems"][0]["code"], "journey.navigation_missing");
    assert_eq!(missing["routes"][0]["status"], "unavailable");
    assert_eq!(missing["revision"], "0");

    let nav = json!({"min":[-1,0],"max":[1,0],"layers":[{"name":"Collision","solid":[1]}]});
    let paint = |tile: i32| json!({"op":"tile.paint","cell":[0,0],"layer":"Collision","tile":tile});
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Block the path","dry_run":false,
        "edits":[{"op":"scene.property.set","field":"navigation","value":nav},paint(1)]}),
        true,
    );
    let blocked = c.call("scene_validate", args.clone(), true);
    assert_eq!(blocked["routes"][0]["status"], "no_path");
    let issue = &blocked["problems"][0];
    assert_eq!(issue["code"], "journey.unreachable_goal");
    assert_eq!(issue["path"], "routes/0/to");
    assert_eq!(issue["got"], blocked["routes"][0]);
    assert_eq!(issue["mutated"], false);
    assert_eq!(issue["repair"]["tool"], "scene_properties");
    assert!(blocked["errors"].as_u64().unwrap() > 0);
    assert_eq!(blocked["revision"], "1");

    c.call("transaction_apply",json!({"expected_revision":"1","label":"Clear the wall","edits":[paint(0)],"dry_run":false}),true);
    let mut limited = query.clone();
    limited["max_expansions"] = json!(1);
    let checked = c.call("scene_validate", json!({"routes":[limited,query]}), true);
    assert_eq!(checked["routes"][0]["status"], "budget_exhausted");
    assert_eq!(checked["routes"][0]["expansions"], 1);
    assert_eq!(
        checked["problems"][0]["code"],
        "journey.reachability_inconclusive"
    );
    let path = c.call("nav_path", query, true);
    assert_eq!(path["status"], "found");
    assert_eq!(checked["routes"][1]["cost"], path["cost"]);
    let fixed = c.call("scene_validate", args, true);
    assert_eq!(fixed["revision"], "2");
    assert_eq!(fixed["mutated"], false);
    assert_eq!(fixed["routes"][0]["status"], "found");
    assert_eq!(
        fixed["errors"],
        c.call("scene_validate", json!({}), true)["errors"]
    );
    for bad in [
        json!([]),
        json!([{"from":[1,0],"to":[0,0],"max_expansions":0}]),
        json!(vec![limited; 9]),
    ] {
        assert_eq!(
            c.call("scene_validate", json!({"routes":bad}), false)["code"],
            "invalid_arguments"
        );
    }
}

#[test]
fn validation_accepts_only_limits_and_never_treats_missing_measurements_as_success() {
    let dir = tempfile::tempdir().unwrap();
    engine_scene::SceneDocument::new_template("Profile", 8)
        .save_to_path(&dir.path().join("map.scene.json"))
        .unwrap();
    let mut c = Client::new(dir.path(), false);
    let report = c.call(
        "scene_validate",
        json!({"budget":{"run_id":"4","systems":{"studio.play.step":10000}}}),
        true,
    );
    assert_eq!(report["problems"][0]["code"], "budget.profile_missing");
    assert_eq!(report["problems"][0]["mutated"], false);
    assert_eq!(report["budget"]["checks"], json!([]));
    for budget in [
        json!({"run_id":"4"}),
        json!({"run_id":"4","systems":{}}),
        json!({"run_id":"4","frame_max_us":0}),
        json!({"run_id":"4","frame_max_us":9_007_199_254_740_992u64}),
        json!({"run_id":"4","frame_max_us":1000,"samples":1,"frame":{"max_us":1}}),
    ] {
        assert_eq!(
            c.call("scene_validate", json!({"budget":budget}), false)["code"],
            "invalid_arguments"
        );
    }
}
