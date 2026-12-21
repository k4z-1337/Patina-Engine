//! A scene's `space` is creation-only: over MCP, every `scene.property.set` or
//! `scene.property.remove` of `space` is refused with the same typed `invalid_edit` Studio's
//! shared bus raises, previewed or applied, and nothing changes.
use super::{
    Client,
    meadowbrook::{meadowbrook_copy, open},
};
use engine_editor::StudioState;
use engine_scene::{PrefabDocument, SceneDocument};
use serde_json::{Value, json};
use std::{fs, process::Stdio};

const MAP: &str = "scenes/meadowbrook.scene.json";
const HINT: &str = "Leave properties.space as it is: a scene's space is chosen when the scene is created. To work in another space, create a new scene.";

fn expected_schema() -> Value {
    json!({"type":"string","enum":["2d","3d"],"readOnly":true,"x-patina-creation-only":true})
}

fn transaction(edits: Value, dry_run: bool) -> Value {
    json!({"expected_revision":"0","label":"Change the scene's space","dry_run":dry_run,"edits":edits})
}

/// `edits` refused at `index`, with `got` as the value the agent sent there.
fn assert_refused(c: &mut Client, edits: &Value, index: u32, got: &Value) {
    for dry_run in [true, false] {
        let error = c.call(
            "transaction_apply",
            transaction(edits.clone(), dry_run),
            false,
        );
        assert_eq!(error["code"], "invalid_edit", "{error}");
        assert_eq!(error["index"], index, "{error}");
        assert_eq!(
            error["path"],
            format!("edits[{index}].scene.properties.space"),
            "{error}"
        );
        assert_eq!(error["component"], "scene.properties");
        assert_eq!(error["field"], "space");
        assert!(error.get("axis").is_none(), "{error}");
        assert_eq!(error["detail"], json!({"code":"scene_space_immutable"}));
        assert_eq!(error["expected"], expected_schema());
        assert_eq!(error["expected"]["readOnly"], true);
        assert_eq!(&error["got"], got, "{error}");
        assert_eq!(error["hint"], HINT);
        assert_eq!(error["alternatives"], json!([]), "{error}");
        assert!(
            error["message"]
                .as_str()
                .unwrap()
                .contains("a scene's space is chosen when it is created"),
            "{error}"
        );
    }
}

#[test]
fn space_edits_are_refused_typed_previewed_or_applied_and_change_nothing() {
    let project = meadowbrook_copy();
    let path = project.path().join(MAP);
    let before = fs::read(&path).unwrap();
    let mut c = open(project.path(), true);
    let initial = c.call("scene_properties", json!({}), true);
    assert!(initial["properties"].get("space").is_none());
    // Reserved until the scene format stores it: not offered as a property to add.
    assert!(
        initial["fields"]
            .as_array()
            .unwrap()
            .iter()
            .all(|f| f["key"] != "space")
    );

    for value in [json!("3d"), json!("2d"), Value::Null] {
        let edits = json!([{"op":"scene.property.set","field":"space","value":value}]);
        assert_refused(&mut c, &edits, 0, &value);
    }
    assert_refused(
        &mut c,
        &json!([{"op":"scene.property.remove","field":"space"}]),
        0,
        &Value::Null,
    );
    // After a valid edit in the same batch, the refusal is the space edit's own and the
    // whole batch is refused.
    assert_refused(
        &mut c,
        &json!([
            {"op":"scene.property.set","field":"game_projection","value":"isometric_2_to_1"},
            {"op":"scene.property.set","field":"space","value":"3d"}
        ]),
        1,
        &json!("3d"),
    );

    assert_eq!(c.call("scene_properties", json!({}), true), initial);
    let history = c.call("history_list", json!({}), true);
    assert_eq!(history["undo_count"], 0);
    assert_eq!(c.call("session_info", json!({}), true)["revision"], "0");
    assert_eq!(fs::read(&path).unwrap(), before);

    // Discoverable: the code, and the creation-only schema form.
    let docs = c.call(
        "docs_search",
        json!({"query":"scene_space_immutable"}),
        true,
    );
    assert!(
        docs["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|hit| hit["tool"] == "transaction_apply"
                && hit["description"]
                    .as_str()
                    .unwrap()
                    .contains("scene_space_immutable")),
        "{docs}"
    );
    let form = c.call(
        "docs_search",
        json!({"query":"x-patina-creation-only","kind":"schema"}),
        true,
    );
    assert!(
        form["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|hit| hit["edit_policy"] == "creation_only"
                && hit["schema"]["readOnly"] == true
                && hit["schema"]["x-patina-creation-only"] == true),
        "{form}"
    );
}

#[test]
fn a_stored_space_opens_and_stays_as_it_is() {
    let project = meadowbrook_copy();
    let path = project.path().join(MAP);
    let mut scene: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    scene["properties"]["space"] = json!("2d");
    let stored = serde_json::to_vec_pretty(&scene).unwrap();
    fs::write(&path, &stored).unwrap();
    let mut c = open(project.path(), true);
    assert_eq!(
        c.call("scene_properties", json!({}), true)["properties"]["space"],
        "2d"
    );
    assert_eq!(c.call("scene_validate", json!({}), true)["errors"], 0);
    assert_refused(
        &mut c,
        &json!([{"op":"scene.property.remove","field":"space"}]),
        0,
        &Value::Null,
    );
    assert_refused(
        &mut c,
        &json!([{"op":"scene.property.set","field":"space","value":"2d"}]),
        0,
        &json!("2d"),
    );
    assert_eq!(
        c.call("scene_properties", json!({}), true)["properties"]["space"],
        "2d"
    );
    assert_eq!(fs::read(&path).unwrap(), stored);
}

/// A project holding a 3D map and a 3D prefab beside Meadowbrook, and their bytes.
fn with_3d_files() -> (tempfile::TempDir, [(&'static str, String); 2]) {
    let project = meadowbrook_copy();
    let files = [
        (
            "scenes/sky.scene.json",
            SceneDocument::new_3d("Sky").to_json_pretty().unwrap(),
        ),
        (
            "prefabs/lamp.prefab.json",
            PrefabDocument::new_3d("lamp", "Lamp", "Props")
                .to_json_pretty()
                .unwrap(),
        ),
    ];
    fs::create_dir_all(project.path().join("prefabs")).unwrap();
    for (path, text) in &files {
        fs::write(project.path().join(path), text).unwrap();
    }
    (project, files)
}

/// Studio and MCP edit 2D documents. A 3D map or prefab is refused by name and left alone, not
/// opened as an empty 2D one: on a map switch, on a prefab read, and when it is the map a
/// server or Studio starts on.
#[test]
fn a_3d_map_or_prefab_is_refused_with_its_own_code_and_never_rewritten() {
    let (project, files) = with_3d_files();
    let root = project.path();
    let mut c = open(root, true);
    for (tool, args, code, path) in [
        (
            "project_file_edit",
            json!({"op":"open","path":files[0].0,"expected_revision":"0","dry_run":true}),
            "scene_space_unsupported",
            "/properties/space",
        ),
        (
            "project_file_edit",
            json!({"op":"open","path":files[0].0,"expected_revision":"0","dry_run":false}),
            "scene_space_unsupported",
            "/properties/space",
        ),
        (
            "prefab_read",
            json!({"path":files[1].0}),
            "prefab_space_unsupported",
            "/space",
        ),
    ] {
        let error = c.call(tool, args, false);
        assert_eq!(error["code"], code, "{error}");
        assert_eq!(error["path"], path, "{error}");
        assert_eq!(error["expected"], "an absent key or \"2d\"", "{error}");
        assert!(error["hint"].as_str().unwrap().contains("3D"), "{error}");
        let got = if tool == "prefab_read" {
            "actual"
        } else {
            "got"
        };
        assert_eq!(error[got], "3d", "{error}");
    }
    assert_eq!(c.call("session_info", json!({}), true)["scene"], MAP);
    drop(c);

    let mut start = super::command(root, files[0].0, true);
    let out = start.stdin(Stdio::null()).output().unwrap();
    assert!(!out.status.success());
    let words = String::from_utf8(out.stderr).unwrap();
    assert!(words.contains("scene_space_unsupported"), "{words}");

    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    let held = studio.doc.clone();
    let refused = studio.open_scene_from(&root.join(files[0].0)).unwrap_err();
    assert!(
        refused.to_string().contains("scene_space_unsupported"),
        "{refused}"
    );
    assert_eq!(studio.doc, held);
    for (path, text) in files {
        assert_eq!(fs::read_to_string(root.join(path)).unwrap(), text);
    }
}

/// A project file normally replaces the starter prefab with its ID. A 3D one does too, and is
/// then refused by name: the map never falls back to the 2D starter, and the prefab is never
/// called missing. Validation, placing, export and Studio all say so.
#[test]
fn a_3d_prefab_never_falls_back_to_the_starter_with_its_id() {
    const COTTAGE: &str = "prop.cottage";
    let project = meadowbrook_copy();
    let root = project.path();
    let map: Value = serde_json::from_slice(&fs::read(root.join(MAP)).unwrap()).unwrap();
    assert!(
        map["entities"]
            .as_object()
            .unwrap()
            .values()
            .any(|e| e["prefab"] == COTTAGE),
        "the map uses the starter cottage"
    );
    fs::create_dir_all(root.join("prefabs")).unwrap();
    let text = PrefabDocument::new_3d(COTTAGE, "Cottage", "Props")
        .to_json_pretty()
        .unwrap();
    fs::write(root.join("prefabs/cottage.prefab.json"), text).unwrap();

    let data = tempfile::tempdir().unwrap();
    let mut cmd = super::command(root, MAP, true);
    cmd.arg("--execute")
        .env("PATINA_DEBUG_DATA_ROOT", data.path());
    let mut c = Client::launch(cmd);
    let problems = c.call("scene_validate", json!({}), true);
    let problem = problems["problems"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["code"] == "prefab_space_unsupported")
        .unwrap_or_else(|| panic!("{problems}"));
    let words = problem["message"].as_str().unwrap();
    assert!(words.contains("`prop.cottage`"), "{words}");

    let error = c.call(
        "transaction_apply",
        transaction(
            json!([{"op":"entity.spawn","prefab":COTTAGE,"position":[0,0]}]),
            true,
        ),
        false,
    );
    assert_eq!(error["code"], "invalid_edit", "{error}");
    assert_eq!(error["path"], "edits[0].prefab", "{error}");
    assert_eq!(error["detail"]["code"], "prefab_space_unsupported");
    assert_eq!(error["got"], "3d", "{error}");
    let play = c.call("debug_session", json!({"op":"start"}), false);
    assert_eq!(play["detail"]["code"], "prefab_space_unsupported", "{play}");
    assert_eq!(play["got"], "3d", "{play}");
    let files = c.call("project_files", json!({}), true);
    let listed = files["entries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["path"] == "prefabs/cottage.prefab.json")
        .unwrap_or_else(|| panic!("{files}"));
    assert!(listed["prefab"].is_null(), "not offered: {listed}");
    let export = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"0","dry_run":true}),
        false,
    );
    assert!(
        export.to_string().contains("prefab_space_unsupported"),
        "{export}"
    );
    drop(c);

    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    let refused = studio
        .place_prefab_at(COTTAGE, glam::Vec2::ZERO)
        .unwrap_err();
    assert!(
        refused.to_string().contains("prefab_space_unsupported"),
        "{refused}"
    );
}

/// Renaming a script re-points the files that use it. A 3D map or prefab that uses it is never
/// rewritten, so the rename is refused by that file's name, over MCP and in Studio, and every
/// file stays as it was. One that does not use the script is no obstacle.
#[test]
fn a_script_a_3d_document_uses_is_not_renamed_under_it() {
    const GUIDE: &str = "behaviors/guide.pscript";
    const SKY_COPY: &str = "scenes/other.scene.json.autosave.json";
    let using = |doc: Value, at: &str| {
        let mut doc = doc;
        *doc.pointer_mut(at).unwrap() = json!({"patina.behavior":{"asset":GUIDE}});
        doc.to_string()
    };
    let mut map = serde_json::to_value(SceneDocument::new_3d("Sky")).unwrap();
    map["entities"] = json!({"1":{"id":1,"components":{}}});
    map["next_entity_id"] = json!(2);
    let map = using(map, "/entities/1/components");
    let prefab = using(
        serde_json::to_value(PrefabDocument::new_3d("lamp", "Lamp", "Props")).unwrap(),
        "/components",
    );
    let flat = SceneDocument::new_template("Other", 32)
        .to_json_pretty()
        .unwrap();
    for (path, text, code, named) in [
        (
            "scenes/sky.scene.json",
            &map,
            "scene_space_unsupported",
            "map",
        ),
        (
            "prefabs/lamp.prefab.json",
            &prefab,
            "prefab_space_unsupported",
            "prefab",
        ),
        (SKY_COPY, &map, "scene_space_unsupported", "recovery"),
    ] {
        let (project, _) = with_3d_files();
        let root = project.path();
        fs::write(root.join("scenes/other.scene.json"), &flat).unwrap();
        fs::write(root.join(path), text).unwrap();
        let before = super::rename_references::tree(root);
        for dry_run in [true, false] {
            let mut c = open(root, true);
            let error = c.call(
                "project_file_edit",
                json!({"op":"rename","path":GUIDE,"new_name":"mentor","expected_revision":"0","dry_run":dry_run}),
                false,
            );
            assert_eq!(error["code"], code, "{error}");
            assert_eq!(error[named], path, "{error}");
        }
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(root).unwrap();
        let refused = studio
            .rename_or_move_project_file(GUIDE, "behaviors/mentor.pscript")
            .unwrap_err();
        assert!(refused.to_string().contains(path), "{refused}");
        drop(studio);
        let after = super::rename_references::tree(root);
        assert!(
            super::rename_references::differ(&before, &after).is_empty(),
            "{path}"
        );
    }
    let (project, _) = with_3d_files();
    let mut c = open(project.path(), true);
    c.call(
        "project_file_edit",
        json!({"op":"rename","path":GUIDE,"new_name":"mentor","expected_revision":"0","dry_run":false}),
        true,
    );
}

/// A recovery copy of the open map that is a 3D map keeps its own refusal, and `docs_search`
/// explains the codes.
#[test]
fn a_3d_recovery_copy_is_refused_by_name_and_the_codes_are_documented() {
    let project = meadowbrook_copy();
    let copy = format!("{MAP}.autosave.json");
    let text = SceneDocument::new_3d("Sky").to_json_pretty().unwrap();
    fs::write(project.path().join(&copy), &text).unwrap();
    let mut c = open(project.path(), true);
    let error = c.call(
        "scene_recover",
        json!({"expected_revision":"0","dry_run":true}),
        false,
    );
    assert_eq!(error["code"], "scene_space_unsupported", "{error}");
    assert_eq!(error["path"], "/properties/space", "{error}");
    assert_eq!(error["got"], "3d", "{error}");
    assert_eq!(error["copy"], copy, "{error}");
    assert_eq!(
        fs::read_to_string(project.path().join(&copy)).unwrap(),
        text
    );
    for code in [
        "scene_space_unsupported",
        "prefab_space_unsupported",
        "legacy_space_conflict",
    ] {
        let found = c.call("docs_search", json!({"query":code}), true);
        assert!(
            !found["matches"].as_array().unwrap().is_empty(),
            "{code}: {found}"
        );
    }
}
