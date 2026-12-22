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
use std::fs;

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
    // Listed as what no edit sets, so an agent need not try one to learn it.
    let fields = initial["fields"].as_array().unwrap();
    let space = fields.iter().find(|f| f["key"] == "space").unwrap();
    assert_eq!(
        space["schema"],
        json!({"type":"string","enum":["2d","3d"],"readOnly":true,"x-patina-creation-only":true})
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

/// A 3D map and a 3D prefab open in Studio and over MCP, on a switch or as the map a server
/// starts on, and opening rewrites neither. What a 3D map cannot do is refused by one code.
#[test]
fn a_3d_map_and_prefab_open_in_both_hosts_and_name_what_they_cannot_do() {
    let (project, files) = with_3d_files();
    let root = project.path();
    let mut c = open(root, true);
    let info = c.call("session_info", json!({}), true);
    assert_eq!(
        (&info["space"], &info["unavailable"]),
        (&json!("2d"), &Value::Null)
    );
    for dry_run in [true, false] {
        let args = json!({"op":"open","path":files[0].0,"expected_revision":"0","dry_run":dry_run});
        c.call("project_file_edit", args, true);
    }
    let lamp = c.call("prefab_read", json!({"path":files[1].0}), true);
    assert_eq!(lamp["space"], "3d");
    drop(c);

    let mut cmd = super::command(root, files[0].0, true);
    let data = tempfile::tempdir().unwrap();
    cmd.arg("--execute")
        .env("PATINA_DEBUG_DATA_ROOT", data.path());
    let mut c = Client::launch(cmd);
    let info = c.call("session_info", json!({}), true);
    assert_eq!(
        (&info["scene"], &info["space"]),
        (&json!(files[0].0), &json!("3d"))
    );
    assert_eq!(c.call("scene_summary", json!({}), true)["space"], "3d");
    let reason = &info["unavailable"];
    assert_eq!(reason["code"], "scene_space_unsupported", "{reason}");
    let hint = reason["hint"].clone();
    let tools: Vec<_> = reason["tools"].as_array().unwrap().iter().collect();
    for tool in ["scene_export", "playtest_bot_run"] {
        assert!(tools.contains(&&json!(tool)), "{reason}");
    }
    for tool in ["debug_session", "game_frame", "viewport"] {
        assert!(!tools.contains(&&json!(tool)), "{reason}");
    }
    for tool in tools {
        let args = match tool.as_str().unwrap() {
            "scene_export" => json!({"target":"web","expected_revision":"0","dry_run":true}),
            "scene_export_web" => json!({"expected_revision":"0"}),
            "sprite_place" => {
                json!({"expected_revision":"0","source":"a.png","sheet":"a","clip":"a","position":[0.0,0.0],"dry_run":true})
            }
            _ => json!({}),
        };
        let error = c.call(tool.as_str().unwrap(), args, false);
        let code = error["detail"]["code"].as_str().or(error["code"].as_str());
        assert_eq!(code, Some("scene_space_unsupported"), "{tool}: {error}");
        assert_eq!(error["got"], "3d", "{tool}: {error}");
    }
    // Validation itself works; only its checks that walk tiles or play the map are refused.
    c.call("scene_validate", json!({}), true);
    let route = json!({"routes":[{"from":[0,0],"to":[1,0]}]});
    let error = c.call("scene_validate", route, false);
    assert_eq!(error["code"], "scene_space_unsupported", "{error}");
    // Nor is the part of a tool that needs a 2D map, and none of it writes anything.
    let budget = json!({"budget":{"run_id":"1","frame_max_us":16000}});
    let pin = |dry_run: bool| json!({"op":"create","source":"debug_session","entity":"1","note":"x","dry_run":dry_run});
    for (tool, args) in [
        ("scene_validate", budget),
        ("viewport", json!({"pick":[16.0,16.0]})),
        ("debug_pins", pin(true)),
        ("debug_pins", pin(false)),
    ] {
        let error = c.call(tool, args, false);
        assert_eq!(error["code"], "scene_space_unsupported", "{tool}: {error}");
        assert!(reason["calls"].to_string().contains(tool), "{reason}");
    }
    let pins = c.call("debug_pins", json!({"op":"list"}), true);
    assert!(!pins.to_string().contains("DBG-"), "{pins}");
    drop(c);

    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    studio.open_scene_from(&root.join(files[0].0)).unwrap();
    assert_eq!(studio.doc, SceneDocument::new_3d("Sky"));
    assert_eq!(json!(studio.no_export_reason()), hint);
    for (path, text) in files {
        assert_eq!(fs::read_to_string(root.join(path)).unwrap(), text);
    }
}

/// The whole of 3D authoring over MCP: make a prefab and a map, open it, preview and apply a
/// batch, undo, redo, save, reopen and recover. Studio's New Scene makes the same map.
#[test]
fn a_3d_map_is_made_edited_saved_and_recovered_over_mcp() {
    const YARD: &str = "scenes/yard.scene.json";
    let project = meadowbrook_copy();
    let root = project.path();
    let mut c = open(root, true);
    let made = json!({"op":"create","path":"post.prefab.json","space":"3d","expected_revision":"0","dry_run":false});
    let post = c.call("project_file_edit", made, true);
    assert_eq!(post["space"], "3d", "{post}");
    let new = |dry_run: bool| json!({"op":"new_scene","new_name":"Yard","space":"3d","expected_revision":"0","dry_run":dry_run});
    c.call("project_file_edit", new(true), true);
    assert!(!root.join(YARD).exists());
    c.call("project_file_edit", new(false), true);
    let made = fs::read_to_string(root.join(YARD)).unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.new_scene(engine_scene::document::Space::ThreeD, "Yard", 32);
    assert_eq!(studio.doc.to_json_pretty().unwrap(), made);

    c.call(
        "project_file_edit",
        json!({"op":"open","path":YARD,"expected_revision":"0","dry_run":false}),
        true,
    );
    let valid = c.call("scene_validate", json!({}), true);
    assert_eq!(
        (&valid["errors"], &valid["warnings"]),
        (&json!(0), &json!(0)),
        "{valid}"
    );

    let edits = json!([
        {"op":"entity.spawn","prefab":"post","position":[1.0, 0.0, -2.0]},
        {"op":"component.set","entity":"2","component":"engine.light3d","field":"intensity","value":2.5},
        {"op":"entities.move","entities":["3"],"delta":[0.0, 1.0, 0.5]},
    ]);
    let rev = |c: &mut Client| c.call("session_info", json!({}), true)["revision"].clone();
    let batch = |rev: Value, edits: &Value, dry_run: bool| json!({"expected_revision":rev,"label":"Set up the yard","dry_run":dry_run,"edits":edits});
    let now = rev(&mut c);
    c.call("transaction_apply", batch(now, &edits, true), true);
    assert_eq!(c.call("scene_summary", json!({}), true)["entity_count"], 3);
    let now = rev(&mut c);
    c.call("transaction_apply", batch(now, &edits, false), true);
    let at = |c: &mut Client, id: &str| {
        c.call("entity_get", json!({"entity":id}), true)["components"]["engine.transform"].clone()
    };
    assert_eq!(at(&mut c, "4"), json!({"xy":[1.0, 0.0],"z":-2.0}));
    assert_eq!(at(&mut c, "3"), json!({"xy":[0.0, 1.5],"z":0.5}));
    let now = rev(&mut c);
    c.call("undo", json!({"expected_revision":now}), true);
    assert_eq!(c.call("scene_summary", json!({}), true)["entity_count"], 3);
    assert_eq!(at(&mut c, "3"), json!({"xy":[0.0, 0.5],"z":0.0}));
    let now = rev(&mut c);
    c.call("redo", json!({"expected_revision":now}), true);

    // Refused by the field the agent sent, and nothing changes.
    for (edit, path) in [
        (
            json!({"op":"entity.spawn","position":[1.0, 2.0]}),
            "edits[0].position",
        ),
        (
            json!({"op":"entities.move","entities":["3"],"delta":[1.0, 0.0]}),
            "edits[0].delta",
        ),
        (
            json!({"op":"entity.spawn","prefab":"prop.cottage","position":[0.0, 0.0, 0.0]}),
            "edits[0].prefab",
        ),
        (
            json!({"op":"tile.paint","layer":"Ground","cell":[0,0],"tile":1}),
            "edits[0].op",
        ),
    ] {
        let args = batch(rev(&mut c), &json!([edit]), true);
        let error = c.call("transaction_apply", args, false);
        assert_eq!(error["path"], path, "{error}");
    }
    let now = rev(&mut c);
    c.call("scene_save", json!({"expected_revision":now}), true);
    drop(c);

    // Reopened as saved, and a recovery copy of it comes back as one undoable step.
    let saved = SceneDocument::load_from_path(&root.join(YARD)).unwrap();
    assert_eq!(saved.entities.len(), 4);
    let mut unsaved = saved.clone();
    unsaved.name = "Yard at dusk".into();
    let copy = root.join(format!("{YARD}.autosave.json"));
    fs::write(&copy, unsaved.to_json_pretty().unwrap()).unwrap();
    let mut c = Client::launch(super::command(root, YARD, true));
    let args = json!({"expected_revision":"0","dry_run":false});
    c.call("scene_recover", args.clone(), true);
    assert_eq!(
        c.call("scene_summary", json!({}), true)["name"],
        "Yard at dusk"
    );
    c.call("undo", json!({"expected_revision":"1"}), true);
    assert_eq!(c.call("scene_summary", json!({}), true)["name"], "Yard");
    drop(c);
    fs::write(
        &copy,
        SceneDocument::new_template("Flat", 32)
            .to_json_pretty()
            .unwrap(),
    )
    .unwrap();
    let mut c = Client::launch(super::command(root, YARD, true));
    let error = c.call("scene_recover", args, false);
    assert_eq!(error["code"], "scene_space_mismatch", "{error}");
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
    assert_eq!(
        (&listed["prefab"], &listed["space"]),
        (&json!(COTTAGE), &json!("3d")),
        "{listed}"
    );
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

/// Renaming a script re-points every file that names it, a 3D map, prefab or recovery copy
/// too: none can use a script, but one written by hand keeps naming the same file.
#[test]
fn a_script_a_3d_document_names_is_followed_when_renamed() {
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
    for (path, text, named) in [
        ("scenes/sky.scene.json", &map, "maps"),
        ("prefabs/lamp.prefab.json", &prefab, "prefabs"),
        (SKY_COPY, &map, "recovery"),
    ] {
        let (project, _) = with_3d_files();
        let root = project.path();
        fs::write(root.join("scenes/other.scene.json"), &flat).unwrap();
        fs::write(root.join(path), text).unwrap();
        let mut c = open(root, true);
        let rename = |dry_run: bool| json!({"op":"rename","path":GUIDE,"new_name":"mentor","expected_revision":"0","dry_run":dry_run});
        let planned = c.call("project_file_edit", rename(true), true);
        assert!(planned[named].to_string().contains(path), "{planned}");
        assert_eq!(fs::read_to_string(root.join(path)).unwrap(), *text);
        c.call("project_file_edit", rename(false), true);
        let expected = text.replace("guide.pscript", "mentor.pscript");
        assert_eq!(
            fs::read_to_string(root.join(path)).unwrap(),
            expected,
            "{path}"
        );
    }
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
        "scene_space_mismatch",
        "prefab_space_unsupported",
        "prefab_space_mismatch",
        "prefab_space_immutable",
        "prefab_id_duplicate",
        "legacy_space_conflict",
        "position_arity",
        "duplicate_position",
        "field_order_violation",
        "required_in_mode",
        "color_alpha_not_opaque",
        "asset_extension",
    ] {
        let found = c.call("docs_search", json!({"query":code}), true);
        assert!(
            !found["matches"].as_array().unwrap().is_empty(),
            "{code}: {found}"
        );
    }
}

/// An export issue's typed refusal names the codes of the rules between fields too.
#[test]
fn an_export_refusal_documents_every_code_of_a_3d_component() {
    let project = meadowbrook_copy();
    let mut c = open(project.path(), true);
    for code in [
        "vec3_not_unit",
        "not_one_of",
        "field_order_violation",
        "required_in_mode",
        "color_alpha_not_opaque",
        "asset_extension",
    ] {
        let found = c.call("docs_search", json!({"query":code}), true);
        assert!(
            found["matches"]
                .as_array()
                .unwrap()
                .iter()
                .any(|m| m["tool"] == "scene_export" && m["output"] == "refusal"),
            "{code}: {found}"
        );
    }
}

/// A prefab save refused by a rule between fields gives the rule's advice once, then its own.
#[test]
fn a_refused_prefab_save_gives_its_advice_once() {
    let project = meadowbrook_copy();
    let mut c = open(project.path(), true);
    let make = json!({"op":"create","path":"eye.prefab.json","space":"3d","expected_revision":"0","dry_run":false});
    let path = c.call("project_file_edit", make, true)["path"].clone();
    let mut draft = c.call("prefab_read", json!({"path":path}), true);
    for mut args in [
        json!({"op":"add_component","component":"engine.camera3d"}),
        json!({"op":"field","component":"engine.camera3d","field":"near","value":300.0}),
    ] {
        args["path"] = path.clone();
        args["expected_revision"] = draft["revision"].clone();
        args["dry_run"] = json!(false);
        draft = c.call("prefab_edit", args, true);
    }
    let save =
        json!({"op":"save","path":path,"expected_revision":draft["revision"],"dry_run":true});
    let error = c.call("prefab_edit", save, false);
    assert_eq!(error["detail"]["code"], "field_order_violation", "{error}");
    assert_eq!(error["path"], "/components/engine.camera3d/far", "{error}");
    let hint = error["hint"].as_str().unwrap();
    assert_eq!(hint.matches("Raise this field").count(), 1, "{hint}");
    assert!(hint.ends_with("fit together before saving."), "{hint}");
}

/// An open 3D map that names a script follows its rename as a closed one does, as an unsaved
/// edit that undoing the rename takes back.
#[test]
fn an_open_3d_map_follows_a_renamed_script() {
    const SKY: &str = "scenes/sky.scene.json";
    const GUIDE: &str = "behaviors/guide.pscript";
    let (project, _) = with_3d_files();
    let root = project.path();
    let mut map = serde_json::to_value(SceneDocument::new_3d("Sky")).unwrap();
    map["entities"] = json!({"1":{"id":1,"components":{"patina.behavior":{"asset":GUIDE}}}});
    map["next_entity_id"] = json!(2);
    let text = map.to_string();
    fs::write(root.join(SKY), &text).unwrap();
    let mut c = Client::launch(super::command(root, SKY, true));
    let named = |c: &mut Client| {
        let entity = c.call("entity_get", json!({"entity":"1"}), true);
        entity["components"]["patina.behavior"]["asset"].clone()
    };
    let args = json!({"op":"rename","path":GUIDE,"new_name":"mentor","expected_revision":"0","dry_run":false});
    let done = c.call("project_file_edit", args, true);
    assert_eq!(named(&mut c), "behaviors/mentor.pscript", "{done}");
    assert_eq!(fs::read_to_string(root.join(SKY)).unwrap(), text);
    let files = c.call("project_files", json!({}), true);
    let undo = json!({"op":"undo","expected_revision":files["revision"],"dry_run":false});
    c.call("project_file_edit", undo, true);
    assert_eq!(named(&mut c), GUIDE);
}

/// An agent reads the angles of a 3D rotation as Studio shows them, on a map's object and in a
/// prefab's draft, and a 2D map's flat angle has none.
#[test]
fn an_agent_reads_the_angles_of_a_3d_rotation() {
    let project = meadowbrook_copy();
    let root = project.path();
    let mut map = SceneDocument::new_3d("Turned");
    let turned = json!([
        0.0,
        std::f32::consts::FRAC_1_SQRT_2,
        0.0,
        std::f32::consts::FRAC_1_SQRT_2
    ]);
    let mut sign = PrefabDocument::new_3d("sign", "Sign", "Props");
    for components in [
        &mut sign.components,
        &mut map
            .entities
            .entry(engine_scene::SceneEntityId(1))
            .or_insert_with(|| serde_json::from_value(json!({"id":1,"components":{}})).unwrap())
            .components,
    ] {
        components.insert("engine.transform".into(), json!({"rotation_xyzw":turned}));
    }
    map.next_entity_id = 2;
    fs::write(
        root.join("scenes/turned.scene.json"),
        map.to_json_pretty().unwrap(),
    )
    .unwrap();
    fs::create_dir_all(root.join("prefabs")).unwrap();
    fs::write(
        root.join("prefabs/sign.prefab.json"),
        sign.to_json_pretty().unwrap(),
    )
    .unwrap();
    let mut c = Client::launch(super::command(root, "scenes/turned.scene.json", true));
    let entity = c.call("entity_get", json!({"entity":"1"}), true);
    let prefab = c.call(
        "prefab_read",
        json!({"path":"prefabs/sign.prefab.json"}),
        true,
    );
    for read in [entity, prefab] {
        let angles = read["euler_yxz_deg"]["engine.transform"]["rotation_xyzw"]
            .as_array()
            .unwrap_or_else(|| panic!("no angles: {read}"));
        let [yaw, pitch, roll] = [0, 1, 2].map(|k| angles[k].as_f64().unwrap());
        assert!((yaw - 90.0).abs() < 1e-3, "{read}");
        assert!(pitch.abs() < 1e-3 && roll.abs() < 1e-3, "{read}");
    }
    // Written in degrees, it reads back in degrees.
    let edits = json!([{"op":"component.set_euler_yxz_deg","entity":"1","component":"engine.transform","field":"rotation_xyzw","value":[30.0, 0.0, 0.0]}]);
    c.call("transaction_apply", transaction(edits, false), true);
    let entity = c.call("entity_get", json!({"entity":"1"}), true);
    let yaw = &entity["euler_yxz_deg"]["engine.transform"]["rotation_xyzw"][0];
    assert!((yaw.as_f64().unwrap() - 30.0).abs() < 1e-3, "{entity}");
    drop(c);

    let mut c = open(root, false);
    let page = c.call("scene_summary", json!({}), true);
    let id = page["entities"][0].clone();
    let entity = c.call("entity_get", json!({"entity":id}), true);
    assert!(entity.get("euler_yxz_deg").is_none(), "{entity}");
}

/// A standalone session refuses to project a 3D map as Studio does, previewed or applied, and
/// names the operation at fault; the 3D camera still turns the view.
#[test]
fn a_standalone_3d_map_has_no_projection_to_set() {
    let (project, files) = with_3d_files();
    let root = project.path();
    let mut c = Client::launch(super::command(root, files[0].0, true));
    let before = c.call("viewport", json!({}), true);
    let edit = |before: &Value, ops: Value, dry_run: bool| json!({"expected_revision":before["revision"],"expected_view_revision":before["view_revision"],"dry_run":dry_run,"ops":ops});
    let project_it = json!({"op":"viewport.set_projection","projection":"isometric_2_to_1"});
    let turn = json!({"op":"viewport.set_camera_3d","camera":{"yaw_rad":0.5}});
    for (ops, path) in [
        (json!([project_it]), "ops[0].projection"),
        (json!([turn, project_it]), "ops[1].projection"),
    ] {
        for dry_run in [true, false] {
            let error = c.call("viewport", edit(&before, ops.clone(), dry_run), false);
            assert_eq!(error["code"], "space_unsupported", "{error}");
            assert_eq!(error["path"], path, "{error}");
            assert_eq!(
                (&error["expected"], &error["got"]),
                (&json!("a 2D scene"), &json!("a 3D scene"))
            );
            assert!(
                error["hint"]
                    .as_str()
                    .unwrap()
                    .contains("viewport.set_camera_3d")
            );
        }
    }
    let after = c.call("viewport", json!({}), true);
    for key in ["view_revision", "projection", "camera_3d", "can_undo"] {
        assert_eq!(after[key], before[key], "{key}");
    }
    let done = c.call("viewport", edit(&before, json!([turn]), false), true);
    assert_eq!(done["camera_3d"]["yaw_rad"], 0.5, "{done}");
    drop(c);
    // A 2D map still takes it.
    let mut c = open(root, true);
    let before = c.call("viewport", json!({}), true);
    let done = c.call("viewport", edit(&before, json!([project_it]), false), true);
    assert_eq!(done["projection"], "isometric_2_to_1", "{done}");
}

/// The published edit schema takes a position of two or three numbers, and only two for what a
/// 2D map alone holds, in the short list and in full.
#[test]
fn the_edit_schema_takes_2d_and_3d_positions() {
    let project = meadowbrook_copy();
    let mut c = open(project.path(), true);
    let listed = c.rpc("tools/list", json!({}));
    let tools = listed["result"]["tools"].as_array().unwrap();
    let input = &tools
        .iter()
        .find(|t| t["name"] == "transaction_apply")
        .unwrap()["inputSchema"];
    let edits = input["properties"]["edits"]["items"]["oneOf"]
        .as_array()
        .unwrap();
    for (op, key, most) in [
        ("entity.spawn", "position", 3),
        ("entities.move", "delta", 3),
        ("sprite.place", "position", 2),
        ("tilemap.place", "position", 2),
    ] {
        let edit = edits
            .iter()
            .find(|e| e["properties"]["op"]["const"] == op)
            .unwrap();
        let at = &edit["properties"][key];
        let shared = at["$ref"]
            .as_str()
            .and_then(|r| input.pointer(r.trim_start_matches('#')))
            .unwrap_or(at);
        assert_eq!(shared["minItems"], 2, "{op}: {at}");
        // A `maxItems` beside a `$ref` narrows it.
        let limit = at.get("maxItems").unwrap_or(&shared["maxItems"]);
        assert_eq!(limit, most, "{op}: {at}");
    }
}

/// What a refused edit of a 3D map says it wants, and got, is the 3D field's.
#[test]
fn a_refused_3d_edit_names_the_field_at_fault_and_its_3d_bounds() {
    let project = meadowbrook_copy();
    let mut c = open(project.path(), true);
    let call = |c: &mut Client, args: Value| c.call("project_file_edit", args, true);
    call(
        &mut c,
        json!({"op":"new_scene","new_name":"Yard","space":"3d","expected_revision":"0","dry_run":false}),
    );
    call(
        &mut c,
        json!({"op":"open","path":"scenes/yard.scene.json","expected_revision":"0","dry_run":false}),
    );
    let info = c.call("session_info", json!({}), true);
    let refused = |c: &mut Client, edits: Value| {
        let args = json!({"expected_revision":info["revision"],"label":"Try","dry_run":true,"edits":edits});
        c.call("transaction_apply", args, false)
    };
    let set = |component: &str, field: &str, value: Value| json!({"op":"component.set","entity":"1","component":component,"field":field,"value":value});
    // A delta is refused by its 3D schema.
    let error = refused(
        &mut c,
        json!([{"op":"entities.move","entities":["1"],"delta":[1.0,0.0]}]),
    );
    assert_eq!(
        (&error["path"], &error["got"], &error["detail"]),
        (
            &json!("edits[0].delta"),
            &json!([1.0, 0.0]),
            &json!({"code":"position_arity","space":"3d","count":3})
        ),
        "{error}"
    );
    assert_eq!(error["expected"]["minItems"], 3, "{error}");
    // A new camera with `near` beyond the default far plane names that default.
    let error = refused(
        &mut c,
        json!([{"op":"entity.spawn","position":[0.0,0.0,0.0],"components":{"engine.camera3d":{"near":300.0}}}]),
    );
    assert_eq!(
        error["path"], "edits[0].components.engine.camera3d.far",
        "{error}"
    );
    assert_eq!(error["detail"]["code"], "field_order_violation", "{error}");
    assert!(error["got"].is_number(), "{error}");
    // The camera's far plane is 250 m, and `near` is what the agent set.
    let error = refused(
        &mut c,
        json!([set("engine.camera3d", "near", json!(300.0))]),
    );
    assert_eq!(error["path"], "edits[0].engine.camera3d.far", "{error}");
    assert_eq!(error["got"], 250.0, "{error}");
    let error = refused(
        &mut c,
        json!([set("engine.transform", "scale_xy", json!("big"))]),
    );
    let bounds = error["expected"].to_string();
    assert!(bounds.contains("0.001"), "{error}");
    let listing = c.call("project_files", json!({}), true);
    // A 2D component is refused as one, even on an object made from a 3D prefab.
    call(
        &mut c,
        json!({"op":"create","path":"post.prefab.json","space":"3d","expected_revision":listing["revision"],"dry_run":false}),
    );
    let spawn = json!([{"op":"entity.spawn","prefab":"post","position":[0.0,0.0,0.0]}]);
    let args =
        json!({"expected_revision":info["revision"],"label":"Place","dry_run":false,"edits":spawn});
    let placed = c.call("transaction_apply", args, true);
    let mut paint = set(
        "engine.material2d",
        "material",
        json!("materials/a.material.json"),
    );
    paint["entity"] = json!("4");
    let args = json!({"expected_revision":placed["revision"],"label":"Try","dry_run":true,"edits":[paint]});
    let error = c.call("transaction_apply", args, false);
    assert!(
        error["path"]
            .as_str()
            .unwrap()
            .contains("engine.material2d"),
        "{error}"
    );
    assert_eq!(error["detail"]["code"], "space_unsupported", "{error}");
}
