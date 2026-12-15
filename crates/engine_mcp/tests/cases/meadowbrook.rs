//! The Meadowbrook starter template, driven by an agent over MCP alone.
use super::{Client, command};
use serde_json::{Value, json};
use std::{fs, path::Path};

/// A fresh copy of the template that ships in every download.
pub(crate) fn meadowbrook_copy() -> tempfile::TempDir {
    let template = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/distribution/templates/Meadowbrook");
    let temp = tempfile::tempdir().unwrap();
    let mut stack = vec![template.clone()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            let to = temp.path().join(path.strip_prefix(&template).unwrap());
            if path.is_dir() {
                fs::create_dir_all(&to).unwrap();
                stack.push(path);
            } else {
                fs::create_dir_all(to.parent().unwrap()).unwrap();
                fs::copy(&path, &to).unwrap();
            }
        }
    }
    temp
}

pub(crate) fn open(project: &Path, write: bool) -> Client {
    Client::launch(command(project, "scenes/meadowbrook.scene.json", write))
}

#[test]
fn agents_can_inspect_and_edit_meadowbrooks_starter_components() {
    let project = meadowbrook_copy();
    let mut c = open(project.path(), true);
    for component in [
        "sample.npc",
        "sample.prop",
        "sample.player_spawn",
        "patina.behavior",
    ] {
        let schema = c.call("schema_describe", json!({ "component": component }), true);
        assert_eq!(schema["component"], component);
        assert!(!schema["fields"].as_array().unwrap().is_empty(), "{schema}");
    }
    let hits = c.call("docs_search", json!({ "query": "patrol" }), true);
    assert!(hits.to_string().contains("sample.npc"), "{hits}");
    // Rename the guide on its prefab instance, as Studio's Inspector does.
    let edit = |dry_run: bool, value: &str| {
        json!({
            "expected_revision": "0",
            "label": "Rename the guide",
            "dry_run": dry_run,
            "edits": [{
                "op": "component.set",
                "entity": "2",
                "component": "sample.npc",
                "field": "display_name",
                "value": value,
            }],
        })
    };
    c.call("transaction_apply", edit(true, "Rowan the Guide"), true);
    let applied = c.call("transaction_apply", edit(false, "Rowan the Guide"), true);
    assert_eq!(applied["revision"], "1", "{applied}");
    let got = c.call("entity_get", json!({ "entity": "2" }), true);
    assert_eq!(
        got["components"]["sample.npc"]["display_name"],
        "Rowan the Guide"
    );
    c.call("undo", json!({ "expected_revision": "1" }), true);
    let got: Value = c.call("entity_get", json!({ "entity": "2" }), true);
    assert!(got["components"].get("sample.npc").is_none(), "{got}");
}

/// Synthetic web player files, enough for export to package.
pub(crate) fn stub_web_player(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    for name in [
        "index.html",
        "authored_scene.js",
        "icon-192.png",
        "icon-512.png",
        "manifest.webmanifest",
    ] {
        fs::write(dir.join(name), name).unwrap();
    }
    fs::write(dir.join("authored_scene_bg.wasm"), b"\0asm\x01\0\0\0demo").unwrap();
}

#[test]
fn painted_starter_tiles_export_with_the_starter_art() {
    let project = tempfile::tempdir().unwrap();
    let templates = tempfile::tempdir().unwrap();
    stub_web_player(templates.path());
    engine_scene::SceneDocument::new_template("Paint", 32)
        .save_to_path(&project.path().join("paint.scene.json"))
        .unwrap();
    let mut cmd = command(project.path(), "paint.scene.json", true);
    cmd.env("PATINA_WEB_PLAYER", templates.path());
    let mut c = Client::launch(cmd);
    let mut edits = Vec::new();
    for y in 0..4 {
        for x in 0..6 {
            let tile = if y == 2 { 3 } else { 1 };
            edits.push(json!({"op":"tile.paint","layer":"Ground","cell":[x,y],"tile":tile}));
        }
        edits.push(json!({"op":"tile.paint","layer":"Collision","cell":[5,y],"tile":8}));
    }
    edits.push(
        json!({"op":"entity.spawn","position":[32.0,32.0],"name":"Hero","prefab":"player.spawn"}),
    );
    edits.push(
        json!({"op":"entity.spawn","position":[96.0,32.0],"name":"Rowan","prefab":"npc.ranger"}),
    );
    let painted = c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Paint a field","dry_run":false,"edits":edits}),
        true,
    );
    assert_eq!(painted["revision"], "1");
    let out = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"1"}),
        true,
    );
    let dir = project.path().join(out["directory"].as_str().unwrap());
    let atlas = fs::read(dir.join("assets/patina/starter_atlas.png")).unwrap();
    assert_eq!(
        atlas,
        engine_scene::starter_art::atlas_png().unwrap(),
        "the starter art Studio draws"
    );
    let scene: Value =
        serde_json::from_slice(&fs::read(dir.join("assets/scene.json")).unwrap()).unwrap();
    assert_eq!(
        scene["manifest"]["files"]["patina/starter_atlas.png"],
        "patina/starter_atlas.png"
    );
    // Starter actors export flattened, with the components the player draws them from.
    let entities = scene["scene"]["entities"].as_object().unwrap();
    let with = |component: &str| {
        entities
            .values()
            .filter(|e| e["components"].get(component).is_some())
            .count()
    };
    assert_eq!(with("sample.player_spawn"), 1);
    assert_eq!(with("sample.npc"), 1);
    assert!(
        entities
            .values()
            .any(|e| e["components"]["sample.npc"]["look"] == "guide")
    );
    assert!(
        entities
            .values()
            .all(|e| e.get("prefab").is_none_or(Value::is_null))
    );
    let layers = scene["scene"]["tile_layers"].as_array().unwrap();
    assert!(
        layers
            .iter()
            .any(|l| l["name"] == "Collision" && !l["chunks"].as_object().unwrap().is_empty())
    );

    // A layer painted from its own tileset image exports that image; a missing one is refused,
    // naming the layer and the file.
    drop(c);
    let mut doc = engine_scene::SceneDocument::new_template("Own tiles", 32);
    let ground = doc.layer_mut("Ground").unwrap();
    ground.tileset_rel_path = Some("tiles/own.png".into());
    ground.set_tile(glam::IVec2::ZERO, 1).unwrap();
    doc.save_to_path(&project.path().join("own.scene.json"))
        .unwrap();
    let mut cmd = command(project.path(), "own.scene.json", true);
    cmd.env("PATINA_WEB_PLAYER", templates.path());
    let mut c = Client::launch(cmd);
    let refused = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"0"}),
        false,
    );
    assert!(
        refused["message"]
            .as_str()
            .is_some_and(|m| m.starts_with("Layer Ground: tileset tiles/own.png: ")),
        "{refused}"
    );
}

#[test]
fn meadowbrook_exports_with_its_guide_script_and_a_broken_script_is_refused() {
    let project = meadowbrook_copy();
    let templates = tempfile::tempdir().unwrap();
    stub_web_player(templates.path());
    let mut cmd = command(project.path(), "scenes/meadowbrook.scene.json", true);
    cmd.env("PATINA_WEB_PLAYER", templates.path());
    let mut c = Client::launch(cmd);
    let out = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"0"}),
        true,
    );
    let dir = project.path().join(out["directory"].as_str().unwrap());
    let scene: Value =
        serde_json::from_slice(&fs::read(dir.join("assets/scene.json")).unwrap()).unwrap();
    let guide = fs::read_to_string(project.path().join("behaviors/guide.pscript")).unwrap();
    assert_eq!(scene["scripts"]["behaviors/guide.pscript"], guide);
    let entities = scene["scene"]["entities"].as_object().unwrap();
    assert_eq!(
        entities["2"]["components"]["patina.behavior"]["asset"],
        "behaviors/guide.pscript"
    );
    assert!(dir.join("assets/patina/starter_atlas.png").is_file());
    drop(c);

    // A script that does not compile stops the export and says where.
    fs::write(
        project.path().join("behaviors/guide.pscript"),
        guide.replace("say \"Welcome", "sayy \"Welcome"),
    )
    .unwrap();
    let mut cmd = command(project.path(), "scenes/meadowbrook.scene.json", true);
    cmd.env("PATINA_WEB_PLAYER", templates.path());
    let mut c = Client::launch(cmd);
    let refused = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"0"}),
        false,
    );
    assert!(
        refused
            .to_string()
            .contains("behaviors/guide.pscript line 7"),
        "{refused}"
    );
}

#[test]
fn colliders_point_lights_and_spot_lights_export() {
    let project = tempfile::tempdir().unwrap();
    let templates = tempfile::tempdir().unwrap();
    stub_web_player(templates.path());
    engine_scene::SceneDocument::new_template("Lit", 32)
        .save_to_path(&project.path().join("lit.scene.json"))
        .unwrap();
    let mut cmd = command(project.path(), "lit.scene.json", true);
    cmd.env("PATINA_WEB_PLAYER", templates.path());
    let mut c = Client::launch(cmd);
    let edits = json!([
        {"op":"tile.paint","layer":"Ground","cell":[0,0],"tile":1},
        {"op":"entity.spawn","position":[64.0,0.0],"name":"Fence","components":{
            "engine.collider2d":{"offset":[0,0],"size":[32,64],"sensor":false}}},
        {"op":"entity.spawn","position":[0.0,64.0],"name":"Lamp","components":{
            "engine.point_light2d":{"color":[1.0,0.7,0.3,1.0],"radius":64}}}
    ]);
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Light a field","dry_run":false,"edits":edits}),
        true,
    );
    let out = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"1"}),
        true,
    );
    let dir = project.path().join(out["directory"].as_str().unwrap());
    let scene: Value =
        serde_json::from_slice(&fs::read(dir.join("assets/scene.json")).unwrap()).unwrap();
    let entities = scene["scene"]["entities"].as_object().unwrap();
    let has = |c: &str| entities.values().any(|e| e["components"].get(c).is_some());
    assert!(has("engine.collider2d") && has("engine.point_light2d"));

    // A spot light exports with its cone, which bounds its glow in the game, and validation
    // finds nothing wrong with it.
    let cone = json!({"color":[1.0,0.9,0.6,1.0],"radius":60,"height":12,
        "direction":[1.0,0.0,0.0],"inner_deg":15,"outer_deg":25});
    let spot = json!([{"op":"entity.spawn","position":[0.0,0.0],"name":"Spot","components":{
        "engine.spot_light2d":cone}}]);
    c.call(
        "transaction_apply",
        json!({"expected_revision":"1","label":"Add a spot","dry_run":false,"edits":spot}),
        true,
    );
    let checked = c.call("scene_validate", json!({}), true);
    assert!(
        !checked.to_string().contains("spot"),
        "a spot light is no problem: {checked}"
    );
    let out = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"2"}),
        true,
    );
    let dir = project.path().join(out["directory"].as_str().unwrap());
    let scene: Value =
        serde_json::from_slice(&fs::read(dir.join("assets/scene.json")).unwrap()).unwrap();
    let exported = scene["scene"]["entities"]
        .as_object()
        .unwrap()
        .values()
        .find_map(|e| e["components"].get("engine.spot_light2d"))
        .expect("the spot light is exported");
    for field in ["radius", "height", "direction", "inner_deg", "outer_deg"] {
        assert_eq!(exported[field], cone[field], "{field}: {exported}");
    }
}

#[test]
fn a_material_exports_with_its_shader_and_an_invalid_one_is_refused() {
    let project = tempfile::tempdir().unwrap();
    let templates = tempfile::tempdir().unwrap();
    stub_web_player(templates.path());
    let root = project.path();
    fs::create_dir(root.join("materials")).unwrap();
    let ink = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/materials");
    fs::copy(ink.join("ink.wgsl"), root.join("materials/ink.wgsl")).unwrap();
    let mut def: Value =
        serde_json::from_slice(&fs::read(ink.join("ink.material.json")).unwrap()).unwrap();
    def["shader"] = json!("materials/ink.wgsl");
    fs::write(root.join("materials/ink.material.json"), def.to_string()).unwrap();
    engine_scene::SceneDocument::new_template("Dye", 32)
        .save_to_path(&root.join("dye.scene.json"))
        .unwrap();
    let mut cmd = command(root, "dye.scene.json", true);
    cmd.env("PATINA_WEB_PLAYER", templates.path());
    let mut c = Client::launch(cmd);
    let edits = json!([
        {"op":"tile.paint","layer":"Ground","cell":[0,0],"tile":1},
        {"op":"entity.spawn","position":[0.0,0.0],"name":"Dyed","prefab":"prop.signpost","components":{
            "engine.material2d":{"material":"materials/ink.material.json","overrides":{"color":[0.1,0.6,0.7,1.0]}}}}
    ]);
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Dye a sign","dry_run":false,"edits":edits}),
        true,
    );
    let out = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"1"}),
        true,
    );
    let dir = root.join(out["directory"].as_str().unwrap());
    let scene: Value =
        serde_json::from_slice(&fs::read(dir.join("assets/scene.json")).unwrap()).unwrap();
    for file in ["materials/ink.material.json", "materials/ink.wgsl"] {
        assert_eq!(scene["manifest"]["files"][file], file);
        assert_eq!(
            fs::read(dir.join("assets").join(file)).unwrap(),
            fs::read(root.join(file)).unwrap()
        );
    }

    // A definition that fails validation stops the export.
    def["stage"] = json!("post_sparkle");
    fs::write(root.join("materials/ink.material.json"), def.to_string()).unwrap();
    let refused = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"1"}),
        false,
    );
    assert!(
        refused.to_string().contains("materials/ink.material.json"),
        "{refused}"
    );
}

#[test]
fn a_read_only_dry_run_plans_the_meadowbrook_export_without_writing() {
    let project = meadowbrook_copy();
    let templates = tempfile::tempdir().unwrap();
    stub_web_player(templates.path());
    let mut cmd = command(project.path(), "scenes/meadowbrook.scene.json", false);
    cmd.env("PATINA_WEB_PLAYER", templates.path());
    let mut c = Client::launch(cmd);
    let plan = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"0","dry_run":true}),
        true,
    );
    assert_eq!(plan["dry_run"], true);
    assert_eq!(plan["ready"], true, "{plan}");
    assert_eq!(plan["target"], "web");
    assert_eq!(plan["scripts"], json!(["behaviors/guide.pscript"]));
    let scene: Value = serde_json::from_slice(
        &fs::read(project.path().join("scenes/meadowbrook.scene.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        plan["entities"],
        scene["entities"].as_object().unwrap().len()
    );
    assert!(plan["tile_layers"].as_u64().unwrap() >= 1);
    // Only the starter atlas: scripts travel inside scene.json.
    assert_eq!(plan["asset_count"], 1);
    assert!(plan["estimated_bytes"].as_u64().unwrap() > 0);
    assert!(
        !project.path().join("exports").exists(),
        "a dry run writes nothing"
    );

    // Without dry_run a read-only session may not export.
    let denied = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"0"}),
        false,
    );
    assert!(denied.to_string().contains("permission_denied"), "{denied}");
    drop(c);

    // A refusal points at the entity it is about.
    let mut cmd = command(project.path(), "scenes/meadowbrook.scene.json", true);
    cmd.env("PATINA_WEB_PLAYER", templates.path());
    let mut c = Client::launch(cmd);
    let out = c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Add a cutscene","dry_run":false,"edits":[
            {"op":"entity.spawn","position":[0.0,0.0],"name":"Cutscene","components":{
                "engine.timeline":{}}}]}),
        true,
    );
    let id = out["created_entities"][0].as_str().unwrap();
    let refused = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"1","dry_run":true}),
        false,
    );
    super::export_issues::check_issue(&refused, "export_component_unsupported");
    assert_eq!(refused["entity"], id);
    assert_eq!(refused["component"], "engine.timeline");
    assert!(refused["asset"].is_null());
    assert!(!project.path().join("exports").exists());
    assert_eq!(
        c.call(
            "scene_export",
            json!({"target":"web","expected_revision":"1"}),
            false
        ),
        refused,
    );
    assert!(!project.path().join("exports").exists());
}
