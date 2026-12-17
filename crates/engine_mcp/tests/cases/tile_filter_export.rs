//! Both tile surface targets use the same validation, export and reflected edits in each host.
use super::export_transforms::{export, studio_export_in_folder};
use super::meadowbrook::{meadowbrook_copy, open};
use super::tileset_export::{bind_and_paint, write_tileset};
use engine_scene::material::TILE_FILTER;
use engine_scene::preview::TILE_FILTER_UNBOUND;
use serde_json::{Value, json};
use std::{fs, path::Path};

/// testdata's ink surface material and Aseprite tilemap, in the project at `root`.
pub(super) fn write_assets(root: &Path) {
    let testdata = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata");
    fs::create_dir_all(root.join("materials")).unwrap();
    fs::create_dir_all(root.join("art")).unwrap();
    fs::copy(
        testdata.join("materials/ink.wgsl"),
        root.join("materials/ink.wgsl"),
    )
    .unwrap();
    let mut def: Value =
        serde_json::from_slice(&fs::read(testdata.join("materials/ink.material.json")).unwrap())
            .unwrap();
    def["shader"] = json!("materials/ink.wgsl");
    fs::write(root.join("materials/ink.material.json"), def.to_string()).unwrap();
    fs::copy(
        testdata.join("aseprite/tilemap.aseprite"),
        root.join("art/tilemap.aseprite"),
    )
    .unwrap();
}

/// A dyed material and a filter selecting every tile, with `extra` components beside them.
fn dyed(extra: &[(&str, Value)]) -> Value {
    let mut components = json!({
        "engine.material2d": {"material": "materials/ink.material.json",
            "overrides": {"color": [0.1, 0.6, 0.7, 1.0]}},
        "engine.tile_surface_filter": {"target": "entity", "layer": "", "tile_id": -1},
    });
    for (name, value) in extra {
        components[*name] = value.clone();
    }
    components
}

/// Meadowbrook with an entity "Weave" holding `components`, saved over MCP. Returns the
/// saved revision.
fn spawn_and_save(c: &mut super::Client, components: Value) -> String {
    c.call(
        "transaction_apply",
        json!({"expected_revision": "0", "label": "Weave", "dry_run": false, "edits": [
            {"op": "entity.spawn", "position": [64.0, 64.0], "name": "Weave",
             "components": components}]}),
        true,
    );
    c.call("scene_save", json!({"expected_revision": "1"}), true);
    "1".to_owned()
}

fn unbound(problems: &Value) -> Vec<Value> {
    problems["problems"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["code"] == TILE_FILTER_UNBOUND)
        .cloned()
        .collect()
}

fn studio_unbound(root: &Path) -> Vec<Value> {
    let mut studio = super::uncompilable_script::studio(root);
    studio.refresh_validation();
    super::uncompilable_script::studio_problems(&studio)
        .into_iter()
        .filter(|p| p["code"] == TILE_FILTER_UNBOUND)
        .collect()
}

#[test]
fn a_tile_filter_without_an_aseprite_tilemap_is_refused_in_both_hosts() {
    let project = meadowbrook_copy();
    let root = project.path();
    write_assets(root);
    let mut c = open(root, true);
    let revision = spawn_and_save(&mut c, dyed(&[]));
    let validated = unbound(&c.call("scene_validate", json!({}), true));
    assert_eq!(validated.len(), 1, "{validated:?}");
    let problem = &validated[0];
    assert_eq!(problem["severity"], "error");
    let entity = problem["entity"].as_str().unwrap().to_owned();
    let message = problem["message"].as_str().unwrap().to_owned();
    assert_eq!(
        message,
        format!(
            "Scene entity {entity} targets its own tilemap but has no Aseprite tilemap. Add an Aseprite tilemap, target a painted layer with its own tileset, or remove the filter."
        )
    );
    // Export refuses it in the same words, planned or not, and writes nothing.
    let issue = export(&mut c, &revision, true);
    super::export_issues::check_issue(&issue, "export_tile_filter_unbound");
    assert_eq!(issue["entity"], entity);
    assert_eq!(issue["component"], engine_scene::material::TILE_FILTER);
    assert_eq!(issue["message"], message);
    assert_eq!(export(&mut c, &revision, false), issue);
    drop(c);
    // Studio's Problems list says the same, and its Export window refuses it alike.
    assert_eq!(studio_unbound(root), validated);
    assert_eq!(studio_export_in_folder(root), Err(message));
    assert!(!root.join("exports").exists(), "nothing is written");
}

#[test]
fn a_tile_filter_on_its_own_aseprite_tilemap_validates_and_exports() {
    let project = meadowbrook_copy();
    let root = project.path();
    write_assets(root);
    let mut c = open(root, true);
    let tilemap = json!({"source": "art/tilemap.aseprite", "frame": 0, "include_hidden": false});
    let components = dyed(&[("engine.aseprite_tilemap", tilemap)]);
    let revision = spawn_and_save(&mut c, components.clone());
    assert_eq!(
        unbound(&c.call("scene_validate", json!({}), true)),
        Vec::<Value>::new()
    );
    let receipt = export(&mut c, &revision, false);
    assert_eq!(receipt["message"], Value::Null, "{receipt}");
    drop(c);
    let dir = root.join(receipt["directory"].as_str().unwrap());
    let game: Value =
        serde_json::from_slice(&fs::read(dir.join("assets/scene.json")).unwrap()).unwrap();
    let weave = game["scene"]["entities"]
        .as_object()
        .unwrap()
        .values()
        .find(|e| e["components"].get("engine.tile_surface_filter").is_some())
        .expect("the filtered tilemap is exported");
    for name in [
        "engine.aseprite_tilemap",
        "engine.material2d",
        "engine.tile_surface_filter",
    ] {
        assert_eq!(weave["components"][name], components[name], "{name}");
    }
    assert!(
        game["manifest"]["files"]
            .get("art/tilemap.aseprite")
            .is_some()
    );
    assert_eq!(studio_unbound(root), Vec::<Value>::new());
    let studio = studio_export_in_folder(root).unwrap();
    assert_eq!(studio["directory"], receipt["directory"], "{studio}");
}

fn painted(layer: &str, cell: i32) -> Value {
    let mut components = dyed(&[]);
    components[TILE_FILTER] = json!({"target": "painted_map", "layer":layer, "tile_id":cell});
    json!({"op":"entity.spawn","name":"Dye","position":[64.0,64.0],"components":components})
}

#[test]
fn painted_target_is_reflected_validated_and_undoable_as_one_transaction() {
    let project = meadowbrook_copy();
    let root = project.path();
    write_assets(root);
    write_tileset(root);
    let mut c = open(root, true);
    let fields = c.call("schema_describe", json!({"component":TILE_FILTER}), true);
    let field = |name: &str| {
        fields["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["key"] == name)
            .unwrap()
    };
    assert_eq!(field("target")["default"], "entity");
    assert_eq!(
        field("target")["schema"]["enum"],
        json!(["entity", "painted_map"])
    );
    assert_eq!(field("tile_id")["schema"]["minimum"], -1);
    for query in ["painted map", "painted_map"] {
        let docs = c.call("docs_search", json!({"query":query}), true);
        assert!(
            docs["matches"]
                .as_array()
                .unwrap()
                .iter()
                .any(|hit| hit["component"] == TILE_FILTER && hit["field"] == "target"),
            "{docs}"
        );
    }
    let revision = bind_and_paint(&mut c, vec![]);
    let edit = |dry_run: bool, target: &str| {
        json!({
            "expected_revision":revision, "label":"Select Decor", "dry_run":dry_run,
            "edits":[
                {"op":"component.set","entity":"2","component":"engine.material2d","field":"material","value":"materials/ink.material.json"},
                {"op":"component.set","entity":"2","component":TILE_FILTER,"field":"layer","value":"Decor"},
                {"op":"component.set","entity":"2","component":TILE_FILTER,"field":"tile_id","value":5},
                {"op":"component.set","entity":"2","component":TILE_FILTER,"field":"target","value":target}
            ]
        })
    };
    let read = |c: &mut super::Client| {
        c.call("entity_get", json!({"entity":"2"}), true)["components"].clone()
    };
    let original = read(&mut c);
    for dry_run in [true, false] {
        let bad = c.call("transaction_apply", edit(dry_run, "starter"), false);
        assert!(bad["path"].as_str().unwrap().ends_with(".target"), "{bad}");
        assert_eq!(bad["got"], "starter");
        assert_eq!(read(&mut c), original);
    }
    let plan = c.call("transaction_apply", edit(true, "painted_map"), true);
    assert_eq!(plan["revision"], revision);
    assert_eq!(read(&mut c), original);
    let applied = c.call("transaction_apply", edit(false, "painted_map"), true);
    assert_eq!(applied["revision"], "2");
    let selected = read(&mut c);
    assert_eq!(
        selected[TILE_FILTER],
        json!({"target":"painted_map","layer":"Decor","tile_id":5})
    );
    let problems = c.call("scene_validate", json!({}), true);
    assert_eq!(problems["problems"], json!([]), "{problems}");
    c.call("undo", json!({"expected_revision":"2"}), true);
    assert_eq!(read(&mut c), original);
    c.call("redo", json!({"expected_revision":"3"}), true);
    assert_eq!(read(&mut c), selected);
    c.call("scene_save", json!({"expected_revision":"4"}), true);
    assert_eq!(export(&mut c, "4", true)["ready"], true);
    let receipt = export(&mut c, "4", false);
    let dir = root.join(receipt["directory"].as_str().unwrap());
    let game: Value =
        serde_json::from_slice(&fs::read(dir.join("assets/scene.json")).unwrap()).unwrap();
    assert_eq!(
        game["scene"]["entities"]["2"]["components"][TILE_FILTER],
        selected[TILE_FILTER]
    );
    assert_eq!(
        game["scene"]["schema_version"],
        engine_scene::SCENE_SCHEMA_VERSION
    );
    drop(c);
    let studio = super::uncompilable_script::studio(root);
    assert_eq!(
        studio
            .resolve_effective_components(engine_scene::SceneEntityId(2))
            .unwrap()[TILE_FILTER],
        selected[TILE_FILTER]
    );
    assert_eq!(
        studio_export_in_folder(root).unwrap()["directory"],
        receipt["directory"]
    );
}

#[test]
fn painted_filter_refusals_match_in_studio_and_mcp_before_writing() {
    for (layer, tile, reason, field) in [
        ("", -1, "empty_layer", "layer"),
        ("Unknown", 0, "unknown_layer", "layer"),
        ("Ground", -1, "starter", "layer"),
        ("Decor", 6, "out_of_range", "tile_id"),
        ("Decor", 0, "duplicate", "target"),
    ] {
        let project = meadowbrook_copy();
        let root = project.path();
        write_assets(root);
        write_tileset(root);
        let mut c = open(root, true);
        let mut edits = vec![painted(layer, tile)];
        if reason == "duplicate" {
            edits.push(
                json!({"op":"layer.tileset.set","layer":"Ground","path":"../tiles/props.png"}),
            );
            edits.push(painted("Ground", -1));
        }
        let revision = bind_and_paint(&mut c, edits);
        let validation = c.call("scene_validate", json!({}), true);
        let code = format!("scene.tile_filter_{reason}");
        let matching: Vec<_> = validation["problems"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["code"] == code)
            .collect();
        assert_eq!(matching.len(), 1, "{code}: {validation}");
        let problem = matching[0];
        assert_eq!(problem["severity"], "error");
        let issue = export(&mut c, &revision, true);
        super::export_issues::check_issue(&issue, &format!("export_tile_filter_{reason}"));
        assert_eq!(issue["component"], TILE_FILTER);
        for key in ["message", "entity"] {
            assert_eq!(issue[key], problem[key], "{issue}");
        }
        for key in ["code", "expected", "got", "hint"] {
            assert_eq!(issue[key], problem["finding"][key], "{issue}");
        }
        assert_eq!(
            problem["finding"]["path"],
            format!(
                "{}/components/{TILE_FILTER}/{field}",
                issue["path"].as_str().unwrap()
            )
        );
        assert_eq!(export(&mut c, &revision, false), issue);
        drop(c);
        let mut studio = super::uncompilable_script::studio(root);
        studio.refresh_validation();
        assert!(super::uncompilable_script::studio_problems(&studio).contains(problem));
        assert_eq!(
            studio_export_in_folder(root),
            Err(issue["message"].as_str().unwrap().into())
        );
        assert!(!root.join("exports").exists());
    }
}
