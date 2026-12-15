//! A tile surface filter selects tiles of the Aseprite tilemap on its own entity, which is how
//! the exported game binds it. On an entity without one the game would draw nothing with it, so
//! export refuses it and validation says so in the same words, in Studio and over MCP, naming
//! the entity. On an Aseprite tilemap it validates and exports as before.
use super::export_transforms::{export, studio_export_in_folder};
use super::meadowbrook::{meadowbrook_copy, open};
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
        "engine.tile_surface_filter": {"layer": "", "tile_id": -1},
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
            "Scene entity {entity} has a tile surface filter, which applies only to an Aseprite tilemap on the same entity; it is not bound to the painted map yet. Add an Aseprite tilemap to this entity, or remove its tile surface filter."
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
