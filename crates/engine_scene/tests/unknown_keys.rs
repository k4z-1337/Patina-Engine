//! A scene keeps the keys this Patina does not know through load and save (`extra` on the
//! document, its tile layers and its entities), and known fields are always written from the
//! typed fields.
use engine_scene::{SceneDocument, SceneEntityId};
use serde_json::{Value, json};

fn map() -> Value {
    let mut doc = SceneDocument::new_template("Kept", 32);
    let id = doc.allocate_entity_id();
    doc.entities.insert(
        id,
        engine_scene::EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            components: [("engine.name".to_owned(), json!({"value": "Post"}))].into(),
        },
    );
    let mut v = serde_json::to_value(&doc).unwrap();
    v["x_top"] = json!({"nested": [1, {"deep": true}]});
    v["tile_layers"][1]["x_layer"] = json!(-3);
    v["entities"][id.0.to_string()]["x_entity"] = json!("tag");
    v
}

#[test]
fn unknown_keys_survive_load_and_save_at_every_level() {
    let original = map();
    let doc = SceneDocument::from_json(&original.to_string()).unwrap();
    assert_eq!(doc.extra["x_top"], original["x_top"]);
    assert_eq!(doc.tile_layers[1].extra["x_layer"], -3);
    assert_eq!(doc.entities[&SceneEntityId(1)].extra["x_entity"], "tag");
    let saved = doc.to_json_pretty().unwrap();
    let back: Value = serde_json::from_str(&saved).unwrap();
    assert_eq!(back, original, "nothing dropped, nothing changed");
    // A second load and save writes the same bytes.
    let again = SceneDocument::from_json(&saved).unwrap();
    assert_eq!(again, doc);
    assert_eq!(again.to_json_pretty().unwrap(), saved);
}

#[test]
fn an_edit_to_a_known_field_is_saved_beside_the_kept_keys() {
    let mut doc = SceneDocument::from_json(&map().to_string()).unwrap();
    doc.name = "Edited".to_owned();
    doc.tile_layers[1].visible = false;
    let back: Value = serde_json::from_str(&doc.to_json_pretty().unwrap()).unwrap();
    assert_eq!(back["name"], "Edited");
    assert_eq!(back["tile_layers"][1]["visible"], false);
    assert_eq!(back["x_top"], map()["x_top"]);
    assert_eq!(back["tile_layers"][1]["x_layer"], -3);
}

/// A prefab with keys this Patina does not know at every level the format has: the document,
/// a field inside a component and a whole component.
#[cfg(not(target_family = "wasm"))]
fn prefab() -> Value {
    let doc = engine_scene::PrefabDocument::new("npc.kept", "Kept", "Characters")
        .with_component("engine.name", json!({"value": "Post"}));
    let mut v = serde_json::to_value(&doc).unwrap();
    v["x_tool"] = json!({"made_by": "prefab-kit", "rev": [1, 2]});
    v["x_count"] = json!(12345678901234567890u64);
    v["components"]["engine.name"]["x_note"] = json!(0.25);
    v["components"]["x.custom"] = json!({"v": 1});
    v
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn a_prefab_keeps_unknown_keys_through_load_and_save() {
    use engine_scene::PrefabDocument;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("kept.prefab.json");
    let original = prefab();
    let doc = PrefabDocument::from_json(&original.to_string()).unwrap();
    doc.save_to_path(&file).unwrap();
    let saved = std::fs::read_to_string(&file).unwrap();
    let back: Value = serde_json::from_str(&saved).unwrap();
    assert_eq!(back, original, "nothing dropped, nothing changed");
    // Known fields first, in their declared order.
    assert!(saved.starts_with(&format!(
        "{{\n  \"schema_version\": {},\n  \"prefab_id\":",
        engine_scene::PREFAB_SCHEMA_VERSION
    )));
    // A second load and save writes the same bytes.
    let again = PrefabDocument::from_json(&saved).unwrap();
    assert_eq!(again, doc);
    again.save_to_path(&file).unwrap();
    assert_eq!(std::fs::read_to_string(&file).unwrap(), saved);
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn a_prefab_edit_is_saved_beside_the_kept_keys_and_a_kept_key_never_shadows_it() {
    use engine_scene::PrefabDocument;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("kept.prefab.json");
    let mut doc = PrefabDocument::from_json(&prefab().to_string()).unwrap();
    doc.display_name = "Edited".to_owned();
    doc.thumbnail = Some("thumbs/kept.png".to_owned());
    doc.save_to_path(&file).unwrap();
    let text = std::fs::read_to_string(&file).unwrap();
    let back: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(back["display_name"], "Edited");
    assert_eq!(back["thumbnail"], "thumbs/kept.png");
    for key in ["x_tool", "x_count"] {
        assert_eq!(back[key], prefab()[key], "{key}");
    }
    assert_eq!(back["components"], prefab()["components"]);
    assert_eq!(text.matches("\"display_name\"").count(), 1);
}

#[test]
fn a_prefab_from_a_newer_patina_or_unparseable_is_still_refused() {
    let mut v = serde_json::to_value(engine_scene::PrefabDocument::new("p", "P", "Props")).unwrap();
    v["x_tool"] = json!(1);
    v["schema_version"] = json!(99);
    assert!(matches!(
        engine_scene::PrefabDocument::from_json(&v.to_string()),
        Err(engine_scene::SceneSdkError::UnsupportedSchemaVersion { found: 99, .. })
    ));
    v["schema_version"] = json!(1);
    v["display_name"] = json!(7);
    assert!(engine_scene::PrefabDocument::from_json(&v.to_string()).is_err());
    assert!(engine_scene::PrefabDocument::from_json("{\"schema_version\": 1,").is_err());
}
