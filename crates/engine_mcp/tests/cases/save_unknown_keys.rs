//! Saving a map keeps the keys this Patina does not know, in Studio and over MCP alike, and both
//! write the same bytes through the one scene serializer (`SceneDocument::to_json_pretty`).
use super::meadowbrook::{meadowbrook_copy, open};
use engine_editor::StudioState;
use engine_scene::{SceneDocument, SceneEntityId};
use serde_json::{Value, json};
use std::path::Path;

const MAIN: &str = "scenes/meadowbrook.scene.json";

/// Meadowbrook with keys this Patina does not know at every level a map has: the document,
/// a tile layer, an entity, a component field, a whole component and a scene property.
fn with_unknown_keys() -> (tempfile::TempDir, std::path::PathBuf, Value) {
    let project = meadowbrook_copy();
    let root = project.path().canonicalize().unwrap();
    let mut v: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join(MAIN)).unwrap()).unwrap();
    v["x_tool"] = json!({"made_by": "level-kit", "layers": [1, 2]});
    v["x_count"] = json!(12345678901234567890u64);
    v["tile_layers"][0]["x_paint_mode"] = json!("stamp");
    v["entities"]["2"]["x_tag"] = json!(["quest", 7]);
    v["entities"]["2"]["components"]["sample.npc"]["x_mood"] = json!(0.25);
    v["entities"]["2"]["components"]["x.custom"] = json!({"v": 1});
    v["properties"] = json!({"x_weather": "rain"});
    std::fs::write(root.join(MAIN), serde_json::to_string_pretty(&v).unwrap()).unwrap();
    (project, root, v)
}

/// The unknown keys of `saved`, as `with_unknown_keys` put them.
fn unknown(saved: &Value) -> Value {
    let rowan = &saved["entities"]["2"];
    json!([
        saved["x_tool"],
        saved["x_count"],
        saved["tile_layers"][0]["x_paint_mode"],
        rowan["x_tag"],
        rowan["components"]["sample.npc"]["x_mood"],
        rowan["components"]["x.custom"],
        saved["properties"],
    ])
}

fn read(root: &Path) -> (Vec<u8>, Value) {
    let bytes = std::fs::read(root.join(MAIN)).unwrap();
    let value = serde_json::from_slice(&bytes).unwrap();
    (bytes, value)
}

fn rename_in_studio(s: &mut StudioState) {
    s.set_entity_property(
        SceneEntityId(2),
        "sample.npc",
        "display_name",
        json!("Rowan the Guide"),
        None,
    )
    .unwrap();
}

fn rename_over_mcp(c: &mut super::Client) {
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Rename the guide","dry_run":false,"edits":[{
            "op":"component.set","entity":"2","component":"sample.npc",
            "field":"display_name","value":"Rowan the Guide"}]}),
        true,
    );
}

#[test]
fn studio_and_mcp_saves_keep_unknown_keys_and_write_the_same_bytes() {
    let ((_a, ra, original), (_b, rb, _)) = (with_unknown_keys(), with_unknown_keys());
    let mut s = StudioState::new_with_sample();
    s.open_project_directory(&ra).unwrap();
    rename_in_studio(&mut s);
    s.save_scene().unwrap();
    let mut c = open(&rb, true);
    rename_over_mcp(&mut c);
    c.call("scene_save", json!({"expected_revision":"1"}), true);

    let (studio_bytes, studio) = read(&ra);
    let (mcp_bytes, mcp) = read(&rb);
    assert_eq!(studio_bytes, mcp_bytes, "one serializer, the same bytes");
    // Every unknown key survives with its value, and the known edit is saved.
    assert_eq!(unknown(&studio), unknown(&original));
    let name = &studio["entities"]["2"]["components"]["sample.npc"]["display_name"];
    assert_eq!(name, "Rowan the Guide");
    // Known fields keep Studio's order; the kept keys follow them.
    let text = String::from_utf8(studio_bytes.clone()).unwrap();
    assert!(
        text.starts_with(&format!(
            "{{\n  \"schema_version\": {},\n  \"name\":",
            engine_scene::SCENE_SCHEMA_VERSION
        )),
        "{}",
        &text[..80]
    );
    let _ = mcp;

    // Load, save, load: no drift on a second save in either host.
    let mut again = StudioState::new_with_sample();
    again.open_project_directory(&ra).unwrap();
    again.save_scene().unwrap();
    assert_eq!(read(&ra).0, studio_bytes);
    drop(c);
    let mut c = open(&rb, true);
    c.call("scene_save", json!({"expected_revision":"0"}), true);
    assert_eq!(read(&rb).0, studio_bytes);
}

#[test]
fn studio_undo_redo_and_autosave_recovery_keep_unknown_keys() {
    let (_a, root, original) = with_unknown_keys();
    let mut s = StudioState::new_with_sample();
    s.open_project_directory(&root).unwrap();
    rename_in_studio(&mut s);
    s.undo().unwrap();
    s.redo().unwrap();
    // A recovery snapshot carries them too, and recovering it then saving keeps them.
    s.tick_autosave(61.0);
    let autosave = engine_scene::document::autosave_path_for(&root.join(MAIN));
    let snapshot: Value =
        serde_json::from_str(&std::fs::read_to_string(&autosave).unwrap()).unwrap();
    assert_eq!(unknown(&snapshot), unknown(&original));
    let mut recovered = StudioState::new_with_sample();
    recovered.open_project_directory(&root).unwrap();
    assert!(recovered.has_autosave_recovery());
    recovered.recover_autosave().unwrap();
    recovered.save_scene().unwrap();
    let (_, saved) = read(&root);
    assert_eq!(unknown(&saved), unknown(&original));
    assert_eq!(
        saved["entities"]["2"]["components"]["sample.npc"]["display_name"],
        "Rowan the Guide"
    );
    assert!(
        !autosave.exists(),
        "saving clears the recovery snapshot, as before"
    );
}

#[test]
fn a_map_from_a_newer_patina_is_still_refused_and_left_alone() {
    let (_a, root, mut v) = with_unknown_keys();
    v["schema_version"] = json!(99);
    let text = serde_json::to_string_pretty(&v).unwrap();
    std::fs::write(root.join(MAIN), &text).unwrap();
    assert!(matches!(
        SceneDocument::from_json(&text),
        Err(engine_scene::SceneSdkError::UnsupportedSchemaVersion { found: 99, .. })
    ));
    let mut s = StudioState::new_with_sample();
    assert!(s.open_scene_from(&root.join(MAIN)).is_err());
    assert_eq!(std::fs::read_to_string(root.join(MAIN)).unwrap(), text);
}

/// An export carries what a game reads: the keys this Patina does not know stay in the project's
/// map and prefab files, so a map or prefab with them exports the same game as one without.
#[test]
fn unknown_keys_stay_in_the_project_and_out_of_the_export() {
    use engine_sprite::project::export::{ExportTarget, export_scene};
    let players = tempfile::tempdir().unwrap();
    let env = super::destruction::stub_players(players.path());
    let web = &env
        .iter()
        .find(|(k, _)| *k == "PATINA_WEB_PLAYER")
        .unwrap()
        .1;
    let studio = StudioState::new_with_sample();
    let export = |doc: &SceneDocument, prefabs: &engine_scene::PrefabRegistry| {
        let root = tempfile::tempdir().unwrap();
        for (path, script) in &studio.scripts.drafts.documents {
            let file = root.path().join(path);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, &script.source).unwrap();
        }
        let receipt = export_scene(
            root.path(),
            Some(""),
            doc,
            &studio.registry,
            prefabs,
            ExportTarget::Web,
            web,
        )
        .unwrap();
        let dir = root.path().join(receipt["directory"].as_str().unwrap());
        std::fs::read(dir.join("assets/scene.json")).unwrap()
    };
    let plain = studio.doc.clone();
    let mut kept = plain.clone();
    kept.extra.insert("x_tool".into(), json!("level-kit"));
    kept.tile_layers[0]
        .extra
        .insert("x_paint_mode".into(), json!("stamp"));
    let first = *kept.entities.keys().next().unwrap();
    kept.entities
        .get_mut(&first)
        .unwrap()
        .extra
        .insert("x_tag".into(), json!(1));
    assert_ne!(kept, plain);
    assert_eq!(
        export(&kept, &studio.prefabs),
        export(&plain, &studio.prefabs)
    );
    // A placed prefab whose file carries kept keys exports the same game too.
    let prefab = plain
        .entities
        .values()
        .find_map(|r| r.prefab.clone())
        .expect("the sample places prefabs");
    let mut prefabs = studio.prefabs.clone();
    let mut with_keys = prefabs.get(&prefab).unwrap().clone();
    with_keys.extra.insert("x_tool".into(), json!("prefab-kit"));
    prefabs.register(with_keys);
    assert_ne!(prefabs.get(&prefab), studio.prefabs.get(&prefab));
    assert_eq!(export(&plain, &prefabs), export(&plain, &studio.prefabs));
}
