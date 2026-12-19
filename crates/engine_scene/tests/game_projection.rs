//! Projection is a map property. The player's coordinates, prefabs and the transient editor
//! viewport keep their existing meanings through the projection and space upgrades.

use engine_core::digest::sha256_hex;
use engine_scene::{
    ComponentRegistry, FieldKind, PREFAB_SCHEMA_VERSION, PrefabDocument, PrefabRegistry,
    SCENE_SCHEMA_VERSION, SceneDocument, SceneSdkError, UndoStack,
    command_bus::{SceneEdit, SceneTransaction, TransactionError},
    document::Space,
    metadata::{FIELDS, GAME_PROJECTION},
    upgrade::project_registry,
    viewport::GridProjection::{Isometric2to1, Orthogonal},
};
use engine_upgrade::{FileStatus, PlanStatus, UpgradePlan};
use serde_json::{Value, json};

const MAP: &str = "scenes/meadowbrook.scene.json";
const MAP_V2: &str = include_str!(
    "../../../testdata/upgrade/constructed/game-projection-v2/scenes/meadowbrook.scene.json"
);
const FIELD: &str = "game_projection";
const V3: &str = r#"{
  "schema_version": 3,
  "name": "Crossing",
  "tile_size": 32,
  "next_entity_id": 4294967297,
  "properties": {
    "game_projection": "isometric_2_to_1"
  },
  "tile_layers": [],
  "entities": {}
}"#;

fn plan(source: &str) -> UpgradePlan {
    project_registry()
        .unwrap()
        .plan(&[MAP.into()], &mut |path| {
            assert_eq!(path, MAP);
            Ok(source.as_bytes().to_vec())
        })
}

fn value(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

#[test]
fn reflected_projection_is_an_atomic_undoable_scene_edit_with_stable_bytes() {
    let spec = FIELDS.iter().find(|f| f.name == FIELD).unwrap();
    assert_eq!(spec.name, GAME_PROJECTION.name);
    assert_eq!(
        spec.kind,
        FieldKind::Enum(&["orthogonal", "isometric_2_to_1"])
    );
    assert_eq!((spec.default_value)(), json!(Orthogonal));
    assert_eq!((SCENE_SCHEMA_VERSION, PREFAB_SCHEMA_VERSION), (4, 3));

    let v4 = V3.replacen("\"schema_version\": 3", "\"schema_version\": 4", 1);
    let mut original = value(V3);
    original.as_object_mut().unwrap().remove("properties");
    let original = SceneDocument::from_json(&original.to_string()).unwrap();
    let mut doc = original.clone();
    let registry = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::new();
    let mut history = UndoStack::new();
    let set = |value| SceneEdit::SetSceneProperty {
        field: FIELD.into(),
        value,
    };
    let edits = [set(json!(Isometric2to1))];
    let change = SceneTransaction {
        label: "Play in diamond projection",
        expected_revision: 0,
        edits: &edits,
    };
    let preview = change
        .run(&mut doc, &mut history, &registry, &prefabs, true)
        .unwrap();
    assert_eq!(preview[0].before, None);
    assert_eq!(doc, original);
    assert_eq!(doc.game_projection().unwrap(), Orthogonal);
    assert_eq!(history.revision(), 0);

    for invalid in [
        json!(null),
        json!(1),
        json!("diamond"),
        json!({"orthogonal":null}),
    ] {
        let edits = [set(json!(Orthogonal)), set(invalid)];
        let bad = SceneTransaction {
            label: "Invalid projection",
            expected_revision: 0,
            edits: &edits,
        };
        for dry_run in [true, false] {
            assert!(matches!(
                bad.run(&mut doc, &mut history, &registry, &prefabs, dry_run),
                Err(TransactionError::InvalidEdit {index:1, source: SceneSdkError::ValidationFailed {component, field, ..}})
                if component == "scene.properties" && field == FIELD
            ));
            assert_eq!(doc, original);
            assert_eq!(history.revision(), 0);
        }
    }
    change
        .run(&mut doc, &mut history, &registry, &prefabs, false)
        .unwrap();
    assert_eq!(doc.game_projection().unwrap(), Isometric2to1);
    assert_eq!(doc.to_json_for_save(V3).unwrap(), V3);
    assert_eq!(doc.to_json_pretty().unwrap(), v4);
    assert_eq!(SceneDocument::from_json(V3).unwrap(), doc);
    assert_eq!(SceneDocument::from_json(&v4).unwrap(), doc);
    assert_eq!(doc.space().unwrap(), Space::TwoD);
    assert_eq!(plan(V3).writes()[MAP].text, v4);
    history.undo(&mut doc, &registry, &prefabs).unwrap();
    assert_eq!(doc, original);
    history.redo(&mut doc, &registry, &prefabs).unwrap();
    assert_eq!(doc.to_json_for_save(V3).unwrap(), V3);
    assert_eq!(doc.to_json_pretty().unwrap(), v4);

    SceneTransaction {
        label: "Restore the default",
        expected_revision: history.revision(),
        edits: &[SceneEdit::RemoveSceneProperty {
            field: FIELD.into(),
        }],
    }
    .run(&mut doc, &mut history, &registry, &prefabs, false)
    .unwrap();
    assert_eq!(doc, original);
    history.undo(&mut doc, &registry, &prefabs).unwrap();
    assert_eq!(doc.game_projection().unwrap(), Isometric2to1);
}

#[test]
fn every_older_schema_upgrades_by_adjacent_steps_and_remains_orthogonal() {
    assert_eq!(
        sha256_hex(MAP_V2.as_bytes()),
        "7818a57edaff8a3aa70e5e172a1e623f6578b24e90a9df264ee1b47540e4b7fc"
    );
    for version in [None, Some(0_u32), Some(1), Some(2), Some(3)] {
        let mut map = value(MAP_V2);
        if let Some(v) = version {
            map["schema_version"] = json!(v);
        } else {
            map.as_object_mut().unwrap().remove("schema_version");
        }
        let found = version.unwrap_or(1);
        let source = map.to_string();
        // Players deserialize the scene in a package directly, without upgrading a project.
        // Older exports carry the original version and no projection field.
        if let Some(schema) = version {
            let packaged: SceneDocument = serde_json::from_str(&source).unwrap();
            assert_eq!(packaged.schema_version, schema);
            assert_eq!(packaged.game_projection().unwrap(), Orthogonal);
        }
        let mut loaded = SceneDocument::from_json(&source).unwrap();
        assert_eq!(loaded.game_projection().unwrap(), Orthogonal);
        assert_eq!(loaded.space().unwrap(), Space::TwoD);
        assert!(loaded.properties.is_empty());
        let dry = plan(&source);
        assert_eq!(dry.status, PlanStatus::Ready, "{}", dry.to_text());
        let file = dry.files.iter().find(|f| f.path == MAP).unwrap();
        assert_eq!(file.status, FileStatus::Upgrade);
        assert_eq!(
            (file.found, file.current),
            (Some(found), SCENE_SCHEMA_VERSION)
        );
        let steps: Vec<_> = file.steps.iter().map(|step| (step.from, step.to)).collect();
        assert_eq!(
            steps,
            (found..SCENE_SCHEMA_VERSION)
                .map(|n| (n, n + 1))
                .collect::<Vec<_>>()
        );
        if found < 3 {
            assert!(dry.to_text().contains("orthogonal"));
        }
        assert!(dry.to_text().contains("2D"));
        map["schema_version"] = json!(SCENE_SCHEMA_VERSION);
        let upgraded = &dry.writes()[MAP].text;
        assert_eq!(value(upgraded), map);
        assert_eq!(upgraded, &loaded.to_json_pretty().unwrap());
        assert!(!plan(upgraded).writes().contains_key(MAP));

        map["schema_version"] = json!(found);
        assert_eq!(value(&loaded.to_json_for_save(&source).unwrap()), map);
        for projection in [Orthogonal, Isometric2to1] {
            loaded.properties.insert(FIELD.into(), json!(projection));
            if found < 3 {
                assert!(matches!(
                    loaded.to_json_for_save(&source),
                    Err(SceneSdkError::UpgradeRequired {path, found: disk, required:3})
                    if disk == found && path == "/properties/game_projection"
                ));
            } else {
                let saved = loaded.to_json_for_save(&source).unwrap();
                assert_eq!(value(&saved)["schema_version"], found);
                assert_eq!(SceneDocument::from_json(&saved).unwrap(), loaded);
            }
            assert_eq!(loaded.game_projection().unwrap(), projection);
            let written = loaded.to_json_for_save(upgraded).unwrap();
            assert_eq!(SceneDocument::from_json(&written).unwrap(), loaded);
        }
    }
}

#[test]
fn old_saves_and_the_v2_step_preserve_painted_and_sparse_filters_and_extensions() {
    const FILTER: &str = "engine.tile_surface_filter";
    let mut original = value(MAP_V2);
    original["x_game"] = json!({"version":4294967297_u64});
    original["properties"] = json!({"game_projection":"orthogonal", "x_weather":"wind"});
    original["tile_layers"][0]["x_side"] = json!("east");
    let entities = &mut original["entities"];
    entities["1"]["x_plugin"] = json!([1, 2, 3]);
    entities["1"]["components"][FILTER] = json!({"target":"painted_map","tile_id":1,"x_ink":true});
    entities["2"]["components"][FILTER] = json!({"tile_id":2});
    let source = original.to_string();
    let mut doc = SceneDocument::from_json(&source).unwrap();
    assert_eq!(doc.game_projection().unwrap(), Orthogonal);
    assert_eq!(value(&doc.to_json_for_save(&source).unwrap()), original);
    let dry = plan(&source);
    original["schema_version"] = json!(SCENE_SCHEMA_VERSION);
    assert_eq!(value(&dry.writes()[MAP].text), original);
    doc.properties.insert(FIELD.into(), json!(Isometric2to1));
    assert!(matches!(
        doc.to_json_for_save(&source),
        Err(SceneSdkError::UpgradeRequired { required: 3, .. })
    ));
}

#[test]
fn invalid_and_conflicting_values_are_refused_at_each_boundary() {
    let current = SceneDocument::from_json(V3).unwrap();
    for version in 0..=SCENE_SCHEMA_VERSION {
        for projection in [
            json!("diamond"),
            json!(null),
            json!({"orthogonal":null}),
            json!(Isometric2to1),
        ] {
            if version >= 3 && projection == "isometric_2_to_1" {
                continue;
            }
            let mut map = value(V3);
            map["schema_version"] = json!(version);
            map["properties"][FIELD] = projection;
            let text = map.to_string();
            let raw: SceneDocument = serde_json::from_str(&text).unwrap();
            for error in [
                SceneDocument::from_json(&text).unwrap_err(),
                raw.game_projection().unwrap_err(),
                raw.to_json_pretty().unwrap_err(),
                current.to_json_for_save(&text).unwrap_err(),
            ] {
                assert!(
                    matches!(error, SceneSdkError::ValidationFailed {component, field, ..}
                    if component == "scene.properties" && field == FIELD)
                );
            }
            let blocked = plan(&text);
            assert_eq!(blocked.status, PlanStatus::Blocked);
            assert!(!blocked.writes().contains_key(MAP));
            let report = blocked.files.iter().find(|f| f.path == MAP).unwrap();
            let issue = report.issue.as_ref().unwrap();
            assert!(issue.message.contains("scene.properties.game_projection"));
            if version < 3 {
                assert_eq!(issue.code, "upgrade.step_failed");
            }
        }
    }
    let mut map = value(V3);
    const FUTURE_SCENE: u32 = SCENE_SCHEMA_VERSION + 1;
    const FUTURE_PREFAB: u32 = PREFAB_SCHEMA_VERSION + 1;
    map["schema_version"] = json!(FUTURE_SCENE);
    let future: SceneDocument = serde_json::from_value(map.clone()).unwrap();
    assert!(matches!(
        future.game_projection(),
        Err(SceneSdkError::UnsupportedSchemaVersion {
            found: FUTURE_SCENE,
            max_supported: SCENE_SCHEMA_VERSION
        })
    ));
    assert!(matches!(
        current.to_json_for_save(&map.to_string()),
        Err(SceneSdkError::UnsupportedSchemaVersion {
            found: FUTURE_SCENE,
            max_supported: SCENE_SCHEMA_VERSION
        })
    ));
    let prefab = PrefabDocument::new("bridge", "Bridge", "Props");
    assert_eq!(prefab.schema_version, PREFAB_SCHEMA_VERSION);
    assert!(matches!(
        prefab.to_json_for_save(&json!({"schema_version":FUTURE_PREFAB}).to_string()),
        Err(SceneSdkError::UnsupportedSchemaVersion {
            found: FUTURE_PREFAB,
            max_supported: PREFAB_SCHEMA_VERSION
        })
    ));
}

#[test]
fn extracting_legacy_pixel_bounds_checks_tile_size_before_signed_division() {
    // The largest u32 would narrow to -1 and overflow i32::MIN / -1.
    let mut doc = SceneDocument::new_template("Edge", u32::MAX);
    doc.origin_px = Some([i32::MIN, 0]);
    doc.size_px = Some([1, 1]);
    assert!(doc.extract_layer_grid("Ground").is_none());
    doc.tile_size = u32::try_from(i32::MAX).unwrap();
    let (origin, width, height, cells) = doc.extract_layer_grid("Ground").unwrap();
    assert_eq!(
        (origin.to_array(), width, height, cells),
        ([-2, 0], 1, 1, vec![0])
    );
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn direct_and_tracked_saves_keep_projection_edits_available_for_recovery() {
    use engine_scene::document::{KnownMapFiles, MAP_CHANGED_ON_DISK};
    use std::fs;

    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("town.scene.json");
    fs::write(&path, MAP_V2).unwrap();
    let mut known = KnownMapFiles::default();
    let mut doc = known.load(&path).unwrap();
    doc.name = "Crossing".into();
    known.save(&doc, &path).unwrap();
    let saved = fs::read_to_string(&path).unwrap();
    let mut wanted = value(MAP_V2);
    wanted["name"] = json!("Crossing");
    assert_eq!(value(&saved), wanted);
    let upgraded_elsewhere = doc.to_json_pretty().unwrap();
    doc.properties.insert(FIELD.into(), json!(Isometric2to1));
    let snapshot = doc.to_json_pretty().unwrap();
    let recovery = doc.write_autosave(&path).unwrap();
    for result in [
        doc.save_to_path(&path),
        known.write(&doc, &path),
        known.save(&doc, &path),
        known.save_with_limit(&doc, &path, 1),
    ] {
        assert!(matches!(
            result,
            Err(SceneSdkError::UpgradeRequired {
                found: 2,
                required: 3,
                ..
            })
        ));
    }
    assert_eq!(fs::read_to_string(&path).unwrap(), saved);
    assert_eq!(fs::read_to_string(&recovery).unwrap(), snapshot);
    let copy = temp.path().join("copy.scene.json");
    known.save(&doc, &copy).unwrap();
    assert_eq!(fs::read_to_string(&copy).unwrap(), snapshot);
    assert_eq!(SceneDocument::load_from_path(&copy).unwrap(), doc);

    fs::write(&path, &upgraded_elsewhere).unwrap();
    assert!(
        known
            .write(&doc, &path)
            .unwrap_err()
            .to_string()
            .contains(MAP_CHANGED_ON_DISK)
    );
    assert_eq!(fs::read_to_string(&path).unwrap(), upgraded_elsewhere);
    known.load(&path).unwrap();
    known.save(&doc, &path).unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), snapshot);
    assert!(!recovery.exists());
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn reviewed_upgrade_changes_only_the_v2_map_and_restores_its_exact_bytes() {
    use engine_upgrade::fs::{apply, inspect, restore};
    use std::fs;

    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let map = root.join(MAP);
    let prefab = root.join("prefabs/bridge.prefab.json");
    let original = PrefabDocument::new("bridge", "Bridge", "Props")
        .to_json_pretty()
        .unwrap();
    fs::create_dir(root.join("scenes")).unwrap();
    fs::create_dir(root.join("prefabs")).unwrap();
    fs::write(
        root.join("patina.project.json"),
        engine_scene::project::sample_manifest_text(),
    )
    .unwrap();
    fs::write(&map, MAP_V2).unwrap();
    fs::write(&prefab, &original).unwrap();
    let registry = project_registry().unwrap();
    let dry = inspect(root, &registry).unwrap().plan;
    assert_eq!(dry.status, PlanStatus::Ready);
    assert_eq!(dry.writes().len(), 1);
    assert_eq!(
        dry.files
            .iter()
            .find(|f| f.path == "prefabs/bridge.prefab.json")
            .unwrap()
            .status,
        FileStatus::Current
    );
    assert_eq!(fs::read_to_string(&map).unwrap(), MAP_V2);
    assert!(!root.join(".patina-upgrade").exists());

    let receipt = apply(root, &registry, &dry.plan_id, "test").unwrap();
    let backup = root.join(receipt.backup).join("before");
    assert_eq!(fs::read_to_string(backup.join(MAP)).unwrap(), MAP_V2);
    assert!(!backup.join("prefabs/bridge.prefab.json").exists());
    assert_eq!(fs::read_to_string(&prefab).unwrap(), original);
    assert_eq!(fs::read_to_string(&map).unwrap(), dry.writes()[MAP].text);
    assert_eq!(
        SceneDocument::load_from_path(&map)
            .unwrap()
            .game_projection()
            .unwrap(),
        Orthogonal
    );
    assert_eq!(
        inspect(root, &registry).unwrap().plan.status,
        PlanStatus::Current
    );
    restore(root, receipt.record, "test").unwrap();
    assert_eq!(fs::read_to_string(&map).unwrap(), MAP_V2);
    assert_eq!(fs::read_to_string(&prefab).unwrap(), original);
    assert_eq!(inspect(root, &registry).unwrap().plan, dry);
}
