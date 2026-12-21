//! Version 1 stored tile surface filters on Aseprite entities. Their targets stay explicit
//! and independent of the painted map, even when an instance overrides only the tile ID.

use engine_core::digest::sha256_hex;
use engine_scene::{
    ComponentRegistry, PREFAB_SCHEMA_VERSION, PrefabDocument, PrefabRegistry, SCENE_SCHEMA_VERSION,
    SceneDocument, SceneEntityId, SceneSdkError, upgrade::project_registry,
};
use engine_upgrade::{FileStatus, PlanStatus, UpgradePlan};
use serde_json::{Value, json};

const MAP: &str = "scenes/loom.scene.json";
const PREFAB: &str = "prefabs/loom.prefab.json";
const MAP_V1: &str =
    include_str!("../../../testdata/upgrade/constructed/tile-filter-v1/scenes/loom.scene.json");
const PREFAB_V1: &str =
    include_str!("../../../testdata/upgrade/constructed/tile-filter-v1/prefabs/loom.prefab.json");
const FILTER: &str = "engine.tile_surface_filter";

fn plan(map: &str, prefab: &str) -> UpgradePlan {
    project_registry()
        .unwrap()
        .plan(&[MAP.into(), PREFAB.into()], &mut |path| {
            Ok(match path {
                MAP => map,
                PREFAB => prefab,
                _ => panic!("unrecognized path {path}"),
            }
            .as_bytes()
            .to_vec())
        })
}

#[test]
fn old_map_and_prefab_match_the_reviewed_upgrade_byte_for_byte() {
    // The fixture uses the original writer's exact layout, including kept extension keys.
    let original_scene: SceneDocument = serde_json::from_str(MAP_V1).unwrap();
    let original_prefab: PrefabDocument = serde_json::from_str(PREFAB_V1).unwrap();
    assert_eq!(original_scene.to_json_pretty().unwrap(), MAP_V1);
    assert_eq!(original_prefab.to_json_pretty().unwrap(), PREFAB_V1);

    let scene = SceneDocument::from_json(MAP_V1).unwrap();
    let prefab = PrefabDocument::from_json(PREFAB_V1).unwrap();
    let dry = plan(MAP_V1, PREFAB_V1);
    assert_eq!(dry.status, PlanStatus::Ready, "{}", dry.to_text());
    for (path, text, current, notes, previous_digest, digest) in [
        (
            MAP,
            scene.to_json_pretty().unwrap(),
            SCENE_SCHEMA_VERSION,
            2,
            "d1dda361efaf05da555076227e784351715142475f3e94633ba06c5020ee80dd",
            "cb02c912f1d3ff8082b3cd39cbeb413070e74833ee28a3d161f87aaa6aa55163",
        ),
        (
            PREFAB,
            prefab.to_json_pretty().unwrap(),
            PREFAB_SCHEMA_VERSION,
            1,
            "31efe42ffc7e304414322a574555ca03f1e33a9618474fbaf2c9e065e0ca7067",
            "840f6a5d4f0722e5d329bc1a660bd5327ac59aef97bfc9c12dcf5cf4c1ae649d",
        ),
    ] {
        let report = dry.files.iter().find(|f| f.path == path).unwrap();
        assert_eq!(
            (report.found, report.status),
            (Some(1), FileStatus::Upgrade)
        );
        assert_eq!(report.current, current);
        assert_eq!(
            report
                .steps
                .iter()
                .map(|s| (s.from, s.to))
                .collect::<Vec<_>>(),
            (1..current).map(|n| (n, n + 1)).collect::<Vec<_>>()
        );
        let step = &report.steps[0];
        assert_eq!((step.from, step.to), (1, 2));
        assert_eq!(step.changes.len(), notes);
        assert!(step.changes.iter().all(|n| n.contains("`entity`")));
        assert_eq!(dry.writes()[path].text, text);
        assert_eq!(sha256_hex(text.as_bytes()), digest, "{path}");

        // The space upgrade changes only the version. Ordinary Save must
        // still reproduce the earlier reviewed writer's exact bytes.
        let previous = text.replacen(
            &format!("\"schema_version\": {current}"),
            &format!("\"schema_version\": {}", current - 1),
            1,
        );
        assert_eq!(sha256_hex(previous.as_bytes()), previous_digest, "{path}");
        let saved = if path == MAP {
            scene.to_json_for_save(&previous)
        } else {
            prefab.to_json_for_save(&previous)
        };
        assert_eq!(saved.unwrap(), previous);
    }

    let mut expected: Value = serde_json::from_str(MAP_V1).unwrap();
    expected["schema_version"] = json!(SCENE_SCHEMA_VERSION);
    for id in ["1", "2"] {
        expected["entities"][id]["components"][FILTER]["target"] = json!("entity");
    }
    assert_eq!(serde_json::to_value(&scene).unwrap(), expected);
    let mut expected: Value = serde_json::from_str(PREFAB_V1).unwrap();
    expected["schema_version"] = json!(PREFAB_SCHEMA_VERSION);
    expected["components"][FILTER]["target"] = json!("entity");
    assert_eq!(serde_json::to_value(&prefab).unwrap(), expected);
    let registry = ComponentRegistry::with_engine_defaults();
    let mut prefabs = PrefabRegistry::new();
    prefabs.register(prefab);
    for (id, tile) in [(1, 3), (2, 0), (3, -1)] {
        let components = scene.entities[&SceneEntityId(id)]
            .resolve_components(&registry, &prefabs)
            .unwrap();
        assert_eq!(
            components[FILTER],
            json!({"target":"entity", "layer":"", "tile_id":tile})
        );
    }
}

#[test]
fn an_unversioned_map_uses_the_v1_step_and_an_unversioned_prefab_is_refused() {
    let strip = |text: &str| text.replacen("  \"schema_version\": 1,\n", "", 1);
    let map = strip(MAP_V1);
    let prefab = strip(PREFAB_V1);
    assert_eq!(
        SceneDocument::from_json(&map).unwrap(),
        SceneDocument::from_json(MAP_V1).unwrap()
    );
    assert!(PrefabDocument::from_json(&prefab).is_err());
    let result = plan(&map, &prefab);
    let file = |path| result.files.iter().find(|f| f.path == path).unwrap();
    assert_eq!(file(MAP).found, Some(1));
    assert_eq!(file(MAP).steps[0].changes.len(), 2);
    assert_eq!(file(PREFAB).status, FileStatus::Unreadable);
    let malformed = MAP_V1.replacen("\"schema_version\": 1", "\"schema_version\": null", 1);
    assert!(SceneDocument::from_json(&malformed).is_err());
}

#[test]
fn tile_target_upgrade_keeps_extension_keys_and_reports_asset_paths_without_editing_them() {
    let mut map: Value = serde_json::from_str(MAP_V1).unwrap();
    let mut prefab: Value = serde_json::from_str(PREFAB_V1).unwrap();
    let extra = json!({"palette": "red", "level": 3});
    let path = r"sounds\loom.ogg";
    let audio = engine_scene::audio_emitter::COMPONENT;
    let fields = &mut map["entities"]["1"]["components"];
    fields[audio] = json!({"sound":path});
    fields[FILTER]["x_loom"] = extra.clone();
    prefab["components"][FILTER]["x_loom"] = extra.clone();
    let old = plan(&map.to_string(), &prefab.to_string());
    let scene = &old.writes()[MAP].text;
    let prefab = &old.writes()[PREFAB].text;
    let current = plan(scene, prefab);
    assert!(!current.writes().contains_key(MAP));
    for result in [&old, &current] {
        let report = result.files.iter().find(|f| f.path == MAP).unwrap();
        assert_eq!(report.warnings.len(), 1);
        assert!(report.warnings[0].contains("asset_paths.use_slash"));
    }
    let map = SceneDocument::from_json(scene).unwrap();
    let fields = &map.entities[&SceneEntityId(1)].components;
    assert_eq!(fields[audio]["sound"], path);
    assert_eq!(fields[FILTER]["x_loom"], extra);
    assert_eq!(
        PrefabDocument::from_json(prefab).unwrap().components[FILTER]["x_loom"],
        extra
    );
}

#[test]
fn old_files_cannot_silently_activate_a_painted_map_binding_or_lose_a_conflicting_key() {
    let mut map: Value = serde_json::from_str(MAP_V1).unwrap();
    let mut prefab: Value = serde_json::from_str(PREFAB_V1).unwrap();
    map["entities"]["2"]["components"][FILTER]["target"] = json!("painted_map");
    prefab["components"][FILTER]["target"] = json!({"extension":true});
    let map = map.to_string();
    let prefab = prefab.to_string();
    for error in [
        SceneDocument::from_json(&map).unwrap_err(),
        PrefabDocument::from_json(&prefab).unwrap_err(),
    ] {
        assert!(
            matches!(error, SceneSdkError::ValidationFailed { component, field, .. } if component == FILTER && field == "target")
        );
    }
    let result = plan(&map, &prefab);
    assert_eq!(result.status, PlanStatus::Blocked);
    for path in [MAP, PREFAB] {
        let issue = result
            .files
            .iter()
            .find(|f| f.path == path)
            .unwrap()
            .issue
            .as_ref()
            .unwrap();
        assert_eq!(issue.code, "upgrade.step_failed");
        assert!(issue.message.contains("tile_surface_filter.target"));
        assert!(!result.writes().contains_key(path));
    }
}

#[test]
fn newer_versions_are_refused_before_an_upgrade_is_planned() {
    let newer = |text: &str, future: u32| {
        text.replacen(
            "\"schema_version\": 1",
            &format!("\"schema_version\": {future}"),
            1,
        )
    };
    let map = newer(MAP_V1, SCENE_SCHEMA_VERSION + 1);
    let prefab = newer(PREFAB_V1, PREFAB_SCHEMA_VERSION + 1);
    for (error, current) in [
        (
            SceneDocument::from_json(&map).unwrap_err(),
            SCENE_SCHEMA_VERSION,
        ),
        (
            PrefabDocument::from_json(&prefab).unwrap_err(),
            PREFAB_SCHEMA_VERSION,
        ),
    ] {
        assert!(
            matches!(error, SceneSdkError::UnsupportedSchemaVersion {found, max_supported} if found == current + 1 && max_supported == current)
        );
    }
    let result = plan(&map, &prefab);
    assert_eq!(result.status, PlanStatus::Blocked);
    for path in [MAP, PREFAB] {
        let report = result.files.iter().find(|f| f.path == path).unwrap();
        assert_eq!(report.status, FileStatus::Future);
        assert!(report.steps.is_empty());
        assert!(!result.writes().contains_key(path));
    }
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn tile_filter_upgrade_backs_up_applies_and_restores_both_files() {
    use engine_upgrade::fs::{apply, inspect, restore};
    use std::fs;

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let originals = [(MAP, MAP_V1), (PREFAB, PREFAB_V1)];
    for (rel, source) in originals {
        let file = root.join(rel);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, source).unwrap();
    }
    let registry = project_registry().unwrap();
    let dry = inspect(root, &registry).unwrap().plan;
    assert_eq!(dry, plan(MAP_V1, PREFAB_V1));
    for (rel, source) in originals {
        assert_eq!(fs::read_to_string(root.join(rel)).unwrap(), source);
    }
    assert!(!root.join("patina.project.json").exists());
    assert!(!root.join(".patina-upgrade").exists());
    let applied = apply(root, &registry, &dry.plan_id, "test").unwrap();
    let before = root.join(applied.backup).join("before");
    for (rel, source) in originals {
        assert_eq!(fs::read_to_string(before.join(rel)).unwrap(), source);
        assert_eq!(
            fs::read_to_string(root.join(rel)).unwrap(),
            dry.writes()[rel].text
        );
    }
    assert_eq!(
        inspect(root, &registry).unwrap().plan.status,
        PlanStatus::Current
    );
    restore(root, applied.record, "test").unwrap();
    for (rel, source) in originals {
        assert_eq!(fs::read_to_string(root.join(rel)).unwrap(), source);
    }
    assert!(!root.join("patina.project.json").exists());
    assert_eq!(inspect(root, &registry).unwrap().plan, dry);
}

#[cfg(feature = "materials")]
#[test]
fn tile_filter_descriptor_validates_and_round_trips_both_targets() {
    use engine_core::World;
    use engine_scene::{
        FieldKind,
        material::{TileFilterTarget, TileSurfaceFilter},
    };

    let registry = ComponentRegistry::with_engine_defaults();
    let descriptor = registry.get(FILTER).unwrap();
    let target = descriptor.field("target").unwrap();
    assert_eq!(target.kind, FieldKind::Enum(&["entity", "painted_map"]));
    assert_eq!((target.default_value)(), "entity");
    assert_eq!(
        (descriptor.default_json)(),
        json!({"target":"entity","layer":"","tile_id":-1})
    );
    let mut world = World::new();
    let entity = world.spawn(());
    descriptor
        .attach(&mut world, entity, &json!({"tile_id":0}))
        .unwrap();
    assert_eq!(
        world.get::<&TileSurfaceFilter>(entity).unwrap().target,
        TileFilterTarget::Entity
    );
    let painted = json!({"target":"painted_map","layer":"Ground","tile_id":0});
    descriptor.attach(&mut world, entity, &painted).unwrap();
    assert_eq!(
        (descriptor.serialize_entity)(&world, entity),
        Some(painted.clone())
    );
    {
        let filter = world.get::<&TileSurfaceFilter>(entity).unwrap();
        assert_eq!(filter.target, TileFilterTarget::PaintedMap);
        assert!(filter.matches("Ground", 0));
        assert!(!filter.matches("Ground", 1));
        assert!(!filter.matches("Decor", 0));
    }
    for invalid in [
        json!({"target":"all"}),
        json!({"target":7}),
        json!({"tile_id":-2}),
    ] {
        assert!(descriptor.attach(&mut world, entity, &invalid).is_err());
        assert!((descriptor.apply_to_entity)(&mut world, entity, &invalid).is_err());
        assert_eq!(
            (descriptor.serialize_entity)(&world, entity).as_ref(),
            Some(&painted)
        );
    }
}

#[test]
fn ordinary_saves_keep_the_old_version_and_strip_only_synthesized_targets() {
    for version in [0, 1] {
        let old = |text: &str| {
            text.replacen(
                "\"schema_version\": 1",
                &format!("\"schema_version\": {version}"),
                1,
            )
        };
        let map = old(MAP_V1);
        let prefab = old(PREFAB_V1);
        let mut scene = SceneDocument::from_json(&map).unwrap();
        let mut loom = PrefabDocument::from_json(&prefab).unwrap();
        assert_eq!(scene.to_json_for_save(&map).unwrap(), map);
        assert_eq!(loom.to_json_for_save(&prefab).unwrap(), prefab);

        scene.name = "New loom".into();
        loom.display_name = "New loom".into();
        assert_eq!(
            scene.to_json_for_save(&map).unwrap(),
            map.replace("\"Loom\"", "\"New loom\"")
        );
        assert_eq!(
            loom.to_json_for_save(&prefab).unwrap(),
            prefab.replace("\"Loom\"", "\"New loom\"")
        );
        assert_eq!(scene.schema_version, SCENE_SCHEMA_VERSION);
        assert_eq!(loom.schema_version, PREFAB_SCHEMA_VERSION);
        assert_eq!(loom.components[FILTER]["target"], "entity");
    }
    // A previous extension with the same spelling is not an injected default.
    let mut original: Value = serde_json::from_str(MAP_V1).unwrap();
    let fields = &mut original["entities"]["1"]["components"][FILTER];
    fields["target"] = json!("entity");
    fields["extra"] = json!({"key": "kept"});
    let text = original.to_string();
    let scene = SceneDocument::from_json(&text).unwrap();
    let saved: Value = serde_json::from_str(&scene.to_json_for_save(&text).unwrap()).unwrap();
    assert_eq!(saved, original);
}

#[cfg(feature = "materials")]
#[test]
fn legacy_map_saves_preserve_the_target_of_a_newer_prefab() {
    use engine_scene::{SetPropertyCommand, UndoStack};

    let registry = ComponentRegistry::with_engine_defaults();
    let mut prefabs = PrefabRegistry::new();
    let painted = json!({"target":"painted_map","layer":"Ground","tile_id":-1});
    let mut prefab: Value = serde_json::from_str(PREFAB_V1).unwrap();
    prefab["schema_version"] = json!(2);
    prefab["components"][FILTER] = painted.clone();
    prefabs.register(PrefabDocument::from_json(&prefab.to_string()).unwrap());
    let resolved = |scene: &SceneDocument, id| {
        scene.entities[&SceneEntityId(id)]
            .resolve_components(&registry, &prefabs)
            .unwrap()[FILTER]
            .clone()
    };
    let mut map: Value = serde_json::from_str(MAP_V1).unwrap();
    map["entities"]["1"]["components"]
        .as_object_mut()
        .unwrap()
        .remove(FILTER);
    for version in [0, 1] {
        map["schema_version"] = json!(version);
        let original = map.to_string();
        let mut scene = SceneDocument::from_json(&original).unwrap();
        let current = scene.to_json_pretty().unwrap();
        let mut undo = UndoStack::new();
        let mut set = |doc: &mut SceneDocument, id, field: &str, value| {
            undo.execute(
                doc,
                &registry,
                &prefabs,
                SetPropertyCommand::new(SceneEntityId(id), FILTER, field, value, None),
            )
            .unwrap();
        };

        // A standalone sparse filter defaults to entity. An untouched instance
        // inherits the prefab, while a pre-existing legacy override pins entity.
        set(&mut scene, 1, "tile_id", json!(7));
        let saved = scene.to_json_for_save(&original).unwrap();
        let reopened = SceneDocument::from_json(&saved).unwrap();
        assert_eq!(
            resolved(&reopened, 1),
            json!({"target":"entity","layer":"","tile_id":7})
        );
        assert_eq!(resolved(&reopened, 2)["target"], "entity");
        assert_eq!(resolved(&reopened, 3), painted);

        // Overriding only tile_id on a prefab must keep inheriting its target.
        set(&mut scene, 3, "tile_id", json!(4));
        let inherited = json!({"target":"painted_map","layer":"Ground","tile_id":4});
        assert_eq!(resolved(&scene, 3), inherited);
        let error = scene.to_json_for_save(&saved).unwrap_err();
        assert!(
            matches!(error, SceneSdkError::UpgradeRequired {path, found, required:2}
            if found == version && path == "/entities/3/components/engine.tile_surface_filter/target")
        );
        assert_eq!(
            scene.entities[&SceneEntityId(3)].components[FILTER],
            json!({"tile_id":4})
        );
        let upgraded = scene.to_json_for_save(&current).unwrap();
        let reopened = SceneDocument::from_json(&upgraded).unwrap();
        assert_eq!(resolved(&reopened, 3), inherited);
        assert_eq!(reopened, scene);

        set(&mut scene, 3, "target", json!("entity"));
        let saved = scene.to_json_for_save(&saved).unwrap();
        let stored: Value = serde_json::from_str(&saved).unwrap();
        assert_eq!(stored["schema_version"], version);
        assert_eq!(
            stored["entities"]["1"]["components"][FILTER],
            json!({"tile_id":7})
        );
        assert_eq!(
            stored["entities"]["3"]["components"][FILTER],
            json!({"tile_id":4})
        );
        let reopened = SceneDocument::from_json(&saved).unwrap();
        assert_eq!(
            resolved(&reopened, 3),
            json!({"target":"entity","layer":"Ground","tile_id":4})
        );
        undo.undo(&mut scene, &registry, &prefabs).unwrap();
        assert_eq!(resolved(&scene, 3), inherited);
        assert!(matches!(
            scene.to_json_for_save(&saved),
            Err(SceneSdkError::UpgradeRequired { .. })
        ));
    }
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn held_and_direct_map_saves_keep_the_legacy_schema_until_the_upgrade() {
    use engine_scene::document::{KnownMapFiles, MAP_CHANGED_ON_DISK};
    use std::fs;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("loom.scene.json");
    fs::write(&file, MAP_V1).unwrap();
    let mut known = KnownMapFiles::default();
    let mut scene = known.load(&file).unwrap();
    scene.name = "Loom 2".into();
    known.save(&scene, &file).unwrap();
    assert_eq!(
        fs::read_to_string(&file).unwrap(),
        MAP_V1.replace("\"Loom\"", "\"Loom 2\"")
    );
    scene.name = "Loom".into();
    known.write(&scene, &file).unwrap();
    assert_eq!(fs::read_to_string(&file).unwrap(), MAP_V1);
    let new_map = scene.to_json_pretty().unwrap();
    let id = SceneEntityId(2);
    scene
        .entities
        .get_mut(&id)
        .unwrap()
        .components
        .get_mut(FILTER)
        .unwrap()["target"] = json!("painted_map");
    let sidecar = scene.write_autosave(&file).unwrap();
    let snapshot = scene.to_json_pretty().unwrap();
    for error in [
        known.write(&scene, &file).unwrap_err(),
        known.save(&scene, &file).unwrap_err(),
        scene.save_to_path(&file).unwrap_err(),
    ] {
        assert!(
            matches!(error, SceneSdkError::UpgradeRequired {path,found:1,required:2} if path == "/entities/2/components/engine.tile_surface_filter/target")
        );
    }
    assert_eq!(fs::read_to_string(&file).unwrap(), MAP_V1);
    assert_eq!(fs::read_to_string(&sidecar).unwrap(), snapshot);
    let new_file = dir.path().join("copy.scene.json");
    known.save(&scene, &new_file).unwrap();
    assert_eq!(fs::read_to_string(new_file).unwrap(), snapshot);

    // A different host upgraded a file with otherwise identical contents.
    fs::write(&file, &new_map).unwrap();
    assert!(
        known
            .write(&scene, &file)
            .unwrap_err()
            .to_string()
            .contains(MAP_CHANGED_ON_DISK)
    );
    assert_eq!(fs::read_to_string(&file).unwrap(), new_map);
    known.load(&file).unwrap();
    known.save(&scene, &file).unwrap();
    assert_eq!(fs::read_to_string(file).unwrap(), snapshot);
    assert!(!sidecar.exists());
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn a_limited_save_measures_the_file_it_will_write_including_legacy_fields() {
    use engine_scene::document::KnownMapFiles;
    use std::fs;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("loom.scene.json");
    fs::write(&file, MAP_V1).unwrap();
    let mut known = KnownMapFiles::default();
    let mut doc = known.load(&file).unwrap();
    doc.name = "A loom".into();
    let wanted = MAP_V1.replace("\"Loom\"", "\"A loom\"");
    assert!(doc.to_json_pretty().unwrap().len() > wanted.len());
    let exact = u64::try_from(wanted.len()).unwrap();
    assert!(matches!(
        known.save_with_limit(&doc, &file, exact - 1),
        Err(SceneSdkError::MapSaveTooLarge { bytes, limit }) if bytes == exact && limit == exact - 1
    ));
    assert_eq!(fs::read_to_string(&file).unwrap(), MAP_V1);
    known.save_with_limit(&doc, &file, exact).unwrap();
    assert_eq!(fs::read_to_string(&file).unwrap(), wanted);
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn direct_saves_never_replace_newer_destinations() {
    use std::fs;
    let dir = tempfile::tempdir().unwrap();
    let map = dir.path().join("next.scene.json");
    let prefab = dir.path().join("next.prefab.json");
    let future = r#"{"schema_version":99}"#;
    fs::write(&map, future).unwrap();
    fs::write(&prefab, future).unwrap();
    for error in [
        SceneDocument::new_template("Map", 16)
            .save_to_path(&map)
            .unwrap_err(),
        SceneDocument::new_template("Map", 16)
            .save_to_path(&dir.path().join("new/../next.scene.json"))
            .unwrap_err(),
        PrefabDocument::new("prop.loom", "Loom", "Props")
            .save_to_path(&prefab)
            .unwrap_err(),
    ] {
        assert!(matches!(
            error,
            SceneSdkError::UnsupportedSchemaVersion { found: 99, .. }
        ));
    }
    assert_eq!(fs::read_to_string(map).unwrap(), future);
    assert_eq!(fs::read_to_string(prefab).unwrap(), future);
}

#[cfg(unix)]
#[test]
fn save_as_checks_the_original_size_before_parsing_or_replacing_it() {
    use engine_upgrade::fs::MAX_UPGRADE_FILE_BYTES;
    use std::fs;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("large.scene.json");
    let scene = SceneDocument::new_template("Map", 16);
    for len in [MAX_UPGRADE_FILE_BYTES + 1, (1_u64 << 32) + 1] {
        // Sparse file, no correspondingly sized writes or reads.
        fs::File::create(&path).unwrap().set_len(len).unwrap();
        let error = scene.save_to_path(&path).unwrap_err().to_string();
        assert!(
            error.contains(&MAX_UPGRADE_FILE_BYTES.to_string()),
            "{error}"
        );
        assert_eq!(fs::metadata(&path).unwrap().len(), len);
    }
}

#[cfg(all(
    not(target_family = "wasm"),
    feature = "project-files",
    feature = "materials"
))]
#[test]
fn a_legacy_prefab_save_previews_and_refuses_the_same_unrepresentable_edit() {
    use engine_scene::drafts::{PrefabDrafts, PrefabOp};
    use std::fs;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let file = root.join(PREFAB);
    fs::create_dir_all(file.parent().unwrap()).unwrap();
    fs::write(&file, PREFAB_V1).unwrap();
    let registry = ComponentRegistry::with_engine_defaults();
    let mut drafts = PrefabDrafts::new();
    drafts
        .open(root, PREFAB, &PrefabRegistry::new(), "prop.loom")
        .unwrap();
    let edit = |drafts: &mut PrefabDrafts, op| {
        drafts
            .apply(PREFAB, None, op, &registry, None, false)
            .unwrap()
    };
    edit(&mut drafts, PrefabOp::DisplayName("New loom".into()));
    let target = PrefabOp::Field {
        component: FILTER.into(),
        field: "target".into(),
        value: json!("painted_map"),
    };
    let before = edit(&mut drafts, target).draft;
    for preview in [true, false] {
        let error = drafts
            .save(root, PREFAB, Some(before.revision()), &registry, preview)
            .unwrap_err();
        assert_eq!(error.code, "upgrade_required");
        assert_eq!(error.field, "/components/engine.tile_surface_filter/target");
        assert_eq!(error.actual.as_deref(), Some("schema 1"));
        assert!(error.hint.contains("project_upgrade"));
        assert_eq!(fs::read_to_string(&file).unwrap(), PREFAB_V1);
        let held = drafts.get(PREFAB).unwrap();
        assert_eq!(held.value(), before.value());
        assert_eq!(held.history(), before.history());
        assert!(held.dirty());
    }
    edit(&mut drafts, PrefabOp::Undo);
    drafts.save(root, PREFAB, None, &registry, true).unwrap();
    assert_eq!(fs::read_to_string(&file).unwrap(), PREFAB_V1);
    drafts.save(root, PREFAB, None, &registry, false).unwrap();
    assert_eq!(
        fs::read_to_string(&file).unwrap(),
        PREFAB_V1.replace("\"Loom\"", "\"New loom\"")
    );
    assert!(!drafts.get(PREFAB).unwrap().dirty());
    assert!(!drafts.reload(root, PREFAB, None, false).unwrap().changed);
}
