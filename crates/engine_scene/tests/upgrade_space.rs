//! The scene 3 -> 4 and prefab 2 -> 3 steps reserve authored space without converting
//! coordinates, adding transform defaults or requiring 3D components in the reader.

use engine_core::digest::sha256_hex;
use engine_scene::{
    ComponentRegistry, PREFAB_SCHEMA_VERSION, PrefabDocument, PrefabRegistry, SCENE_SCHEMA_VERSION,
    SceneDocument, SceneEntityId, SceneSdkError,
    document::{
        Space, check_map_opens, check_prefab_opens, fingerprint_content, read_prefab_space,
        read_scene_space,
    },
    registry::FieldDetail,
    upgrade::{MANIFEST_PATH, project_registry},
    viewport::GridProjection,
};
use engine_upgrade::{FileStatus, PlanStatus, UpgradePlan};
use serde_json::{Value, json};

const MAP: &str = "scenes/main.scene.json";
const PREFAB: &str = "prefabs/river_lamp.prefab.json";
const MEADOWBROOK: &str =
    include_str!("../../../testdata/upgrade/preview2/Meadowbrook/scenes/meadowbrook.scene.json");
const FIREFLY: &str =
    include_str!("../../../testdata/upgrade/preview2/FireflyCrossing/scenes/main.scene.json");
const LAMP: &str = include_str!("../../../testdata/upgrade/constructed/space-v2/prefab.json");
const TRANSFORM: &str = "engine.transform";
const LEGACY: &str = "legacy_space_conflict";

fn plan(path: &str, source: &str) -> UpgradePlan {
    project_registry()
        .unwrap()
        .plan(&[MANIFEST_PATH.into(), path.into()], &mut |p| {
            Ok(match p {
                MANIFEST_PATH => br#"{"format_version":1}"#.to_vec(),
                _ => {
                    assert_eq!(p, path);
                    source.as_bytes().to_vec()
                }
            })
        })
}

fn value(source: &str) -> Value {
    serde_json::from_str(source).unwrap()
}

fn linked_scene() -> Value {
    // A constructed v3 instance. Neither unmodified release map links a file prefab.
    json!({
        "schema_version":3,"name":"River","tile_size":32,"next_entity_id":4294967298_u64,
        "tile_layers":[], "entities":{"4294967297":{
            "id":4294967297_u64, "prefab":"prop.river_lamp",
            "components":{TRANSFORM:{"xy":[-16,32]}}, "x_entity":{"scale_z":0}
        }},
        "x_game":{"engine.overlay2d":{}}
    })
}

fn adjacent(path: &str, source: &str, from: u32, old: &str, new: &str) -> String {
    assert_eq!(sha256_hex(source.as_bytes()), old);
    let review = plan(path, source);
    assert_eq!(review.status, PlanStatus::Ready, "{}", review.to_text());
    let file = review.files.iter().find(|f| f.path == path).unwrap();
    assert_eq!(file.status, FileStatus::Upgrade);
    assert_eq!((file.found, file.current), (Some(from), from + 1));
    let [step] = file.steps.as_slice() else {
        panic!("expected one adjacent step")
    };
    assert_eq!((step.from, step.to), (from, from + 1));
    let written = &review.writes()[path].text;
    assert_eq!(sha256_hex(written.as_bytes()), new, "{path}");
    let mut expected = value(source);
    expected["schema_version"] = json!(from + 1);
    assert_eq!(value(written), expected);
    assert_eq!(plan(path, written).status, PlanStatus::Current);
    written.clone()
}

#[test]
fn both_preview_2_maps_keep_their_exact_inputs_projection_and_canonical_outputs() {
    assert_eq!((SCENE_SCHEMA_VERSION, PREFAB_SCHEMA_VERSION), (4, 3));
    for (input, projection, old, new) in [
        (
            MEADOWBROOK,
            GridProjection::Orthogonal,
            "a0fd9ebf83caf8cfe185e8742f8208ecafbc34781381307f4e9b3ff7591a617e",
            "2b35d14fceb14e26c9289c7dc1e1a23d9dd96cc3d038ecb1986e28507d701403",
        ),
        (
            FIREFLY,
            GridProjection::Isometric2to1,
            "397a8a4411085b0897087ac74c49fbe99da618936026f029a29610a8f6b86ebb",
            "d057f94db68e45f24f8bc0095df317a6c9e0bc4ed532a13504d5514ec10cbc9f",
        ),
    ] {
        let written = adjacent(MAP, input, 3, old, new);
        let doc = SceneDocument::from_json(input).unwrap();
        assert_eq!(doc.space().unwrap(), Space::TwoD);
        assert_eq!(doc.game_projection().unwrap(), projection);
        assert_eq!(doc.to_json_pretty().unwrap(), written);
        assert_eq!(doc, SceneDocument::from_json(&written).unwrap());
        assert_eq!(value(&doc.to_json_for_save(input).unwrap()), value(input));
    }
}

#[test]
fn constructed_v2_prefab_and_sparse_link_keep_their_authored_layers() {
    let raw: PrefabDocument = serde_json::from_str(LAMP).unwrap();
    assert_eq!(raw.to_json_pretty().unwrap(), LAMP);
    let written = adjacent(
        PREFAB,
        LAMP,
        2,
        "d58929ca647d881164c387207bf3f4d8acf86d5f5cd3fa0336187cd506cd7ed6",
        "6fff705ba0c96e3a5b62fe2bd8bdbf8f6fc630712fd1979d4e2659c2b3ed8d9a",
    );
    let lamp = PrefabDocument::from_json(LAMP).unwrap();
    assert_eq!(lamp.space().unwrap(), Space::TwoD);
    assert_eq!(lamp.to_json_pretty().unwrap(), written);
    assert_eq!(lamp.to_json_for_save(LAMP).unwrap(), LAMP);
    let scene = linked_scene().to_string();
    let map = SceneDocument::from_json(&scene).unwrap();
    assert_eq!(
        map.to_json_pretty().unwrap(),
        plan(MAP, &scene).writes()[MAP].text
    );
    assert_eq!(
        value(&map.to_json_for_save(&scene).unwrap()),
        linked_scene()
    );
    let mut prefabs = PrefabRegistry::new();
    prefabs.register(lamp);
    let instance = &map.entities[&SceneEntityId(4294967297)];
    let resolved = instance
        .resolve_components(&ComponentRegistry::with_engine_defaults(), &prefabs)
        .unwrap();
    assert_eq!(resolved[TRANSFORM], json!({"xy":[-16,32], "z":3.0}));
    assert_eq!(instance.components[TRANSFORM], json!({"xy":[-16,32]}));
}

#[test]
fn only_creating_in_3d_writes_a_marker_and_opening_allows_repairs() {
    let scene = SceneDocument::new_template("Plain", 32);
    let prefab = PrefabDocument::new("plain", "Plain", "Props");
    assert_eq!(scene.space().unwrap(), Space::TwoD);
    assert_eq!(prefab.space().unwrap(), Space::TwoD);
    assert!(!scene.properties.contains_key("space"));
    assert!(!prefab.extra.contains_key("space"));

    let mut scene = SceneDocument::new_3d("Sky");
    assert_eq!(scene.tile_size, 32);
    assert!(scene.tile_layers.is_empty() && scene.entities.is_empty());
    assert_eq!(scene.properties["space"], "3d");
    assert_eq!(scene.space().unwrap(), Space::ThreeD);
    let mut prefab = PrefabDocument::new_3d("lamp", "Lamp", "Props");
    assert!(prefab.components.is_empty());
    assert_eq!(prefab.extra["space"], "3d");
    assert_eq!(prefab.space().unwrap(), Space::ThreeD);
    // Semantic applicability belongs to validation, even in a build without mesh3d.
    scene
        .properties
        .insert("game_projection".into(), json!("orthogonal"));
    prefab
        .components
        .insert("engine.mesh3d".into(), json!({"source":"future"}));
    let map = scene.to_json_pretty().unwrap();
    let data = prefab.to_json_pretty().unwrap();
    assert_eq!(SceneDocument::from_json(&map).unwrap(), scene);
    assert_eq!(PrefabDocument::from_json(&data).unwrap(), prefab);
    assert_eq!(plan(MAP, &map).status, PlanStatus::Current);
    assert_eq!(plan(PREFAB, &data).status, PlanStatus::Current);
}

fn refused(error: SceneSdkError, code: &str, path: &str, got: &Value) {
    let SceneSdkError::Space(detail) = error else {
        panic!("unexpected refusal: {error}")
    };
    assert_eq!(detail.code, code);
    assert_eq!(detail.path, path);
    assert_eq!(&detail.got, got);
    assert!(!detail.expected.is_empty() && !detail.hint.is_empty());
}

fn blocked(file: &str, doc: &Value, code: &str, path: &str, got: &Value) {
    let source = doc.to_string();
    if file == MAP {
        let typed: SceneDocument = serde_json::from_str(&source).unwrap();
        refused(typed.space().unwrap_err(), code, path, got);
        refused(
            SceneDocument::from_json(&source).unwrap_err(),
            code,
            path,
            got,
        );
        refused(
            SceneDocument::new_template("Keep", 32)
                .to_json_for_save(&source)
                .unwrap_err(),
            code,
            path,
            got,
        );
    } else {
        let typed: PrefabDocument = serde_json::from_str(&source).unwrap();
        refused(typed.space().unwrap_err(), code, path, got);
        refused(
            PrefabDocument::from_json(&source).unwrap_err(),
            code,
            path,
            got,
        );
        refused(
            PrefabDocument::new("keep", "Keep", "Props")
                .to_json_for_save(&source)
                .unwrap_err(),
            code,
            path,
            got,
        );
    }
    let review = plan(file, &source);
    assert_eq!(review.status, PlanStatus::Blocked);
    assert!(review.writes().is_empty());
    let report = review.files.iter().find(|f| f.path == file).unwrap();
    let issue = report.issue.as_ref().unwrap();
    assert_eq!(issue.code, code);
    assert_eq!(issue.path.as_deref(), Some(path));
    assert_eq!(issue.comparison.as_ref().unwrap().got, got.to_string());
    assert!(report.steps.is_empty());
}

#[test]
fn invalid_markers_and_legacy_collisions_are_distinct_even_for_explicit_null() {
    for marker in [
        json!(null),
        json!(false),
        json!("3D"),
        json!({"x":"3d"}),
        json!("3d"),
    ] {
        for v in 0..=4 {
            let mut scene = linked_scene();
            scene["schema_version"] = json!(v);
            scene["properties"] = json!({"space":marker});
            if v < 4 || marker != "3d" {
                blocked(
                    MAP,
                    &scene,
                    if v < 4 { LEGACY } else { "scene_space_invalid" },
                    "/properties/space",
                    &marker,
                );
            }
        }
        for v in 0..=3 {
            let mut prefab = value(LAMP);
            prefab["schema_version"] = json!(v);
            prefab["space"] = marker.clone();
            if v < 3 || marker != "3d" {
                blocked(
                    PREFAB,
                    &prefab,
                    if v < 3 {
                        LEGACY
                    } else {
                        "prefab_space_invalid"
                    },
                    "/space",
                    &marker,
                );
            }
        }
    }
}

#[test]
fn every_reserved_slot_is_checked_before_old_filters_can_be_migrated() {
    const COMPONENTS: &str = "/entities/4294967297/components";
    for key in [
        "engine.transform/rotation_xyzw",
        "engine.transform/scale_z",
        "engine.camera3d",
        "engine.light3d",
        "engine.mesh3d",
        "engine.linear_motion3d",
        "engine.overlay2d",
    ] {
        let mut scene = linked_scene();
        let mut prefab = value(LAMP);
        for (doc, prefix, file) in [
            (&mut scene, COMPONENTS, MAP),
            (&mut prefab, "/components", PREFAB),
        ] {
            let components = doc.pointer_mut(prefix).unwrap();
            let got = if let Some(field) = key.strip_prefix("engine.transform/") {
                components[TRANSFORM][field] = Value::Null;
                Value::Null
            } else {
                components[key] = json!({});
                json!({})
            };
            let path = format!("{prefix}/{key}");
            blocked(file, doc, LEGACY, &path, &got);
            doc["schema_version"] = json!(1);
            doc.pointer_mut(prefix).unwrap()["engine.tile_surface_filter"] =
                json!({"target":"painted_map"});
            blocked(file, doc, LEGACY, &path, &got);
        }
    }
}

fn open_and_save_refusals(file: &str, source: &str) -> [SceneSdkError; 2] {
    match file {
        MAP => [
            SceneDocument::from_json(source).unwrap_err(),
            SceneDocument::new_template("Keep", 32)
                .to_json_for_save(source)
                .unwrap_err(),
        ],
        PREFAB => [
            PrefabDocument::from_json(source).unwrap_err(),
            PrefabDocument::new("keep", "Keep", "Props")
                .to_json_for_save(source)
                .unwrap_err(),
        ],
        _ => panic!("unknown fixture {file}"),
    }
}

fn duplicate_blocked(file: &str, source: &str, key: &str) {
    for refusal in open_and_save_refusals(file, source) {
        let error = refusal.to_string();
        assert!(
            error.contains("duplicate") && error.contains(key),
            "{error}"
        );
    }
    let review = plan(file, source);
    let report = review.files.iter().find(|f| f.path == file).unwrap();
    let issue = report.issue.as_ref().unwrap();
    assert_eq!(issue.code, "upgrade.not_json");
    assert!(issue.message.contains("duplicate") && issue.message.contains(key));
    assert_eq!(review.status, PlanStatus::Blocked);
    assert!(report.steps.is_empty());
    assert!(review.writes().is_empty());
}

#[test]
fn duplicate_prefab_fields_are_never_silently_collapsed_at_open_or_upgrade() {
    for key in [
        "schema_version",
        "prefab_id",
        "display_name",
        "category",
        "thumbnail",
        "components",
        "space",
    ] {
        let mut base = value(LAMP);
        base["space"] = json!("2d");
        let input = base.to_string();
        let duplicate = format!(r#"{{"{key}":null,{}"#, &input[1..]);
        // Keep a legal version first so duplicate version keys test the same refusal.
        let source = if key == "schema_version" {
            format!(r#"{{"schema_version":2,{}"#, &input[1..])
        } else {
            duplicate
        };
        duplicate_blocked(PREFAB, &source, key);
    }
    let future = r#"{"space":false,"space":null,"schema_version":4}"#;
    assert!(matches!(
        PrefabDocument::from_json(future),
        Err(SceneSdkError::UnsupportedSchemaVersion { found: 4, .. })
    ));
    assert!(
        plan(PREFAB, future)
            .files
            .iter()
            .any(|file| file.status == FileStatus::Future)
    );
}

#[test]
fn ambiguous_versions_hidden_legacy_fields_and_nested_extension_duplicates_block_writes() {
    let map = linked_scene().to_string();
    let prefab = value(LAMP).to_string();
    let hidden_space = map.replacen('{', r#"{"properties":{"space":"3d","sp\u0061ce":"2d"},"#, 1);
    duplicate_blocked(MAP, &hidden_space, "space");
    for (file, base, old, current) in [(MAP, &map, 3, 4), (PREFAB, &prefab, 2, 3)] {
        for fields in [
            r#""schema_version":8,"schema_version":1"#,
            r#""schema_version":1,"schema_version":8"#,
            r#""schema_version":8,"schema_vers\u0069on":8"#,
        ] {
            let text = base.replace(&format!(r#""schema_version":{old}"#), fields);
            duplicate_blocked(file, &text, "schema_version");
        }
        let hidden_component = base.replacen(
            r#""engine.transform":"#,
            r#""engine.transform":{"scale_z":1},"engine.transform":"#,
            1,
        );
        duplicate_blocked(file, &hidden_component, "engine.transform");
        for version in [old, current] {
            let text = base.replace(
                &format!(r#""schema_version":{old}"#),
                &format!(r#""schema_version":{version}"#),
            );
            let extension = text.replacen('{', r#"{"x":[{},{"k":null,"\u006b":1}],"#, 1);
            duplicate_blocked(file, &extension, "k");
        }
    }
}

#[test]
fn future_versions_win_over_conflicting_markers_and_unknown_fields() {
    let bad = json!(false);
    for error in [
        read_scene_space(5, Some(&bad)).unwrap_err(),
        read_prefab_space(4, Some(&bad)).unwrap_err(),
    ] {
        assert!(matches!(
            error,
            SceneSdkError::UnsupportedSchemaVersion { .. }
        ));
    }
    for (file, version) in [
        (MAP, 5_u64),
        (PREFAB, 4),
        (MAP, u64::MAX),
        (PREFAB, u64::MAX),
    ] {
        let source = json!({"schema_version":version, "properties":{"space":false}, "space":false})
            .to_string();
        let malformed = if file == MAP {
            r#""properties":false,"entities":[null]"#
        } else {
            r#""components":[],"space":null"#
        };
        for source in [
            source,
            format!(r#"{{{malformed},"schema_version":{version}}}"#),
            format!(r#"{{"x":[{{"k":1,"k":2}}],{malformed},"schema_version":{version}}}"#),
        ] {
            let refusals = open_and_save_refusals(file, &source);
            for error in refusals {
                assert!(
                    matches!(error, SceneSdkError::UnsupportedSchemaVersion {found, ..}
                if found == u32::try_from(version).unwrap_or(u32::MAX))
                );
            }
            let review = plan(file, &source);
            let report = review.files.iter().find(|f| f.path == file).unwrap();
            assert_eq!(report.status, FileStatus::Future);
            assert_eq!(
                report.issue.as_ref().unwrap().code,
                "upgrade.future_version"
            );
            assert!(review.writes().is_empty());
        }
    }
}

#[test]
fn ordinary_saves_keep_explicit_markers_and_existing_2d_features_at_their_own_versions() {
    let mut scene = linked_scene();
    scene["properties"] = json!({"space":"2d", "x_origin":f64::from(217.6_f32)});
    let source = scene.to_string();
    let mut doc = SceneDocument::from_json(&source).unwrap();
    assert_eq!(doc.space().unwrap(), Space::TwoD);
    assert_eq!(doc.properties["space"], "2d");
    assert_eq!(
        doc.properties["x_origin"].as_f64(),
        Some(f64::from(217.6_f32))
    );
    assert_eq!(
        plan(MAP, &source).writes()[MAP].text,
        doc.to_json_pretty().unwrap()
    );
    doc.properties.insert(
        "game_projection".into(),
        json!(GridProjection::Isometric2to1),
    );
    let saved = doc.to_json_for_save(&source).unwrap();
    assert_eq!(value(&saved)["schema_version"], 3);
    assert_eq!(SceneDocument::from_json(&saved).unwrap(), doc);

    let mut prefab = value(LAMP);
    prefab["space"] = json!("2d");
    let source = prefab.to_string();
    let mut lamp = PrefabDocument::from_json(&source).unwrap();
    assert_eq!(lamp.space().unwrap(), Space::TwoD);
    assert_eq!(lamp.extra["space"], "2d");
    assert_eq!(
        plan(PREFAB, &source).writes()[PREFAB].text,
        lamp.to_json_pretty().unwrap()
    );
    lamp.components.insert(
        "engine.tile_surface_filter".into(),
        json!({"target":"painted_map"}),
    );
    let saved = lamp.to_json_for_save(&source).unwrap();
    assert_eq!(value(&saved)["schema_version"], 2);
    assert_eq!(PrefabDocument::from_json(&saved).unwrap(), lamp);
}

#[test]
fn ordinary_save_cannot_add_strip_or_convert_a_marker() {
    for marker in [None, Some("2d"), Some("3d")] {
        let mut scene = SceneDocument::new_template("Original", 32);
        let mut prefab = PrefabDocument::new("original", "Original", "Props");
        if let Some(value) = marker {
            scene.properties.insert("space".into(), json!(value));
            prefab.extra.insert("space".into(), json!(value));
        }
        let source = scene.to_json_pretty().unwrap();
        let original = prefab.to_json_pretty().unwrap();
        for proposed in [None, Some("2d"), Some("3d")] {
            scene.properties.remove("space");
            prefab.extra.remove("space");
            if let Some(value) = proposed {
                scene.properties.insert("space".into(), json!(value));
                prefab.extra.insert("space".into(), json!(value));
            }
            let map = scene.to_json_for_save(&source);
            let lamp = prefab.to_json_for_save(&original);
            if marker == proposed {
                assert_eq!(map.unwrap(), source);
                assert_eq!(lamp.unwrap(), original);
            } else {
                // The refusal an edit of the same field gives.
                for (error, component, detail) in [
                    (
                        map.unwrap_err(),
                        "scene.properties",
                        FieldDetail::SceneSpaceImmutable,
                    ),
                    (
                        lamp.unwrap_err(),
                        "prefab",
                        FieldDetail::PrefabSpaceImmutable,
                    ),
                ] {
                    let refusal = error.field_refusal().expect("a field refusal");
                    assert_eq!(refusal.component, component);
                    assert_eq!(refusal.field, "space");
                    assert_eq!(refusal.detail, detail);
                    assert_eq!(refusal.got, json!(proposed));
                }
            }
        }
    }
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn rejected_destinations_keep_their_exact_bytes_on_disk() {
    use std::fs;
    let root = tempfile::tempdir().unwrap();
    fs::write(root.path().join(MANIFEST_PATH), br#"{"format_version":1}"#).unwrap();
    for (file, base, future) in [
        (
            MAP,
            linked_scene().to_string(),
            r#"{"properties":false,"schema_version":5}"#,
        ),
        (
            PREFAB,
            value(LAMP).to_string(),
            r#"{"components":[],"schema_version":4}"#,
        ),
    ] {
        let path = root.path().join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let duplicate = base.replacen('{', r#"{"x":[{"a":1,"a":2}],"#, 1);
        for source in [duplicate.as_str(), future] {
            fs::write(&path, source).unwrap();
            if file == MAP {
                SceneDocument::new_template("Keep", 32)
                    .save_to_path(&path)
                    .unwrap_err();
            } else {
                PrefabDocument::new("keep", "Keep", "Props")
                    .save_to_path(&path)
                    .unwrap_err();
            }
            let review = engine_upgrade::fs::inspect(root.path(), &project_registry().unwrap())
                .unwrap()
                .plan;
            assert_eq!(review.status, PlanStatus::Blocked);
            assert!(review.writes().is_empty());
            assert_eq!(fs::read(&path).unwrap(), source.as_bytes());
        }
    }
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn copies_open_without_writes_and_reviewed_upgrades_restore_the_exact_originals() {
    use engine_upgrade::fs::{apply, inspect, restore};
    use std::fs;

    let river = linked_scene().to_string();
    let meadowbrook = [
        (
            MANIFEST_PATH,
            include_str!("../../../testdata/upgrade/preview2/Meadowbrook/patina.project.json"),
        ),
        (
            "behaviors/guide.pscript",
            include_str!("../../../testdata/upgrade/preview2/Meadowbrook/behaviors/guide.pscript"),
        ),
        ("scenes/meadowbrook.scene.json", MEADOWBROOK),
    ];
    let firefly = [
        (
            MANIFEST_PATH,
            include_str!("../../../testdata/upgrade/preview2/FireflyCrossing/patina.project.json"),
        ),
        (MAP, FIREFLY),
    ];
    let linked = [
        (MANIFEST_PATH, r#"{"format_version":1}"#),
        (MAP, river.as_str()),
        (PREFAB, LAMP),
    ];
    let registry = project_registry().unwrap();
    for files in [&meadowbrook[..], &firefly[..], &linked[..]] {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for &(rel, text) in files {
            let path = root.join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, text).unwrap();
            if rel.ends_with(".scene.json") {
                let opened = SceneDocument::load_from_path(&path).unwrap();
                assert_eq!(opened.schema_version, 4);
                assert_eq!(opened.space().unwrap(), Space::TwoD);
                assert!(SceneDocument::new_3d("Other").save_to_path(&path).is_err());
            } else if rel == PREFAB {
                let opened =
                    PrefabDocument::from_json(&fs::read_to_string(&path).unwrap()).unwrap();
                assert_eq!(opened.schema_version, 3);
                assert_eq!(opened.space().unwrap(), Space::TwoD);
                assert!(
                    PrefabDocument::new_3d("other", "Other", "Props")
                        .save_to_path(&path)
                        .is_err()
                );
            }
        }
        let review = inspect(root, &registry).unwrap().plan;
        assert_eq!(review.status, PlanStatus::Ready);
        assert_eq!(review, inspect(root, &registry).unwrap().plan);
        for &(rel, original) in files {
            assert_eq!(fs::read(root.join(rel)).unwrap(), original.as_bytes());
        }
        let receipt = apply(root, &registry, &review.plan_id, "test").unwrap();
        for &(rel, original) in files {
            let expected = if rel == PREFAB || rel.ends_with(".scene.json") {
                let backup = root.join(&receipt.backup).join("before").join(rel);
                assert_eq!(fs::read(backup).unwrap(), original.as_bytes());
                &review.writes()[rel].text
            } else {
                original
            };
            assert_eq!(fs::read(root.join(rel)).unwrap(), expected.as_bytes());
        }
        assert_eq!(
            inspect(root, &registry).unwrap().plan.status,
            PlanStatus::Current
        );
        restore(root, receipt.record, "test").unwrap();
        for &(rel, original) in files {
            assert_eq!(fs::read(root.join(rel)).unwrap(), original.as_bytes());
        }
    }
}

#[test]
fn direct_legacy_candidates_use_the_reader_before_preserving_the_destination_schema() {
    // Exercise the version-only steps and the v1 migration that adds a real target.
    const LOOM: &str =
        include_str!("../../../testdata/upgrade/constructed/tile-filter-v1/scenes/loom.scene.json");
    const LOOM_PREFAB: &str = include_str!(
        "../../../testdata/upgrade/constructed/tile-filter-v1/prefabs/loom.prefab.json"
    );
    let linked = linked_scene().to_string();
    for source in [linked.as_str(), LOOM] {
        let mut raw: SceneDocument = serde_json::from_str(source).unwrap();
        let before = raw.to_json_pretty().unwrap();
        let review = plan(MAP, source);
        let current = &review.writes()[MAP].text;
        assert_eq!(raw.to_json_for_save(current).unwrap(), *current);
        assert_eq!(value(&raw.to_json_for_save(source).unwrap()), value(source));
        assert_eq!(raw.to_json_pretty().unwrap(), before);
        raw.schema_version = SCENE_SCHEMA_VERSION + 1;
        assert!(matches!(
            raw.to_json_for_save(current),
            Err(SceneSdkError::UnsupportedSchemaVersion { .. })
        ));
    }
    for source in [LAMP, LOOM_PREFAB] {
        let mut raw: PrefabDocument = serde_json::from_str(source).unwrap();
        let review = plan(PREFAB, source);
        let current = &review.writes()[PREFAB].text;
        assert_eq!(raw.to_json_for_save(current).unwrap(), *current);
        assert_eq!(raw.to_json_for_save(source).unwrap(), source);
        assert_eq!(raw.to_json_pretty().unwrap(), source);
        raw.schema_version = PREFAB_SCHEMA_VERSION + 1;
        assert!(matches!(
            raw.to_json_for_save(current),
            Err(SceneSdkError::UnsupportedSchemaVersion { .. })
        ));
    }
}

#[test]
fn flattened_extensions_cannot_replace_omitted_fields_or_duplicate_written_fields() {
    let mut doc = SceneDocument::from_json(&linked_scene().to_string()).unwrap();
    let original = doc.to_json_pretty().unwrap();
    for field in ["properties", "name", "schema_version", "size_px"] {
        doc.extra.insert(field.into(), json!({"space":"3d"}));
        assert!(doc.to_json_pretty().is_err());
        assert!(doc.to_json_for_save(&original).is_err());
        doc.extra.remove(field);
    }
    let id = SceneEntityId(4294967297);
    doc.entities
        .get_mut(&id)
        .unwrap()
        .extra
        .insert("components".into(), json!({}));
    assert!(doc.to_json_for_save(&original).is_err());
    let mut tiles = SceneDocument::new_template("Map", 32);
    tiles.tile_layers[0]
        .extra
        .insert("visible".into(), json!(false));
    assert!(tiles.to_json_pretty().is_err());
    let mut lamp = PrefabDocument::from_json(LAMP).unwrap();
    lamp.extra.insert("components".into(), json!({}));
    assert!(lamp.to_json_for_save(LAMP).is_err());
    assert!(lamp.to_json_pretty().is_err());
}

#[test]
fn positional_arrays_cannot_stand_in_for_saved_objects() {
    for (file, source) in [
        (MAP, "[4]"),
        (PREFAB, "[3]"),
        (MAP, r#"{"schema_version":4,"properties":[]}"#),
        (MAP, r#"{"schema_version":4,"entities":{"1":[{}]}}"#),
    ] {
        open_and_save_refusals(file, source);
        let review = plan(file, source);
        assert_eq!(review.status, PlanStatus::Blocked);
        assert!(review.writes().is_empty());
    }
    let mut doc = SceneDocument::new_template("Map", 32);
    doc.extra.insert(
        "plugin".into(),
        json!({"properties":[],"entities":{"1":[{}]}}),
    );
    let saved = doc.to_json_pretty().unwrap();
    assert_eq!(SceneDocument::from_json(&saved).unwrap(), doc);
    assert_eq!(doc.to_json_for_save(&saved).unwrap(), saved);
    let mut prefab = PrefabDocument::from_json(LAMP).unwrap();
    prefab.extra.insert("properties".into(), json!([]));
    let saved = prefab.to_json_pretty().unwrap();
    assert_eq!(prefab.to_json_for_save(&saved).unwrap(), saved);
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn rejected_candidates_and_positional_destinations_leave_all_disk_bytes_intact() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("sample.scene.json");
    let mut doc = SceneDocument::new_template("Keep", 32);
    for source in ["[4]", r#"{"schema_version":4,"properties":[]}"#] {
        std::fs::write(&path, source).unwrap();
        assert!(doc.save_to_path(&path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), source.as_bytes());
    }
    std::fs::write(&path, MEADOWBROOK).unwrap();
    doc.extra.insert("properties".into(), json!({"space":"3d"}));
    assert!(doc.save_to_path(&path).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), MEADOWBROOK.as_bytes());
    let path = root.path().join("sample.prefab.json");
    let mut lamp = PrefabDocument::from_json(LAMP).unwrap();
    std::fs::write(&path, "[3]").unwrap();
    assert!(lamp.save_to_path(&path).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), b"[3]");
    std::fs::write(&path, LAMP).unwrap();
    lamp.extra.insert("schema_version".into(), json!(1));
    assert!(lamp.save_to_path(&path).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), LAMP.as_bytes());
}

/// The exact bytes a new 3D document is written with, the same on every target.
#[test]
fn new_3d_documents_have_pinned_bytes() {
    let sky = SceneDocument::new_3d("Sky").to_json_pretty().unwrap();
    let lamp = PrefabDocument::new_3d("lamp", "Lamp", "Props")
        .to_json_pretty()
        .unwrap();
    assert_eq!(
        (
            sha256_hex(sky.as_bytes()).as_str(),
            sha256_hex(lamp.as_bytes()).as_str()
        ),
        (
            "57c74c57a2e06611f39ea62f1906c3da1c1f6c757a4e7a38402cb9b9acb47c9d",
            "4d559a28186421758c1310b19a7e701cbc329f97c85bc5152c2d024492195f17"
        ),
        "{sky}\n{lamp}"
    );
}

/// Hosts resolve every scene as 2D until the 3D components exist, so opening, playing and
/// registering a 3D document is refused rather than read wrongly. Reading and saving are not.
#[test]
fn a_3d_document_opens_and_starts_only_where_3d_is_built_in() {
    let scene = SceneDocument::new_3d("Sky");
    let prefab = PrefabDocument::new_3d("lamp", "Lamp", "Props");
    let got = json!("3d");
    let unsupported = "scene_space_unsupported";
    refused(
        scene.require_2d().unwrap_err(),
        unsupported,
        "/properties/space",
        &got,
    );
    // A build without the 3D components opens only 2D documents.
    let opens = [check_map_opens(&scene), check_prefab_opens(&prefab)];
    for opened in opens {
        assert_eq!(opened.is_ok(), cfg!(feature = "mesh3d"), "{opened:?}");
    }
    if cfg!(feature = "mesh3d") {
        let mut tiled = scene.clone();
        tiled.tile_layers = SceneDocument::new_template("Flat", 32).tile_layers;
        refused(
            check_map_opens(&tiled).unwrap_err(),
            "space_unsupported",
            "/tile_layers",
            &json!(tiled.tile_layers.len()),
        );
    }
    refused(
        prefab.require_2d().unwrap_err(),
        "prefab_space_unsupported",
        "/space",
        &got,
    );
    let mut world = engine_ecs::World::new();
    let reg = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::new();
    if cfg!(feature = "mesh3d") {
        scene.instantiate(&mut world, &reg, &prefabs).unwrap();
        let mut tiled = scene.clone();
        tiled.tile_layers = SceneDocument::new_template("Flat", 32).tile_layers;
        let error = tiled
            .instantiate(&mut engine_ecs::World::new(), &reg, &prefabs)
            .map(|_| ())
            .unwrap_err();
        refused(
            error,
            "space_unsupported",
            "/tile_layers",
            &json!(tiled.tile_layers.len()),
        );
    } else {
        let error = scene
            .instantiate(&mut world, &reg, &prefabs)
            .map(|_| ())
            .unwrap_err();
        refused(error, unsupported, "/properties/space", &got);
    }

    let mut flat = SceneDocument::new_template("Flat", 32);
    check_map_opens(&flat).unwrap();
    flat.properties.insert("space".into(), json!("2d"));
    check_map_opens(&flat).unwrap();
}

/// Replay pins digest [`fingerprint_content`]. Version 4 and prefab version 3 changed no 2D
/// gameplay, so a pin recorded before them still matches; a 3D document never matches one.
#[test]
fn fingerprints_of_2d_documents_survive_the_space_versions() {
    let content = |scene: &SceneDocument, prefab: &PrefabDocument| {
        let mut prefabs = PrefabRegistry::new();
        prefabs.register(prefab.clone());
        fingerprint_content(scene, &prefabs).unwrap()
    };
    let mut scene = SceneDocument::from_json(&linked_scene().to_string()).unwrap();
    let mut prefab = PrefabDocument::from_json(LAMP).unwrap();
    assert_eq!((scene.schema_version, prefab.schema_version), (4, 3));
    let current = content(&scene, &prefab);
    scene.schema_version = 3;
    prefab.schema_version = 2;
    // What the hosts digested before either version existed: the documents as they are.
    assert_eq!(current, json!({"scene":scene, "prefabs":[prefab]}));
    assert_eq!(current, content(&scene, &prefab));

    for (version, prefab_version) in [(2, 1), (5, 4)] {
        scene.schema_version = version;
        prefab.schema_version = prefab_version;
        let other = content(&scene, &prefab);
        assert_eq!(other["scene"]["schema_version"], version);
        assert_eq!(other["prefabs"][0]["schema_version"], prefab_version);
    }
    scene.schema_version = 4;
    prefab.schema_version = 3;
    scene.properties.insert("space".into(), json!("3d"));
    prefab.extra.insert("space".into(), json!("3d"));
    let solid = content(&scene, &prefab);
    assert_eq!(solid["scene"]["schema_version"], 4);
    assert_eq!(solid["prefabs"][0]["schema_version"], 3);
}

/// Prefabs were read with serde_json's fast float parser until version 3, and pins digested
/// what it gave. They now load exactly, and the fingerprint still gives the older numbers.
#[test]
fn a_prefab_with_long_decimals_keeps_its_older_fingerprint() {
    let mut source = value(LAMP);
    source["components"][TRANSFORM]["z"] = json!(0);
    source["components"]["game.speed"] = json!({"near":1});
    let text = source
        .to_string()
        .replace(r#""z":0"#, r#""z":9.600000381469727"#)
        .replace(r#""near":1"#, r#""near":3.9000000000000004"#);
    // The reader as it was: a plain typed parse of the file.
    let older: PrefabDocument = serde_json::from_str(&text).unwrap();
    let now = PrefabDocument::from_json(&text).unwrap();
    assert_eq!(now.components[TRANSFORM]["z"], json!(9.600000381469727_f64));
    assert_ne!(older.components, now.components, "the two readers differ");
    let mut prefabs = PrefabRegistry::new();
    prefabs.register(now);
    let content = fingerprint_content(&SceneDocument::new_template("Map", 32), &prefabs).unwrap();
    assert_eq!(content["prefabs"], json!([older]));
}

/// A 3D prefab is refused where every host resolves it, so no caller can place it as 2D.
#[test]
fn a_3d_prefab_is_refused_wherever_an_entity_uses_it() {
    let mut prefabs = PrefabRegistry::new();
    prefabs.register(PrefabDocument::new_3d("prop.river_lamp", "Lamp", "Props"));
    let map = SceneDocument::from_json(&linked_scene().to_string()).unwrap();
    let registry = ComponentRegistry::with_engine_defaults();
    let (code, got) = ("prefab_space_unsupported", json!("3d"));
    let error = map.entities[&SceneEntityId(4294967297)]
        .resolve_components(&registry, &prefabs)
        .unwrap_err();
    refused(error, code, "/space", &got);
    let error = map
        .instantiate(&mut engine_ecs::World::new(), &registry, &prefabs)
        .map(|_| ())
        .unwrap_err();
    refused(error, code, "/space", &got);
}
