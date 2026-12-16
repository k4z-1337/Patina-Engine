//! Failures shared by export planning and publishing, before any bundle is created.
#![cfg(all(feature = "import-authoring", not(target_family = "wasm")))]

use engine_scene::{ComponentRegistry, EntityRecord, PrefabRegistry, SceneDocument};
use engine_sprite::project::export::{ExportIssue, ExportTarget, export_scene, preflight_export};
use glam::IVec2;
use serde_json::json;
use std::{fs, path::Path};

fn painted() -> SceneDocument {
    let mut doc = SceneDocument::new_template("Docks", 16);
    doc.layer_mut("Ground")
        .unwrap()
        .set_tile(IVec2::ZERO, 1)
        .unwrap();
    doc
}

fn web_player() -> tempfile::TempDir {
    let player = tempfile::tempdir().unwrap();
    for file in [
        "index.html",
        "authored_scene.js",
        "icon-192.png",
        "icon-512.png",
        "manifest.webmanifest",
    ] {
        fs::write(player.path().join(file), file).unwrap();
    }
    fs::write(
        player.path().join("authored_scene_bg.wasm"),
        b"\0asm\x01\0\0\0",
    )
    .unwrap();
    player
}

fn check(issue: &ExportIssue, code: &str) {
    assert_eq!(issue.code, code, "{issue:?}");
    for text in [
        &issue.path,
        &issue.message,
        &issue.hint,
        &issue.expected,
        &issue.got,
    ] {
        assert!(!text.trim().is_empty(), "{issue:?}");
    }
    if let Some(id) = &issue.entity {
        assert_eq!(&id.parse::<u64>().unwrap().to_string(), id);
        assert_eq!(issue.path, format!("scene/entities/{id}"));
    }
}

fn refused(root: &Path, doc: &SceneDocument, code: &str) -> ExportIssue {
    let player = web_player();
    let registry = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::default();
    let plan = preflight_export(
        root,
        Some(""),
        doc,
        &registry,
        &prefabs,
        ExportTarget::Web,
        Ok(player.path()),
    )
    .unwrap_err();
    check(&plan, code);
    assert!(!root.join("exports").exists());
    assert!(!root.join(".patina-sprite.lock").exists());
    let published = export_scene(
        root,
        Some(""),
        doc,
        &registry,
        &prefabs,
        ExportTarget::Web,
        player.path(),
    )
    .unwrap_err();
    assert_eq!(published, plan);
    assert!(!root.join("exports").exists());
    *plan
}

#[test]
fn unresolved_prefab_preserves_the_instance_id_beyond_json_integer_precision() {
    let root = tempfile::tempdir().unwrap();
    let mut doc = painted();
    doc.next_entity_id = u64::MAX - 1;
    let id = doc.allocate_entity_id();
    doc.entities.insert(
        id,
        EntityRecord {
            id,
            prefab: Some("prop.absent".into()),
            components: Default::default(),
            extra: Default::default(),
        },
    );
    let issue = refused(root.path(), &doc, "export_prefab_resolution");
    assert_eq!(issue.entity, Some(id.0.to_string()));
    assert!(issue.message.contains("prop.absent"));
}

#[test]
fn invalid_starter_grid_is_reported_before_publication() {
    let root = tempfile::tempdir().unwrap();
    let mut doc = painted();
    doc.tile_size = 24;
    let issue = refused(root.path(), &doc, "export_starter_tiles");
    assert!(issue.message.contains("24 px"));
    assert!(issue.entity.is_none());
}

#[test]
fn excessive_painted_span_refuses_planning_and_publication_before_writing() {
    let root = tempfile::tempdir().unwrap();
    let mut doc = painted();
    doc.layer_mut("Ground")
        .unwrap()
        .set_tile(IVec2::new(i32::MAX, 0), 1)
        .unwrap();
    let issue = refused(root.path(), &doc, "export_starter_tiles");
    assert!(issue.message.contains("1048576"));
    assert_eq!(issue.path, "scene/tile_layers");
}

#[test]
fn scene_payload_cap_counts_serialized_bytes() {
    let root = tempfile::tempdir().unwrap();
    let mut doc = painted();
    // The escaped tabs alone take 8 MiB of the JSON payload.
    doc.name = "\t".repeat(4 << 20);
    let issue = refused(root.path(), &doc, "export_scene_too_large");
    assert!(issue.entity.is_none());
}

#[test]
fn missing_project_is_not_created_by_either_operation() {
    let parent = tempfile::tempdir().unwrap();
    let root = parent.path().join("absent");
    let issue = refused(&root, &painted(), "export_project_unreadable");
    assert_eq!(issue.path, "project");
    assert!(!root.exists());
}

#[test]
fn player_scene_path_cannot_be_shadowed_by_a_project_asset() {
    let root = tempfile::tempdir().unwrap();
    let mut doc = painted();
    let id = doc.allocate_entity_id();
    doc.entities.insert(
        id,
        EntityRecord {
            id,
            prefab: None,
            components: [(
                "engine.particle_emitter_2d".into(),
                json!({"image":"scene.json"}),
            )]
            .into_iter()
            .collect(),
            extra: Default::default(),
        },
    );
    fs::write(root.path().join("scene.json"), b"project asset").unwrap();
    let issue = refused(root.path(), &doc, "export_path_reserved");
    assert_eq!(issue.asset.as_deref(), Some("scene.json"));
    assert_eq!(
        fs::read(root.path().join("scene.json")).unwrap(),
        b"project asset"
    );
}

#[test]
fn preflight_counts_the_player_in_the_total_without_reading_the_module() {
    let root = tempfile::tempdir().unwrap();
    let player = web_player();
    let doc = painted();
    let registry = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::default();
    let plan = || {
        preflight_export(
            root.path(),
            Some(""),
            &doc,
            &registry,
            &prefabs,
            ExportTarget::Web,
            Ok(player.path()),
        )
    };
    let baseline = plan().unwrap();
    assert!(baseline.ready);
    let module = fs::OpenOptions::new()
        .write(true)
        .open(player.path().join("authored_scene_bg.wasm"))
        .unwrap();
    let cap = 768u64 << 20;
    let shell = baseline
        .estimated_bytes
        .checked_sub(module.metadata().unwrap().len())
        .unwrap();
    let at_limit = cap.checked_sub(shell).unwrap();
    module.set_len(at_limit).unwrap();
    assert_eq!(plan().unwrap().estimated_bytes, cap);
    module.set_len(at_limit.checked_add(1).unwrap()).unwrap();
    check(&plan().unwrap_err(), "export_too_large");
    assert!(!root.path().join("exports").exists());
}
