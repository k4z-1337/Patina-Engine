//! A build of export without the `dynamics` feature cannot judge rigid bodies and hinge joints
//! as the solver would stand them, so it refuses them instead of exporting them unjudged.
//! Studio and patina-mcp enable the feature; no player does.
#![cfg(all(
    feature = "import-authoring",
    not(feature = "dynamics"),
    not(target_family = "wasm")
))]

use engine_scene::{ComponentRegistry, EntityRecord, PrefabRegistry, SceneDocument};
use engine_sprite::project::export::{ExportTarget, player_for_scene, preflight_export};
use serde_json::json;

#[test]
fn a_rigid_body_or_hinge_is_refused_by_export_built_without_the_dynamics_check() {
    let root = tempfile::tempdir().unwrap();
    for (component, value) in [
        (
            "engine.rigid_body_2d",
            json!({"settings": {"id": "crate", "kind": "dynamic",
                "collider": {"shape": {"kind": "box", "half": [8.0, 8.0]}}}}),
        ),
        (
            "engine.joint_2d",
            json!({"settings": {"id": "hinge", "first": "a", "second": "b",
                "anchor_first": [0.0, 0.0], "anchor_second": [0.0, 0.0]}}),
        ),
    ] {
        let mut doc = SceneDocument::new_template("Yard", 16);
        let id = doc.allocate_entity_id();
        let components = [
            ("engine.transform".to_owned(), json!({"xy": [0.0, 0.0]})),
            (component.to_owned(), value),
        ]
        .into_iter()
        .collect();
        doc.entities.insert(
            id,
            EntityRecord {
                extra: Default::default(),
                id,
                prefab: None,
                components,
            },
        );
        let (registry, prefabs) = (
            ComponentRegistry::with_engine_defaults(),
            PrefabRegistry::default(),
        );
        assert_eq!(
            player_for_scene(&doc, &registry, &prefabs),
            "authored_scene_dynamics"
        );
        let e = preflight_export(
            root.path(),
            Some(""),
            &doc,
            &registry,
            &prefabs,
            ExportTarget::Web,
            Err("no player"),
        )
        .unwrap_err();
        assert_eq!(e.code, "export_component_unavailable");
        assert_eq!(e.component.as_deref(), Some(component));
        assert_eq!(
            e.message,
            format!(
                "Scene entity {} uses {component}, which this build of export cannot check. Export from Patina Studio or patina-mcp.",
                id.0
            )
        );
    }
}
