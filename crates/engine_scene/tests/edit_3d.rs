//! Reading and editing a 3D scene from its own space: defaults, prefabs and field kinds are
//! those of 3D, and a 2D scene's do not change. Pure; run on native and under Wasmtime.
use engine_scene::{
    ComponentRegistry, EntityRecord, PrefabDocument, PrefabRegistry, SceneDocument, SceneSdkError,
    document::Space,
};
use serde_json::{Value, json};

const TRANSFORM: &str = "engine.transform";

fn registry() -> ComponentRegistry {
    ComponentRegistry::with_engine_defaults()
}

fn prefab(space: Space, id: &str) -> PrefabDocument {
    match space {
        Space::TwoD => PrefabDocument::new(id, id, "Test"),
        Space::ThreeD => PrefabDocument::new_3d(id, id, "Test"),
    }
    .with_component(TRANSFORM, json!({"z": 4.0}))
}

/// A prefab of each space, named after it.
fn prefabs() -> PrefabRegistry {
    let mut prefabs = PrefabRegistry::new();
    for space in [Space::TwoD, Space::ThreeD] {
        prefabs.register(prefab(space, &space.to_string()));
    }
    prefabs
}

fn space_code(error: &SceneSdkError) -> (&'static str, &Value) {
    match error {
        SceneSdkError::Space(refusal) => (refusal.code, &refusal.got),
        other => panic!("expected a space refusal, got {other:?}"),
    }
}

#[test]
fn components_resolve_with_the_defaults_of_the_space() {
    let mut record = EntityRecord {
        id: engine_scene::SceneEntityId(1),
        prefab: None,
        components: [(TRANSFORM.to_owned(), json!({"xy": [1.0, 2.0]}))].into(),
        extra: Default::default(),
    };
    let (registry, prefabs) = (registry(), prefabs());
    let in_3d = record.resolve_components_in(Space::ThreeD, &registry, &prefabs);
    assert_eq!(
        in_3d.unwrap()[TRANSFORM],
        json!({"xy": [1.0, 2.0], "z": 0.0, "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
            "scale_xy": [1.0, 1.0], "scale_z": 1.0})
    );
    let in_2d = record.resolve_components_in(Space::TwoD, &registry, &prefabs);
    assert_eq!(
        in_2d.unwrap()[TRANSFORM],
        json!({"xy": [1.0, 2.0], "z": 0.0, "rotation_deg": 0.0, "scale_xy": [1.0, 1.0]})
    );

    // A prefab stores only what it sets, and an override lies on top.
    for space in [Space::TwoD, Space::ThreeD] {
        record.prefab = Some(space.to_string());
        let resolved = record.resolve_components_in(space, &registry, &prefabs);
        assert_eq!(
            resolved.unwrap()[TRANSFORM],
            json!({"xy": [1.0, 2.0], "z": 4.0})
        );
    }
}

#[test]
fn a_prefab_is_refused_in_a_document_of_the_other_space() {
    let (registry, prefabs) = (registry(), prefabs());
    let place = |id: Space| EntityRecord {
        id: engine_scene::SceneEntityId(1),
        prefab: Some(id.to_string()),
        components: Default::default(),
        extra: Default::default(),
    };
    let flat = place(Space::TwoD)
        .resolve_components_in(Space::ThreeD, &registry, &prefabs)
        .unwrap_err();
    assert_eq!(space_code(&flat), ("prefab_space_mismatch", &json!("2d")));
    // The other way round keeps the code it has always had, through both functions.
    let solid = place(Space::ThreeD);
    for error in [
        solid.resolve_components_in(Space::TwoD, &registry, &prefabs),
        solid.resolve_components(&registry, &prefabs),
    ] {
        let error = error.unwrap_err();
        assert_eq!(
            space_code(&error),
            ("prefab_space_unsupported", &json!("3d"))
        );
    }
}

#[test]
fn a_scene_reads_an_effective_value_in_its_own_space() {
    let (registry, prefabs) = (registry(), prefabs());
    for (mut doc, turn, absent) in [
        (
            SceneDocument::new_3d("Yard"),
            ("rotation_xyzw", json!([0.0, 0.0, 0.0, 1.0])),
            "rotation_deg",
        ),
        (
            SceneDocument::new_template("Yard", 32),
            ("rotation_deg", json!(0.0)),
            "rotation_xyzw",
        ),
    ] {
        let id = engine_scene::SceneEntityId(1);
        doc.entities.insert(
            id,
            EntityRecord {
                id,
                prefab: None,
                components: [(TRANSFORM.to_owned(), json!({"z": 2.0}))].into(),
                extra: Default::default(),
            },
        );
        let read = |field| {
            doc.get_effective_property(id, TRANSFORM, field, &registry, &prefabs)
                .unwrap()
        };
        assert_eq!(read(turn.0), Some(turn.1));
        assert_eq!(read(absent), None);
        assert_eq!(read("z"), Some(json!(2.0)));
    }
}
