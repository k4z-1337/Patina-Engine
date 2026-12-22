//! A scene's `space` is chosen when the scene is created and no edit changes it afterwards:
//! every set or remove of `properties.space` is refused by the shared command bus, through
//! Studio's interactive edit and through transactions (MCP), dry run and commit alike,
//! including no-op edits and an edit that follows a valid one in the same batch. The refusal
//! comes from the reflected spec's edit policy (`metadata::SPACE`), not from its name.
//! Pure; runs on native and on `wasm32-wasip1` under Wasmtime.

use engine_scene::{
    ComponentRegistry, FieldKind, PrefabRegistry, SceneDocument, SceneSdkError, UndoStack,
    command_bus::{SceneEdit, SceneTransaction, TransactionError},
    document::Space,
    metadata,
    registry::{EditPolicy, FieldDetail},
};
use serde_json::{Value, json};

fn attempts() -> [SceneEdit; 4] {
    let set = |value| SceneEdit::SetSceneProperty {
        field: "space".into(),
        value,
    };
    [
        set(json!("2d")),
        set(json!("3d")),
        set(Value::Null),
        SceneEdit::RemoveSceneProperty {
            field: "space".into(),
        },
    ]
}

/// The value the refusal reports: the proposed value, or `null` for a remove.
fn proposed(edit: &SceneEdit) -> Value {
    match edit {
        SceneEdit::SetSceneProperty { value, .. } => value.clone(),
        _ => Value::Null,
    }
}

/// The scene states a `space` edit is tried on: absent (an older map), and `"2d"` and `"3d"`
/// as a stored document may hold them.
fn documents() -> [SceneDocument; 3] {
    let absent = SceneDocument::new_template("plain", 32);
    let with = |space: &str| {
        let mut doc = absent.clone();
        doc.properties.insert("space".into(), json!(space));
        doc
    };
    [absent.clone(), with("2d"), with("3d")]
}

fn assert_refused(error: &SceneSdkError, edit: &SceneEdit, door: &str) {
    let SceneSdkError::FieldInvalid(refusal) = error else {
        panic!("{door} {edit:?}: expected FieldInvalid, got {error:?}");
    };
    assert_eq!(refusal.component, "scene.properties", "{door}");
    assert_eq!(refusal.field, "space", "{door}");
    assert_eq!(refusal.index, None, "{door}");
    assert_eq!(refusal.got, proposed(edit), "{door} {edit:?}");
    assert!(refusal.cause.is_none(), "{door}");
    assert_eq!(
        serde_json::to_value(refusal.detail).unwrap(),
        json!({"code": "scene_space_immutable"}),
        "{door}"
    );
    assert!(!refusal.detail.hint().is_empty());
    assert_eq!(
        error.to_string(),
        "Invalid value for `scene.properties.space`: a scene's space is chosen when it is created and cannot be changed",
        "{door}"
    );
}

#[test]
fn space_is_refused_on_both_doors_for_every_set_and_remove() {
    let registry = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::new();
    for original in documents() {
        for attempt in attempts() {
            let mut doc = original.clone();
            let mut history = UndoStack::new();
            // MCP's door: a transaction whose first edit is valid, so the refusal is the
            // second edit's own, and nothing of the first is kept.
            let edits = [
                SceneEdit::SetSceneProperty {
                    field: "plugin.scene".into(),
                    value: json!(true),
                },
                attempt.clone(),
            ];
            let transaction = SceneTransaction {
                label: "Change the scene's space",
                expected_revision: 0,
                edits: &edits,
            };
            for dry_run in [true, false] {
                match transaction.run(&mut doc, &mut history, &registry, &prefabs, dry_run) {
                    Err(TransactionError::InvalidEdit { index: 1, source }) => {
                        assert_refused(&source, &attempt, "transaction");
                    }
                    other => panic!(
                        "transaction (dry_run {dry_run}) {attempt:?} on {:?}: {:?}",
                        original.properties.get("space"),
                        other.map(|changes| changes.len())
                    ),
                }
                assert_eq!(doc, original);
                assert_eq!(history.revision(), 0);
                assert_eq!(history.undo_len(), 0);
            }
            // Studio's door: the same shared command, interactively.
            let error = attempt
                .execute(&mut history, &mut doc, &registry, &prefabs, None)
                .expect_err("Studio's edit must be refused too");
            assert_refused(&error, &attempt, "Studio");
            assert_eq!(doc, original);
            assert_eq!(history.revision(), 0);
            assert_eq!(history.undo_len(), 0);
        }
    }
}

#[test]
fn other_scene_properties_stay_editable_and_undoable() {
    let registry = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::new();
    for original in documents() {
        let mut doc = original.clone();
        let mut history = UndoStack::new();
        // The projection is a 2D scene's; the ID is any scene's.
        let (field, value) = match original.space().unwrap() {
            Space::TwoD => ("game_projection", json!("isometric_2_to_1")),
            Space::ThreeD => ("scene_id", json!("yard")),
        };
        let edits = [SceneEdit::SetSceneProperty {
            field: field.into(),
            value: value.clone(),
        }];
        let transaction = SceneTransaction {
            label: "Set a property",
            expected_revision: 0,
            edits: &edits,
        };
        transaction
            .run(&mut doc, &mut history, &registry, &prefabs, false)
            .expect("an editable property");
        assert_eq!(doc.properties[field], value);
        assert_eq!(
            doc.properties.get("space"),
            original.properties.get("space")
        );
        SceneEdit::RemoveSceneProperty {
            field: field.into(),
        }
        .execute(&mut history, &mut doc, &registry, &prefabs, None)
        .expect("Studio removes it");
        assert_eq!(history.undo_len(), 2);
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        assert_eq!(doc, original);
    }
}

#[test]
fn the_reflected_space_spec_is_creation_only_and_matches_the_space_type() {
    assert_eq!(Space::default(), Space::TwoD);
    for (space, name) in [(Space::TwoD, "2d"), (Space::ThreeD, "3d")] {
        assert_eq!(serde_json::to_value(space).unwrap(), json!(name));
        assert_eq!(serde_json::from_value::<Space>(json!(name)).unwrap(), space);
    }
    for wrong in ["3D", "2D", "three_d", ""] {
        assert!(
            serde_json::from_value::<Space>(json!(wrong)).is_err(),
            "{wrong}"
        );
    }
    for (spec, detail) in [
        (metadata::SPACE, FieldDetail::SceneSpaceImmutable),
        (metadata::PREFAB_SPACE, FieldDetail::PrefabSpaceImmutable),
    ] {
        assert_eq!(spec.name, "space");
        assert_eq!(spec.edit, EditPolicy::CreationOnly(detail));
        assert!(detail.is_creation_only());
        let FieldKind::Enum(names) = spec.kind else {
            panic!("{:?}", spec.kind)
        };
        let variants: Vec<Value> = [Space::TwoD, Space::ThreeD]
            .into_iter()
            .map(|s| serde_json::to_value(s).unwrap())
            .collect();
        assert_eq!(names.iter().map(|n| json!(n)).collect::<Vec<_>>(), variants);
        assert_eq!(
            (spec.default_value)(),
            serde_json::to_value(Space::default()).unwrap()
        );
    }
    assert_eq!(
        serde_json::to_value(FieldDetail::PrefabSpaceImmutable).unwrap(),
        json!({"code": "prefab_space_immutable"})
    );
    // Reserved until the scene format that stores it: not offered as an addable property.
    assert!(metadata::FIELDS.iter().all(|f| f.name != "space"));
    assert!(metadata::RESERVED.iter().any(|f| f.name == "space"));
    // A stored document with a space still validates; only edits are refused.
    for doc in documents() {
        for (field, value) in &doc.properties {
            metadata::validate(field, Some(value)).expect("stored space validates");
        }
    }
}
