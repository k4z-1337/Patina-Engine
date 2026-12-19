//! Space is selected on creation. Every subsequent property edit is refused,
//! including no-op sets/removes in a combined transaction or an interactive edit.

use engine_scene::{
    ComponentRegistry, PrefabRegistry, SceneDocument, SceneSdkError, UndoStack,
    command_bus::{SceneEdit, SceneTransaction, TransactionError},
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

fn refusal(error: SceneSdkError) {
    let SceneSdkError::Space(detail) = error else {
        panic!("wrong error {error:?}")
    };
    assert_eq!(detail.code, "scene_space_immutable");
    assert_eq!(detail.path, "/properties/space");
    assert!(!detail.expected.is_empty() && !detail.hint.is_empty());
}

#[test]
fn space_cannot_be_overridden_even_by_a_noop_or_combined_edit() {
    let registry = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::new();
    let implicit = SceneDocument::new_template("plain", 32);
    let mut explicit = implicit.clone();
    explicit.properties.insert("space".into(), json!("2d"));
    for original in [implicit, explicit, SceneDocument::new_3d("depth")] {
        let mut doc = original.clone();
        let mut history = UndoStack::new();
        for attempt in attempts() {
            let prior = SceneEdit::SetSceneProperty {
                field: "plugin.scene".into(),
                value: json!(true),
            };
            let edits = [prior, attempt];
            let transaction = SceneTransaction {
                label: "Space cannot be rewritten",
                expected_revision: 0,
                edits: &edits,
            };
            for dry_run in [true, false] {
                match transaction.run(&mut doc, &mut history, &registry, &prefabs, dry_run) {
                    Err(TransactionError::InvalidEdit { index: 1, source }) => refusal(source),
                    _ => panic!("space edit did not fail at its own path"),
                }
                assert_eq!(doc, original);
                assert_eq!(history.revision(), 0);
                assert_eq!(history.undo_len(), 0);
            }
            let result = edits[1].execute(&mut history, &mut doc, &registry, &prefabs, None);
            refusal(result.expect_err("an interactive edit must not bypass the guard"));
            assert_eq!(doc, original);
            assert_eq!(history.revision(), 0);
        }
    }
}
