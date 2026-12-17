//! A staged edit is the only candidate seen by both the reviewer and commit.
use engine_scene::{
    ComponentRegistry, PrefabRegistry, SceneDocument, SceneEntityId, UndoStack,
    command_bus::{ReviewError, SceneEdit, SceneTransaction, TransactionError},
    review::{DiffError, MAX_DIFF_BYTES, MAX_DIFF_ROWS, transaction_diff},
};
use serde_json::{Value, json};

fn paint(cell: [i32; 2], tile: i32) -> SceneEdit {
    SceneEdit::Paint {
        layer: "Ground".into(),
        cell,
        tile,
    }
}
fn spawn() -> SceneEdit {
    serde_json::from_value(json!({"op":"entity.spawn","name":"Beacon","position":[12.0,30.0]}))
        .unwrap()
}

#[test]
fn rejected_review_does_not_consume_ids_revision_dirty_bit_or_redo() {
    let mut doc = SceneDocument::new_template("yard", 16);
    let mut history = UndoStack::new();
    let reg = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::new();
    let first = [paint([-1, 2], 7)];
    SceneTransaction {
        expected_revision: 0,
        label: "First edit",
        edits: &first,
    }
    .run(&mut doc, &mut history, &reg, &prefabs, false)
    .unwrap();
    let saved = doc.clone();
    history.undo(&mut doc, &reg, &prefabs).unwrap();
    history.mark_saved();
    let original = doc.clone();
    let redo = history.next_redo_id().unwrap();
    let edits = [spawn(), paint([-1, 2], 2), paint([-1, 2], 3)];
    let tx = SceneTransaction {
        expected_revision: 2,
        label: "Close the path",
        edits: &edits,
    };
    for dry_run in [true, false] {
        let result = tx.run_reviewed(
            &mut doc,
            &mut history,
            &reg,
            &prefabs,
            dry_run,
            |before, staged| {
                assert_eq!(before, &original);
                let diff = transaction_diff(before, staged).unwrap();
                assert_eq!(diff.len(), 2);
                assert_eq!(diff[0].path, "/entities/1");
                assert_eq!(diff[1].after, Some(json!(3)));
                Err::<(), _>("route blocked")
            },
        );
        assert!(matches!(
            result,
            Err(ReviewError::Rejected("route blocked"))
        ));
        assert_eq!(doc, original);
        assert_eq!(history.next_redo_id(), Some(redo));
        assert_eq!(history.revision(), 2);
        assert!(!history.is_dirty());
    }
    history.redo(&mut doc, &reg, &prefabs).unwrap();
    assert_eq!(doc, saved);
    let stale = tx.run_reviewed(
        &mut doc,
        &mut history,
        &reg,
        &prefabs,
        false,
        |_, _| -> Result<(), ()> { panic!("must not review a stale command") },
    );
    assert!(matches!(
        stale,
        Err(ReviewError::Transaction(TransactionError::Conflict {
            expected: 2,
            actual: 3
        }))
    ));
}

#[test]
fn full_width_ids_and_cells_have_exact_history_paths_in_both_directions() {
    let mut doc = SceneDocument::new_template("shore", 16);
    doc.next_entity_id = u64::MAX - 2;
    let mut history = UndoStack::new();
    let reg = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::new();
    SceneTransaction {
        expected_revision: 0,
        label: "Add",
        edits: &[spawn()],
    }
    .run(&mut doc, &mut history, &reg, &prefabs, false)
    .unwrap();
    let prior = doc.clone();
    let edits = [
        SceneEdit::Set {
            entity: SceneEntityId(u64::MAX - 2),
            component: "engine.name".into(),
            field: "value".into(),
            value: json!("Harbor"),
        },
        paint([i32::MIN, i32::MAX], 4),
        paint([i32::MIN, i32::MAX], 7),
        paint([-1, 1], 4),
        paint([-1, 1], 0),
    ];
    let tx = SceneTransaction {
        expected_revision: 1,
        label: "Rename and paint",
        edits: &edits,
    };
    let expected = json!([
        {"path":"/entities/18446744073709551613/components/engine.name/value","before":"Beacon","after":"Harbor"},
        {"path":"/tile_layers/Ground/cells/-2147483648,2147483647","before":0,"after":7}
    ]);
    for preview in [true, false] {
        let result = tx
            .run_reviewed(
                &mut doc,
                &mut history,
                &reg,
                &prefabs,
                preview,
                transaction_diff,
            )
            .unwrap();
        assert_eq!(serde_json::to_value(result.report).unwrap(), expected);
        if preview {
            assert_eq!(doc, prior);
        }
    }
    assert_eq!(history.revision(), 2);
    assert_eq!(history.history_labels(), ["Add", "Rename and paint"]);
    let reversed = transaction_diff(&doc, &prior).unwrap();
    assert_eq!(reversed[0].before, Some(json!("Harbor")));
    assert_eq!(reversed[1].after, Some(json!(0)));
    history.undo(&mut doc, &reg, &prefabs).unwrap();
    assert_eq!(doc, prior);
}

#[test]
fn escaped_paths_distinguish_present_null_from_an_absent_value() {
    let a = SceneDocument::new_template("coast", 16);
    let mut b = a.clone();
    b.properties.insert("a~/b".into(), Value::Null);
    assert_eq!(
        serde_json::to_value(transaction_diff(&a, &b).unwrap()).unwrap(),
        json!([{"path":"/properties/a~0~1b","after":null}])
    );
    assert_eq!(
        serde_json::to_value(transaction_diff(&b, &a).unwrap()).unwrap(),
        json!([{"path":"/properties/a~0~1b","before":null}])
    );
}

#[test]
fn never_return_a_partial_review_or_assume_one_byte_per_character() {
    let a = SceneDocument::new_template("coast", 16);
    let mut b = a.clone();
    // This many control characters fit unescaped and exceed the encoded limit.
    b.properties.insert(
        "x".into(),
        json!("\u{1}".repeat(usize::try_from(MAX_DIFF_BYTES / 4).unwrap())),
    );
    assert!(matches!(transaction_diff(&a, &b), Err(DiffError::Bytes)));
    let mut b = a.clone();
    for i in 0..=MAX_DIFF_ROWS {
        b.properties.insert(i.to_string(), json!(true));
    }
    assert!(matches!(transaction_diff(&a, &b), Err(DiffError::Rows)));
}
