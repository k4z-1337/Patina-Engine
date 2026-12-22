//! An edit that breaks a rule between a component's fields is refused, by every way of making
//! one, and a component already broken can be repaired. Pure; run on native and under Wasmtime.
use engine_scene::{
    ComponentDescriptor, ComponentRegistry, EntityRecord, FieldKind, FieldSpec, HistoryRefusal,
    PrefabDocument, PrefabRegistry, SceneDocument, SceneEntityId, SceneSdkError, UndoStack,
    command_bus::{SceneEdit, SceneTransaction, TransactionError},
    commands::RecoverMapCommand,
    document::Space,
    registry::{FieldDetail, ResolvedRefusal},
};
use serde_json::{Value, json};

/// `min` may not be above `max`; each alone takes any number.
const RANGE: &str = "game.range";

fn ordered(v: &Value) -> Result<(), ResolvedRefusal> {
    let min = v["min"].as_f64();
    if min <= v["max"].as_f64() {
        return Ok(());
    }
    Err(ResolvedRefusal {
        field: "max",
        index: None,
        detail: FieldDetail::OutOfRange { min, max: None },
    })
}

fn registry() -> ComponentRegistry {
    const NUMBER: FieldKind = FieldKind::Float {
        min: None,
        max: None,
    };
    static FIELDS: &[FieldSpec] = &[
        FieldSpec {
            name: "min",
            kind: NUMBER,
            ..FieldSpec::BASE
        },
        FieldSpec {
            name: "max",
            kind: NUMBER,
            ..FieldSpec::BASE
        },
    ];
    let mut registry = ComponentRegistry::with_engine_defaults();
    registry.register(ComponentDescriptor {
        stable_id: RANGE,
        fields: FIELDS,
        default_json: || json!({"min": 0.0, "max": 10.0}),
        validate_resolved: Some(ordered),
        ..ComponentDescriptor::BASE
    });
    registry
}

struct Map {
    doc: SceneDocument,
    history: UndoStack,
    registry: ComponentRegistry,
    prefabs: PrefabRegistry,
}

const ID: SceneEntityId = SceneEntityId(1);

impl Map {
    /// A map whose entity 1 holds `range`, as a file may, valid or not.
    fn holding(space: Space, range: Value) -> Self {
        let mut doc = match space {
            Space::TwoD => SceneDocument::new_template("Yard", 32),
            Space::ThreeD => SceneDocument::new_3d("Yard"),
        };
        doc.next_entity_id = 2;
        doc.entities.insert(
            ID,
            EntityRecord {
                id: ID,
                prefab: None,
                components: [(RANGE.to_owned(), range)].into(),
                extra: Default::default(),
            },
        );
        Self {
            doc,
            history: UndoStack::new(),
            registry: registry(),
            prefabs: PrefabRegistry::new(),
        }
    }

    fn range(&self) -> &Value {
        &self.doc.entity(ID).unwrap().components[RANGE]
    }

    fn state(&self) -> (SceneDocument, u64, usize, usize) {
        let h = &self.history;
        (self.doc.clone(), h.revision(), h.undo_len(), h.redo_len())
    }

    fn run(&mut self, edits: Value, dry_run: bool) -> Result<(), TransactionError> {
        let edits: Vec<SceneEdit> = serde_json::from_value(edits).unwrap();
        SceneTransaction {
            expected_revision: self.history.revision(),
            label: "Test",
            edits: &edits,
        }
        .run(
            &mut self.doc,
            &mut self.history,
            &self.registry,
            &self.prefabs,
            dry_run,
        )
        .map(drop)
    }

    /// `edits` are refused for the rule at `index`, previewed or not, with nothing changed.
    fn refused(&mut self, edits: &Value, index: u32) {
        let before = self.state();
        for dry_run in [true, false] {
            match self.run(edits.clone(), dry_run).unwrap_err() {
                TransactionError::InvalidEdit { index: at, source } => {
                    assert_eq!(at, index);
                    broke_the_rule(&source);
                }
                other => panic!("{other}"),
            }
            assert_eq!(self.state(), before);
        }
    }

    /// One edit as Studio makes it, in a drag when `gesture` is given.
    fn studio(&mut self, edit: &SceneEdit, gesture: Option<u64>) -> Result<(), SceneSdkError> {
        edit.execute(
            &mut self.history,
            &mut self.doc,
            &self.registry,
            &self.prefabs,
            gesture,
        )
    }
}

fn broke_the_rule(error: &SceneSdkError) {
    let refusal = error.field_refusal().expect("a typed refusal");
    assert_eq!(
        (
            refusal.component.as_str(),
            refusal.field.as_str(),
            refusal.detail.code()
        ),
        (RANGE, "max", "out_of_range")
    );
}

fn set(field: &str, value: f64) -> Value {
    json!({"op": "component.set", "entity": "1", "component": RANGE, "field": field, "value": value})
}

fn edit(value: Value) -> SceneEdit {
    serde_json::from_value(value).unwrap()
}

#[test]
fn an_edit_that_breaks_a_rule_is_refused_in_both_spaces() {
    for space in [Space::TwoD, Space::ThreeD] {
        let mut map = Map::holding(space, json!({"min": 1.0}));
        // Against the other field's default, and against its stored value.
        map.refused(&json!([set("min", 11.0)]), 0);
        map.refused(&json!([set("max", 0.5)]), 0);
        let before = map.state();
        for alone in [set("min", 11.0), set("max", 0.5)] {
            broke_the_rule(&map.studio(&edit(alone.clone()), None).unwrap_err());
            assert_eq!(map.state(), before);
            broke_the_rule(&map.studio(&edit(alone), Some(3)).unwrap_err());
            assert_eq!(map.state(), before);
        }
        map.run(json!([set("max", 1.0)]), false).unwrap();
        assert_eq!(map.range(), &json!({"min": 1.0, "max": 1.0}));
    }
}

#[test]
fn a_batch_is_judged_by_what_it_leaves() {
    let mut map = Map::holding(Space::ThreeD, json!({"min": 1.0, "max": 2.0}));
    let start = map.doc.clone();
    // Each alone would break the rule on the way.
    let both = json!([set("min", 20.0), set("max", 30.0)]);
    map.run(both.clone(), true).unwrap();
    map.run(both, false).unwrap();
    assert_eq!(map.range(), &json!({"min": 20.0, "max": 30.0}));
    map.history
        .undo(&mut map.doc, &map.registry, &map.prefabs)
        .unwrap();
    assert_eq!(map.doc, start);
    map.history
        .redo(&mut map.doc, &map.registry, &map.prefabs)
        .unwrap();
    assert_eq!(map.range(), &json!({"min": 20.0, "max": 30.0}));

    // The refusal names the last edit of the component, not one that changes nothing or
    // edits something else.
    let elsewhere = json!({"op": "scene.property.set", "field": "scene_id", "value": "yard"});
    let still = json!({"op": "entities.move", "entities": ["1"], "delta": [0.0, 0.0, 0.0]});
    map.refused(
        &json!([still, set("min", 5.0), set("max", 4.0), elsewhere]),
        2,
    );

    // Studio's batch, as its editors with several fields make.
    let before = map.state();
    for (max, accepted) in [(3.0, false), (6.0, true)] {
        let edits = [edit(set("min", 5.0)), edit(set("max", max))];
        let made = SceneEdit::execute_all(
            &edits,
            "Test",
            &mut map.history,
            &mut map.doc,
            &map.registry,
            &map.prefabs,
            None,
        );
        assert_eq!(made.is_ok(), accepted);
        if !accepted {
            broke_the_rule(&made.unwrap_err());
            assert_eq!(map.state(), before);
        }
    }
}

#[test]
fn a_component_already_broken_is_repaired_a_field_at_a_time() {
    let mut map = Map::holding(Space::TwoD, json!({"min": 50.0, "max": 40.0}));
    let start = map.doc.clone();
    // Still broken, and accepted: each step is on the way to a repair.
    map.run(json!([set("max", 45.0)]), false).unwrap();
    map.studio(&edit(set("min", 46.0)), None).unwrap();
    map.studio(&edit(set("min", 44.0)), Some(1)).unwrap();
    assert_eq!(map.range(), &json!({"min": 44.0, "max": 45.0}));
    // Repaired, it is held to the rule again.
    map.refused(&json!([set("min", 46.0)]), 0);
    // Undo goes back through maps that were, broken or not.
    for _ in 0..3 {
        map.history
            .undo(&mut map.doc, &map.registry, &map.prefabs)
            .unwrap();
    }
    assert_eq!(map.doc, start);
    for _ in 0..3 {
        map.history
            .redo(&mut map.doc, &map.registry, &map.prefabs)
            .unwrap();
    }
    assert_eq!(map.range(), &json!({"min": 44.0, "max": 45.0}));
}

/// One wrong field hides the rule, so mending it is not what broke the rule.
#[test]
fn a_component_with_a_wrong_field_is_repaired_a_field_at_a_time() {
    let mut map = Map::holding(Space::ThreeD, json!({"min": "low", "max": -5.0}));
    map.run(json!([set("min", 1.0)]), true).unwrap();
    map.studio(&edit(set("min", 1.0)), None).unwrap();
    assert_eq!(map.range(), &json!({"min": 1.0, "max": -5.0}));
    map.history
        .undo(&mut map.doc, &map.registry, &map.prefabs)
        .unwrap();
    map.run(json!([set("min", 1.0)]), false).unwrap();
    map.run(json!([set("max", 2.0)]), false).unwrap();
    map.refused(&json!([set("max", 0.0)]), 0);
}

/// A batch may complete the entity it spawns, and is refused for what it leaves.
#[test]
fn a_spawn_in_a_batch_is_judged_with_the_batch() {
    let mut map = Map::holding(Space::ThreeD, json!({}));
    let start = map.doc.clone();
    let spawn = json!({"op": "entity.spawn", "position": [0.0, 0.0, 0.0],
        "components": {RANGE: {"min": 11.0}}});
    let mut raise = set("max", 20.0);
    raise["entity"] = json!("2");
    let elsewhere = json!({"op": "scene.property.set", "field": "scene_id", "value": "yard"});
    map.refused(&json!([elsewhere, spawn]), 1);
    let mut low = raise.clone();
    low["value"] = json!(5.0);
    map.refused(&json!([spawn, low]), 1);

    let both = json!([spawn, raise]);
    map.run(both.clone(), true).unwrap();
    map.run(both.clone(), false).unwrap();
    let made = map.doc.clone();
    assert_eq!(
        made.entity(SceneEntityId(2)).unwrap().components[RANGE],
        json!({"min": 11.0, "max": 20.0})
    );
    map.history
        .undo(&mut map.doc, &map.registry, &map.prefabs)
        .unwrap();
    assert_eq!(map.doc.entities, start.entities);
    map.history
        .redo(&mut map.doc, &map.registry, &map.prefabs)
        .unwrap();
    assert_eq!(map.doc, made);

    // Studio's batch is judged the same way.
    let mut map = Map::holding(Space::ThreeD, json!({}));
    let edits: Vec<SceneEdit> = serde_json::from_value(both).unwrap();
    for (edits, accepted) in [(&edits[..1], false), (&edits[..], true)] {
        let made = SceneEdit::execute_all(
            edits,
            "Test",
            &mut map.history,
            &mut map.doc,
            &map.registry,
            &map.prefabs,
            None,
        );
        assert_eq!(made.is_ok(), accepted);
    }
    assert_eq!(map.doc.entities, made.entities);
}

#[test]
fn a_new_entity_must_keep_the_rule() {
    let mut map = Map::holding(Space::ThreeD, json!({}));
    let mut prefab = PrefabDocument::new_3d("game.low", "Low", "Test");
    prefab = prefab.with_component(RANGE, json!({"min": 0.0, "max": 5.0}));
    map.prefabs.register(prefab);
    let spawn = |prefab: Option<&str>, range: Value| {
        let mut edit = json!({"op": "entity.spawn", "position": [0.0, 0.0, 0.0],
            "components": {RANGE: range}});
        if let Some(prefab) = prefab {
            edit["prefab"] = json!(prefab);
        }
        json!([edit])
    };
    // `refused` also proves that no entity ID was used up.
    map.refused(&spawn(None, json!({"min": 11.0})), 0);
    map.refused(&spawn(Some("game.low"), json!({"min": 6.0})), 0);
    let before = map.state();
    let one = edit(spawn(None, json!({"min": 11.0}))[0].clone());
    broke_the_rule(&map.studio(&one, None).unwrap_err());
    assert_eq!(map.state(), before);
    map.run(spawn(None, json!({"min": 6.0})), false).unwrap();
    // Taking away the values that repair a broken prefab breaks it again.
    let broken = PrefabDocument::new_3d("game.broken", "Broken", "Test")
        .with_component(RANGE, json!({"min": 20.0, "max": 5.0}));
    map.prefabs.register(broken);
    map.refused(&spawn(Some("game.broken"), json!({})), 0);
    let entity = map.doc.entities.get_mut(&ID).unwrap();
    entity.prefab = Some("game.broken".into());
    entity.components = [(RANGE.to_owned(), json!({"max": 30.0}))].into();
    map.refused(
        &json!([{"op": "component.remove", "entity": "1", "component": RANGE}]),
        0,
    );
}

#[test]
fn an_undo_or_redo_out_of_order_may_not_break_the_rule() {
    let mut map = Map::holding(Space::TwoD, json!({"min": 0.0, "max": 10.0}));
    // Raise `max`, then raise `min` past where `max` was: different fields, so neither entry
    // depends on the other.
    map.run(json!([set("max", 100.0)]), false).unwrap();
    let raised = map.history.next_undo_id().unwrap();
    map.run(json!([set("min", 50.0)]), false).unwrap();
    let before = map.state();
    let Err(HistoryRefusal::Failed(error)) =
        map.history
            .undo_entry(raised, false, &mut map.doc, &map.registry, &map.prefabs)
    else {
        panic!("the first edit cannot be undone alone");
    };
    broke_the_rule(&error);
    assert_eq!(map.state(), before);

    // The other way round, a redo.
    let mut map = Map::holding(Space::TwoD, json!({"min": 0.0, "max": 10.0}));
    map.history.set_actor("person");
    map.run(json!([set("min", 5.0)]), false).unwrap();
    let id = map.history.next_undo_id().unwrap();
    map.history
        .undo(&mut map.doc, &map.registry, &map.prefabs)
        .unwrap();
    map.history.set_actor("agent");
    map.run(json!([set("max", 2.0)]), false).unwrap();
    let before = map.state();
    let Err(HistoryRefusal::Failed(error)) =
        map.history
            .redo_entry(id, false, &mut map.doc, &map.registry, &map.prefabs)
    else {
        panic!("the undone edit no longer fits");
    };
    broke_the_rule(&error);
    assert_eq!(map.state(), before);

    // A gesture is always taken back, whatever else changed: Escape cannot fail for a rule.
    let mut map = Map::holding(Space::TwoD, json!({"min": 0.0, "max": 100.0}));
    map.run(json!([set("max", 200.0)]), false).unwrap();
    let dragged = map.history.next_undo_id().unwrap();
    map.run(json!([set("min", 150.0)]), false).unwrap();
    let undone =
        map.history
            .cancel_gesture_entries(&[dragged], &mut map.doc, &map.registry, &map.prefabs);
    assert!(undone.unwrap());
    assert_eq!(map.range(), &json!({"min": 150.0, "max": 100.0}));
}

/// Undoing a repair gives back the component the file held, whatever else changed since.
#[test]
fn a_repair_is_undone_alone_after_someone_elses_edit() {
    let stored = json!({"min": 50.0, "max": 40.0});
    let mut map = Map::holding(Space::TwoD, stored.clone());
    map.history.set_actor("agent");
    map.run(json!([set("max", 100.0)]), false).unwrap();
    let repair = map.history.newest_undo_by("agent").unwrap();
    map.history.set_actor("person");
    let elsewhere = json!({"op": "scene.property.set", "field": "scene_id", "value": "yard"});
    map.run(json!([elsewhere]), false).unwrap();
    map.history
        .undo_entry(repair, false, &mut map.doc, &map.registry, &map.prefabs)
        .unwrap();
    assert_eq!(map.range(), &stored);
    assert_eq!(map.doc.properties["scene_id"], json!("yard"));
    map.history
        .redo_entry(repair, false, &mut map.doc, &map.registry, &map.prefabs)
        .unwrap();
    assert_eq!(map.range(), &json!({"min": 50.0, "max": 100.0}));

    // Another edit of the same component since makes one that never was.
    let mut map = Map::holding(Space::TwoD, stored);
    map.run(json!([set("max", 100.0)]), false).unwrap();
    let repair = map.history.next_undo_id().unwrap();
    map.run(json!([set("min", 60.0)]), false).unwrap();
    let before = map.state();
    let Err(HistoryRefusal::Failed(error)) =
        map.history
            .undo_entry(repair, false, &mut map.doc, &map.registry, &map.prefabs)
    else {
        panic!("the repair cannot be undone under the later edit");
    };
    broke_the_rule(&error);
    assert_eq!(map.state(), before);
}

/// An edit that repaired nothing may not be undone into a combination that never was, though no
/// entry left in place touched the component: one before it was undone on its own.
#[test]
fn an_undo_after_an_earlier_one_was_undone_alone_keeps_the_rule() {
    let mut map = Map::holding(Space::TwoD, json!({"min": 0.0, "max": 100.0}));
    map.history.set_actor("person");
    map.run(json!([set("max", 200.0)]), false).unwrap();
    let widened = map.history.next_undo_id().unwrap();
    map.history.set_actor("agent");
    map.run(json!([set("min", 150.0)]), false).unwrap();
    map.run(json!([set("min", 50.0)]), false).unwrap();
    let lowered = map.history.next_undo_id().unwrap();
    map.history.set_actor("person");
    let elsewhere = json!({"op": "scene.property.set", "field": "scene_id", "value": "yard"});
    map.run(json!([elsewhere]), false).unwrap();
    map.history
        .undo_entry(widened, false, &mut map.doc, &map.registry, &map.prefabs)
        .unwrap();
    assert_eq!(map.range(), &json!({"min": 50.0, "max": 100.0}));
    let before = map.state();
    let Err(HistoryRefusal::Failed(error)) =
        map.history
            .undo_entry(lowered, false, &mut map.doc, &map.registry, &map.prefabs)
    else {
        panic!("the undo would leave 150 above 100");
    };
    broke_the_rule(&error);
    assert_eq!(map.state(), before);
}

#[test]
fn a_recovery_copy_is_installed_as_it_is() {
    let mut map = Map::holding(Space::TwoD, json!({"min": 0.0}));
    let start = map.doc.clone();
    let broken = Map::holding(Space::TwoD, json!({"min": 50.0})).doc;
    map.history
        .execute(
            &mut map.doc,
            &map.registry,
            &map.prefabs,
            RecoverMapCommand::new(broken.clone()),
        )
        .unwrap();
    assert_eq!(map.doc, broken);
    map.history
        .undo(&mut map.doc, &map.registry, &map.prefabs)
        .unwrap();
    assert_eq!(map.doc, start);
}
