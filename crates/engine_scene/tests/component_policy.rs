//! A creation-only component field, and a creation-only component, are chosen when the entity
//! is created (`entity.spawn`) and no edit changes them afterwards: the shared command bus
//! refuses every set, and every remove that would drop one, through Studio's interactive edit
//! and through transactions (MCP), dry run and commit alike. The refusal comes from the
//! registered descriptor's edit policy, never from a name. Pure; runs on native and on
//! `wasm32-wasip1` under Wasmtime.

use engine_scene::{
    ComponentDescriptor, ComponentRegistry, FieldKind, FieldSpec, PrefabDocument, PrefabRegistry,
    SceneDocument, SceneEntityId, SceneSdkError, UndoStack,
    command_bus::{SceneEdit, SceneTransaction, TransactionError},
    registry::{EditPolicy, FieldDetail, ResolvedRefusal},
};
use serde_json::{Value, json};

const LOCKED: &str = "game.locked";
const MARKER: &str = "game.marker";

static LOCKED_FIELDS: &[FieldSpec] = &[
    FieldSpec {
        name: "team",
        kind: FieldKind::Int {
            min: Some(0),
            max: Some(9),
        },
        default_value: || json!(1),
        edit: EditPolicy::CreationOnly(FieldDetail::FieldCreationOnly),
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "badge",
        kind: FieldKind::Asset { kind: "image" },
        default_value: || json!(""),
        edit: EditPolicy::CreationOnly(FieldDetail::FieldCreationOnly),
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "health",
        kind: FieldKind::Int {
            min: Some(0),
            max: None,
        },
        default_value: || json!(10),
        ..FieldSpec::BASE
    },
];

fn locked() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: LOCKED,
        display_name: "Locked",
        category: "Game",
        fields: LOCKED_FIELDS,
        default_json: || json!({"team": 1, "badge": "", "health": 10}),
        apply_to_entity: |_, _, _| Ok(()),
        ..ComponentDescriptor::BASE
    }
}

/// A component that is creation-only as a whole; its one field's own policy is editable.
fn marker() -> ComponentDescriptor {
    static FIELDS: &[FieldSpec] = &[FieldSpec {
        name: "layer",
        kind: FieldKind::Int {
            min: None,
            max: None,
        },
        default_value: || json!(0),
        ..FieldSpec::BASE
    }];
    ComponentDescriptor {
        stable_id: MARKER,
        display_name: "Marker",
        category: "Game",
        fields: FIELDS,
        default_json: || json!({"layer": 0}),
        apply_to_entity: |_, _, _| Ok(()),
        edit: EditPolicy::CreationOnly(FieldDetail::ComponentCreationOnly),
        ..ComponentDescriptor::BASE
    }
}

fn registry() -> ComponentRegistry {
    let mut registry = ComponentRegistry::with_engine_defaults();
    registry.register(locked());
    registry.register(marker());
    registry
}

struct Map {
    doc: SceneDocument,
    history: UndoStack,
    registry: ComponentRegistry,
    prefabs: PrefabRegistry,
}

impl Map {
    fn new() -> Self {
        let mut prefabs = PrefabRegistry::new();
        prefabs.register(
            PrefabDocument::new("game.guard", "Guard", "Game")
                .with_component(LOCKED, json!({"team": 4, "health": 20})),
        );
        Self {
            doc: SceneDocument::new_template("policy", 32),
            history: UndoStack::new(),
            registry: registry(),
            prefabs,
        }
    }

    fn run(&mut self, edits: &[SceneEdit], dry_run: bool) -> Result<(), TransactionError> {
        SceneTransaction {
            label: "Edit",
            expected_revision: self.history.revision(),
            edits,
        }
        .run(
            &mut self.doc,
            &mut self.history,
            &self.registry,
            &self.prefabs,
            dry_run,
        )
        .map(|_| ())
    }

    fn spawn(&mut self, prefab: Option<&str>, components: Value) -> SceneEntityId {
        let before: Vec<_> = self.doc.entities.keys().copied().collect();
        self.run(
            &[SceneEdit::SpawnEntity {
                position: [0.0, 0.0],
                name: None,
                prefab: prefab.map(str::to_owned),
                components: serde_json::from_value(components).unwrap(),
            }],
            false,
        )
        .expect("entity.spawn chooses creation-only values");
        *self
            .doc
            .entities
            .keys()
            .find(|id| !before.contains(id))
            .unwrap()
    }

    /// `edit` is refused at `component.field` with `code` on both doors, previewed and applied,
    /// after a valid edit in the same transaction; nothing changes.
    fn refused(&mut self, edit: &SceneEdit, component: &str, field: &str, code: &str) {
        let (doc, revision, undo) = (
            self.doc.clone(),
            self.history.revision(),
            self.history.undo_len(),
        );
        let check = |error: &SceneSdkError, door: &str| {
            let refusal = error
                .field_refusal()
                .unwrap_or_else(|| panic!("{door} {edit:?}: {error:?}"));
            assert_eq!(refusal.component, component, "{door} {edit:?}");
            assert_eq!(refusal.field, field, "{door} {edit:?}");
            assert_eq!(refusal.detail.code(), code, "{door} {edit:?}");
            let sent = match edit {
                SceneEdit::Set { value, .. } => value.clone(),
                _ => Value::Null,
            };
            assert_eq!(refusal.got, sent, "{door} {edit:?}");
        };
        let batch = [
            SceneEdit::SetSceneProperty {
                field: "plugin.scene".into(),
                value: json!(true),
            },
            edit.clone(),
        ];
        for dry_run in [true, false] {
            match self.run(&batch, dry_run) {
                Err(TransactionError::InvalidEdit { index: 1, source }) => {
                    check(&source, "transaction");
                }
                other => panic!("{edit:?} (dry_run {dry_run}): {other:?}"),
            }
        }
        let error = self.studio(edit).expect_err("Studio's edit is refused too");
        check(&error, "Studio");
        assert_eq!(self.doc, doc, "{edit:?}");
        assert_eq!(self.history.revision(), revision, "{edit:?}");
        assert_eq!(self.history.undo_len(), undo, "{edit:?}");
    }

    fn studio(&mut self, edit: &SceneEdit) -> Result<(), SceneSdkError> {
        edit.execute(
            &mut self.history,
            &mut self.doc,
            &self.registry,
            &self.prefabs,
            None,
        )
    }

    fn undo(&mut self) {
        self.history
            .undo(&mut self.doc, &self.registry, &self.prefabs)
            .unwrap();
    }

    fn redo(&mut self) {
        self.history
            .redo(&mut self.doc, &self.registry, &self.prefabs)
            .unwrap();
    }
}

fn set(entity: SceneEntityId, component: &str, field: &str, value: Value) -> SceneEdit {
    SceneEdit::Set {
        entity,
        component: component.into(),
        field: field.into(),
        value,
    }
}

fn remove(entity: SceneEntityId, component: &str) -> SceneEdit {
    SceneEdit::RemoveComponent {
        entity,
        component: component.into(),
    }
}

#[test]
fn a_creation_only_field_is_chosen_at_spawn_and_refused_on_both_doors_afterwards() {
    let mut map = Map::new();
    let own = map.spawn(None, json!({LOCKED: {"team": 3, "health": 5}}));
    let bare = map.spawn(None, json!({}));
    let instance = map.spawn(Some("game.guard"), json!({}));
    let chosen = map.spawn(Some("game.guard"), json!({LOCKED: {"team": 7}}));
    assert_eq!(map.doc.entities[&own].components[LOCKED]["team"], 3);
    assert_eq!(map.doc.entities[&chosen].components[LOCKED]["team"], 7);
    // Changed, unchanged, invalid or null; on a stored value, on an entity without the
    // component, and as an override of a prefab's value.
    for entity in [own, bare, instance, chosen] {
        for value in [json!(2), json!(3), json!("x"), Value::Null] {
            map.refused(
                &set(entity, LOCKED, "team", value),
                LOCKED,
                "team",
                "field_creation_only",
            );
        }
    }
    // Removing the component would drop the stored value.
    for entity in [own, chosen] {
        map.refused(
            &remove(entity, LOCKED),
            LOCKED,
            "team",
            "field_creation_only",
        );
    }
}

#[test]
fn the_rest_of_the_component_stays_editable_and_undoable() {
    let mut map = Map::new();
    let own = map.spawn(None, json!({LOCKED: {"team": 3}}));
    let bare = map.spawn(None, json!({}));
    let start = map.doc.clone();
    map.run(&[set(own, LOCKED, "health", json!(8))], false)
        .unwrap();
    // Adding the component later takes the field's default, which is not stored, so the
    // component can be removed again.
    map.studio(&set(bare, LOCKED, "health", json!(9))).unwrap();
    let resolved = map.doc.entities[&bare]
        .resolve_components(&map.registry, &map.prefabs)
        .unwrap();
    assert_eq!(
        resolved[LOCKED],
        json!({"team": 1, "badge": "", "health": 9})
    );
    map.run(&[remove(bare, LOCKED)], false).unwrap();
    map.studio(&SceneEdit::DeleteEntity { entity: own })
        .expect("an entity with a creation-only value can be deleted");
    let end = map.doc.clone();
    for _ in 0..4 {
        map.undo();
    }
    assert_eq!(map.doc, start);
    for _ in 0..4 {
        map.redo();
    }
    assert_eq!(map.doc, end);
    // Spawns that chose a value undo and redo too.
    for _ in 0..6 {
        map.undo();
    }
    assert!(!map.doc.entities.contains_key(&own));
    for _ in 0..6 {
        map.redo();
    }
    assert_eq!(map.doc, end);
}

/// Within one transaction the spawn itself chooses the value; a later edit of it is an edit.
#[test]
fn a_spawn_then_a_set_in_one_transaction_is_refused_at_the_set() {
    let mut map = Map::new();
    let next = SceneEntityId(map.doc.next_entity_id);
    let before = map.doc.clone();
    let spawn = SceneEdit::SpawnEntity {
        position: [0.0, 0.0],
        name: None,
        prefab: None,
        components: serde_json::from_value(json!({LOCKED: {"team": 2}})).unwrap(),
    };
    let result = map.run(&[spawn, set(next, LOCKED, "team", json!(5))], false);
    assert!(
        matches!(result, Err(TransactionError::InvalidEdit { index: 1, .. })),
        "{result:?}"
    );
    assert_eq!(map.doc, before);
}

#[test]
fn a_creation_only_component_is_never_added_changed_or_removed_by_an_edit() {
    let mut map = Map::new();
    let marked = map.spawn(None, json!({MARKER: {"layer": 2}}));
    let empty = map.spawn(None, json!({MARKER: {}}));
    let bare = map.spawn(None, json!({}));
    for entity in [marked, empty, bare] {
        map.refused(
            &set(entity, MARKER, "layer", json!(2)),
            MARKER,
            "layer",
            "component_creation_only",
        );
    }
    for entity in [marked, empty] {
        map.refused(
            &remove(entity, MARKER),
            MARKER,
            "",
            "component_creation_only",
        );
    }
    let error = map.studio(&remove(marked, MARKER)).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Invalid edit of `game.marker`: it is chosen when the entity or prefab is created and cannot be added, changed or removed"
    );
    // A field the component does not declare is unknown, not creation-only.
    assert!(matches!(
        map.studio(&set(marked, MARKER, "nope", json!(1))),
        Err(SceneSdkError::UnknownField { .. })
    ));
}

/// A stored value its own check refuses (a file changed outside Patina) is not fixed: an edit
/// may repair it, with a valid value only, and then it is.
#[test]
fn an_invalid_stored_creation_only_value_can_be_repaired_once() {
    let mut map = Map::new();
    let id = map.spawn(
        None,
        json!({LOCKED: {"team": 3, "badge": "art/a.png", "health": 5}}),
    );
    let stored = |map: &mut Map, field: &str, value: Value| {
        map.doc
            .entities
            .get_mut(&id)
            .unwrap()
            .components
            .get_mut(LOCKED)
            .unwrap()[field] = value;
    };
    stored(&mut map, "team", json!(99));
    assert!(map.studio(&set(id, LOCKED, "team", json!(98))).is_err());
    map.run(&[set(id, LOCKED, "team", json!(6))], false)
        .expect("a repair");
    map.undo();
    assert_eq!(map.doc.entities[&id].components[LOCKED]["team"], 99);
    map.redo();
    assert_eq!(map.doc.entities[&id].components[LOCKED]["team"], 6);
    map.refused(
        &set(id, LOCKED, "team", json!(5)),
        LOCKED,
        "team",
        "field_creation_only",
    );
    // `asset_paths.use_slash` rewrites only paths the field's check refuses, so it repairs too.
    stored(&mut map, "badge", json!("art\\a.png"));
    map.run(&[SceneEdit::UseSlashInAssetPaths {}], false)
        .unwrap();
    assert_eq!(
        map.doc.entities[&id].components[LOCKED]["badge"],
        "art/a.png"
    );
}

/// A game may replace the transform with one whose position is creation-only: a group move is
/// refused at the entity, with the stored field as the cause, like every stored-data refusal.
#[test]
fn a_group_move_asks_the_position_s_policy() {
    static FIELDS: &[FieldSpec] = &[FieldSpec {
        name: "xy",
        kind: FieldKind::Vec2,
        default_value: || json!([0.0, 0.0]),
        edit: EditPolicy::CreationOnly(FieldDetail::FieldCreationOnly),
        ..FieldSpec::BASE
    }];
    let mut map = Map::new();
    let id = map.spawn(None, json!({}));
    map.registry.register(ComponentDescriptor {
        stable_id: "engine.transform",
        fields: FIELDS,
        ..ComponentDescriptor::BASE
    });
    let before = map.doc.clone();
    for delta in [[8.0, 0.0], [0.0, 0.0]] {
        for dry_run in [true, false] {
            let edit = SceneEdit::MoveEntities {
                entities: vec![id],
                delta,
            };
            let Err(TransactionError::InvalidEdit { index: 0, source }) = map.run(&[edit], dry_run)
            else {
                panic!("a move by {delta:?} must be refused");
            };
            let refusal = source.field_refusal().unwrap();
            assert_eq!(refusal.component, "entities.move");
            assert_eq!(refusal.field, "entities[0]");
            assert_eq!(refusal.detail, FieldDetail::FieldCreationOnly);
            let cause = refusal.cause.as_deref().unwrap();
            assert_eq!(
                (&*cause.component, &*cause.field),
                ("engine.transform", "xy")
            );
            assert_eq!(cause.got, json!([0.0, 0.0]), "where the entity is");
        }
    }
    assert_eq!(map.doc, before);
}

#[cfg(feature = "project-files")]
#[test]
fn a_prefab_draft_refuses_the_same_edits_and_repairs_an_invalid_value() {
    use engine_scene::drafts::{PrefabDrafts, PrefabOp};
    let registry = registry();
    let open = |components: Value| {
        let mut prefab = PrefabDocument::new("game.guard", "Guard", "Game");
        prefab.components = serde_json::from_value(components).unwrap();
        let mut drafts = PrefabDrafts::new();
        drafts.hold("guard.prefab.json", prefab, true);
        drafts
    };
    let edit = |drafts: &mut PrefabDrafts, op: PrefabOp, dry_run: bool| {
        drafts.apply("guard.prefab.json", None, op, &registry, None, dry_run)
    };
    let field = |name: &str, value: Value| PrefabOp::Field {
        component: LOCKED.into(),
        field: name.into(),
        value,
    };
    let unset = |component: &str, name: &str| PrefabOp::UnsetField {
        component: component.into(),
        field: name.into(),
    };
    let mut drafts = open(json!({LOCKED: {"team": 4, "health": 20}, MARKER: {"layer": 1}}));
    for (op, code, at) in [
        (field("team", json!(5)), "field_creation_only", "value"),
        (field("team", json!(4)), "field_creation_only", "value"),
        (unset(LOCKED, "team"), "field_creation_only", "field"),
        (
            PrefabOp::RemoveComponent(LOCKED.into()),
            "field_creation_only",
            "component",
        ),
        (unset(MARKER, "layer"), "component_creation_only", "field"),
        (
            PrefabOp::RemoveComponent(MARKER.into()),
            "component_creation_only",
            "component",
        ),
    ] {
        for dry_run in [true, false] {
            let e = edit(&mut drafts, op.clone(), dry_run).unwrap_err();
            assert_eq!((e.code, e.field), ("prefab_field_invalid", at), "{op:?}");
            assert_eq!(e.refusal.unwrap().detail.code(), code, "{op:?}");
        }
    }
    edit(&mut drafts, field("health", json!(30)), false).expect("an editable field");
    let mut drafts = open(json!({}));
    let e = edit(&mut drafts, PrefabOp::AddComponent(MARKER.into()), false).unwrap_err();
    assert_eq!(
        e.refusal.unwrap().detail,
        FieldDetail::ComponentCreationOnly
    );
    edit(&mut drafts, PrefabOp::AddComponent(LOCKED.into()), false)
        .expect("a component with a creation-only field can be added");
    // The field is not stored, so an instance reads its default and the component can be
    // removed again.
    let added = drafts.get("guard.prefab.json").unwrap().value().clone();
    assert_eq!(added.components[LOCKED], json!({"health": 10}));
    let mut map = Map::new();
    map.prefabs.register(added);
    let id = map.spawn(Some("game.guard"), json!({}));
    let resolved = map.doc.entities[&id]
        .resolve_components(&map.registry, &map.prefabs)
        .unwrap();
    assert_eq!(
        resolved[LOCKED],
        json!({"team": 1, "badge": "", "health": 10})
    );
    edit(&mut drafts, PrefabOp::RemoveComponent(LOCKED.into()), false).unwrap();
    for repair in [unset(LOCKED, "team"), field("team", json!(2))] {
        let mut drafts = open(json!({LOCKED: {"team": 99}}));
        edit(&mut drafts, repair, false).expect("an invalid stored value can be repaired");
    }
}

/// `validate_resolved` judges the complete object: defaults fill what is not stored, it runs
/// after every field's own check, and its refusal names a field, axis and the value there.
/// Sparse checks never call it.
#[test]
fn the_cross_field_check_sees_the_complete_object_and_names_a_field() {
    fn ordered(v: &Value) -> Result<(), ResolvedRefusal> {
        let at = |k: usize| v["range"][k].as_f64().unwrap();
        if at(0) <= at(1) && v["limit"].as_f64().unwrap() >= at(1) {
            return Ok(());
        }
        Err(ResolvedRefusal {
            field: "range",
            index: Some(1),
            detail: FieldDetail::OutOfRange {
                min: None,
                max: v["limit"].as_f64(),
            },
        })
    }
    static FIELDS: &[FieldSpec] = &[
        FieldSpec {
            name: "limit",
            kind: FieldKind::Float {
                min: None,
                max: None,
            },
            ..FieldSpec::BASE
        },
        FieldSpec {
            name: "range",
            kind: FieldKind::Vec2,
            ..FieldSpec::BASE
        },
    ];
    let ranged = ComponentDescriptor {
        stable_id: "game.ranged",
        fields: FIELDS,
        default_json: || json!({"limit": 10.0, "range": [0.0, 1.0]}),
        validate_resolved: Some(ordered),
        ..ComponentDescriptor::BASE
    };
    assert!(ranged.validate_resolved_object(&json!({})).is_ok());
    let wide = json!({"range": [0.0, 12.0]});
    assert!(ranged.validate_object(&wide).is_ok(), "sparse");
    let error = ranged.validate_resolved_object(&wide).unwrap_err();
    let refusal = error.field_refusal().unwrap();
    assert_eq!(
        (&*refusal.component, &*refusal.field, refusal.index),
        ("game.ranged", "range", Some(1))
    );
    assert_eq!(refusal.got, 12.0);
    assert_eq!(refusal.kind, FieldKind::Vec2);
    // A field's own refusal comes first.
    assert!(matches!(
        ranged.validate_resolved_object(&json!({"range": "x"})),
        Err(SceneSdkError::ValidationFailed { .. })
    ));
    // Without a check, only the fields are judged.
    assert!(
        locked()
            .validate_resolved_object(&json!({"team": 3}))
            .is_ok()
    );
}
