//! A creation-only component field, and a creation-only component, are chosen when the entity
//! is created (`entity.spawn`) and no edit changes them afterwards: the shared command bus
//! refuses every set, and every remove that would drop one, through Studio's interactive edit
//! and through transactions (MCP), dry run and commit alike. The refusal comes from the
//! registered descriptor's edit policy, never from a name. A component or field used only in
//! the other coordinate space is refused the same way, and can always be removed. Pure; runs on native and on
//! `wasm32-wasip1` under Wasmtime.

use engine_scene::{
    ComponentDescriptor, ComponentRegistry, FieldKind, FieldSpec, PrefabDocument, PrefabRegistry,
    SceneDocument, SceneEntityId, SceneSdkError, UndoStack,
    command_bus::{SceneEdit, SceneTransaction, TransactionError},
    document::Space,
    registry::{EditPolicy, FieldDetail, ResolvedRefusal, Spaces},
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
    registry.register(flight());
    registry.register(beacon());
    registry
}

const FLIGHT: &str = "game.flight";
const BEACON: &str = "game.beacon";
const ANY_NUMBER: FieldKind = FieldKind::Float {
    min: None,
    max: None,
};

/// A component used in both spaces: `speed` in both, `heading_deg` in 2D only, `heading` in 3D
/// only, `offset` in both but bounded in 3D, and `wing`, 3D only and creation-only.
fn flight() -> ComponentDescriptor {
    static FIELDS: &[FieldSpec] = &[
        FieldSpec {
            name: "speed",
            kind: ANY_NUMBER,
            default_value: || json!(1.0),
            ..FieldSpec::BASE
        },
        FieldSpec {
            name: "heading_deg",
            kind: ANY_NUMBER,
            default_value: || json!(0.0),
            ..FieldSpec::BASE
        },
        FieldSpec {
            name: "heading",
            kind: FieldKind::Quat,
            default_value: || json!([0.0, 0.0, 0.0, 1.0]),
            ..FieldSpec::BASE
        },
        FieldSpec {
            name: "offset",
            kind: FieldKind::Vec2,
            default_value: || json!([0.0, 0.0]),
            ..FieldSpec::BASE
        },
        FieldSpec {
            name: "wing",
            kind: FieldKind::String,
            default_value: || json!("glider"),
            edit: EditPolicy::CreationOnly(FieldDetail::FieldCreationOnly),
            ..FieldSpec::BASE
        },
    ];
    ComponentDescriptor {
        stable_id: FLIGHT,
        display_name: "Flight",
        category: "Game",
        fields: FIELDS,
        default_json: || json!({"speed": 1.0, "heading_deg": 0.0, "offset": [0.0, 0.0]}),
        apply_to_entity: |_, _, _| Ok(()),
        field_spaces: &[
            ("heading_deg", Spaces::TwoD),
            ("heading", Spaces::ThreeD),
            ("wing", Spaces::ThreeD),
        ],
        kinds_3d: &[(
            "offset",
            FieldKind::BoundedVec2 {
                min: Some(-10.0),
                max: Some(10.0),
            },
        )],
        ..ComponentDescriptor::BASE
    }
}

/// A component used in 3D only.
fn beacon() -> ComponentDescriptor {
    static FIELDS: &[FieldSpec] = &[FieldSpec {
        name: "range",
        kind: ANY_NUMBER,
        default_value: || json!(5.0),
        ..FieldSpec::BASE
    }];
    ComponentDescriptor {
        stable_id: BEACON,
        display_name: "Beacon",
        category: "Game",
        fields: FIELDS,
        default_json: || json!({"range": 5.0}),
        apply_to_entity: |_, _, _| Ok(()),
        spaces: Spaces::ThreeD,
        ..ComponentDescriptor::BASE
    }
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
                position: [0.0, 0.0].into(),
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
        position: [0.0, 0.0].into(),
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
                delta: delta.into(),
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
            assert_eq!((e.code, &*e.field), ("prefab_field_invalid", at), "{op:?}");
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

#[test]
fn each_space_uses_its_own_fields_kinds_and_defaults() {
    let (two, three) = (Space::TwoD, Space::ThreeD);
    let flight = flight();
    let names = |space| flight.fields_in(space).map(|f| f.name).collect::<Vec<_>>();
    assert_eq!(names(two), ["speed", "heading_deg", "offset"]);
    assert_eq!(names(three), ["speed", "heading", "offset", "wing"]);
    let kind = |space, name| flight.effective_field(space, name).map(|(_, kind)| kind);
    let bounded = FieldKind::BoundedVec2 {
        min: Some(-10.0),
        max: Some(10.0),
    };
    assert_eq!(kind(two, "offset"), Some(FieldKind::Vec2));
    assert_eq!(kind(three, "offset"), Some(bounded));
    assert_eq!(flight.fields_in(three).nth(2).unwrap().kind, bounded);
    // Without an entry of its own, a field has one kind in both.
    assert_eq!(kind(three, "speed"), kind(two, "speed"));
    assert_eq!(kind(two, "heading"), None);
    assert_eq!(kind(three, "missing"), None);

    let defaults = [
        (
            two,
            json!({"speed": 1.0, "heading_deg": 0.0, "offset": [0.0, 0.0]}),
        ),
        (
            three,
            json!({"speed": 1.0, "offset": [0.0, 0.0], "heading": [0.0, 0.0, 0.0, 1.0], "wing": "glider"}),
        ),
    ];
    for (space, want) in defaults {
        assert_eq!(flight.default_for(space), want, "{space}");
        flight.validate_object_in(space, &want).unwrap();
        let other = if space == two { three } else { two };
        assert!(flight.validate_object_in(other, &want).is_err(), "{space}");
    }
    // The forms without a space are the 2D ones.
    let far = json!({"offset": [50.0, 0.0]});
    assert!(flight.validate_object(&far).is_ok());
    let refused = flight.validate_object_in(three, &far).unwrap_err();
    assert_eq!(
        refused.field_refusal().unwrap().detail.code(),
        "out_of_range"
    );
    assert_eq!(refused.field_refusal().unwrap().kind, bounded);
    let registry = registry();
    let beacon = json!(2.0);
    assert!(
        registry
            .validate_property(BEACON, "range", &beacon)
            .is_err()
    );
    registry
        .validate_property_in(three, BEACON, "range", &beacon)
        .unwrap();
    assert!(matches!(
        registry.validate_property_in(three, BEACON, "missing", &beacon),
        Err(SceneSdkError::UnknownField { .. })
    ));
}

/// Where every built-in component is used. A new one needs a line here: 2D unless a 3D scene
/// was shown to use it.
fn built_in_spaces(id: &str) -> Spaces {
    match id {
        "engine.name" | "engine.transform" | "engine.visibility" => Spaces::Any,
        "engine.camera3d" | "engine.light3d" | "engine.linear_motion3d" | "engine.mesh3d" => {
            Spaces::ThreeD
        }
        "engine.animator"
        | "engine.aseprite_tilemap"
        | "engine.audio_emitter_2d"
        | "engine.brain"
        | "engine.collider2d"
        | "engine.destructible"
        | "engine.joint_2d"
        | "engine.ldtk_entity"
        | "engine.localized_text"
        | "engine.material2d"
        | "engine.particle_emitter_2d"
        | "engine.point_light2d"
        | "engine.proxy_sidecar"
        | "engine.render_layer"
        | "engine.rig_2d"
        | "engine.rigid_body_2d"
        | "engine.sorting_group"
        | "engine.spline_terrain_2d"
        | "engine.spot_light2d"
        | "engine.sprite_mask"
        | "engine.sprite_mask_interaction"
        | "engine.sprite_source"
        | "engine.tile_surface_filter"
        | "engine.timeline"
        | "engine.tweens"
        | "engine.ysort"
        | "sample.npc"
        | "sample.platformer"
        | "sample.player_spawn"
        | "sample.prop" => Spaces::TwoD,
        other => panic!("{other} has no line in built_in_spaces"),
    }
}

#[test]
fn every_built_in_component_says_where_it_is_used() {
    let mut registry = ComponentRegistry::with_engine_defaults();
    engine_scene::starter::register_starter_pack(&mut registry, &mut PrefabRegistry::new());
    for desc in registry.iter() {
        let id = desc.stable_id;
        assert_eq!(desc.spaces, built_in_spaces(id), "{id}");
        if id != "engine.transform" {
            assert!(
                desc.field_spaces.is_empty() && desc.kinds_3d.is_empty(),
                "{id}"
            );
        }
        // What a 2D document stores for a component it can use is unchanged.
        if desc.spaces != Spaces::ThreeD {
            assert_eq!(desc.default_for(Space::TwoD), (desc.default_json)(), "{id}");
        }
    }
    assert_eq!(
        registry.iter().any(|d| d.spaces == Spaces::ThreeD),
        cfg!(feature = "mesh3d")
    );
}

/// Registration checks a component's lists; the scene's properties are never registered.
#[test]
fn a_3d_scene_uses_only_its_space_and_scene_id_of_the_built_in_properties() {
    let properties = engine_scene::metadata::PROPERTIES;
    ComponentRegistry::new().register(properties);
    for field in properties.fields {
        let spaces = if ["space", "scene_id"].contains(&field.name) {
            Spaces::Any
        } else {
            Spaces::TwoD
        };
        assert_eq!(properties.spaces_of(field.name), spaces, "{}", field.name);
    }
    let set = |space, name: &str, value| {
        engine_scene::metadata::validate_in(space, name, Some(&value)).map_err(|e| {
            e.field_refusal()
                .map(|r| r.detail.code())
                .unwrap_or_default()
        })
    };
    let top_down = json!("orthogonal");
    assert_eq!(set(Space::ThreeD, "scene_id", json!("cove")), Ok(()));
    assert_eq!(
        set(Space::TwoD, "game_projection", top_down.clone()),
        Ok(())
    );
    assert_eq!(
        set(Space::ThreeD, "game_projection", top_down),
        Err("space_unsupported")
    );
}

#[test]
fn a_2d_map_refuses_what_only_3d_uses_on_both_doors() {
    let mut map = Map::new();
    let id = map.spawn(None, json!({FLIGHT: {"speed": 2.0}}));
    let code = "space_unsupported";
    let heading = json!([0.0, 0.0, 0.0, 1.0]);
    map.refused(
        &set(id, FLIGHT, "heading", heading),
        FLIGHT,
        "heading",
        code,
    );
    // Where the field is used is decided before its creation-only policy and its kind.
    map.refused(&set(id, FLIGHT, "wing", json!(7)), FLIGHT, "wing", code);
    map.refused(&set(id, BEACON, "range", json!(2.0)), BEACON, "", code);
    for components in [
        json!({BEACON: {}}),
        json!({FLIGHT: {"heading": [0.0, 0.0, 0.0, 1.0]}}),
    ] {
        let before = map.doc.clone();
        let spawn = SceneEdit::SpawnEntity {
            position: [0.0, 0.0].into(),
            name: None,
            prefab: None,
            components: serde_json::from_value(components).unwrap(),
        };
        for dry_run in [true, false] {
            let error = map.run(std::slice::from_ref(&spawn), dry_run).unwrap_err();
            let TransactionError::InvalidEdit { index: 0, source } = error else {
                panic!("{error:?}");
            };
            assert_eq!(source.field_refusal().unwrap().detail.code(), code);
        }
        assert!(map.studio(&spawn).is_err());
        assert_eq!(map.doc, before);
    }
    // A field both use keeps its 2D kind, with no bounds.
    map.run(&[set(id, FLIGHT, "offset", json!([50.0, 0.0]))], false)
        .unwrap();
}

/// A file changed outside Patina can hold what its space does not use. It stays until it is
/// removed, which is always allowed, creation-only or not.
#[test]
fn a_stored_component_the_map_does_not_use_can_be_removed_and_restored() {
    let mut map = Map::new();
    let id = map.spawn(None, json!({}));
    let stored = [
        (BEACON, json!({"range": 3.0})),
        (FLIGHT, json!({"speed": 2.0, "wing": "kite"})),
    ];
    for (component, value) in &stored {
        let own = &mut map.doc.entities.get_mut(&id).unwrap().components;
        own.insert((*component).to_owned(), value.clone());
    }
    let desc = map.registry.get(BEACON).unwrap();
    let refused = desc.validate_object(&stored[0].1).unwrap_err();
    assert_eq!(
        refused.to_string(),
        "Invalid edit of `game.beacon`: it is used only in 3d documents, and this one is 2d"
    );
    for (component, value) in stored {
        map.run(&[remove(id, component)], true).unwrap();
        map.run(&[remove(id, component)], false).unwrap();
        assert!(!map.doc.entities[&id].components.contains_key(component));
        map.undo();
        assert_eq!(map.doc.entities[&id].components[component], value);
        map.redo();
        assert!(!map.doc.entities[&id].components.contains_key(component));
    }
    // A stored field of the other space is cleared even beside a fixed creation-only value,
    // which alone still holds the component.
    const MIXED: &str = "game.mixed";
    map.registry.register(ComponentDescriptor {
        stable_id: MIXED,
        field_spaces: &[("heading", Spaces::ThreeD)],
        ..flight()
    });
    let fixed = json!({"wing": "kite"});
    let mixed = json!({"wing": "kite", "heading": [0.0, 0.0, 0.0, 1.0]});
    let store = |map: &mut Map, value: &Value| {
        let own = &mut map.doc.entities.get_mut(&id).unwrap().components;
        own.insert(MIXED.to_owned(), value.clone());
    };
    store(&mut map, &fixed);
    map.refused(&remove(id, MIXED), MIXED, "wing", "field_creation_only");
    store(&mut map, &mixed);
    map.run(&[remove(id, MIXED)], false).unwrap();
    assert!(!map.doc.entities[&id].components.contains_key(MIXED));
    map.undo();
    assert_eq!(map.doc.entities[&id].components[MIXED], mixed);
    let desc = map.registry.get(MIXED).unwrap();
    assert!(desc.check_remove(Space::ThreeD, &mixed).is_err());
    // A refused edit names the kind the field has in that space.
    let fixed_offset = ComponentDescriptor {
        edit: EditPolicy::CreationOnly(FieldDetail::ComponentCreationOnly),
        ..flight()
    };
    for space in [Space::TwoD, Space::ThreeD] {
        let refused = fixed_offset
            .check_set(space, "offset", None, &json!([1.0, 1.0]))
            .unwrap_err();
        let (_, kind) = fixed_offset.effective_field(space, "offset").unwrap();
        assert_eq!(refused.field_refusal().unwrap().kind, kind);
    }

    // A creation-only component of the other space too.
    let role = ComponentDescriptor {
        edit: EditPolicy::CreationOnly(FieldDetail::OverlayRoleImmutable),
        ..beacon()
    };
    let own = json!({"range": 1.0});
    assert!(role.check_remove(Space::TwoD, &own).is_ok());
    assert!(role.check_remove(Space::ThreeD, &own).is_err());
    let code = |space| {
        let refused = role.check_add(space).unwrap_err();
        refused.field_refusal().unwrap().detail.code()
    };
    assert_eq!(code(Space::TwoD), "space_unsupported");
    assert_eq!(code(Space::ThreeD), "overlay_role_immutable");
}

#[cfg(feature = "project-files")]
#[test]
fn a_prefab_draft_refuses_what_only_3d_uses_and_removes_a_stored_one() {
    use engine_scene::drafts::{PrefabDrafts, PrefabOp};
    const PATH: &str = "guard.prefab.json";
    let registry = registry();
    let mut prefab = PrefabDocument::new("game.guard", "Guard", "Game");
    prefab.components = serde_json::from_value(json!({
        FLIGHT: {"speed": 2.0, "heading": [0.0, 0.0, 0.0, 1.0]}, BEACON: {"range": 3.0}
    }))
    .unwrap();
    let mut drafts = PrefabDrafts::new();
    drafts.hold(PATH, prefab, true);
    let mut edit = |op: PrefabOp| drafts.apply(PATH, None, op, &registry, None, false);
    let field = |component: &str, field: &str, value: Value| PrefabOp::Field {
        component: component.into(),
        field: field.into(),
        value,
    };
    for op in [
        field(FLIGHT, "wing", json!("kite")),
        field(BEACON, "range", json!(1.0)),
        field(BEACON, "rnage", json!(1.0)),
    ] {
        let e = edit(op.clone()).unwrap_err();
        assert_eq!(
            (e.code, &*e.field),
            ("prefab_field_invalid", "value"),
            "{op:?}"
        );
        assert_eq!(e.refusal.unwrap().detail.code(), "space_unsupported");
    }
    edit(PrefabOp::UnsetField {
        component: FLIGHT.into(),
        field: "heading".into(),
    })
    .expect("a stored field the prefab does not use can be unset");
    edit(PrefabOp::RemoveComponent(BEACON.into())).expect("and a component removed");
    let e = edit(PrefabOp::AddComponent(BEACON.into())).unwrap_err();
    assert_eq!((e.code, &*e.field), ("prefab_field_invalid", "component"));
    assert_eq!(e.refusal.unwrap().detail.code(), "space_unsupported");
    edit(PrefabOp::RemoveComponent(FLIGHT.into())).unwrap();
    edit(PrefabOp::AddComponent(FLIGHT.into())).unwrap();
    assert_eq!(
        drafts.get(PATH).unwrap().value().components[FLIGHT],
        json!({"speed": 1.0, "heading_deg": 0.0, "offset": [0.0, 0.0]})
    );
}
