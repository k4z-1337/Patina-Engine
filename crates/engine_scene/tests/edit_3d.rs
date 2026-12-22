//! Reading and editing a 3D scene from its own space: defaults, prefabs and field kinds are
//! those of 3D, and a 2D scene's do not change. Pure; run on native and under Wasmtime.
use engine_scene::{
    ComponentRegistry, Coords, EntityRecord, PrefabDocument, PrefabRegistry, SceneDocument,
    SceneEntityId, SceneSdkError, UndoStack,
    command_bus::{SceneEdit, SceneTransaction, TransactionError},
    document::Space,
};
use engine_scene::{starter::StarterSceneValidator, validate_scene};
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
        id: SceneEntityId(1),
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
        id: SceneEntityId(1),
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
        let id = SceneEntityId(1);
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

/// A map with its history, edited through the shared command bus as Studio and MCP edit it.
struct Map {
    doc: SceneDocument,
    history: UndoStack,
    registry: ComponentRegistry,
    prefabs: PrefabRegistry,
}

/// Why an edit was refused: its code, component, field and axis.
type Refused = (String, String, String, Option<u32>);

impl Map {
    fn new(space: Space) -> Self {
        Self {
            doc: match space {
                Space::TwoD => SceneDocument::new_template("Yard", 32),
                Space::ThreeD => SceneDocument::new_3d("Yard"),
            },
            history: UndoStack::default(),
            registry: registry(),
            prefabs: prefabs(),
        }
    }

    fn run(&mut self, edits: Value, dry_run: bool) -> Result<Value, TransactionError> {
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
        .map(|changes| json!(changes))
    }

    /// Previews `edits`, which changes nothing, then applies them; both give the same changes.
    fn apply(&mut self, edits: Value) -> Value {
        let (doc, revision) = (self.doc.clone(), self.history.revision());
        let planned = self.run(edits.clone(), true).unwrap();
        assert_eq!((&self.doc, self.history.revision()), (&doc, revision));
        let changes = self.run(edits, false).unwrap();
        assert_eq!(planned, changes);
        changes
    }

    /// The refusal of `edits`, the same in a preview, and with nothing changed.
    fn refused(&mut self, edits: Value) -> Refused {
        let (doc, revision) = (self.doc.clone(), self.history.revision());
        let [preview, real] =
            [true, false].map(
                |dry_run| match self.run(edits.clone(), dry_run).unwrap_err() {
                    TransactionError::InvalidEdit { source, .. } => {
                        let r = source.field_refusal().expect("a typed refusal");
                        (
                            r.detail.code().to_owned(),
                            r.component.clone(),
                            r.field.clone(),
                            r.index,
                        )
                    }
                    other => panic!("{other}"),
                },
            );
        assert_eq!(preview, real);
        assert_eq!((&self.doc, self.history.revision()), (&doc, revision));
        real
    }

    fn spawn(&mut self, position: Value, prefab: Option<Space>) -> String {
        let mut edit = json!({"op": "entity.spawn", "position": position});
        if let Some(space) = prefab {
            edit["prefab"] = json!(space.to_string());
        }
        self.apply(json!([edit]))[0]["entity"]
            .as_str()
            .unwrap()
            .to_owned()
    }

    fn stored(&self, id: &str) -> Value {
        let id = SceneEntityId(id.parse().unwrap());
        json!(self.doc.entity(id).unwrap().components[TRANSFORM])
    }

    fn undo(&mut self) {
        assert!(
            self.history
                .undo(&mut self.doc, &self.registry, &self.prefabs)
                .unwrap()
                .is_some()
        );
    }

    fn redo(&mut self) {
        assert!(
            self.history
                .redo(&mut self.doc, &self.registry, &self.prefabs)
                .unwrap()
                .is_some()
        );
    }
}

fn refusal(code: &str, component: &str, field: &str, index: Option<u32>) -> Refused {
    (code.into(), component.into(), field.into(), index)
}

#[test]
fn coordinates_are_two_or_three_numbers_and_keep_their_count() {
    for text in ["[0.1,-2.5]", "[0.1,-2.5,3.0]"] {
        let coords: Coords = serde_json::from_str(text).unwrap();
        assert_eq!(serde_json::to_string(&coords).unwrap(), text);
    }
    for text in ["[]", "[1.0]", "[1.0,2.0,3.0,4.0]", "3.0", "[1.0,null]"] {
        assert!(serde_json::from_str::<Coords>(text).is_err(), "{text}");
    }
    // The wire form of a 2D edit, as every build before 3D read and wrote it.
    for text in [
        r#"{"op":"entity.spawn","position":[0.1,2.0]}"#,
        r#"{"op":"entities.move","entities":["18446744073709551615"],"delta":[0.1,-2.0]}"#,
    ] {
        let edit: SceneEdit = serde_json::from_str(text).unwrap();
        assert_eq!(serde_json::to_string(&edit).unwrap(), text);
    }
}

#[test]
fn a_spawn_takes_a_position_of_the_scenes_space() {
    let mut solid = Map::new(Space::ThreeD);
    let empty = solid.doc.entities.clone();
    for prefab in [None, Some(Space::ThreeD)] {
        let id = solid.spawn(json!([1.5, -2.0, 3.25]), prefab);
        assert_eq!(solid.stored(&id), json!({"xy": [1.5, -2.0], "z": 3.25}));
        let placed = solid.doc.entities.clone();
        solid.undo();
        assert_eq!(solid.doc.entities, empty);
        solid.redo();
        assert_eq!(solid.doc.entities, placed);
        solid.undo();
    }

    let mut flat = Map::new(Space::TwoD);
    let id = flat.spawn(json!([1.5, -2.0]), Some(Space::TwoD));
    assert_eq!(flat.stored(&id), json!({"xy": [1.5, -2.0]}));

    let spawn = |position: Value| json!([{"op": "entity.spawn", "position": position}]);
    let arity = refusal("position_arity", "entity.spawn", "position", None);
    assert_eq!(solid.refused(spawn(json!([1.0, 2.0]))), arity);
    assert_eq!(flat.refused(spawn(json!([1.0, 2.0, 3.0]))), arity);
    // Each axis has the 3D scene's bounds, which it may reach.
    for (axis, field, index) in [(0, "xy", Some(0)), (1, "xy", Some(1)), (2, "z", None)] {
        for (value, accepted) in [(10_000.0, true), (-10_000.0, true), (10_001.0, false)] {
            let mut position = json!([0.0, 0.0, 0.0]);
            position[axis] = json!(value);
            if accepted {
                solid.apply(spawn(position));
            } else {
                assert_eq!(
                    solid.refused(spawn(position)),
                    refusal("out_of_range", TRANSFORM, field, index)
                );
            }
        }
    }
}

#[test]
fn a_3d_spawn_refuses_a_second_position_and_keeps_the_rest_of_the_transform() {
    let turned = json!({"rotation_xyzw": [0.0, 1.0, 0.0, 0.0], "scale_z": 2.0});
    let spawn = |position: Value, transform: &Value| {
        json!([{"op": "entity.spawn", "position": position,
            "components": {TRANSFORM: transform}}])
    };
    let mut solid = Map::new(Space::ThreeD);
    solid.apply(spawn(json!([1.0, 2.0, 3.0]), &turned));
    for (field, value) in [("xy", json!([9.0, 9.0])), ("z", json!(0.0))] {
        let mut both = turned.clone();
        both[field] = value;
        assert_eq!(
            solid.refused(spawn(json!([1.0, 2.0, 3.0]), &both)),
            refusal("duplicate_position", TRANSFORM, field, None)
        );
    }
    // A 2D spawn has always replaced the position, and kept the depth.
    let mut flat = Map::new(Space::TwoD);
    let changes = flat.apply(spawn(
        json!([1.0, 2.0]),
        &json!({"xy": [9.0, 9.0], "z": 5.0}),
    ));
    let id = changes[0]["entity"].as_str().unwrap();
    assert_eq!(flat.stored(id), json!({"xy": [1.0, 2.0], "z": 5.0}));
}

#[test]
fn a_spawn_refuses_a_prefab_of_the_other_space() {
    for (space, prefab, code) in [
        (Space::ThreeD, Space::TwoD, "prefab_space_mismatch"),
        (Space::TwoD, Space::ThreeD, "prefab_space_unsupported"),
    ] {
        let mut map = Map::new(space);
        let position = if space == Space::ThreeD {
            json!([0.0, 0.0, 0.0])
        } else {
            json!([0.0, 0.0])
        };
        let edits = json!([{"op": "entity.spawn", "position": position,
            "prefab": prefab.to_string()}]);
        match map.run(edits, false).unwrap_err() {
            TransactionError::InvalidEdit { source, .. } => {
                assert_eq!(space_code(&source).0, code);
            }
            other => panic!("{other}"),
        }
        assert!(map.doc.entities.is_empty());
    }
}

#[test]
fn a_move_adds_every_axis_of_the_scenes_space() {
    let mut map = Map::new(Space::ThreeD);
    // One entity with a transform of its own, and one whose depth its prefab gives.
    let own = map.spawn(json!([1.0, 2.0, 3.0]), None);
    let inherits = map.spawn(json!([0.0, 0.0, 0.0]), Some(Space::ThreeD));
    let id = SceneEntityId(inherits.parse().unwrap());
    map.doc.entities.get_mut(&id).unwrap().components.clear();
    let start = map.doc.clone();

    let edit = json!([{"op": "entities.move", "entities": [own, inherits],
        "delta": [0.5, -1.0, 2.0]}]);
    let changes = map.apply(edit);
    assert_eq!(
        changes[0]["before"],
        json!({&own: [1.0, 2.0, 3.0], &inherits: [0.0, 0.0, 4.0]})
    );
    assert_eq!(map.stored(&own), json!({"xy": [1.5, 1.0], "z": 5.0}));
    assert_eq!(map.stored(&inherits), json!({"xy": [0.5, -1.0], "z": 6.0}));
    let moved = map.doc.clone();
    let touched: Vec<String> = map.history.entries().last().unwrap().touched;
    assert_eq!(
        touched,
        [
            format!("/entities/{own}/components/{TRANSFORM}/xy"),
            format!("/entities/{own}/components/{TRANSFORM}/z"),
            format!("/entities/{inherits}/components/{TRANSFORM}"),
        ]
    );
    map.undo();
    assert_eq!(map.doc, start);
    map.redo();
    assert_eq!(map.doc, moved);

    // Nothing to do on any axis: no history entry, but the same checks.
    let revision = map.history.revision();
    let still =
        |ids: Value| json!([{"op": "entities.move", "entities": ids, "delta": [0.0, 0.0, 0.0]}]);
    assert_eq!(map.apply(still(json!([own]))), json!([]));
    assert_eq!(map.history.revision(), revision);
    assert!(map.run(still(json!([])), false).is_err());
    // Up alone is a move.
    map.apply(json!([{"op": "entities.move", "entities": [own], "delta": [0.0, 0.0, 1.0]}]));
    assert_eq!(map.stored(&own), json!({"xy": [1.5, 1.0], "z": 6.0}));
}

#[test]
fn a_move_is_refused_on_the_axis_it_breaks() {
    let mut map = Map::new(Space::ThreeD);
    let id = map.spawn(json!([9_999.0, 9_999.0, 9_999.0]), None);
    let shift = |delta: Value| json!([{"op": "entities.move", "entities": [id], "delta": delta}]);
    for axis in 0..3_u32 {
        let mut delta = json!([0.0, 0.0, 0.0]);
        delta[usize::try_from(axis).unwrap()] = json!(2.0);
        assert_eq!(
            map.refused(shift(delta)),
            refusal("out_of_range", "entities.move", "entities[0]", Some(axis))
        );
    }
    let arity = refusal("position_arity", "entities.move", "delta", None);
    assert_eq!(map.refused(shift(json!([1.0, 1.0]))), arity);
    assert_eq!(map.refused(shift(json!([0.0, 0.0]))), arity);

    // In 2D the depth is no part of a move.
    let mut flat = Map::new(Space::TwoD);
    let id = flat.spawn(json!([1.0, 2.0]), None);
    flat.apply(
        json!([{"op": "component.set", "entity": id, "component": TRANSFORM,
        "field": "z", "value": 7.0}]),
    );
    let shift = |delta: Value| json!([{"op": "entities.move", "entities": [id], "delta": delta}]);
    let changes = flat.apply(shift(json!([1.0, 1.0])));
    assert_eq!(changes[0]["before"], json!({&id: [1.0, 2.0]}));
    assert_eq!(flat.stored(&id), json!({"xy": [2.0, 3.0], "z": 7.0}));
    assert_eq!(flat.refused(shift(json!([1.0, 1.0, 1.0]))), arity);
}

#[test]
fn a_drag_in_3d_is_one_history_entry() {
    let mut map = Map::new(Space::ThreeD);
    let id = map.spawn(json!([0.0, 0.0, 0.0]), None);
    let start = map.doc.clone();
    let entries = map.history.entries().count();
    for delta in [[1.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 3.0, 0.0]] {
        SceneEdit::MoveEntities {
            entities: vec![SceneEntityId(id.parse().unwrap())],
            delta: delta.into(),
        }
        .execute(
            &mut map.history,
            &mut map.doc,
            &map.registry,
            &map.prefabs,
            Some(7),
        )
        .unwrap();
    }
    assert_eq!(map.stored(&id), json!({"xy": [1.0, 3.0], "z": 2.0}));
    assert_eq!(map.history.entries().count(), entries + 1);
    map.undo();
    assert_eq!(map.doc, start);
}

#[test]
fn a_component_edit_follows_the_scenes_space() {
    let mut map = Map::new(Space::ThreeD);
    let id = map.spawn(json!([0.0, 0.0, 0.0]), None);
    let set = |field: &str, value: Value| {
        json!([{"op": "component.set", "entity": id, "component": TRANSFORM,
            "field": field, "value": value}])
    };
    let start = map.doc.clone();
    map.apply(set("rotation_xyzw", json!([0.0, 1.0, 0.0, 0.0])));
    map.apply(set("scale_z", json!(2.5)));
    assert_eq!(
        map.stored(&id),
        json!({"xy": [0.0, 0.0], "z": 0.0, "rotation_xyzw": [0.0, 1.0, 0.0, 0.0], "scale_z": 2.5})
    );
    assert_eq!(
        map.refused(set("rotation_deg", json!(90.0))),
        refusal("space_unsupported", TRANSFORM, "rotation_deg", None)
    );
    // The 3D bounds, which 2D has not.
    assert_eq!(
        map.refused(set("scale_xy", json!([0.0, 1.0]))),
        refusal("out_of_range", TRANSFORM, "scale_xy", Some(0))
    );
    map.undo();
    map.undo();
    assert_eq!(map.doc, start);

    let turn = json!([{"op": "component.set_euler_yxz_deg", "entity": id,
        "component": TRANSFORM, "field": "rotation_xyzw", "value": [90.0, 0.0, 0.0]}]);
    map.apply(turn);
    let turned = map.stored(&id)["rotation_xyzw"].clone();
    assert!((turned[1].as_f64().unwrap() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    map.undo();
    assert_eq!(map.doc, start);

    map.apply(json!([{"op": "component.remove", "entity": id, "component": TRANSFORM}]));
    map.undo();
    assert_eq!(map.doc, start);
}

#[test]
fn a_3d_scene_refuses_an_edit_only_a_2d_one_has() {
    let mut map = Map::new(Space::ThreeD);
    #[allow(unused_mut)]
    let mut edits = vec![
        json!({"op": "tile.paint", "layer": "Ground", "cell": [0, 0], "tile": 1}),
        json!({"op": "tile.fill", "layer": "Ground", "cell": [0, 0], "tile": 1}),
        json!({"op": "layer.tileset.set", "layer": "Ground", "path": null}),
    ];
    #[cfg(feature = "terrain")]
    edits.push(json!({"op": "terrain.paint", "layer": "Ground", "cell": [0, 0], "terrain": 1}));
    for edit in edits {
        let op = edit["op"].as_str().unwrap().to_owned();
        let unsupported = refusal("space_unsupported", &op, "", None);
        assert_eq!(map.refused(json!([edit])), unsupported);
        // The refusal comes before that of an earlier edit, and names its own place.
        let batch = json!([{"op": "entity.delete", "entity": "99"}, edit]);
        match map.run(batch, false).unwrap_err() {
            TransactionError::InvalidEdit { index, source } => {
                assert_eq!(
                    (index, source.field_refusal().unwrap().component.as_str()),
                    (1, &*op)
                );
            }
            other => panic!("{other}"),
        }
        // Studio's two ways of running an edit refuse it too.
        let edit: SceneEdit = serde_json::from_value(edit).unwrap();
        let (doc, revision) = (map.doc.clone(), map.history.revision());
        for error in [
            edit.execute(
                &mut map.history,
                &mut map.doc,
                &map.registry,
                &map.prefabs,
                None,
            ),
            SceneEdit::execute_all(
                std::slice::from_ref(&edit),
                "Test",
                &mut map.history,
                &mut map.doc,
                &map.registry,
                &map.prefabs,
                None,
            ),
        ] {
            let error = error.unwrap_err();
            assert_eq!(
                error.field_refusal().unwrap().detail.code(),
                "space_unsupported"
            );
        }
        assert_eq!((map.doc.clone(), map.history.revision()), (doc, revision));
    }
}

#[test]
fn a_3d_scene_takes_only_the_properties_its_space_uses() {
    let mut map = Map::new(Space::ThreeD);
    let set = |field: &str, value: Value| json!([{"op": "scene.property.set", "field": field, "value": value}]);
    map.apply(set("scene_id", json!("yard")));
    map.apply(set("my_game", json!({"any": 1})));
    #[allow(unused_mut)]
    let mut flat = vec![("game_projection", json!("orthogonal"))];
    #[cfg(feature = "nav")]
    flat.push((engine_scene::navigation::PROPERTY.name, json!({})));
    for (field, value) in flat {
        assert_eq!(
            map.refused(set(field, value.clone())),
            refusal("space_unsupported", "scene.properties", field, None)
        );
        // One a file holds can always be taken out.
        map.doc.properties.insert(field.into(), value);
        map.apply(json!([{"op": "scene.property.remove", "field": field}]));
        assert!(!map.doc.properties.contains_key(field));
    }
    for edit in [
        set("space", json!("2d")),
        json!([{"op": "scene.property.remove", "field": "space"}]),
    ] {
        assert_eq!(map.refused(edit).0, "scene_space_immutable");
    }
}

#[test]
fn validation_judges_a_3d_scene_as_3d() {
    let mut map = Map::new(Space::ThreeD);
    map.spawn(json!([1.0, 2.0, 3.0]), None);
    map.spawn(json!([-9_000.0, 0.0, 9_000.0]), Some(Space::ThreeD));
    let problems = |map: &Map| -> Vec<(Option<u64>, Option<&'static str>)> {
        validate_scene(
            &map.doc,
            &map.registry,
            &map.prefabs,
            &[&StarterSceneValidator],
        )
        .into_iter()
        .map(|p| (p.entity.map(|id| id.0), p.code))
        .collect()
    };
    let expected_readiness: &[(Option<u64>, Option<&'static str>)] = if cfg!(feature = "mesh3d") {
        &[
            (None, Some("no_active_camera")),
            (None, Some("no_active_light")),
        ]
    } else {
        &[]
    };
    assert_eq!(problems(&map), expected_readiness);

    // One fault to an entity, each as a file could hold it, and each with its own code.
    for (id, prefab, components) in [
        (11, None, json!({"engine.collider2d": {}})),
        (12, None, json!({TRANSFORM: {"rotation_deg": 5.0}})),
        (13, None, json!({TRANSFORM: {"xy": [0.0, 10_001.0]}})),
        (14, Some("2d"), json!({})),
        (15, Some("missing"), json!({})),
        (16, None, json!({"game.unknown": {}})),
    ] {
        let id = SceneEntityId(id);
        map.doc.entities.insert(
            id,
            EntityRecord {
                id,
                prefab: prefab.map(str::to_owned),
                components: serde_json::from_value(components).unwrap(),
                extra: Default::default(),
            },
        );
    }
    // What the whole map lacks is still said, though none of these loads.
    let broken = [
        (Some(11), Some("space_unsupported")),
        (Some(12), Some("space_unsupported")),
        (Some(13), Some("out_of_range")),
        (Some(14), Some("prefab_space_mismatch")),
        (Some(15), None),
        (Some(16), None),
    ];
    assert_eq!(problems(&map), [&broken, expected_readiness].concat());
}

/// What New Scene makes in 3D, the same from Studio and MCP and on every target.
#[cfg(feature = "mesh3d")]
#[test]
fn a_new_3d_map_holds_a_camera_a_light_and_a_box() {
    let registry = ComponentRegistry::with_engine_defaults();
    let doc = engine_scene::starter::maps::blank_3d(" Yard ", &registry).unwrap();
    assert_eq!(doc.name, "Yard");
    assert_eq!(doc.space().unwrap(), Space::ThreeD);
    let made: Vec<_> = doc
        .entities
        .values()
        .map(|e| {
            let all = e
                .resolve_components_in(Space::ThreeD, &registry, &PrefabRegistry::new())
                .unwrap();
            (
                all["engine.name"]["value"].as_str().unwrap().to_owned(),
                all[TRANSFORM]["xy"].clone(),
                all[TRANSFORM]["z"].clone(),
                e.components.keys().cloned().collect::<Vec<_>>(),
            )
        })
        .collect();
    let entity = |name: &str, x: f64, y: f64, z: f64, component: &str| {
        let mut components = vec![component.to_owned(), "engine.name".into(), TRANSFORM.into()];
        components.sort();
        (name.to_owned(), json!([x, y]), json!(z), components)
    };
    assert_eq!(
        made,
        [
            entity("Camera", 0.0, 1.5, 5.0, "engine.camera3d"),
            entity("Light", 2.5, 4.0, 2.0, "engine.light3d"),
            entity("Box", 0.0, 0.5, 0.0, "engine.mesh3d"),
        ]
    );
    assert_eq!(
        validate_scene(
            &doc,
            &registry,
            &PrefabRegistry::new(),
            &[&StarterSceneValidator]
        ),
        []
    );
    let text = doc.to_json_pretty().unwrap();
    assert_eq!(SceneDocument::from_json(&text).unwrap(), doc);
    assert_eq!(
        engine_core::digest::sha256_hex(text.as_bytes()),
        "65c3aa2276f8fe6513b0024e188ad04664b68c9a9b3b7f4d145c6c1a3ef6644f",
        "{text}"
    );
}

/// A recovery copy never changes the open map's space, whoever read it.
#[test]
fn a_map_is_recovered_only_from_a_copy_of_its_own_space() {
    for (open, copy, code) in [
        (Space::ThreeD, Space::TwoD, Some("scene_space_mismatch")),
        (Space::TwoD, Space::ThreeD, Some("scene_space_unsupported")),
        (Space::ThreeD, Space::ThreeD, None),
        (Space::TwoD, Space::TwoD, None),
    ] {
        let mut map = Map::new(open);
        let mut recovered = Map::new(copy).doc;
        recovered.name = "Recovered".into();
        let before = map.doc.clone();
        let done = map.history.execute(
            &mut map.doc,
            &map.registry,
            &map.prefabs,
            engine_scene::RecoverMapCommand::new(recovered),
        );
        match (done, code) {
            (Ok(()), None) => assert_eq!(map.doc.name, "Recovered"),
            (Err(engine_scene::SceneSdkError::Space(refused)), Some(code)) => {
                assert_eq!(refused.code, code);
                assert_eq!(refused.path, "/properties/space");
                assert_eq!(map.doc, before);
                assert!(map.history.next_undo_id().is_none());
            }
            other => panic!("{open} from {copy}: {other:?}"),
        }
    }
}
