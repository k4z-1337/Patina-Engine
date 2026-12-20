//! Edits to a group of entities at once, shared by Studio's multi-selection and MCP.
use std::any::Any;
use std::collections::BTreeSet;

use serde_json::{Value, json};

use crate::commands::EditorCommand;
use crate::document::{EntityRecord, PrefabRegistry, SceneDocument, SceneEntityId, Space};
use crate::registry::{ComponentRegistry, FieldDetail, FieldKind, FieldRefusal, SceneSdkError};

/// The op name group-move refusals carry as their `component`, so a host can point at the edit.
/// Their `field` is the edit's field at fault: `entities`, `entities[k]` (the `k`th listed
/// entity, whose own data the move cannot keep valid) or `delta`. A moved position past the
/// `f32` range is a [`SceneSdkError::FieldInvalid`] `non_finite` on `entities[k]`, its axis the
/// index. An entity whose own data a field's typed check refuses (a stored position already
/// past the `f32` range) is a `FieldInvalid` on `entities[k]` with that check's detail and the
/// stored field's refusal as its `cause`, in the words the legacy refusal gave.
pub const MOVE_OP: &str = "entities.move";

/// Moves every listed entity by `delta`, as one undo entry: each one's effective transform
/// position (its own, or its prefab's) plus `delta`, written to the entity. Consecutive moves
/// in one drag gesture merge into a single entry.
pub struct MoveEntitiesCommand {
    ids: Vec<SceneEntityId>,
    delta: [f32; 2],
    gesture: Option<u64>,
    /// Filled by the first apply; empty until then.
    before: Vec<EntityRecord>,
    after: Vec<EntityRecord>,
}

impl MoveEntitiesCommand {
    pub fn new(ids: Vec<SceneEntityId>, delta: [f32; 2], gesture: Option<u64>) -> Self {
        Self {
            ids,
            delta,
            gesture,
            before: Vec::new(),
            after: Vec::new(),
        }
    }

    fn refuse(reason: String) -> SceneSdkError {
        SceneSdkError::ValidationFailed {
            component: MOVE_OP.into(),
            field: "entities".into(),
            reason,
        }
    }

    /// Whether the move can be made on `doc`, without making it: a zero move still refuses an
    /// empty list, a repeated entity or one the map lacks.
    ///
    /// # Errors
    /// Why the move is refused, as [`Self::apply`] would refuse it.
    pub fn check(
        &self,
        doc: &SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        self.plan(doc, registry, prefabs).map(|_| ())
    }

    /// The moved records, or why the move is refused; `doc` is not changed.
    fn plan(
        &self,
        doc: &SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<(Vec<EntityRecord>, Vec<EntityRecord>), SceneSdkError> {
        if self.ids.is_empty() {
            return Err(Self::refuse("list at least one entity".into()));
        }
        if !self.delta.iter().all(|d| d.is_finite()) {
            return Err(SceneSdkError::ValidationFailed {
                component: MOVE_OP.into(),
                field: "delta".into(),
                reason: "the delta must be two finite numbers".into(),
            });
        }
        let mut seen = BTreeSet::new();
        let transform = registry
            .get("engine.transform")
            .ok_or_else(|| SceneSdkError::UnknownComponent("engine.transform".into()))?;
        let mut before = Vec::with_capacity(self.ids.len());
        let mut after = Vec::with_capacity(self.ids.len());
        for (k, &id) in self.ids.iter().enumerate() {
            if !seen.insert(id) {
                return Err(Self::refuse(format!("entity {} is listed twice", id.0)));
            }
            let record = doc
                .entities
                .get(&id)
                .ok_or(SceneSdkError::UnknownEntity(id.0))?;
            // What is wrong with this entity's own data (its prefab, its transform), named by
            // its place in the list. A typed field refusal keeps its detail, the stored field's
            // refusal as the cause, so its code reaches the host; its message is the legacy one.
            let at_entity = |e: SceneSdkError| match e {
                SceneSdkError::FieldInvalid(cause) => {
                    SceneSdkError::FieldInvalid(Box::new(FieldRefusal {
                        component: MOVE_OP.into(),
                        field: format!("entities[{k}]"),
                        index: cause.index,
                        kind: cause.kind,
                        detail: cause.detail,
                        got: json!(id.0.to_string()),
                        cause: Some(cause),
                    }))
                }
                e => SceneSdkError::ValidationFailed {
                    component: MOVE_OP.into(),
                    field: format!("entities[{k}]"),
                    reason: format!("entity {}: {e}", id.0),
                },
            };
            let resolved = record
                .resolve_components(registry, prefabs)
                .map_err(at_entity)?;
            let [x, y] = xy(&resolved);
            if !(x.is_finite() && y.is_finite()) {
                // The stored position is past the f32 range already: its own refusal.
                if let Some(stored) = resolved.get("engine.transform") {
                    transform.validate_object(stored).map_err(at_entity)?;
                }
            }
            let pos = [x + self.delta[0], y + self.delta[1]];
            // A computed position past the f32 range: named by the entity's place in the list
            // and the axis (`non_finite`, raised only for computed values).
            if let Some(axis) = pos.iter().position(|p| !p.is_finite()) {
                return Err(SceneSdkError::FieldInvalid(Box::new(FieldRefusal {
                    component: MOVE_OP.into(),
                    field: format!("entities[{k}]"),
                    index: Some(u32::try_from(axis).expect("axis of a 2D position")),
                    kind: transform.field("xy").map_or(FieldKind::Vec2, |f| f.kind),
                    detail: FieldDetail::NonFinite,
                    got: json!(id.0.to_string()),
                    cause: None,
                })));
            }
            // The refusal's cause shows the position the entity has, not the one computed.
            let stored = resolved
                .get("engine.transform")
                .and_then(|tf| tf.get("xy"))
                .cloned()
                .unwrap_or_else(|| json!([x, y]));
            transform
                .check_set(
                    Space::TwoD,
                    "xy",
                    record.components.get("engine.transform"),
                    &stored,
                )
                .map_err(at_entity)?;
            let mut edited = record.clone();
            let tf = edited
                .components
                .entry("engine.transform".into())
                .or_insert_with(|| json!({}));
            let fields = tf.as_object_mut().ok_or_else(|| {
                at_entity(SceneSdkError::Io(
                    "its engine.transform is not an object".into(),
                ))
            })?;
            fields.insert("xy".into(), json!(pos));
            transform.validate_object(tf).map_err(at_entity)?;
            before.push(record.clone());
            after.push(edited);
        }
        Ok((before, after))
    }
}

/// An entity's effective position (`engine.transform.xy`), `[0, 0]` when it has none.
fn xy(resolved: &std::collections::BTreeMap<String, Value>) -> [f32; 2] {
    let xy = resolved
        .get("engine.transform")
        .and_then(|v| v.get("xy"))
        .and_then(Value::as_array);
    // Positions are authored as f32 and read back from JSON as f64; narrowing returns them.
    #[allow(clippy::cast_possible_truncation)]
    let at = |i: usize| {
        xy.and_then(|a| a.get(i))
            .and_then(Value::as_f64)
            .unwrap_or(0.0) as f32
    };
    [at(0), at(1)]
}

/// Writes each entity's position as `from` holds it, and nothing else of the entity: exactly
/// what [`MoveEntitiesCommand::touched`] names, so an undo or redo picked out of the history
/// keeps any later edit to another part of the entity (ADR-0014 (g)). `before` says which
/// entities had a transform before the move; for those without one, the move created it, so
/// the whole transform is put back or removed. All checked before anything is written.
fn put_positions(
    doc: &mut SceneDocument,
    before: &[EntityRecord],
    from: &[EntityRecord],
) -> Result<(), SceneSdkError> {
    const TRANSFORM: &str = "engine.transform";
    for b in before {
        let record = doc
            .entities
            .get(&b.id)
            .ok_or(SceneSdkError::UnknownEntity(b.id.0))?;
        if b.components.contains_key(TRANSFORM)
            && !record
                .components
                .get(TRANSFORM)
                .is_some_and(Value::is_object)
        {
            return Err(SceneSdkError::ValidationFailed {
                component: MOVE_OP.into(),
                field: "entities".into(),
                reason: format!("entity {} no longer has its engine.transform", b.id.0),
            });
        }
    }
    for (b, f) in before.iter().zip(from) {
        let Some(record) = doc.entities.get_mut(&b.id) else {
            continue;
        };
        let source = f.components.get(TRANSFORM);
        if !b.components.contains_key(TRANSFORM) {
            match source {
                Some(tf) => record.components.insert(TRANSFORM.into(), tf.clone()),
                None => record.components.remove(TRANSFORM),
            };
        } else if let Some(fields) = record
            .components
            .get_mut(TRANSFORM)
            .and_then(Value::as_object_mut)
        {
            match source.and_then(|tf| tf.get("xy")) {
                Some(xy) => fields.insert("xy".into(), xy.clone()),
                None => fields.remove("xy"),
            };
        }
    }
    Ok(())
}

impl EditorCommand for MoveEntitiesCommand {
    fn label(&self) -> &str {
        "Move selection"
    }

    fn apply(
        &mut self,
        doc: &mut SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        if self.before.is_empty() {
            (self.before, self.after) = self.plan(doc, registry, prefabs)?;
        }
        put_positions(doc, &self.before, &self.after)
    }

    fn undo(
        &mut self,
        doc: &mut SceneDocument,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        put_positions(doc, &self.before, &self.before)
    }

    /// Each entity's transform position, or its whole transform when the move created it.
    fn touched(&self) -> Vec<String> {
        self.before
            .iter()
            .map(|r| {
                if r.components.contains_key("engine.transform") {
                    crate::history_path::field(r.id, "engine.transform", "xy")
                } else {
                    crate::history_path::component(r.id, "engine.transform")
                }
            })
            .collect()
    }

    fn merge_with(&mut self, next: &mut dyn Any) -> bool {
        let Some(next) = next.downcast_mut::<Self>() else {
            return false;
        };
        if self.gesture.is_some() && self.gesture == next.gesture && self.after == next.before {
            self.after = std::mem::take(&mut next.after);
            true
        } else {
            false
        }
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// The op name group-delete refusals carry as their `component`; their `field` is `entities`.
pub const DELETE_OP: &str = "entities.delete";

/// Deletes every listed entity, as one undo entry that restores their exact records. All or
/// nothing: an empty list, a repeated entity or one the map lacks refuses the whole edit.
pub struct DeleteEntitiesCommand {
    ids: Vec<SceneEntityId>,
    /// Filled by the first apply; empty until then.
    removed: Vec<EntityRecord>,
}

impl DeleteEntitiesCommand {
    pub fn new(ids: Vec<SceneEntityId>) -> Self {
        Self {
            ids,
            removed: Vec::new(),
        }
    }

    fn refuse(reason: String) -> SceneSdkError {
        SceneSdkError::ValidationFailed {
            component: DELETE_OP.into(),
            field: "entities".into(),
            reason,
        }
    }
}

impl EditorCommand for DeleteEntitiesCommand {
    fn label(&self) -> &str {
        "Delete selection"
    }

    fn apply(
        &mut self,
        doc: &mut SceneDocument,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        if self.ids.is_empty() {
            return Err(Self::refuse("list at least one entity".into()));
        }
        let mut seen = BTreeSet::new();
        let mut removed = Vec::with_capacity(self.ids.len());
        for &id in &self.ids {
            if !seen.insert(id) {
                return Err(Self::refuse(format!("entity {} is listed twice", id.0)));
            }
            let record = doc
                .entities
                .get(&id)
                .ok_or(SceneSdkError::UnknownEntity(id.0))?;
            removed.push(record.clone());
        }
        for id in &self.ids {
            doc.entities.remove(id);
        }
        self.removed = removed;
        Ok(())
    }

    fn undo(
        &mut self,
        doc: &mut SceneDocument,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        for record in &self.removed {
            doc.entities.insert(record.id, record.clone());
        }
        Ok(())
    }

    fn touched(&self) -> Vec<String> {
        self.ids
            .iter()
            .map(|&id| crate::history_path::entity(id))
            .collect()
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::UndoStack;

    fn entity(doc: &mut SceneDocument, id: u64, transform: Value) {
        let mut record: EntityRecord =
            serde_json::from_value(json!({"id": id, "components": {}})).unwrap();
        record
            .components
            .insert("engine.transform".into(), transform);
        doc.entities.insert(SceneEntityId(id), record);
    }

    /// A move's undo and redo write the position alone, as its touched paths say: an undo
    /// picked out of the history keeps a later edit to the entity's name.
    #[test]
    fn a_move_undoes_and_redoes_only_the_position() {
        let registry = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("Moves", 32);
        entity(&mut doc, 7, json!({"xy": [1.0, 2.0]}));
        let bare: EntityRecord =
            serde_json::from_value(json!({"id": 8, "components": {}})).unwrap();
        doc.entities.insert(SceneEntityId(8), bare);
        let mut history = UndoStack::new();
        history
            .execute(
                &mut doc,
                &registry,
                &prefabs,
                MoveEntitiesCommand::new(
                    vec![SceneEntityId(7), SceneEntityId(8)],
                    [10.0, 0.0],
                    None,
                ),
            )
            .unwrap();
        let moved = history.next_undo_id().unwrap();
        history
            .execute(
                &mut doc,
                &registry,
                &prefabs,
                crate::SetPropertyCommand::new(
                    SceneEntityId(7),
                    "engine.name",
                    "value",
                    json!("Hero"),
                    None,
                ),
            )
            .unwrap();
        let named = |doc: &SceneDocument| {
            doc.entities[&SceneEntityId(7)]
                .components
                .get("engine.name")
                .cloned()
        };
        let tf = |doc: &SceneDocument, id| {
            doc.entities[&SceneEntityId(id)]
                .components
                .get("engine.transform")
                .cloned()
        };
        history
            .undo_entry(moved, false, &mut doc, &registry, &prefabs)
            .unwrap();
        assert_eq!(tf(&doc, 7), Some(json!({"xy": [1.0, 2.0]})));
        assert_eq!(tf(&doc, 8), None, "the transform the move created goes");
        assert_eq!(named(&doc), Some(json!({"value": "Hero"})));
        history
            .redo_entry(moved, false, &mut doc, &registry, &prefabs)
            .unwrap();
        assert_eq!(tf(&doc, 7), Some(json!({"xy": [11.0, 2.0]})));
        assert_eq!(tf(&doc, 8), Some(json!({"xy": [10.0, 0.0]})));
        assert_eq!(named(&doc), Some(json!({"value": "Hero"})));
    }

    /// A refusal names the listed entity at fault, and changes nothing.
    #[test]
    fn a_move_names_the_entity_whose_own_data_it_cannot_keep_valid() {
        let registry = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("Group", 16);
        entity(&mut doc, 1, json!({"xy": [1.0, 2.0]}));
        entity(&mut doc, 2, json!("not an object"));
        let original = doc.clone();
        let mut history = UndoStack::new();
        let ids = vec![SceneEntityId(1), SceneEntityId(2)];
        let err = history
            .execute(
                &mut doc,
                &registry,
                &prefabs,
                MoveEntitiesCommand::new(ids.clone(), [1.0, 0.0], None),
            )
            .unwrap_err();
        let SceneSdkError::ValidationFailed {
            component, field, ..
        } = &err
        else {
            panic!("{err:?}");
        };
        assert_eq!(
            (component.as_str(), field.as_str()),
            (MOVE_OP, "entities[1]")
        );
        assert_eq!(doc, original);
        // A group delete is all or nothing, and undo restores the exact records.
        let delete = |doc: &mut SceneDocument, history: &mut UndoStack, ids: &[u64]| {
            history.execute(
                doc,
                &registry,
                &prefabs,
                DeleteEntitiesCommand::new(ids.iter().map(|&i| SceneEntityId(i)).collect()),
            )
        };
        for refused in [&[1, 9][..], &[1, 1], &[]] {
            assert!(
                delete(&mut doc, &mut history, refused).is_err(),
                "{refused:?}"
            );
        }
        assert_eq!(doc, original);
        delete(&mut doc, &mut history, &[2, 1]).unwrap();
        assert!(doc.entities.is_empty());
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        assert_eq!(doc, original);
        // A zero move is checked too.
        let zero = MoveEntitiesCommand::new(ids, [0.0, 0.0], None);
        assert!(zero.check(&doc, &registry, &prefabs).is_err());
    }

    /// A move whose result is past the f32 range is `non_finite` on the entity and axis; one
    /// whose stored position is already past it names that field. Nothing changes.
    #[test]
    fn a_move_past_the_f32_range_is_refused_with_the_entity_and_axis() {
        let registry = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("Far", 32);
        entity(&mut doc, 4, json!({"xy": [0.0, 0.0]}));
        entity(&mut doc, 5, json!({"xy": [1.0, 3.0e38]}));
        entity(&mut doc, 6, json!({"xy": [1e39, 0.0]}));
        let before = doc.clone();
        let ids = vec![SceneEntityId(4), SceneEntityId(5)];
        let mut history = UndoStack::new();
        let err = history
            .execute(
                &mut doc,
                &registry,
                &prefabs,
                MoveEntitiesCommand::new(ids, [0.0, 1.0e38], None),
            )
            .unwrap_err();
        let r = err.field_refusal().expect("typed");
        assert_eq!(
            (r.component.as_str(), r.field.as_str(), r.index),
            (MOVE_OP, "entities[1]", Some(1))
        );
        assert_eq!(r.detail, FieldDetail::NonFinite);
        assert_eq!(r.got, json!("5"));
        let stored = MoveEntitiesCommand::new(vec![SceneEntityId(6)], [1.0, 0.0], None)
            .check(&doc, &registry, &prefabs)
            .unwrap_err();
        // The stored field's own refusal rides as the cause, its code kept, in the legacy words.
        let r = stored.field_refusal().expect("typed");
        assert_eq!(
            (r.component.as_str(), r.field.as_str(), r.index),
            (MOVE_OP, "entities[0]", Some(0))
        );
        assert_eq!(r.detail, FieldDetail::F32Overflow);
        assert_eq!(r.got, json!("6"));
        let cause = r.cause.as_deref().expect("the stored field's refusal");
        assert_eq!(
            (cause.component.as_str(), cause.field.as_str(), &cause.got),
            ("engine.transform", "xy", &json!(1e39))
        );
        assert_eq!(
            stored.to_string(),
            format!("Invalid value for `entities.move.entities[0]`: entity 6: {cause}")
        );
        assert!(
            stored
                .to_string()
                .starts_with("Invalid value for `entities.move.entities[0]`: entity 6: Invalid value for `engine.transform.xy`: item 0: value "),
            "{stored}"
        );
        assert!(
            stored.to_string().contains("does not fit in an f32"),
            "{stored}"
        );
        assert_eq!(
            doc.to_json_pretty().unwrap(),
            before.to_json_pretty().unwrap()
        );
        assert!(history.next_undo_id().is_none());
    }
}
