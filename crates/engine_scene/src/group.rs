//! Edits to a group of entities at once, shared by Studio's multi-selection and MCP.
use std::any::Any;
use std::collections::BTreeSet;

use serde_json::{Value, json};

use crate::commands::EditorCommand;
use crate::document::{EntityRecord, PrefabRegistry, SceneDocument, SceneEntityId};
use crate::registry::{ComponentRegistry, SceneSdkError};

/// The op name group-move refusals carry as their `component`, so a host can point at the edit.
/// Their `field` is the edit's field at fault: `entities`, `entities[k]` (the `k`th listed
/// entity, whose own data the move cannot keep valid) or `delta`.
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
            // its place in the list.
            let at_entity = |e: SceneSdkError| SceneSdkError::ValidationFailed {
                component: MOVE_OP.into(),
                field: format!("entities[{k}]"),
                reason: format!("entity {}: {e}", id.0),
            };
            let [x, y] = xy(&record
                .resolve_components(registry, prefabs)
                .map_err(at_entity)?);
            let pos = [x + self.delta[0], y + self.delta[1]];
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
        } else if let Some(gone) = self
            .before
            .iter()
            .find(|r| !doc.entities.contains_key(&r.id))
        {
            return Err(SceneSdkError::UnknownEntity(gone.id.0));
        }
        for record in &self.after {
            doc.entities.insert(record.id, record.clone());
        }
        Ok(())
    }

    fn undo(
        &mut self,
        doc: &mut SceneDocument,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        for record in &self.before {
            doc.entities.insert(record.id, record.clone());
        }
        Ok(())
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
}
