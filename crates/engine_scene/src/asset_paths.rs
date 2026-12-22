//! "Use / in asset paths": the map fix for asset paths written with `\` between folders.
//!
//! Preview 1 read such paths (it had no project-path check) and its Play looked scripts up with
//! `\` turned into `/`, but nothing it wrote produced one: they come from a hand edit or an
//! agent. This build refuses them (validation, Play and export), so the fix rewrites each one an
//! entity holds itself to its `/` form when that form is a valid project path, as one undoable
//! command Studio's Problems list and MCP's `transaction_apply` share (`asset_paths.use_slash`).
//! Everything else stays reported: a path whose `/` form is still refused (a drive letter, `..`)
//! and a path an entity inherits from its prefab, which the prefab file has to change.
//!
//! The command leaves the map version alone. Project upgrade handles version changes
//! separately and reports these paths for review.

use std::any::Any;

use serde::Serialize;
use serde_json::Value;

use crate::{
    ComponentRegistry, EditorCommand, FieldKind, PrefabRegistry, SceneDocument, SceneEntityId,
    SceneSdkError, project_path,
};

/// The command's label, as Studio's undo history, its Problems list and MCP's audit show it.
pub const LABEL: &str = "Use / in asset paths";

/// One path the fix rewrites.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AssetPathFix {
    /// The entity holding the path, as a decimal string on the wire.
    #[serde(with = "crate::command_bus::entity_string")]
    pub entity: SceneEntityId,
    pub component: String,
    pub field: String,
    pub from: String,
    pub to: String,
}

/// One `\` path the fix leaves, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AssetPathLeft {
    #[serde(with = "crate::command_bus::entity_string")]
    pub entity: SceneEntityId,
    pub component: String,
    pub field: String,
    pub path: String,
    pub reason: String,
}

/// What the fix would do to a map: every `\` asset path, rewritten or left.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct AssetPathPlan {
    pub fixes: Vec<AssetPathFix>,
    pub left: Vec<AssetPathLeft>,
}

/// Up to three of `left`, each with why it stays, for a message.
#[must_use]
pub fn describe_left(left: &[AssetPathLeft]) -> String {
    let mut out: Vec<String> = left
        .iter()
        .take(3)
        .map(|l| {
            format!(
                "`{}` (entity {}, {}.{}): {}",
                l.path, l.entity.0, l.component, l.field, l.reason
            )
        })
        .collect();
    if left.len() > 3 {
        out.push(format!("and {} more", left.len() - 3));
    }
    out.join("; ")
}

/// The `/` form of `path` when it uses `\` and that form is a valid project path.
#[must_use]
pub fn slash_form(path: &str) -> Option<String> {
    if !path.contains('\\') {
        return None;
    }
    let slashed = path.replace('\\', "/");
    project_path::validate_rel(&slashed).ok().map(|()| slashed)
}

/// Whether `component.field` is an asset path in `registry`.
fn is_asset_field(registry: &ComponentRegistry, component: &str, field: &str) -> bool {
    registry
        .get(component)
        .and_then(|d| d.field(field))
        .is_some_and(|f| matches!(f.kind, FieldKind::Asset { .. }))
}

/// Every `\` asset path in `doc`, in entity, component and field order: the ones the fix
/// rewrites and the ones it leaves. An asset path is a registered component's
/// [`FieldKind::Asset`] field.
#[must_use]
pub fn plan(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> AssetPathPlan {
    let mut out = AssetPathPlan::default();
    // A map whose space cannot be read does not open; the edits themselves refuse it.
    let space = doc.space().unwrap_or_default();
    for (&id, rec) in &doc.entities {
        for (component, value) in &rec.components {
            let Some(desc) = registry.get(component) else {
                continue;
            };
            for spec in desc.fields {
                if !matches!(spec.kind, FieldKind::Asset { .. }) {
                    continue;
                }
                let Some(path) = value.get(spec.name).and_then(Value::as_str) else {
                    continue;
                };
                if !path.contains('\\') {
                    continue;
                }
                // No edit may set a field the map's space does not use, so the fix leaves it.
                let used = desc.effective_field(space, spec.name).is_some();
                match slash_form(path).filter(|_| used) {
                    Some(to) => out.fixes.push(AssetPathFix {
                        entity: id,
                        component: component.clone(),
                        field: spec.name.to_owned(),
                        from: path.to_owned(),
                        to,
                    }),
                    None => out.left.push(AssetPathLeft {
                        entity: id,
                        component: component.clone(),
                        field: spec.name.to_owned(),
                        path: path.to_owned(),
                        reason: project_path::validate_rel(&path.replace('\\', "/"))
                            .err()
                            .map(|why| format!("with `/` it is still refused: {why}"))
                            .or_else(|| {
                                (!used).then(|| {
                                    format!(
                                        "a {space} map does not use this field; remove the \
                                         component instead"
                                    )
                                })
                            })
                            .unwrap_or_default(),
                    }),
                }
            }
        }
        let Some(prefab) = &rec.prefab else {
            continue;
        };
        let Ok(resolved) = rec.resolve_components_in(space, registry, prefabs) else {
            continue;
        };
        for (component, value) in &resolved {
            let Some(fields) = value.as_object() else {
                continue;
            };
            for (field, path) in fields {
                let Some(path) = path.as_str() else {
                    continue;
                };
                let own = rec
                    .components
                    .get(component)
                    .and_then(|c| c.get(field))
                    .is_some();
                if own || !path.contains('\\') || !is_asset_field(registry, component, field) {
                    continue;
                }
                let used = registry
                    .get(component)
                    .is_some_and(|d| d.effective_field(space, field).is_some());
                out.left.push(AssetPathLeft {
                    entity: id,
                    component: component.clone(),
                    field: field.clone(),
                    path: path.to_owned(),
                    reason: if used {
                        format!(
                            "it comes from prefab `{prefab}`; change it in the prefab, or give \
                             this entity its own value"
                        )
                    } else {
                        format!(
                            "it comes from prefab `{prefab}`, and a {space} map does not use this \
                             field; remove it from the prefab instead"
                        )
                    },
                });
            }
        }
    }
    out
}

/// The fix as an undoable command ([`crate::command_bus::SceneEdit::UseSlashInAssetPaths`]).
/// Applying plans the map as it stands and rewrites every fixable path at once; with nothing
/// to fix it refuses and changes nothing. Undo puts every path back.
#[derive(Debug, Default)]
pub struct UseSlashInAssetPathsCommand {
    applied: Vec<AssetPathFix>,
}

impl UseSlashInAssetPathsCommand {
    /// The paths the last apply rewrote.
    #[must_use]
    pub fn applied(&self) -> &[AssetPathFix] {
        &self.applied
    }

    fn write(doc: &mut SceneDocument, fixes: &[AssetPathFix], forward: bool) {
        for fix in fixes {
            let value = if forward { &fix.to } else { &fix.from };
            if let Some(slot) = doc
                .entities
                .get_mut(&fix.entity)
                .and_then(|rec| rec.components.get_mut(&fix.component))
                .and_then(Value::as_object_mut)
                .and_then(|c| c.get_mut(&fix.field))
            {
                *slot = Value::String(value.clone());
            }
        }
    }
}

impl EditorCommand for UseSlashInAssetPathsCommand {
    fn label(&self) -> &str {
        LABEL
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn apply(
        &mut self,
        doc: &mut SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        let plan = plan(doc, registry, prefabs);
        if plan.fixes.is_empty() {
            let reason = if plan.left.is_empty() {
                "No asset path in this map uses `\\`; there is nothing to change.".to_owned()
            } else {
                format!(
                    "None of this map's {} asset path(s) with `\\` can be fixed this way: {}. \
                     Deal with them by hand.",
                    plan.left.len(),
                    describe_left(&plan.left)
                )
            };
            return Err(SceneSdkError::NothingToChange(reason));
        }
        Self::write(doc, &plan.fixes, true);
        self.applied = plan.fixes;
        Ok(())
    }
    fn undo(
        &mut self,
        doc: &mut SceneDocument,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        Self::write(doc, &self.applied, false);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command_bus::{SceneEdit, SceneTransaction, TransactionError};
    use crate::{EntityRecord, PrefabDocument, UndoStack};
    use serde_json::json;
    use std::collections::BTreeMap;

    const EMITTER: &str = crate::audio_emitter::COMPONENT;

    fn entity(id: u64, prefab: Option<&str>, sound: Option<&str>) -> EntityRecord {
        let mut components = BTreeMap::new();
        if let Some(sound) = sound {
            components.insert(EMITTER.to_owned(), json!({"sound": sound}));
        }
        EntityRecord {
            id: SceneEntityId(id),
            prefab: prefab.map(str::to_owned),
            components,
            extra: BTreeMap::new(),
        }
    }

    /// A fixable path, one still refused with `/`, a clean one, and one inherited from a prefab.
    fn setup() -> (SceneDocument, ComponentRegistry, PrefabRegistry) {
        let mut doc = SceneDocument::new_template("paths", 16);
        doc.entities.clear();
        for rec in [
            entity(1, None, Some("sounds\\bells\\toll.ogg")),
            entity(2, None, Some("C:\\sounds\\toll.ogg")),
            entity(3, None, Some("sounds/rain.ogg")),
            entity(4, Some("bell"), None),
        ] {
            doc.entities.insert(rec.id, rec);
        }
        let mut prefabs = PrefabRegistry::new();
        let mut bell = PrefabDocument::new("bell", "Bell", "Props");
        bell.components
            .insert(EMITTER.to_owned(), json!({"sound": "sounds\\bell.ogg"}));
        prefabs.register(bell);
        (doc, ComponentRegistry::with_engine_defaults(), prefabs)
    }

    #[test]
    fn the_plan_fixes_own_paths_and_says_why_it_leaves_the_rest() {
        let (doc, registry, prefabs) = setup();
        let plan = plan(&doc, &registry, &prefabs);
        assert_eq!(
            plan.fixes,
            [AssetPathFix {
                entity: SceneEntityId(1),
                component: EMITTER.into(),
                field: "sound".into(),
                from: "sounds\\bells\\toll.ogg".into(),
                to: "sounds/bells/toll.ogg".into(),
            }]
        );
        let left: Vec<_> = plan
            .left
            .iter()
            .map(|l| (l.entity.0, l.path.as_str()))
            .collect();
        assert_eq!(left, [(2, "C:\\sounds\\toll.ogg"), (4, "sounds\\bell.ogg")]);
        assert!(plan.left[0].reason.contains("still refused"), "{plan:?}");
        assert!(plan.left[1].reason.contains("prefab `bell`"), "{plan:?}");
        assert_eq!(
            serde_json::to_value(&plan.fixes[0]).unwrap()["entity"],
            json!("1"),
            "entity IDs travel as decimal strings"
        );
    }

    #[test]
    fn the_shared_edit_dry_runs_applies_as_one_undo_step_and_undoes() {
        let (original, registry, prefabs) = setup();
        let mut doc = original.clone();
        let mut history = UndoStack::new();
        let edit: SceneEdit = serde_json::from_str(r#"{"op":"asset_paths.use_slash"}"#).unwrap();
        assert_eq!(
            serde_json::to_string(&edit).unwrap(),
            r#"{"op":"asset_paths.use_slash"}"#
        );
        assert!(
            serde_json::from_str::<SceneEdit>(r#"{"op":"asset_paths.use_slash","x":1}"#).is_err()
        );
        let edits = [edit];
        let transaction = SceneTransaction {
            expected_revision: 0,
            label: LABEL,
            edits: &edits,
        };
        let planned = transaction
            .run(&mut doc, &mut history, &registry, &prefabs, true)
            .unwrap();
        assert_eq!(
            planned[0].before,
            Some(json!(plan(&original, &registry, &prefabs)))
        );
        assert_eq!(doc, original, "a dry run changes nothing");
        transaction
            .run(&mut doc, &mut history, &registry, &prefabs, false)
            .unwrap();
        assert_eq!(history.history_labels(), [LABEL]);
        let sound = |doc: &SceneDocument, id| {
            doc.entities[&SceneEntityId(id)].components[EMITTER]["sound"].clone()
        };
        assert_eq!(sound(&doc, 1), json!("sounds/bells/toll.ogg"));
        assert_eq!(
            sound(&doc, 2),
            json!("C:\\sounds\\toll.ogg"),
            "left as it was"
        );
        let fixed = doc.clone();
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        assert_eq!(doc, original);
        history.redo(&mut doc, &registry, &prefabs).unwrap();
        assert_eq!(doc, fixed);

        // With nothing left to fix, the edit refuses and the map and history stay as they are.
        let again_tx = SceneTransaction {
            expected_revision: history.revision(),
            label: LABEL,
            edits: &edits,
        };
        let again = again_tx.run(&mut doc, &mut history, &registry, &prefabs, false);
        assert!(
            matches!(
                again,
                Err(TransactionError::InvalidEdit {
                    source: SceneSdkError::NothingToChange(ref why),
                    ..
                }) if why.contains("2 asset path(s)")
            ),
            "{:?}",
            again.err()
        );
        assert_eq!(doc, fixed);
        assert_eq!(history.history_labels(), [LABEL]);
    }

    #[test]
    fn validation_codes_only_the_paths_the_fix_changes() {
        let (doc, registry, prefabs) = setup();
        let problems = crate::validate_scene(&doc, &registry, &prefabs, &[]);
        let coded: Vec<_> = problems
            .iter()
            .filter(|p| p.code == Some(crate::preview::ASSET_PATH_BACKSLASH))
            .map(|p| (p.entity.map(|e| e.0), p.asset_ref.as_deref()))
            .collect();
        assert_eq!(coded, [(Some(1), Some("sounds\\bells\\toll.ogg"))]);
        for id in [2, 4] {
            assert!(
                problems
                    .iter()
                    .any(|p| p.entity == Some(SceneEntityId(id)) && p.code.is_none()),
                "entity {id} is still reported, without the fix's code: {problems:?}"
            );
        }
    }

    /// The code comes from the planner, so a fixable path is coded even when its component has
    /// another bad field first, or its entity names a missing prefab; and the fix then applies.
    #[test]
    fn every_path_the_fix_changes_is_coded_whatever_else_is_wrong() {
        let mut doc = SceneDocument::new_template("paths", 16);
        doc.entities.clear();
        let mut bad_bus = entity(5, None, None);
        bad_bus.components.insert(
            EMITTER.to_owned(),
            json!({"bus": "nowhere", "sound": "sounds\\a.ogg"}),
        );
        for rec in [bad_bus, entity(6, Some("gone"), Some("sounds\\b.ogg"))] {
            doc.entities.insert(rec.id, rec);
        }
        let registry = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let problems = crate::validate_scene(&doc, &registry, &prefabs, &[]);
        let coded: Vec<_> = problems
            .iter()
            .filter(|p| p.code == Some(crate::preview::ASSET_PATH_BACKSLASH))
            .map(|p| p.entity.map(|e| e.0))
            .collect();
        assert_eq!(coded, [Some(5), Some(6)], "{problems:?}");
        assert!(
            problems
                .iter()
                .any(|p| p.entity == Some(SceneEntityId(5)) && p.message.contains("bus")),
            "the other bad field is still reported: {problems:?}"
        );
        let fixed: Vec<_> = plan(&doc, &registry, &prefabs)
            .fixes
            .iter()
            .map(|f| f.entity.0)
            .collect();
        assert_eq!(fixed, [5, 6]);
    }
}
