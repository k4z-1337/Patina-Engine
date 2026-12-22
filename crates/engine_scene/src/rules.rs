//! The rules between a component's fields ([`crate::ComponentDescriptor::validate_resolved`]),
//! such as a camera whose near plane must lie before its far one, checked as an edit is made.
//!
//! A field's own check runs on each value an edit writes, as does the part of the component's
//! check that no other field can change, such as a light's opaque colour. A rule between fields
//! is judged on the whole component once the edit, or all of a batch, is applied, so one batch
//! may set both fields. Only a component the edit breaks refuses it: one broken before, as a
//! file changed outside Patina can hold, takes any other edit, so it can be repaired a field at a
//! time.
use std::collections::BTreeSet;

use crate::commands::EditorCommand;
use serde_json::Value;

use crate::document::{EntityRecord, PrefabRegistry, SceneDocument, SceneEntityId, Space};
use crate::registry::{ComponentDescriptor, ComponentRegistry, SceneSdkError};

/// A component of a document that breaks a rule between its fields.
#[derive(Debug)]
pub struct RuleFault {
    /// The entity that has it.
    pub entity: SceneEntityId,
    /// Its stable ID.
    pub component: String,
    /// The field refused, and why.
    pub error: SceneSdkError,
    /// Broken by a rule between fields, which refuses an edit. Otherwise one field is wrong on
    /// its own account, which only says the component was already broken.
    pub between: bool,
}

/// What is wrong with `component` of `entity` in `doc`, if anything: judged on its effective
/// value, its prefab's under its own. A component with no rule between fields has no fault.
pub(crate) fn fault(
    doc: &SceneDocument,
    entity: SceneEntityId,
    component: &str,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> Option<RuleFault> {
    let desc = registry.get(component)?;
    desc.validate_resolved?;
    let space = doc.space().ok()?;
    let resolved = doc
        .entity(entity)?
        .resolve_components_in(space, registry, prefabs)
        .ok()?;
    let (error, between) = broken(desc, space, resolved.get(component)?)?;
    Some(RuleFault {
        entity,
        component: component.to_owned(),
        error,
        between,
    })
}

/// [`fault`] for every component of `entity`.
pub(crate) fn faults_of(
    doc: &SceneDocument,
    entity: SceneEntityId,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> Vec<RuleFault> {
    let resolved = doc
        .entity(entity)
        .zip(doc.space().ok())
        .and_then(|(e, space)| e.resolve_components_in(space, registry, prefabs).ok());
    resolved
        .iter()
        .flat_map(|components| components.keys())
        .filter_map(|component| fault(doc, entity, component, registry, prefabs))
        .collect()
}

/// The first rule between fields a new entity `record` would break in a document in `space`.
pub(crate) fn new_fault(
    record: &EntityRecord,
    space: Space,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> Option<SceneSdkError> {
    let resolved = record
        .resolve_components_in(space, registry, prefabs)
        .ok()?;
    resolved.iter().find_map(|(component, value)| {
        let (error, between) = broken(registry.get(component)?, space, value)?;
        between.then_some(error)
    })
}

/// Why `value` is refused, and whether a rule between fields refuses it: each field is judged
/// on its own account first. A component with no such rule is not judged.
pub(crate) fn broken(
    desc: &ComponentDescriptor,
    space: Space,
    value: &Value,
) -> Option<(SceneSdkError, bool)> {
    desc.validate_resolved?;
    if let Err(own) = desc.validate_object_in(space, value) {
        return Some((own, false));
    }
    let between = desc.validate_resolved_object_in(space, value).err()?;
    Some((between, true))
}

/// A component of an entity that some check refuses, by its stable ID.
pub(crate) type BrokenComponent = (SceneEntityId, String);

/// The components `commands` change that are already broken in `doc`, before any is applied.
pub(crate) fn already_broken<'a, D: 'a>(
    commands: impl IntoIterator<Item = &'a dyn EditorCommand<D>>,
    doc: &D,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> Vec<BrokenComponent> {
    commands
        .into_iter()
        .flat_map(|command| command.rule_faults(doc, registry, prefabs))
        .map(|fault| (fault.entity, fault.component))
        .collect()
}

/// What `commands`, all applied, break in `after` that held in `before`: the first such fault,
/// with the position of the last command that touched its component.
pub(crate) fn introduced<D>(
    commands: &[&dyn EditorCommand<D>],
    before: &D,
    after: &D,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> Option<(usize, SceneSdkError)> {
    let faults = |doc: &D| -> Vec<(usize, RuleFault)> {
        let of = |(at, command): (usize, &&dyn EditorCommand<D>)| {
            let found = command.rule_faults(doc, registry, prefabs);
            found.into_iter().map(move |fault| (at, fault))
        };
        commands.iter().enumerate().flat_map(of).collect()
    };
    let mut broken = faults(after);
    broken.retain(|(_, fault)| fault.between);
    if broken.is_empty() {
        return None;
    }
    let known: BTreeSet<BrokenComponent> = faults(before)
        .into_iter()
        .map(|(_, fault)| (fault.entity, fault.component))
        .collect();
    let (_, first) = broken
        .iter()
        .find(|(_, f)| !known.contains(&(f.entity, f.component.clone())))?;
    let (entity, component) = (first.entity, first.component.clone());
    broken
        .into_iter()
        .rfind(|(_, f)| f.entity == entity && f.component == component)
        .map(|(at, fault)| (at, fault.error))
}

/// Refuses `command`, just applied to `doc`, and takes it back when it broke a rule that held
/// before it. Normally nothing is broken, and nothing is undone to look.
pub(crate) fn keep<D>(
    command: &mut dyn EditorCommand<D>,
    doc: &mut D,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> Result<(), SceneSdkError> {
    let mut broken = command.rule_faults(doc, registry, prefabs);
    broken.retain(|fault| fault.between);
    if broken.is_empty() {
        return Ok(());
    }
    command.undo(doc, registry, prefabs)?;
    let known = command.rule_faults(doc, registry, prefabs);
    match newly(broken, &known) {
        Some(error) => Err(error),
        None => command.apply(doc, registry, prefabs),
    }
}

/// The first of `broken` whose component is not in `known`.
pub(crate) fn newly(broken: Vec<RuleFault>, known: &[RuleFault]) -> Option<SceneSdkError> {
    broken
        .into_iter()
        .find(|f| {
            !known
                .iter()
                .any(|k| k.entity == f.entity && k.component == f.component)
        })
        .map(|f| f.error)
}
