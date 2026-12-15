//! The Inspector animator's unapplied state-machine edits, held in [`StudioState`].
//!
//! The animator edits the selected entity's `engine.animator` definition as a draft. Selecting
//! another entity parks an unapplied draft rather than dropping it, and selecting the entity
//! again brings it back. Save applies each draft through the undoable property command, one
//! undo step each; Discard drops them. Read them with [`StudioState::unsaved_drafts`].
use crate::StudioState;
use engine_core::animator::Definition;
use engine_scene::{SceneEntityId, drafts::UnsavedDraft};
use serde_json::Value;
use std::collections::BTreeMap;

/// One map's animator drafts: the selected entity's and the parked ones.
#[derive(Default)]
pub struct AnimatorDrafts {
    /// The entity being edited and the applied definition its draft was taken from.
    selection: Option<(SceneEntityId, Value)>,
    draft: Definition,
    /// Unapplied edits of entities no longer selected, restored when they are selected again.
    parked: BTreeMap<SceneEntityId, (Value, Definition)>,
}

impl AnimatorDrafts {
    /// Return true when the preview needs resetting. Hold the original applied
    /// value alongside each draft so an intervening edit cannot be lost on Save.
    pub fn select(&mut self, id: SceneEntityId, applied: &Value) -> Option<bool> {
        if let Some((old, base)) = &self.selection
            && *old == id
            && (base == applied || self.selected_unsaved().is_some())
        {
            return Some(false);
        }
        let def = serde_json::from_value(applied.clone()).ok()?;
        if self.selected_unsaved().is_some()
            && let Some((previous, base)) = self.selection.take()
        {
            self.parked
                .insert(previous, (base, std::mem::take(&mut self.draft)));
        }
        let (base, draft) = self
            .parked
            .remove(&id)
            .unwrap_or_else(|| (applied.clone(), def));
        self.draft = draft;
        self.selection = Some((id, base));
        Some(true)
    }

    pub(crate) fn changed_under_draft(&self, applied: &Value) -> bool {
        self.selection
            .as_ref()
            .is_some_and(|(_, base)| base != applied)
    }

    /// The selected entity's draft.
    #[must_use]
    pub fn draft(&self) -> &Definition {
        &self.draft
    }
    /// The selected entity's draft, to edit; edits stay unapplied until applied or saved.
    pub fn draft_mut(&mut self) -> &mut Definition {
        &mut self.draft
    }
    /// Forget `id`'s parked draft: its definition is being applied.
    pub fn forget(&mut self, id: SceneEntityId) {
        self.parked.remove(&id);
        if self
            .selection
            .as_ref()
            .is_some_and(|(selected, _)| *selected == id)
        {
            self.selection = None;
        }
    }
    /// The selected entity, if its draft has edits not yet applied.
    fn selected_unsaved(&self) -> Option<SceneEntityId> {
        self.selection
            .as_ref()
            .filter(|(_, applied)| serde_json::to_value(&self.draft).ok().as_ref() != Some(applied))
            .map(|(id, _)| *id)
    }
    pub(crate) fn is_dirty(&self) -> bool {
        !self.parked.is_empty() || self.selected_unsaved().is_some()
    }
    /// Entities whose animators have edits not yet applied, the selected one included.
    #[must_use]
    pub fn unsaved(&self) -> Vec<SceneEntityId> {
        let mut ids: Vec<_> = self.parked.keys().copied().collect();
        ids.extend(self.selected_unsaved());
        ids.sort_unstable();
        ids
    }
    /// Drop unapplied edits; the next draw reloads the applied definition.
    pub fn discard_unsaved(&mut self) {
        self.parked.clear();
        if self.selected_unsaved().is_some() {
            self.selection = None;
        }
    }
    /// What each unapplied animator draft holds, by entity.
    #[must_use]
    pub fn read_unsaved(&self, path: &str) -> Vec<UnsavedDraft> {
        let read = |entity: SceneEntityId, def: &Definition| UnsavedDraft::Animator {
            path: path.to_owned(),
            entity: entity.0,
            definition: serde_json::to_value(def).unwrap_or(Value::Null),
        };
        let mut out: Vec<_> = self.parked.iter().map(|(id, (_, d))| (*id, d)).collect();
        out.extend(self.selected_unsaved().map(|id| (id, &self.draft)));
        out.sort_unstable_by_key(|(id, _)| *id);
        out.into_iter().map(|(id, d)| read(id, d)).collect()
    }
}

/// Apply every unapplied animator draft through the undoable property command, one undo step
/// each, parked drafts first in entity order; stops at the first that fails.
pub(crate) fn save_unsaved(studio: &mut StudioState) -> Result<(), String> {
    while let Some((&id, (base, def))) = studio.animator_drafts.parked.first_key_value() {
        let (base, def) = (base.clone(), def.clone());
        apply_definition(studio, id, &base, &def)?;
        studio.animator_drafts.parked.remove(&id);
    }
    let Some((id, base)) = studio
        .animator_drafts
        .selection
        .clone()
        .filter(|_| studio.animator_drafts.selected_unsaved().is_some())
    else {
        return Ok(());
    };
    let def = studio.animator_drafts.draft.clone();
    let value = apply_definition(studio, id, &base, &def)?;
    studio.animator_drafts.selection = Some((id, value));
    Ok(())
}

/// Apply `def` to `id`'s animator through the undoable property command.
fn apply_definition(
    studio: &mut StudioState,
    id: SceneEntityId,
    base: &Value,
    def: &Definition,
) -> Result<Value, String> {
    def.validate()
        .map_err(|e| format!("animator on entity #{}: {e}", id.0))?;
    let value = serde_json::to_value(def).map_err(|e| e.to_string())?;
    let current = studio
        .doc
        .get_effective_property(
            id,
            "engine.animator",
            "definition",
            &studio.registry,
            &studio.prefabs,
        )
        .map_err(|err| err.to_string())?;
    if current.as_ref() == Some(&value) {
        return Ok(value);
    }
    if current.as_ref() != Some(base) {
        return Err(format!(
            "Animator on entity #{} changed while this draft was open. Review the change, then use Apply animator to replace it or discard the draft.",
            id.0
        ));
    }
    studio
        .set_entity_property(id, "engine.animator", "definition", value.clone(), None)
        .map_err(|e| format!("animator on entity #{}: {e}", id.0))?;
    Ok(value)
}
