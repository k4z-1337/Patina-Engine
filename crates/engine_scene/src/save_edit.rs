//! Serializable edits for an exported game-progress document. Project hosts use the same native
//! command stack as scene and prefab tools. Slot storage and game simulation remain independent.
use crate::{ComponentRegistry, EditorCommand, PrefabRegistry, SceneSdkError};
use engine_save::{SaveArchive, SaveError};
use serde::{Deserialize, Serialize};
use std::{any::Any, sync::Arc};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", deny_unknown_fields)]
pub enum ArchiveEdit {
    #[serde(rename = "save.label.set")]
    SetLabel { value: String },
    #[serde(rename = "save.import")]
    Import { bytes: Vec<u8> },
}
pub struct ArchiveTransaction {
    label: String,
    before: Arc<SaveArchive>,
    after: Arc<SaveArchive>,
}
impl ArchiveTransaction {
    /// The same prepared transaction supplies both preview and commit. Immutable snapshots share
    /// an allocation between adjacent history entries and leave the source untouched on failure.
    pub fn prepare(
        before: &Arc<SaveArchive>,
        label: String,
        edits: Vec<ArchiveEdit>,
    ) -> Result<Self, SaveError> {
        if label.trim().is_empty() || label.len() > 160 || edits.is_empty() || edits.len() > 32 {
            return Err(SaveError::Format(
                "expected a short label and 1..32 archive edits".into(),
            ));
        }
        let mut after = before.clone();
        for edit in edits {
            match edit {
                ArchiveEdit::SetLabel { value } => {
                    if value.len() > 256 {
                        return Err(SaveError::Format("slot label exceeds 256 bytes".into()));
                    }
                    Arc::make_mut(&mut after).header.label = value;
                }
                ArchiveEdit::Import { bytes } => {
                    let candidate = SaveArchive::decode(&bytes)?;
                    if candidate.header.game_id != before.header.game_id {
                        return Err(SaveError::WrongGame {
                            generation: None,
                            expected: before.header.game_id.clone(),
                            found: candidate.header.game_id,
                        });
                    }
                    if candidate.header.schema_version != before.header.schema_version {
                        return Err(SaveError::Format("use the game's migration registry to match the open schema before importing".into()));
                    }
                    after = Arc::new(candidate);
                }
            }
        }
        Ok(Self {
            label,
            before: before.clone(),
            after,
        })
    }
    pub fn planned(&self) -> &SaveArchive {
        &self.after
    }
}
impl EditorCommand<Arc<SaveArchive>> for ArchiveTransaction {
    fn label(&self) -> &str {
        &self.label
    }
    fn apply(
        &mut self,
        doc: &mut Arc<SaveArchive>,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        if !Arc::ptr_eq(doc, &self.before) {
            return Err(SceneSdkError::Io("archive was replaced".into()));
        }
        doc.clone_from(&self.after);
        Ok(())
    }
    fn undo(
        &mut self,
        doc: &mut Arc<SaveArchive>,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        if !Arc::ptr_eq(doc, &self.after) {
            return Err(SceneSdkError::Io("archive was replaced".into()));
        }
        doc.clone_from(&self.before);
        Ok(())
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
