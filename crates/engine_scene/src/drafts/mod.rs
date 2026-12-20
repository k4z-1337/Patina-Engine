//! Unsaved editor drafts, shared by Patina Studio and the MCP session.
//!
//! A draft store holds every file of one kind an editor has open: its document with applied
//! revisions and the editor's edits not yet applied. Studio's state and an MCP session each
//! own the same stores (`MaterialDrafts` here, with `material-authoring`,
//! `engine_sprite::project::SpriteDrafts` for sprite sources, `engine_script::drafts::ScriptDrafts`
//! for scripts, [`PrefabDrafts`] with `project-files` for prefabs) and create, edit, save, discard
//! and read drafts through the same methods. [`UnsavedDraft`] is the read: what each unsaved
//! draft is and the content the editor shows for it. Drafts are in-memory state of the process
//! that holds them; one process cannot read another's.
#![forbid(unsafe_code)]

use crate::SceneDocument;
use serde::{Serialize, Serializer};
use serde_json::Value;

/// Entities in `doc` whose own `patina.behavior.asset` is `old`: what a rename re-points
/// and what starter companion-script selection inspects.
pub fn script_reference_targets(doc: &SceneDocument, old: &str) -> Vec<u64> {
    doc.entities
        .iter()
        .filter(|(_, rec)| {
            rec.components
                .get("patina.behavior")
                .and_then(|v| v.get("asset"))
                .and_then(Value::as_str)
                .is_some_and(|s| s.replace('\\', "/") == old)
        })
        .map(|(eid, _)| eid.0)
        .collect()
}

#[cfg(all(not(target_family = "wasm"), feature = "material-authoring"))]
mod material;
#[cfg(all(not(target_family = "wasm"), feature = "material-authoring"))]
pub use material::{MaterialDraft, MaterialDrafts, POST_TEMPLATE};
#[cfg(feature = "project-files")]
pub mod prefab;
#[cfg(feature = "project-files")]
pub use prefab::{PrefabDraft, PrefabDraftError, PrefabDrafts, PrefabOp};

/// What Studio last found or left in a script's file, so a save does not write over a script
/// another program or an agent changed there since. In memory only: never saved, sent or hashed
/// into simulation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ScriptOnDisk {
    /// Never looked at (a sample or starter draft made without reading the file): its saves are
    /// not checked.
    #[default]
    Unknown,
    /// No file was there when Studio made the draft (native only: browser Studio has no
    /// project files to look at).
    #[cfg(not(target_family = "wasm"))]
    Absent,
    /// The file held text of this many bytes with this SHA-256.
    Text {
        /// Length in bytes, fixed-width.
        len: u64,
        /// SHA-256 of the bytes, hex.
        sha256: String,
    },
}

impl ScriptOnDisk {
    /// Record the exact bytes of the script that was read or saved.
    pub fn text(text: &str) -> Self {
        Self::Text {
            // A `usize` length always fits `u64` on the targets Patina builds for.
            len: u64::try_from(text.len()).unwrap_or(u64::MAX),
            sha256: engine_core::digest::sha256_hex(text.as_bytes()),
        }
    }
}

/// A held script in the session's file undo stack. Leave the compiler and its
/// derived caches in engine_script, which depends on this crate.
#[derive(Debug, Clone)]
pub struct TrashedScript {
    /// Current text, including unsaved edits.
    pub source: String,
    /// Text to return to on Discard.
    pub saved_source: String,
    /// Last saved revision, absent for a new file.
    pub saved_rev: Option<u64>,
    /// Earlier versions of the draft.
    pub undo: Vec<String>,
    /// Later versions of the draft after an undo.
    pub redo: Vec<String>,
    /// File contents expected at the next save.
    pub on_disk: ScriptOnDisk,
}

/// Transfer a script between the editor and the shared file undo stack.
pub trait ScriptTrash {
    /// Called only after the move to Trash succeeded.
    fn take_for_trash(&mut self, rel: &str) -> Option<Box<TrashedScript>>;
    /// Called only after the file is back and the path is free of other drafts.
    fn restore_trashed(&mut self, rel: &str, draft: TrashedScript);
}

/// One unsaved draft, as Studio's unsaved-changes prompt counts it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum UnsavedDraft {
    /// A material file with edits not yet written.
    Material {
        /// Project-relative path of the material file.
        path: String,
        /// The definition text in the editor, applied or not.
        text: String,
        /// Whether `text` has edits not yet applied to the document.
        unapplied: bool,
        /// The document's revision: how many applied edits it has, saved or not. Sent as a
        /// decimal string, like every revision over MCP.
        #[serde(serialize_with = "decimal")]
        revision: u64,
    },
    /// An entity's animator state machine with edits not yet applied to the scene.
    Animator {
        /// The owning map's tab path. Entity IDs are local to that map.
        path: String,
        /// The entity's stable scene ID.
        #[serde(serialize_with = "decimal")]
        entity: u64,
        /// The state machine in the editor, as its `engine.animator` definition.
        definition: Value,
    },
    /// A sprite source whose import settings have edits not yet written.
    Sprite {
        /// Project-relative path of the sprite source.
        source: String,
        /// The import settings in the editor, applied or not.
        settings: Value,
        /// Whether `settings` has edits not yet applied to the document.
        unapplied: bool,
        /// The document's revision, as for materials.
        #[serde(serialize_with = "decimal")]
        revision: u64,
    },
    /// Unsaved sound loop endpoints in sample frames, end exclusive.
    SoundLoop {
        path: String,
        #[serde(rename = "loop")]
        range: [u64; 2],
        #[serde(serialize_with = "decimal")]
        revision: u64,
    },
    /// A prefab with edits not yet written.
    Prefab {
        /// Project-relative path of the prefab file.
        path: String,
        /// The prefab in the editor, as its file would hold it.
        definition: Value,
        /// The draft's revision, as `prefab_read` and `prefab_edit` give it.
        #[serde(serialize_with = "decimal")]
        revision: u64,
    },
    /// A script with edits not yet written, or a new script never saved.
    Script {
        /// Project-relative path of the script.
        path: String,
        /// The script's text in the editor.
        text: String,
        /// Whether the script has no file yet: it was made in the editor and never saved.
        new_file: bool,
        /// The draft's revision, as `script_read` and `script_edit` give it.
        #[serde(serialize_with = "decimal")]
        revision: u64,
    },
}

fn decimal<S: Serializer>(value: &u64, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_str(value)
}
