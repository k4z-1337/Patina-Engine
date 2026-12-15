//! Material drafts: see [`super`].
use super::UnsavedDraft;
use crate::material::project::{MaterialEdit, ProjectMaterial};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

/// The definition a new or empty material draft starts from.
pub const POST_TEMPLATE: &str = "{\n  \"id\": \"effect\",\n  \"shader\": \"effect.wgsl\",\n  \"stage\": \"post_fog\",\n  \"blend\": \"replace\",\n  \"vertex_hook\": false,\n  \"uniforms\": []\n}";

/// A material file open in an editor: its document and the editor's text for it.
pub struct MaterialDraft {
    doc: ProjectMaterial,
    text: String,
    edited: bool,
    source: Result<Option<String>, String>,
}

impl MaterialDraft {
    /// Open `relative` under `root`, showing its current definition.
    pub fn open(root: &Path, relative: &str) -> Result<Self, String> {
        let mut draft = Self {
            doc: ProjectMaterial::open(root, relative)?,
            text: String::new(),
            edited: false,
            source: Ok(None),
        };
        draft.reset();
        Ok(draft)
    }
    /// The document's applied state.
    #[must_use]
    pub fn document(&self) -> &ProjectMaterial {
        &self.doc
    }
    /// The applied definition's shader source, as of the last reset or save.
    pub fn source(&self) -> &Result<Option<String>, String> {
        &self.source
    }
    /// The definition text the editor shows.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }
    /// Whether the text has edits not yet applied.
    #[must_use]
    pub fn edited(&self) -> bool {
        self.edited
    }
    /// Unapplied text or applied revisions not yet saved.
    #[must_use]
    pub fn unsaved(&self) -> bool {
        self.edited || self.doc.dirty()
    }
    /// Replace the editor's text, as typing in it does.
    pub fn set_text(&mut self, text: String) {
        if self.text != text {
            self.text = text;
            self.edited = true;
        }
    }
    /// Show the document's applied definition again, dropping unapplied text.
    pub fn reset(&mut self) {
        self.text = self
            .doc
            .definition()
            .and_then(|d| serde_json::to_string_pretty(d).ok())
            .unwrap_or_else(|| POST_TEMPLATE.into());
        self.source = self.doc.source();
        self.edited = false;
    }
    /// Replace the text with a template; it is unapplied until applied.
    pub fn load_template(&mut self, template: &str) {
        self.text = template.to_owned();
        self.edited = true;
    }
    /// Apply unapplied text if there is any, then write the document.
    pub fn save(&mut self) -> Result<(), String> {
        if self.edited || (self.doc.definition().is_none() && self.doc.revision() == 0) {
            self.apply(false)?;
        }
        self.doc.save(self.doc.revision())
    }
    /// Validate the text as a definition (`preview`) or apply it as one undoable revision.
    pub fn apply(&mut self, preview: bool) -> Result<(), String> {
        let definition = serde_json::from_str(&self.text).map_err(|e| e.to_string())?;
        self.doc.edit(
            self.doc.revision(),
            MaterialEdit::Replace { definition },
            preview,
        )?;
        if !preview {
            self.reset();
        }
        Ok(())
    }
    /// Undo or redo one applied revision.
    pub fn history(&mut self, redo: bool) -> Result<(), String> {
        self.history_at(self.doc.revision(), redo)
    }
    /// Apply `edit` to the document at `revision` (`dry_run` plans it without applying) and
    /// return the planned or applied change. An applied edit replaces unapplied text.
    pub fn edit_at(
        &mut self,
        revision: u64,
        edit: MaterialEdit,
        dry_run: bool,
    ) -> Result<Value, String> {
        let changes = self.doc.edit(revision, edit, dry_run)?;
        if !dry_run {
            self.reset();
        }
        Ok(changes)
    }
    /// Undo or redo at `revision` only when resetting the editor keeps all edits.
    pub fn history_at(&mut self, revision: u64, redo: bool) -> Result<(), String> {
        if self.edited() {
            return Err(format!(
                "{} has unapplied text. Finish the definition and choose Apply before Undo or Redo.",
                self.doc.relative()
            ));
        }
        self.doc.history(revision, redo)?;
        self.reset();
        Ok(())
    }
    /// Write the document's applied definition at `revision`, leaving unapplied text as it is.
    pub fn persist(&mut self, revision: u64) -> Result<(), String> {
        self.doc.save(revision)?;
        self.source = self.doc.source();
        Ok(())
    }
    fn read(&self) -> UnsavedDraft {
        UnsavedDraft::Material {
            path: self.doc.relative().to_owned(),
            text: self.text.clone(),
            unapplied: self.edited,
            revision: self.doc.revision(),
        }
    }
}

/// Every material file an editor has open, keyed by project folder and project-relative path,
/// so switching between files or projects keeps each file's draft.
#[derive(Default)]
pub struct MaterialDrafts {
    documents: BTreeMap<(PathBuf, String), MaterialDraft>,
}

impl MaterialDrafts {
    /// The draft for `relative` under `root`, opening it from disk the first time.
    pub fn open(&mut self, root: &Path, relative: &str) -> Result<&mut MaterialDraft, String> {
        let key = (root.to_path_buf(), relative.to_owned());
        if !self.documents.contains_key(&key) {
            let draft = MaterialDraft::open(root, relative)?;
            self.documents.insert(key.clone(), draft);
        }
        Ok(self.documents.get_mut(&key).expect("opened material draft"))
    }
    /// The draft for `relative` under `root`, if it is open.
    pub fn get_mut(&mut self, root: &Path, relative: &str) -> Option<&mut MaterialDraft> {
        self.documents
            .get_mut(&(root.to_path_buf(), relative.to_owned()))
    }
    /// Project-relative paths of material files with unsaved edits.
    #[must_use]
    pub fn unsaved(&self) -> Vec<String> {
        self.documents
            .iter()
            .filter(|(_, d)| d.unsaved())
            .map(|((_, rel), _)| rel.clone())
            .collect()
    }
    /// Save every material with unsaved edits; stops at the first that fails.
    pub fn save_unsaved(&mut self) -> Result<(), String> {
        for ((_, rel), draft) in &mut self.documents {
            if draft.unsaved() {
                draft.save().map_err(|e| format!("{rel}: {e}"))?;
            }
        }
        Ok(())
    }
    /// Close every draft of the project at `root` that holds no unsaved edits, so each reopens
    /// from its file. Hosts call this after rewriting the project's files themselves (a project
    /// upgrade or its restore); a draft opened earlier would otherwise keep the old text.
    pub fn close_saved(&mut self, root: &Path) {
        let canonical = root.canonicalize().ok();
        self.documents.retain(|(r, _), d| {
            let same = r == root
                || canonical
                    .as_ref()
                    .is_some_and(|c| r.canonicalize().ok().as_ref() == Some(c));
            !same || d.unsaved()
        });
    }
    /// Drop unsaved edits; the files on disk are unchanged and reopen as saved.
    pub fn discard_unsaved(&mut self) {
        self.documents.retain(|_, d| !d.unsaved());
    }
    /// What each unsaved material draft holds.
    #[must_use]
    pub fn read_unsaved(&self) -> Vec<UnsavedDraft> {
        self.documents
            .values()
            .filter(|d| d.unsaved())
            .map(MaterialDraft::read)
            .collect()
    }
}
