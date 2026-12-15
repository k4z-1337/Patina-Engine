//! Sprite source drafts, shared by Patina Studio's sprite author and the MCP session.
//!
//! A [`SpriteDraft`] is a sprite source an editor has open: its [`SpriteDocument`] with applied
//! revisions, the import settings the editor shows (edits to them stay unapplied until
//! applied) and the last import preview. [`SpriteDrafts`] holds every open source per project
//! folder. Studio's state and an MCP session each own one; see [`engine_scene::drafts`].
#![forbid(unsafe_code)]

use super::{Edit, Preview, SpriteDocument, set_hitboxes};
use engine_scene::drafts::UnsavedDraft;
use serde_json::Value;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

/// A sprite source open in an editor.
pub struct SpriteDraft {
    doc: SpriteDocument,
    /// The settings last applied to (or loaded from) the document.
    synchronized: Value,
    /// The settings the current preview was made from.
    previewed: Value,
    definition: Value,
    preview: Option<Preview>,
    textures: u64,
    playback: u64,
}

impl SpriteDraft {
    /// Open `doc`, showing its current settings.
    #[must_use]
    pub fn new(doc: SpriteDocument) -> Self {
        let definition = doc.definition().unwrap_or(Value::Null);
        Self {
            doc,
            synchronized: definition.clone(),
            previewed: Value::Null,
            definition,
            preview: None,
            textures: 0,
            playback: 0,
        }
    }
    /// The document's applied state.
    #[must_use]
    pub fn document(&self) -> &SpriteDocument {
        &self.doc
    }
    /// The import settings the editor shows.
    #[must_use]
    pub fn definition(&self) -> &Value {
        &self.definition
    }
    /// The import settings to edit; edits stay unapplied until [`Self::apply`].
    pub fn definition_mut(&mut self) -> &mut Value {
        &mut self.definition
    }
    /// The import settings to edit, beside the preview they are edited against.
    pub fn definition_and_preview(&mut self) -> (&mut Value, Option<&Preview>) {
        (&mut self.definition, self.preview.as_ref())
    }
    /// The last import preview, if one was made.
    #[must_use]
    pub fn preview(&self) -> Option<&Preview> {
        self.preview.as_ref()
    }
    /// Changes whenever the preview's images change, so a viewer drops cached textures.
    #[must_use]
    pub fn textures_epoch(&self) -> u64 {
        self.textures
    }
    /// Changes whenever playback should restart from the first frame.
    #[must_use]
    pub fn playback_epoch(&self) -> u64 {
        self.playback
    }
    /// Whether an editor holds settings not yet applied.
    #[must_use]
    pub fn unapplied(&self) -> bool {
        self.definition != self.synchronized
    }
    /// Unapplied settings or applied revisions not yet saved.
    #[must_use]
    pub fn unsaved(&self) -> bool {
        self.definition != self.synchronized || self.doc.dirty()
    }
    fn new_preview(&mut self, preview: Option<Preview>, restart: bool) {
        self.preview = preview;
        self.textures = self.textures.wrapping_add(1);
        if restart {
            self.playback = self.playback.wrapping_add(1);
        }
    }
    /// Commit a hitbox edit: straight to the document when the settings are applied, else
    /// into the unapplied settings, previewed.
    pub fn commit_hitbox_edit(&mut self, edit: Edit) -> Result<(), String> {
        if self.definition == self.synchronized {
            let expected = (self.previewed == self.definition)
                .then(|| self.preview.as_ref().map(Preview::source_digest))
                .flatten();
            let result = self
                .doc
                .edit(self.doc.revision(), edit, false, expected.as_deref())?;
            let definition = self.doc.definition().unwrap_or(Value::Null);
            self.definition = definition.clone();
            self.synchronized = definition.clone();
            self.previewed = definition;
            self.new_preview(Some(result), false);
            Ok(())
        } else if let Edit::SetHitboxes {
            scope,
            key,
            rectangles,
        } = edit
        {
            set_hitboxes(&mut self.definition, scope, key, rectangles)?;
            self.apply(true)
        } else {
            Ok(())
        }
    }
    /// Preview the settings (`dry_run`) or apply them as one undoable revision.
    pub fn apply(&mut self, dry_run: bool) -> Result<(), String> {
        let expected = (!dry_run && self.previewed == self.definition)
            .then(|| self.preview.as_ref().map(Preview::source_digest))
            .flatten();
        let result = self.doc.edit(
            self.doc.revision(),
            Edit::Replace {
                definition: self.definition.clone(),
            },
            dry_run,
            expected.as_deref(),
        )?;
        self.previewed = self.definition.clone();
        if !dry_run {
            self.synchronized = self.definition.clone();
        }
        self.new_preview(Some(result), true);
        Ok(())
    }
    /// Apply unapplied settings if there are any, then write the document.
    pub fn save(&mut self) -> Result<(), String> {
        if self.definition != self.synchronized || self.doc.revision() == 0 {
            self.apply(false)?;
        }
        self.doc.save(self.doc.revision())
    }
    /// Show the document's applied settings again with a fresh preview.
    pub fn reload(&mut self) -> Result<(), String> {
        self.definition = self.doc.definition().unwrap_or(Value::Null);
        self.synchronized = self.definition.clone();
        self.previewed = self.definition.clone();
        self.new_preview(None, true);
        if self.definition != Value::Null {
            self.preview = Some(self.doc.preview()?);
        }
        Ok(())
    }
    // Both reload and follow_document replace the editor's pending settings.
    // Check before advancing history, including for preview-only hitbox edits.
    fn move_history(&mut self, revision: u64, redo: bool) -> Result<(), String> {
        if self.unapplied() {
            return Err(format!(
                "{} has unapplied changes. Choose Apply settings before Undo or Redo.",
                self.doc.source()
            ));
        }
        self.doc.undo_redo(revision, redo)
    }
    /// Undo or redo one applied revision, then reload.
    pub fn undo_redo(&mut self, redo: bool) -> Result<(), String> {
        self.move_history(self.doc.revision(), redo)?;
        self.reload()
    }
    /// Apply `edit` to the document at `revision` (`dry_run` plans it) and return its preview.
    /// An applied edit replaces unapplied settings; the preview is returned, not kept.
    pub fn edit_at(
        &mut self,
        revision: u64,
        edit: Edit,
        dry_run: bool,
        expected_source_digest: Option<&str>,
    ) -> Result<Preview, String> {
        let preview = self
            .doc
            .edit(revision, edit, dry_run, expected_source_digest)?;
        if !dry_run {
            self.follow_document();
        }
        Ok(preview)
    }
    /// Undo or redo at `revision` if there are no unapplied settings.
    pub fn undo_redo_at(&mut self, revision: u64, redo: bool) -> Result<(), String> {
        self.move_history(revision, redo)?;
        self.follow_document();
        Ok(())
    }
    /// Write the document's applied settings at `revision`, leaving unapplied settings as
    /// they are.
    pub fn persist(&mut self, revision: u64) -> Result<(), String> {
        self.doc.save(revision)
    }
    fn follow_document(&mut self) {
        self.definition = self.doc.definition().unwrap_or(Value::Null);
        self.synchronized = self.definition.clone();
        self.previewed = Value::Null;
        self.new_preview(None, true);
    }
    /// Tiles of a frame of the document's applied source.
    pub fn tilemap(
        &self,
        frame: u32,
        include_hidden: bool,
        offset: u32,
        limit: u32,
    ) -> Result<Value, String> {
        self.doc.tilemap(frame, include_hidden, offset, limit)
    }
    fn read(&self) -> UnsavedDraft {
        UnsavedDraft::Sprite {
            source: self.doc.source().to_owned(),
            settings: self.definition.clone(),
            unapplied: self.definition != self.synchronized,
            revision: self.doc.revision(),
        }
    }
}

/// Every sprite source an editor has open, keyed by project folder and source path, so
/// switching between sources or projects keeps each one's draft.
#[derive(Default)]
pub struct SpriteDrafts {
    docs: BTreeMap<(PathBuf, String), SpriteDraft>,
}

impl SpriteDrafts {
    /// The draft for `doc`'s source under `root`, adding `doc` if the source is not open yet.
    pub fn insert(&mut self, root: &Path, doc: SpriteDocument) -> &mut SpriteDraft {
        let key = (root.to_owned(), doc.source().to_owned());
        self.docs
            .entry(key)
            .or_insert_with(|| SpriteDraft::new(doc))
    }
    /// The draft for `source` under `root`, opening it from disk the first time.
    pub fn open(&mut self, root: &Path, source: &str) -> Result<&mut SpriteDraft, String> {
        let key = (root.to_owned(), source.to_owned());
        if !self.docs.contains_key(&key) {
            let doc = SpriteDocument::open(root, source)?;
            self.docs.insert(key.clone(), SpriteDraft::new(doc));
        }
        Ok(self.docs.get_mut(&key).expect("opened sprite draft"))
    }
    /// Whether `source` under `root` is open.
    #[must_use]
    pub fn contains(&self, root: &Path, source: &str) -> bool {
        self.docs
            .contains_key(&(root.to_owned(), source.to_owned()))
    }
    /// The draft for `source` under `root`, if it is open.
    pub fn get_mut(&mut self, root: &Path, source: &str) -> Option<&mut SpriteDraft> {
        self.docs.get_mut(&(root.to_owned(), source.to_owned()))
    }
    /// Remove a draft to work on it alongside other state; put it back with [`Self::restore`].
    pub fn take(&mut self, root: &Path, source: &str) -> Option<SpriteDraft> {
        self.docs.remove(&(root.to_owned(), source.to_owned()))
    }
    /// Put back a draft removed with [`Self::take`].
    pub fn restore(&mut self, root: &Path, draft: SpriteDraft) {
        self.docs
            .insert((root.to_owned(), draft.doc.source().to_owned()), draft);
    }
    /// Sources with unsaved edits.
    #[must_use]
    pub fn unsaved(&self) -> Vec<String> {
        self.docs
            .iter()
            .filter(|(_, d)| d.unsaved())
            .map(|((_, source), _)| source.clone())
            .collect()
    }
    /// Save every source with unsaved edits; stops at the first that fails.
    pub fn save_unsaved(&mut self) -> Result<(), String> {
        for ((_, source), draft) in &mut self.docs {
            if draft.unsaved() {
                draft.save().map_err(|e| format!("{source}: {e}"))?;
            }
        }
        Ok(())
    }
    /// Drop unsaved edits; the files on disk are unchanged and reopen as saved.
    pub fn discard_unsaved(&mut self) {
        self.docs.retain(|_, d| !d.unsaved());
    }
    /// What each unsaved sprite draft holds.
    #[must_use]
    pub fn read_unsaved(&self) -> Vec<UnsavedDraft> {
        self.docs
            .values()
            .filter(|d| d.unsaved())
            .map(SpriteDraft::read)
            .collect()
    }
}
