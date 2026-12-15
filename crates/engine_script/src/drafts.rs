//! Script drafts shared by Studio's Script view and MCP: one `.pscript` document's text, undo
//! and redo, what was last read or written in its file, and its crash-recovery copy, plus the
//! store of a project's held drafts. Studio and an agent edit, save and recover a script through
//! this one code path. In memory only: revisions and copy IDs are never saved, sent or hashed
//! into simulation. Games never enable the `drafts` feature.

use std::collections::BTreeMap;
#[cfg(not(target_family = "wasm"))]
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(not(target_family = "wasm"))]
use engine_scene::document::ScriptRecovery;

use crate::{
    BehaviorRegistry, CompileResult, DiagnosticSeverity, EventCardGroup, QuickFix,
    ScriptDiagnostic, Span, append_say_card_to_handler, apply_card_bool_toggle,
    apply_card_say_edit, build_cards_from_ast, compile_package, compile_pscript,
};

/// Removes `file`'s crash-recovery copy. Missing is the usual case.
#[cfg(not(target_family = "wasm"))]
fn remove_recovery(file: &Path) {
    let _ = std::fs::remove_file(engine_scene::document::autosave_path_for(file));
}

/// Hands out [`ScriptDocument::copy_id`]s, one per document created or loaded in this session
/// and one per Discard.
/// In memory only: never saved, sent, hashed or simulated. Wrapping after 2^64 documents would
/// only reuse an id, which is compared for equality alone.
static NEXT_COPY_ID: AtomicU64 = AtomicU64::new(1);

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
    fn text(text: &str) -> Self {
        Self::Text {
            // A `usize` length always fits `u64` on the targets Patina builds for.
            len: u64::try_from(text.len()).unwrap_or(u64::MAX),
            sha256: engine_core::digest::sha256_hex(text.as_bytes()),
        }
    }
}

/// Authoring buffer, revision counters, undo history, and live AST/Cards/IR cache for one `.pscript` asset.
#[derive(Debug, Clone)]
pub struct ScriptDocument {
    /// Project-relative path (`"behaviors/guide.pscript"`).
    pub asset_path: String,
    /// Current live `.pscript` text shared by both `Cards` and `Text` views.
    pub source: String,
    /// Last saved `.pscript` text on disk (`Save` writes incomplete/broken drafts too!).
    pub saved_source: String,
    /// Monotonic draft revision counter (`1..`).
    pub draft_rev: u64,
    /// `draft_rev` that matches `saved_source` (`None` when unsaved new file).
    pub saved_rev: Option<u64>,
    /// Undo snapshots of `source`.
    undo_stack: Vec<String>,
    /// Redo snapshots of `source`.
    redo_stack: Vec<String>,
    /// Latest parse + static typecheck output.
    pub compile: CompileResult,
    /// Latest projected `EventCardGroup`s (`cards_stale = true` if current draft failed to parse).
    pub cards: Vec<EventCardGroup>,
    /// True when `source` has parse errors so `cards` reflects the last parsable AST snapshot.
    pub cards_stale: bool,
    /// Which copy of the script this is, unique among the documents created or loaded in this
    /// session (a clone keeps it; a Discard starts a new one). In memory only.
    copy_id: u64,
    /// What Studio last read or wrote in this script's file. A rename or move carries it with
    /// the document, as the file goes with it.
    on_disk: ScriptOnDisk,
}

impl ScriptDocument {
    /// Creates a new `ScriptDocument` compiled against `registry`.
    pub fn new(
        asset_path: impl Into<String>,
        initial_source: impl Into<String>,
        mark_clean: bool,
        registry: &BehaviorRegistry,
    ) -> Self {
        let path = asset_path.into();
        let src = initial_source.into();
        let compile = compile_pscript(&path, &src, registry);
        let (cards, cards_stale) = match &compile.ast {
            Some(ast) => (build_cards_from_ast(ast, &src), false),
            None => (Vec::new(), true),
        };
        Self {
            asset_path: path,
            saved_source: if mark_clean {
                src.clone()
            } else {
                String::new()
            },
            source: src,
            draft_rev: 1,
            saved_rev: if mark_clean { Some(1) } else { None },
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            compile,
            cards,
            cards_stale,
            copy_id: NEXT_COPY_ID.fetch_add(1, Ordering::Relaxed),
            on_disk: ScriptOnDisk::Unknown,
        }
    }

    /// Records `text` as what this script's file holds: Studio just read it there or wrote it.
    pub fn found_on_disk(&mut self, text: &str) {
        self.on_disk = ScriptOnDisk::text(text);
    }

    /// For a draft Studio made without reading its file (a starter template, Files' editable
    /// copy): records what is at its path under `root` now, so a script another host makes or
    /// changes there before this draft is saved is not written over. A draft whose file Studio
    /// already read or wrote keeps that record.
    #[cfg(not(target_family = "wasm"))]
    pub fn expect_file_under(&mut self, root: &Path) {
        if self.on_disk != ScriptOnDisk::Unknown {
            return;
        }
        let Ok(path) = engine_scene::project_path::confined_join(root, &self.asset_path) else {
            return;
        };
        match std::fs::read(&path) {
            Ok(bytes) => {
                self.on_disk = ScriptOnDisk::Text {
                    len: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
                    sha256: engine_core::digest::sha256_hex(&bytes),
                };
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                self.on_disk = ScriptOnDisk::Absent;
            }
            Err(_) => {}
        }
    }

    /// Whether the file at `path` (this script's own) holds something other than what Studio
    /// last read or wrote there: another program or an agent saved it, or made it where there
    /// was none. A file that is gone is not a change here (saving puts it back). Only the length
    /// is read when it differs, so a large file is never held to compare it.
    ///
    /// # Errors
    /// The file is there but cannot be read to compare it.
    #[cfg(not(target_family = "wasm"))]
    pub fn changed_on_disk(&self, path: &Path) -> Result<bool, String> {
        let cannot_check = |err: std::io::Error| {
            format!(
                "Not saving script `{}`: nothing was written: the script could not be read to \
                 check it is unchanged: {err}",
                self.asset_path
            )
        };
        let (len, sha256) = match &self.on_disk {
            ScriptOnDisk::Unknown => return Ok(false),
            ScriptOnDisk::Absent => {
                return match std::fs::symlink_metadata(path) {
                    Ok(_) => Ok(true),
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
                    Err(err) => Err(cannot_check(err)),
                };
            }
            ScriptOnDisk::Text { len, sha256 } => (*len, sha256),
        };
        match std::fs::metadata(path) {
            Ok(meta) if meta.len() != len => return Ok(true),
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(err) => return Err(cannot_check(err)),
        }
        match std::fs::read(path) {
            Ok(bytes) => Ok(engine_core::digest::sha256_hex(&bytes) != *sha256),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(err) => Err(cannot_check(err)),
        }
    }

    /// Writes this draft's crash-recovery copy beside its file at `path`.
    #[cfg(not(target_family = "wasm"))]
    fn write_recovery(&self, path: &Path) -> Result<(), String> {
        let body = ScriptRecovery {
            asset: self.asset_path.clone(),
            source: self.source.clone(),
        };
        serde_json::to_vec(&body)
            .map_err(|e| e.to_string())
            .and_then(|bytes| {
                engine_scene::document::write_replacement(
                    &engine_scene::document::autosave_path_for(path),
                    |f| std::io::Write::write_all(f, &bytes),
                )
                .map_err(|e| e.to_string())
            })
    }

    /// Which copy of the script this is: a script text box starts afresh when the copy it shows
    /// changes (another script, a script of another project or loaded again, or this one after
    /// a Discard), so its undo never brings back another copy's text or discarded text. Edits,
    /// saving and a rename keep the copy.
    pub fn copy_id(&self) -> u64 {
        self.copy_id
    }

    /// What was last read or written in this script's file.
    pub fn on_disk(&self) -> &ScriptOnDisk {
        &self.on_disk
    }

    /// True when the current draft differs from the last saved version.
    pub fn is_dirty(&self) -> bool {
        self.saved_rev != Some(self.draft_rev) && self.source != self.saved_source
    }

    /// Number of undo steps available on this `.pscript` buffer.
    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    /// Number of redo steps available on this `.pscript` buffer.
    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    /// Count of blocking `Error` diagnostics in the current draft.
    pub fn error_count(&self) -> usize {
        self.compile
            .diagnostics
            .iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
            .count()
    }

    /// First blocking `Error` diagnostic, if any.
    pub fn first_error(&self) -> Option<&ScriptDiagnostic> {
        self.compile
            .diagnostics
            .iter()
            .find(|d| d.severity == DiagnosticSeverity::Error)
    }

    /// Replaces `self.source` as one undoable edit and re-runs parse/compile/card projection.
    pub fn set_source(&mut self, new_source: String, registry: &BehaviorRegistry) {
        if new_source == self.source {
            return;
        }
        self.undo_stack.push(self.source.clone());
        self.redo_stack.clear();
        self.source = new_source;
        self.draft_rev += 1;
        self.recompile(registry);
    }

    /// Re-runs `compile_pscript` and updates `cards` / `cards_stale`.
    pub fn recompile(&mut self, registry: &BehaviorRegistry) {
        self.compile = compile_pscript(&self.asset_path, &self.source, registry);
        if let Some(ast) = &self.compile.ast {
            self.cards = build_cards_from_ast(ast, &self.source);
            self.cards_stale = !self.compile.diagnostics.is_empty()
                && self.compile.diagnostics.iter().any(|d| d.code == "PS0001");
        } else {
            self.cards_stale = true;
        }
    }

    /// Losslessly edits a `Say` card's string literal while preserving comments & formatting.
    pub fn edit_card_say(
        &mut self,
        literal_span: Span,
        new_unquoted_text: &str,
        registry: &BehaviorRegistry,
    ) {
        let updated = apply_card_say_edit(&self.source, literal_span, new_unquoted_text);
        self.set_source(updated, registry);
    }

    /// Losslessly toggles a boolean `set <state> = true|false` card literal.
    pub fn toggle_card_bool(
        &mut self,
        value_span: Span,
        new_val: bool,
        registry: &BehaviorRegistry,
    ) {
        let updated = apply_card_bool_toggle(&self.source, value_span, new_val);
        self.set_source(updated, registry);
    }

    /// Appends a new `say "..." to player` line at the end of a handler block.
    pub fn append_card_say(
        &mut self,
        handler_span: Span,
        line_text: &str,
        registry: &BehaviorRegistry,
    ) {
        let updated = append_say_card_to_handler(&self.source, handler_span, line_text);
        self.set_source(updated, registry);
    }

    /// Applies a `QuickFix` span replacement as one undoable edit.
    pub fn apply_quick_fix(&mut self, fix: &QuickFix, registry: &BehaviorRegistry) {
        let range = fix.replace_span.range();
        if range.end <= self.source.len()
            && range.start <= range.end
            && self.source.is_char_boundary(range.start)
            && self.source.is_char_boundary(range.end)
        {
            let mut next = self.source.clone();
            next.replace_range(fix.replace_span.range(), &fix.replacement);
            self.set_source(next, registry);
        }
    }

    /// Undoes the latest `.pscript` edit.
    pub fn undo(&mut self, registry: &BehaviorRegistry) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        self.redo_stack.push(self.source.clone());
        self.source = prev;
        self.draft_rev += 1;
        self.recompile(registry);
        true
    }

    /// Redoes the latest undone `.pscript` edit.
    pub fn redo(&mut self, registry: &BehaviorRegistry) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        self.undo_stack.push(self.source.clone());
        self.source = next;
        self.draft_rev += 1;
        self.recompile(registry);
        true
    }

    /// Marks the current draft as saved (`Save` works even when `error_count() > 0`!).
    pub fn mark_saved(&mut self) {
        self.saved_source = self.source.clone();
        self.saved_rev = Some(self.draft_rev);
    }

    /// Restores the last saved source, including a deliberately empty file. Its undo and redo
    /// are emptied, and it becomes a new copy ([`Self::copy_id`]), so no script text box's undo
    /// or redo brings back what was discarded either.
    pub fn discard_changes(&mut self) {
        self.source.clone_from(&self.saved_source);
        self.draft_rev += 1;
        self.saved_rev = Some(self.draft_rev);
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.copy_id = NEXT_COPY_ID.fetch_add(1, Ordering::Relaxed);
    }

    /// Writes this copy to its file under project `root` and marks it saved. With `own_file`
    /// (`root` is the project the copy was held from, so the file is this copy's own), a clean
    /// copy is not written over a file that has since stopped being UTF-8 text: the copy has
    /// nothing of the user's to save, and the file's bytes are kept (an empty draft never saved
    /// counts as clean too). A copy with unsaved edits is written, and so is a clean copy whose
    /// file is gone, unreadable (which fails as before) or other text.
    ///
    /// With `own_file`, a file another program or an agent changed since Studio read or wrote
    /// it ([`Self::changed_on_disk`]) is not written over either: a clean copy is skipped, as it
    /// is older than the file, and a copy with unsaved edits is refused, with nothing written,
    /// its edits kept unsaved and in its crash-recovery copy, and the refusal saying so and what
    /// to do.
    ///
    /// With `adopt` (Studio holds no project, so its scripts follow the map to the folder it is
    /// saved in), a copy written to another folder records what it wrote there as its own file's.
    #[cfg(not(target_family = "wasm"))]
    fn save_under(&mut self, root: &Path, own_file: bool, adopt: bool) -> Result<Saved, String> {
        use engine_scene::document::MAP_CHANGED_ON_DISK;
        use std::io::Write;
        let path = engine_scene::project_path::confined_join(root, &self.asset_path)
            .map_err(|reason| format!("Not saving script `{}`: {reason}.", self.asset_path))?;
        if own_file && !self.is_dirty() && is_present_non_text(&path) {
            return Ok(Saved::Kept);
        }
        if own_file && self.changed_on_disk(&path)? {
            if !self.is_dirty() {
                return Ok(Saved::KeptNewer);
            }
            let how = if self.on_disk == ScriptOnDisk::Absent {
                "made it where Studio's new draft had no file"
            } else {
                "saved it"
            };
            let kept = match self.write_recovery(&path) {
                Ok(()) => "Your edits are kept unsaved and in its recovery copy.".to_owned(),
                Err(err) => format!(
                    "Your edits are kept unsaved, but its recovery copy could not be written: \
                     {err}."
                ),
            };
            return Err(format!(
                "Not saving script `{}`: the script on disk {MAP_CHANGED_ON_DISK}; another \
                 program or an agent {how}, so it was not written. {kept} To load the newer \
                 script instead, copy out what you need, close the script's tab choosing Discard \
                 (open it from Files first if it has no tab), and open it again.",
                self.asset_path
            ));
        }
        engine_scene::document::write_replacement(&path, |f| f.write_all(self.source.as_bytes()))
            .map_err(|err| format!("Failed saving script `{}`: {err}", path.display()))?;
        self.mark_saved();
        if own_file || adopt {
            self.on_disk = ScriptOnDisk::text(&self.source);
        }
        // The draft is on disk now; its crash-recovery copy is obsolete.
        remove_recovery(&path);
        Ok(Saved::Written)
    }
}

/// What [`ScriptDocument::save_under`] did with a copy it was not refused for.
#[cfg(not(target_family = "wasm"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Saved {
    /// Written to its file.
    Written,
    /// Not written: a clean copy whose file stopped being text.
    Kept,
    /// Not written: a clean copy whose file another host changed since Studio read it.
    KeptNewer,
}

/// The refusals of a save that went on past them, as one message; `Ok` when there were none.
#[cfg(not(target_family = "wasm"))]
fn joined(failed: Vec<String>) -> Result<(), String> {
    if failed.is_empty() {
        Ok(())
    } else {
        Err(failed.join(" "))
    }
}

/// Whether the file at `path` is present and readable but not UTF-8 text, as Studio's loader
/// would find it (an uncapped UTF-8 read), checked in bounded pieces so a large file is never
/// held whole. A file that is absent, or cannot be opened or read, is not judged here.
#[cfg(not(target_family = "wasm"))]
fn is_present_non_text(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 8192];
    // Bytes of a character split across reads, carried to the front: at most three.
    let mut carry = 0;
    loop {
        let read = match file.read(&mut buf[carry..]) {
            Ok(0) => return carry != 0,
            Ok(read) => read,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return false,
        };
        let filled = carry + read;
        match std::str::from_utf8(&buf[..filled]) {
            Ok(_) => carry = 0,
            Err(err) if err.error_len().is_none() => {
                buf.copy_within(err.valid_up_to()..filled, 0);
                carry = filled - err.valid_up_to();
            }
            Err(_) => return true,
        }
    }
}

/// A project's held script drafts, keyed by normalized project-relative path, and the
/// behavior registry they compile against. Studio's Script view holds one; MCP's session holds
/// one, and borrows Studio's while Studio shares its map.
#[derive(Debug)]
pub struct ScriptDrafts {
    /// Held `.pscript` documents keyed by normalized relative path.
    pub documents: BTreeMap<String, ScriptDocument>,
    /// The behavior registry scripts compile against: the frozen game-agnostic defaults, or the
    /// project manifest's.
    pub behavior_registry: BehaviorRegistry,
    /// The project folder drafts were last loaded from or recovered into, where their
    /// crash-recovery files live.
    #[cfg(not(target_family = "wasm"))]
    recovery_root: Option<PathBuf>,
    /// Scripts whose unsaved draft was restored from a crash-recovery file on load, for the
    /// host to report. Drained by the caller.
    pub recovered_drafts: Vec<String>,
    /// Scripts a save left alone because another host changed their file since it was read
    /// and the held copy had no unsaved edits, for the host to log.
    #[cfg(not(target_family = "wasm"))]
    kept_newer: Vec<String>,
}

impl ScriptDrafts {
    /// No drafts, compiling against `behavior_registry`.
    pub fn new(behavior_registry: BehaviorRegistry) -> Self {
        Self {
            documents: BTreeMap::new(),
            behavior_registry,
            #[cfg(not(target_family = "wasm"))]
            recovery_root: None,
            recovered_drafts: Vec::new(),
            #[cfg(not(target_family = "wasm"))]
            kept_newer: Vec::new(),
        }
    }

    /// Writes a crash-recovery file for every unsaved script draft under `root`. Returns one
    /// message per draft that could not be written.
    #[cfg(not(target_family = "wasm"))]
    pub fn write_recovery_under(&mut self, root: &Path) -> Vec<String> {
        self.recovery_root = Some(root.to_path_buf());
        let mut failures = Vec::new();
        for (rel, doc) in &self.documents {
            if !doc.is_dirty() {
                continue;
            }
            let Ok(path) = engine_scene::project_path::confined_join(root, rel) else {
                continue;
            };
            if let Err(e) = doc.write_recovery(&path) {
                failures.push(format!("Autosave of script `{rel}` skipped: {e}"));
            }
        }
        failures
    }

    /// Holds `doc`, a draft made without reading its file, recording what is at its path in
    /// the project the held scripts belong to ([`ScriptDocument::expect_file_under`]).
    pub fn hold_new_draft(&mut self, doc: ScriptDocument) {
        #[cfg(not(target_family = "wasm"))]
        let mut doc = doc;
        #[cfg(not(target_family = "wasm"))]
        if let Some(root) = &self.recovery_root {
            doc.expect_file_under(root);
        }
        self.documents.insert(doc.asset_path.clone(), doc);
    }

    /// Scripts a save left alone because their file changed on disk since it was read and the
    /// held copy had no unsaved edits; the host logs them.
    #[cfg(not(target_family = "wasm"))]
    pub fn take_kept_newer(&mut self) -> Vec<String> {
        std::mem::take(&mut self.kept_newer)
    }

    /// Removes `rel`'s crash-recovery file: its draft was saved or discarded.
    pub fn forget_recovery(&self, rel: &str) {
        #[cfg(not(target_family = "wasm"))]
        if let Some(path) = self
            .recovery_root
            .as_deref()
            .and_then(|root| engine_scene::project_path::confined_join(root, rel).ok())
        {
            remove_recovery(&path);
        }
        #[cfg(target_family = "wasm")]
        let _ = rel;
    }

    /// True if any held document has unsaved draft changes.
    pub fn has_dirty_scripts(&self) -> bool {
        self.documents.values().any(ScriptDocument::is_dirty)
    }

    /// Applies a project-level Discard: never-saved drafts are dropped, unsaved edits are
    /// discarded, and their crash-recovery files removed.
    pub fn discard_dirty_drafts(&mut self) {
        let discarded: Vec<String> = self
            .documents
            .iter()
            .filter(|(_, doc)| doc.saved_rev.is_none() || doc.is_dirty())
            .map(|(rel, _)| rel.clone())
            .collect();
        for rel in &discarded {
            self.forget_recovery(rel);
        }
        self.documents.retain(|_, doc| {
            if doc.saved_rev.is_none() {
                return false;
            }
            if doc.is_dirty() {
                doc.discard_changes();
            }
            true
        });
        self.recompile_all_package();
    }

    /// Re-links all held documents together via `compile_package` so `extends` inheritance
    /// and transitive `artifact_hash` invalidation stay synchronized across files.
    pub fn recompile_all_package(&mut self) {
        let sources: BTreeMap<String, String> = self
            .documents
            .iter()
            .map(|(k, d)| (k.clone(), d.source.clone()))
            .collect();
        let pkg = compile_package(&sources, &self.behavior_registry);
        for (path, doc) in &mut self.documents {
            let single = compile_pscript(path, &doc.source, &self.behavior_registry);
            let ast = pkg.asts.get(path).cloned().or(single.ast);
            let artifact = pkg.artifacts.get(path).cloned().or(single.artifact);
            let diagnostics = if single.diagnostics.is_empty() && artifact.is_none() {
                pkg.diagnostics.clone()
            } else {
                single.diagnostics
            };
            if let Some(ref parsed_ast) = ast {
                doc.cards = build_cards_from_ast(parsed_ast, &doc.source);
                doc.cards_stale = diagnostics.iter().any(|d| d.code == "PS0001");
            } else {
                doc.cards_stale = true;
            }
            doc.compile = CompileResult {
                ast,
                artifact,
                diagnostics,
            };
        }
    }

    /// Saves a named script without changing sibling drafts.
    ///
    /// # Errors
    /// No such draft is held, or its save was refused or failed ([`ScriptDocument`]'s save).
    #[cfg(not(target_family = "wasm"))]
    pub fn save_draft_under(&mut self, root: &Path, rel: &str) -> Result<(), String> {
        let saved = self
            .documents
            .get_mut(rel)
            .ok_or_else(|| format!("No open script `{rel}`."))?
            .save_under(root, true, false)?;
        if saved == Saved::KeptNewer {
            self.kept_newer.push(rel.to_owned());
        }
        Ok(())
    }

    /// Writes every dirty, scene-referenced or already-present draft under `root`. `own_files`
    /// says `root` is the project the drafts are held from, and `adopt` that it becomes it
    /// ([`ScriptDocument`]'s save). A draft refused or failed does not stop the others: every
    /// one that can be saved is, and the refusals are returned together.
    ///
    /// # Errors
    /// The refusals and failures, joined.
    #[cfg(not(target_family = "wasm"))]
    pub fn save_all_drafts_under(
        &mut self,
        root: &Path,
        referenced_assets: &[String],
        own_files: bool,
        adopt: bool,
    ) -> Result<(), String> {
        let mut failed = Vec::new();
        for (rel_path, doc) in &mut self.documents {
            let is_referenced = referenced_assets.iter().any(|r| r == rel_path);
            if !doc.is_dirty() && !is_referenced && !root.join(rel_path).exists() {
                continue;
            }
            match doc.save_under(root, own_files, adopt) {
                Ok(Saved::KeptNewer) => self.kept_newer.push(rel_path.clone()),
                Ok(_) => {}
                Err(err) => failed.push(err),
            }
        }
        joined(failed)
    }

    /// Writes only changed scripts and new files needed by the saved project.
    ///
    /// # Errors
    /// The refusals and failures, joined.
    #[cfg(not(target_family = "wasm"))]
    pub fn save_dirty_drafts_under(
        &mut self,
        root: &Path,
        required: &[String],
    ) -> Result<(), String> {
        let mut failed = Vec::new();
        for (rel, doc) in &mut self.documents {
            let new_or_required = doc.saved_rev.is_none() || required.contains(rel);
            let missing = match root.join(rel).try_exists() {
                _ if !new_or_required => false,
                Ok(exists) => !exists,
                Err(err) => {
                    failed.push(format!("Cannot inspect script `{rel}`: {err}"));
                    continue;
                }
            };
            if doc.is_dirty() || missing {
                match doc.save_under(root, true, false) {
                    Ok(Saved::KeptNewer) => self.kept_newer.push(rel.clone()),
                    Ok(_) => {}
                    Err(err) => failed.push(err),
                }
            }
        }
        joined(failed)
    }

    /// Holds `rel` as read from its file (`text`), clean. A draft that was unsaved when its
    /// host stopped (`recovered`) comes back as an unsaved edit on top of it; the file is
    /// untouched until it is saved, and Discard returns to it. Call [`Self::loaded_from`] once
    /// the scripts are held.
    #[cfg(not(target_family = "wasm"))]
    pub fn hold_loaded(&mut self, rel: &str, text: &str, recovered: Option<String>) {
        let mut doc = ScriptDocument::new(rel.to_owned(), text, true, &self.behavior_registry);
        doc.found_on_disk(text);
        if let Some(source) = recovered {
            doc.set_source(source, &self.behavior_registry);
            self.recovered_drafts.push(rel.to_owned());
        }
        self.documents.insert(rel.to_owned(), doc);
    }

    /// Records `root` as the project the held scripts were loaded from, where their
    /// crash-recovery files live, and recompiles them together.
    #[cfg(not(target_family = "wasm"))]
    pub fn loaded_from(&mut self, root: &Path) {
        self.recovery_root = Some(root.to_path_buf());
        self.recompile_all_package();
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    const REL: &str = "behaviors/guide.pscript";
    const ON_DISK: &str = "object Guide\nend\n";
    const EDITED: &str = "object Guide\n  # unsaved\nend\n";

    fn project() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("behaviors")).unwrap();
        std::fs::write(dir.path().join(REL), ON_DISK).unwrap();
        dir
    }

    /// What a script's file is compared with: what Studio read or wrote there, or no file. A
    /// same-length rewrite is a change, a gone file is not, and a draft never looked at is never
    /// judged.
    #[test]
    fn a_script_record_finds_only_another_host_s_file() {
        let dir = project();
        let path = dir.path().join(REL);
        let registry = BehaviorRegistry::with_patina_defaults();
        let mut doc = ScriptDocument::new(REL, ON_DISK, true, &registry);
        assert_eq!(doc.changed_on_disk(&path), Ok(false), "never looked at");
        doc.found_on_disk(ON_DISK);
        assert_eq!(doc.changed_on_disk(&path), Ok(false));
        std::fs::write(&path, ON_DISK.replace("end", "END")).unwrap();
        assert_eq!(
            doc.changed_on_disk(&path),
            Ok(true),
            "same length, other bytes"
        );
        std::fs::write(&path, EDITED).unwrap();
        assert_eq!(doc.changed_on_disk(&path), Ok(true), "other length");
        std::fs::remove_file(&path).unwrap();
        assert_eq!(doc.changed_on_disk(&path), Ok(false), "gone");

        let mut draft = ScriptDocument::new(REL, EDITED, false, &registry);
        draft.expect_file_under(dir.path());
        assert_eq!(draft.on_disk, ScriptOnDisk::Absent);
        assert_eq!(draft.changed_on_disk(&path), Ok(false));
        std::fs::write(&path, ON_DISK).unwrap();
        assert_eq!(
            draft.changed_on_disk(&path),
            Ok(true),
            "made by another host"
        );
        draft.expect_file_under(dir.path());
        assert_eq!(draft.on_disk, ScriptOnDisk::Absent, "a record is kept");
        draft.save_under(dir.path(), true, false).unwrap_err();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), ON_DISK);
        draft.on_disk = ScriptOnDisk::Unknown;
        draft.save_under(dir.path(), true, false).unwrap();
        assert_eq!(
            draft.on_disk,
            ScriptOnDisk::text(EDITED),
            "its own save is known"
        );
        assert_eq!(draft.changed_on_disk(&path), Ok(false));
    }
}
