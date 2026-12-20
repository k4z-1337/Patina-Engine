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
    BehaviorRegistry, CompileResult, DiagnosticSeverity, EventCardGroup, ScriptDiagnostic, Span,
    build_cards_from_ast, compile_package, compile_pscript,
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

/// Hands out draft revisions ([`ScriptDocument::draft_rev`]) for every held script in this
/// process. In memory only: never saved, sent, hashed or simulated.
static NEXT_REVISION: AtomicU64 = AtomicU64::new(1);

/// The next draft revision. The clock never wraps: once it reaches `u64::MAX` it stays there,
/// and [`ScriptDrafts::apply`] refuses further edits (`script_revision_exhausted`). At one
/// revision a nanosecond that takes over 500 years.
fn next_revision() -> u64 {
    NEXT_REVISION
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |r| r.checked_add(1))
        .unwrap_or(u64::MAX)
}

/// Whether the revision clock has run out ([`next_revision`]).
fn revisions_exhausted() -> bool {
    NEXT_REVISION.load(Ordering::Relaxed) == u64::MAX
}

pub use engine_scene::drafts::ScriptOnDisk;

/// The companion starter `.pscript` files (`(rel_path, source)`) referenced by entities in
/// `sample`, shared across cold `project_create`, `project_file_edit`, and Studio Welcome.
pub fn sample_companion_scripts(
    sample: engine_scene::starter::maps::Sample,
) -> Vec<(&'static str, &'static str)> {
    let mut registry = engine_scene::ComponentRegistry::with_engine_defaults();
    let mut prefabs = engine_scene::PrefabRegistry::new();
    engine_scene::starter::register_starter_pack(&mut registry, &mut prefabs);
    let doc = sample.build(&registry, &prefabs);
    crate::cards::BehaviorTemplateKind::ALL
        .into_iter()
        .filter_map(|kind| {
            let path = kind.default_asset_path();
            doc.entities
                .values()
                .any(|rec| {
                    rec.components
                        .get("patina.behavior")
                        .and_then(|v| v.get("asset"))
                        .and_then(serde_json::Value::as_str)
                        .is_some_and(|s| s.replace('\\', "/") == path)
                })
                .then_some((path, kind.template_source()))
        })
        .collect()
}
use engine_scene::drafts::{ScriptTrash, TrashedScript};

/// Authoring buffer, revision counters, undo history, and live AST/Cards/IR cache for one `.pscript` asset.
#[derive(Debug, Clone)]
pub struct ScriptDocument {
    /// Project-relative path (`"behaviors/guide.pscript"`).
    pub asset_path: String,
    /// Current live `.pscript` text shared by both `Cards` and `Text` views.
    pub source: String,
    /// Last saved `.pscript` text on disk (`Save` writes incomplete/broken drafts too!).
    pub saved_source: String,
    /// The draft's revision: a new one for every edit, undo, redo and Discard, taken from one
    /// process-wide clock (`next_revision`), so no two states of any held script share one,
    /// even after a script is closed and opened again.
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
        let revision = next_revision();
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
            draft_rev: revision,
            saved_rev: if mark_clean { Some(revision) } else { None },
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
        self.draft_rev = next_revision();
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

    /// Undoes the latest `.pscript` edit.
    pub fn undo(&mut self, registry: &BehaviorRegistry) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        self.redo_stack.push(self.source.clone());
        self.source = prev;
        self.draft_rev = next_revision();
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
        self.draft_rev = next_revision();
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
        self.draft_rev = next_revision();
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

impl ScriptTrash for ScriptDrafts {
    fn take_for_trash(&mut self, rel: &str) -> Option<Box<TrashedScript>> {
        let doc = self.documents.remove(rel)?;
        self.recompile_all_package();
        Some(Box::new(TrashedScript {
            source: doc.source,
            saved_source: doc.saved_source,
            saved_rev: doc.saved_rev,
            undo: doc.undo_stack,
            redo: doc.redo_stack,
            on_disk: doc.on_disk,
        }))
    }

    fn restore_trashed(&mut self, rel: &str, draft: TrashedScript) {
        // Reopen with a fresh revision and text-box identity. Recompile against today's
        // package, but never infer a new save baseline from the file at restore time.
        let mut doc = ScriptDocument::new(rel, draft.source, false, &self.behavior_registry);
        doc.saved_source = draft.saved_source;
        doc.saved_rev = draft.saved_rev;
        doc.undo_stack = draft.undo;
        doc.redo_stack = draft.redo;
        doc.on_disk = draft.on_disk;
        self.documents.insert(rel.to_owned(), doc);
        self.recompile_all_package();
    }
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

    /// Compile the current package without editing any draft, copying its
    /// history or publishing diagnostics. Play previews use this same link
    /// step so a change to an inherited script is visible immediately.
    pub fn compiled_package(&self) -> BTreeMap<String, CompileResult> {
        let sources: BTreeMap<String, String> = self
            .documents
            .iter()
            .map(|(k, d)| (k.clone(), d.source.clone()))
            .collect();
        let mut pkg = compile_package(&sources, &self.behavior_registry);
        let mut compiled = BTreeMap::new();
        for (path, source) in sources {
            let single = compile_pscript(&path, &source, &self.behavior_registry);
            let ast = pkg.asts.remove(&path).or(single.ast);
            let artifact = pkg.artifacts.remove(&path).or(single.artifact);
            let diagnostics = if single.diagnostics.is_empty() && artifact.is_none() {
                pkg.diagnostics.clone()
            } else {
                single.diagnostics
            };
            compiled.insert(
                path,
                CompileResult {
                    ast,
                    artifact,
                    diagnostics,
                },
            );
        }
        compiled
    }

    /// Relink held documents and refresh their Cards views.
    pub fn recompile_all_package(&mut self) {
        // Both ordered maps have exactly the same keys, including invalid scripts.
        let compiled = self.compiled_package();
        debug_assert!(self.documents.keys().eq(compiled.keys()));
        for (doc, result) in self.documents.values_mut().zip(compiled.into_values()) {
            if let Some(parsed_ast) = &result.ast {
                doc.cards = build_cards_from_ast(parsed_ast, &doc.source);
                doc.cards_stale = result.diagnostics.iter().any(|d| d.code == "PS0001");
            } else {
                doc.cards_stale = true;
            }
            doc.compile = result;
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

    /// Holds `rel` as an agent's read opened it from project `root` ([`Self::hold_loaded`]),
    /// recompiling the held scripts together. `root` becomes where recovery copies live only
    /// when no host recorded one: a lending host keeps its own.
    #[cfg(not(target_family = "wasm"))]
    pub fn hold_read(&mut self, root: &Path, rel: &str, text: &str, recovered: Option<String>) {
        self.hold_loaded(rel, text, recovered);
        if self.recovery_root.is_none() {
            self.recovery_root = Some(root.to_path_buf());
        }
        self.recompile_all_package();
    }

    /// Records `root` as the project the held scripts were loaded from, where their
    /// crash-recovery files live, and recompiles them together.
    #[cfg(not(target_family = "wasm"))]
    pub fn loaded_from(&mut self, root: &Path) {
        self.recovery_root = Some(root.to_path_buf());
        self.recompile_all_package();
    }
}

/// One edit of a held script, as Studio's Script view and MCP's `script_edit` both make it.
/// Spans are those the held draft's diagnostics and cards report for its current revision; only
/// their bytes (`start`, `end`) are compared, so a caller that knows only those may leave the
/// line and column fields at zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScriptOp {
    /// Replaces the bytes of `span` with `text`; the whole text when `span` is `None`.
    Text {
        /// The bytes replaced, or `None` for the whole text.
        span: Option<(u32, u32)>,
        /// The new text.
        text: String,
    },
    /// Sets a Say card's text: `span` is the card's string literal (`literal_span`).
    CardSay {
        /// The literal's span.
        span: Span,
        /// The unquoted text; quoting and escaping are applied here.
        text: String,
    },
    /// Sets a `set <state> = true|false` card: `span` is its `value_span`.
    CardBool {
        /// The value's span.
        span: Span,
        /// The new value.
        value: bool,
    },
    /// Appends a Say card to the end of a handler: `handler` is its group's span.
    CardAppend {
        /// The handler's span.
        handler: Span,
        /// The said text.
        text: String,
    },
    /// Applies the quick fix of the diagnostic at `span`.
    QuickFix {
        /// The diagnostic's span.
        span: Span,
    },
    /// Adds an empty event handler for a registered trigger before the object's `end`, as
    /// Studio's "Add event trigger" menu does: `trigger` is its ID or alias.
    AddEvent {
        /// The trigger's ID or alias.
        trigger: String,
    },
    /// Inserts one of Studio's starter snippets before the last handler's `end`.
    Snippet(Snippet),
    /// Takes back the newest edit.
    Undo,
    /// Puts back the newest undone edit.
    Redo,
}

/// Studio's starter snippets ("+ say", "+ if ... else", "+ after ... ticks"); each is also a card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Snippet {
    /// A Say line.
    Say,
    /// An `if ... else` that greets once.
    IfElse,
    /// An `after ... ticks` that emits a signal.
    AfterTicks,
}

impl Snippet {
    /// Every snippet, in Studio's order.
    pub const ALL: [Self; 3] = [Self::Say, Self::IfElse, Self::AfterTicks];

    /// The snippet's name over MCP.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Say => "say",
            Self::IfElse => "if_else",
            Self::AfterTicks => "after_ticks",
        }
    }

    /// The snippet named `name` ([`Self::name`]).
    #[must_use]
    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.name() == name)
    }

    /// The text inserted.
    #[must_use]
    pub const fn text(self) -> &'static str {
        match self {
            Self::Say => "say \"Hello there!\" to player",
            Self::IfElse => {
                "if not greeted\n      say \"Welcome!\" to player\n      set greeted = true\n    end"
            }
            Self::AfterTicks => "after 5 ticks emit chime()",
        }
    }
}

/// Why a script edit was refused, for Studio's banner and MCP's structured error: a stable
/// code, the reason, the argument at fault and what to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptDraftError {
    /// Stable code, such as `script_span_invalid`.
    pub code: &'static str,
    /// The reason, in Studio's words.
    pub message: String,
    /// The argument at fault: `path`, `expected_revision`, `span`, `text` or `op`.
    pub field: &'static str,
    /// What to do about it.
    pub hint: &'static str,
    /// What was expected, when the refusal compares two values (decimal).
    pub expected: Option<String>,
    /// What was found.
    pub actual: Option<String>,
}

impl ScriptDraftError {
    fn new(
        code: &'static str,
        message: impl Into<String>,
        field: &'static str,
        hint: &'static str,
    ) -> Self {
        Self {
            code,
            message: message.into(),
            field,
            hint,
            expected: None,
            actual: None,
        }
    }

    fn comparing(mut self, expected: impl ToString, actual: impl ToString) -> Self {
        self.expected = Some(expected.to_string());
        self.actual = Some(actual.to_string());
        self
    }
}

impl std::fmt::Display for ScriptDraftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// What [`ScriptDrafts::apply`] did.
#[derive(Debug, Clone)]
pub struct Applied {
    /// Whether the text changed (an edit to the same text changes nothing and keeps the
    /// revision).
    pub changed: bool,
    /// The script as it is now, or on a dry run as it would be: its text, revision,
    /// diagnostics and cards, compiled with the other held scripts.
    pub document: ScriptDocument,
}

/// The Say literal and boolean-value spans of `cards` and the cards nested in them.
fn card_spans(cards: &[crate::ScriptCard], say: &mut Vec<Span>, bools: &mut Vec<Span>) {
    use crate::ScriptCardKind;
    for card in cards {
        match &card.kind {
            ScriptCardKind::Say {
                literal_span: Some(span),
                ..
            } => say.push(*span),
            ScriptCardKind::SetState {
                value_span,
                bool_literal: Some(_),
                ..
            } => bools.push(*value_span),
            ScriptCardKind::If {
                then_cards,
                else_cards,
                ..
            } => {
                card_spans(then_cards, say, bools);
                card_spans(else_cards, say, bools);
            }
            _ => {}
        }
    }
}

/// Whether `a` and `b` cover the same bytes (lines and columns follow from them).
fn same_bytes(a: Span, b: Span) -> bool {
    a.start == b.start && a.end == b.end
}

/// The span list an agent may name, for a refusal's `expected`.
fn listed(spans: &[Span]) -> String {
    spans
        .iter()
        .map(|s| format!("{}..{}", s.start, s.end))
        .collect::<Vec<_>>()
        .join(", ")
}

impl ScriptDocument {
    /// The text `op` makes of this draft, checked against its current revision's cards and
    /// diagnostics: a span that names no card, handler or fix, or falls outside the text or
    /// inside a character, is refused rather than ignored. `Undo` and `Redo` are not edits.
    fn edited(
        &self,
        op: &ScriptOp,
        registry: &BehaviorRegistry,
    ) -> Result<String, ScriptDraftError> {
        let stale = || {
            ScriptDraftError::new(
                "script_cards_stale",
                format!(
                    "The cards of script `{}` are from before its newest edit, which does not parse.",
                    self.asset_path
                ),
                "op",
                "Fix the parse error with a `text` edit first, or undo to a version that parses.",
            )
        };
        let mut say = Vec::new();
        let mut bools = Vec::new();
        for group in &self.cards {
            card_spans(&group.cards, &mut say, &mut bools);
        }
        match op {
            ScriptOp::Text { span, text } => {
                let Some((start, end)) = *span else {
                    return Ok(text.clone());
                };
                let range = usize::try_from(start).ok().zip(usize::try_from(end).ok());
                match range {
                    Some((s, e))
                        if s <= e
                            && e <= self.source.len()
                            && self.source.is_char_boundary(s)
                            && self.source.is_char_boundary(e) =>
                    {
                        let mut next = self.source.clone();
                        next.replace_range(s..e, text);
                        Ok(next)
                    }
                    _ => Err(ScriptDraftError::new(
                        "script_span_invalid",
                        format!(
                            "Bytes {start}..{end} are not a range of script `{}` ({} bytes) between characters.",
                            self.asset_path,
                            self.source.len()
                        ),
                        "span",
                        "Read the script again and give a byte range inside its text, on character boundaries.",
                    )),
                }
            }
            ScriptOp::CardSay { span, text } => {
                if self.cards_stale {
                    return Err(stale());
                }
                let Some(found) = say.iter().find(|s| same_bytes(**s, *span)) else {
                    return Err(ScriptDraftError::new(
                        "script_card_not_found",
                        format!(
                            "Script `{}` has no Say card whose text is at {}..{}.",
                            self.asset_path, span.start, span.end
                        ),
                        "span",
                        "Name a Say card's literal span from the script's cards.",
                    )
                    .comparing(listed(&say), format!("{}..{}", span.start, span.end)));
                };
                Ok(crate::apply_card_say_edit(&self.source, *found, text))
            }
            ScriptOp::CardBool { span, value } => {
                if self.cards_stale {
                    return Err(stale());
                }
                let Some(found) = bools.iter().find(|s| same_bytes(**s, *span)) else {
                    return Err(ScriptDraftError::new(
                        "script_card_not_found",
                        format!(
                            "Script `{}` has no true/false card whose value is at {}..{}.",
                            self.asset_path, span.start, span.end
                        ),
                        "span",
                        "Name a set-state card's value span whose value is true or false.",
                    )
                    .comparing(listed(&bools), format!("{}..{}", span.start, span.end)));
                };
                Ok(crate::apply_card_bool_toggle(&self.source, *found, *value))
            }
            ScriptOp::CardAppend { handler, text } => {
                if self.cards_stale {
                    return Err(stale());
                }
                let handlers: Vec<Span> = self.cards.iter().map(|g| g.span).collect();
                let Some(found) = handlers.iter().find(|s| same_bytes(**s, *handler)) else {
                    return Err(ScriptDraftError::new(
                        "script_card_not_found",
                        format!(
                            "Script `{}` has no event handler at {}..{}.",
                            self.asset_path, handler.start, handler.end
                        ),
                        "span",
                        "Name an event group's span from the script's cards.",
                    )
                    .comparing(
                        listed(&handlers),
                        format!("{}..{}", handler.start, handler.end),
                    ));
                };
                let next = crate::append_say_card_to_handler(&self.source, *found, text);
                if next == self.source {
                    return Err(ScriptDraftError::new(
                        "script_card_not_found",
                        format!(
                            "A Say card cannot be added to the handler at {}..{} of script `{}`.",
                            handler.start, handler.end, self.asset_path
                        ),
                        "span",
                        "Add the line with a `text` edit instead.",
                    ));
                }
                Ok(next)
            }
            ScriptOp::QuickFix { span } => {
                let fix = self
                    .compile
                    .diagnostics
                    .iter()
                    .filter(|d| same_bytes(d.span, *span))
                    .find_map(|d| d.quick_fix.as_ref());
                let Some(fix) = fix else {
                    let fixable: Vec<Span> = self
                        .compile
                        .diagnostics
                        .iter()
                        .filter(|d| d.quick_fix.is_some())
                        .map(|d| d.span)
                        .collect();
                    return Err(ScriptDraftError::new(
                        "script_no_quick_fix",
                        format!(
                            "Script `{}` has no problem with a quick fix at {}..{}.",
                            self.asset_path, span.start, span.end
                        ),
                        "span",
                        "Name the span of a diagnostic that carries a quick fix.",
                    )
                    .comparing(listed(&fixable), format!("{}..{}", span.start, span.end)));
                };
                let range = fix.replace_span.range();
                if range.end <= self.source.len()
                    && range.start <= range.end
                    && self.source.is_char_boundary(range.start)
                    && self.source.is_char_boundary(range.end)
                {
                    let mut next = self.source.clone();
                    next.replace_range(range, &fix.replacement);
                    Ok(next)
                } else {
                    Err(ScriptDraftError::new(
                        "script_no_quick_fix",
                        format!(
                            "The quick fix at {}..{} of script `{}` no longer fits its text.",
                            span.start, span.end, self.asset_path
                        ),
                        "span",
                        "Read the script again; its diagnostics are recompiled with each edit.",
                    ))
                }
            }
            ScriptOp::AddEvent { trigger } => self.with_event(trigger, registry),
            ScriptOp::Snippet(snippet) => {
                let src = &self.source;
                let text = snippet.text();
                Ok(if let Some(idx) = src.rfind("  end") {
                    let mut out = String::with_capacity(src.len() + text.len() + 8);
                    out.push_str(&src[..idx]);
                    out.push_str("    ");
                    out.push_str(text);
                    out.push('\n');
                    out.push_str(&src[idx..]);
                    out
                } else {
                    format!("{src}\n{text}\n")
                })
            }
            ScriptOp::Undo | ScriptOp::Redo => Ok(self.source.clone()),
        }
    }

    /// This draft with an empty handler for `trigger` added on its own lines before the object's
    /// closing `end`, indented one step past it, with the script's line endings.
    fn with_event(
        &self,
        trigger: &str,
        registry: &BehaviorRegistry,
    ) -> Result<String, ScriptDraftError> {
        let Some(found) = registry.resolve_trigger(trigger) else {
            let mut known: Vec<&str> = registry.triggers().map(|t| t.id.as_str()).collect();
            known.sort_unstable();
            return Err(ScriptDraftError::new(
                "script_trigger_unknown",
                format!("No trigger `{trigger}` is registered."),
                "trigger",
                "Name a trigger from script_read's `triggers`.",
            )
            .comparing(known.join(", "), trigger));
        };
        let ast = match &self.compile.ast {
            Some(ast) if !self.cards_stale => ast,
            _ => {
                return Err(ScriptDraftError::new(
                    "script_cards_stale",
                    "Fix the script syntax before adding an event",
                    "op",
                    "Fix the parse error with a `text` edit first, or undo to a version that parses.",
                ));
            }
        };
        if self.cards.iter().any(|g| {
            registry
                .resolve_trigger(&g.trigger)
                .is_some_and(|t| t.id == found.id)
        }) {
            return Err(ScriptDraftError::new(
                "script_event_exists",
                "This event already has a handler",
                "trigger",
                "Add cards to the existing handler instead.",
            ));
        }
        let unterminated = |message: &str| {
            ScriptDraftError::new(
                "script_object_unterminated",
                message,
                "op",
                "Put the object's closing `end` on its own line with a `text` edit.",
            )
        };
        let end = ast.object.span.range().end;
        let close = end
            .checked_sub(3)
            .ok_or_else(|| unterminated("Missing object terminator"))?;
        if self.source.get(close..end) != Some("end") {
            return Err(unterminated("Missing object terminator"));
        }
        let line = self.source[..close].rfind('\n').map_or(0, |n| n + 1);
        let indent = &self.source[line..close];
        if !indent.trim().is_empty() {
            return Err(unterminated("Put the object terminator on its own line"));
        }
        let nl = if self.source[..line].ends_with("\r\n") {
            "\r\n"
        } else {
            "\n"
        };
        let params = found
            .params
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let name = found.alias.as_deref().unwrap_or(&found.id);
        let mut source = self.source.clone();
        source.insert_str(
            line,
            &format!("{indent}  on {name}({params}){nl}{indent}  end{nl}"),
        );
        Ok(source)
    }
}

impl ScriptDrafts {
    /// Applies `op` to held script `rel`, as Studio's Script view and MCP's `script_edit` both
    /// do: checked against `expected` (the revision the caller last read, when it gives one),
    /// refused with a structured reason rather than ignored, capped at
    /// [`crate::scene_play::MAX_SCRIPT_BYTES`] (the largest script Studio, Play and export load),
    /// and recompiled with the other held scripts. On a dry run nothing held changes; the
    /// result is the script as it would be.
    ///
    /// # Errors
    /// No such draft, a stale revision, an op its current text refuses, a result over the size
    /// cap, nothing to undo or redo, or the revision clock run out.
    pub fn apply(
        &mut self,
        rel: &str,
        expected: Option<u64>,
        op: ScriptOp,
        dry_run: bool,
    ) -> Result<Applied, ScriptDraftError> {
        let doc = self.checked(rel, expected)?;
        if revisions_exhausted() {
            return Err(ScriptDraftError::new(
                "script_revision_exhausted",
                "Script revisions have run out in this process.",
                "op",
                "Restart Studio or the MCP server.",
            ));
        }
        let (undo, redo) = (doc.undo_len(), doc.redo_len());
        match op {
            ScriptOp::Undo if undo == 0 => {
                return Err(ScriptDraftError::new(
                    "script_nothing_to_undo",
                    format!("Script `{rel}` has no edit to undo."),
                    "op",
                    "Nothing to do.",
                ));
            }
            ScriptOp::Redo if redo == 0 => {
                return Err(ScriptDraftError::new(
                    "script_nothing_to_redo",
                    format!("Script `{rel}` has no undone edit to redo."),
                    "op",
                    "Nothing to do.",
                ));
            }
            _ => {}
        }
        let next = doc.edited(&op, &self.behavior_registry)?;
        let cap = crate::scene_play::MAX_SCRIPT_BYTES;
        let bytes = u64::try_from(next.len()).unwrap_or(u64::MAX);
        if bytes > cap {
            return Err(ScriptDraftError::new(
                "script_too_large",
                format!(
                    "Script `{rel}` would be {bytes} bytes, over the {cap}-byte script size cap."
                ),
                "text",
                "Split the behavior into smaller scripts.",
            )
            .comparing(cap, bytes));
        }
        let changed = match op {
            ScriptOp::Undo | ScriptOp::Redo => true,
            _ => next != doc.source,
        };
        let mut trial;
        let store = if dry_run {
            trial = Self {
                documents: self.documents.clone(),
                behavior_registry: self.behavior_registry.clone(),
                #[cfg(not(target_family = "wasm"))]
                recovery_root: None,
                recovered_drafts: Vec::new(),
                #[cfg(not(target_family = "wasm"))]
                kept_newer: Vec::new(),
            };
            &mut trial
        } else {
            self
        };
        if changed {
            let registry = store.behavior_registry.clone();
            let doc = store
                .documents
                .get_mut(rel)
                .expect("the script was found above");
            match op {
                ScriptOp::Undo => {
                    doc.undo(&registry);
                }
                ScriptOp::Redo => {
                    doc.redo(&registry);
                }
                _ => doc.set_source(next, &registry),
            }
            store.recompile_all_package();
        }
        Ok(Applied {
            changed,
            document: store.documents[rel].clone(),
        })
    }
}

/// What [`ScriptDrafts::save`] did, or on a dry run would do.
#[cfg(not(target_family = "wasm"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaveOutcome {
    /// The draft was written to its file.
    Written,
    /// Nothing written: the draft has no unsaved edits and its file is no longer UTF-8 text,
    /// so its bytes are kept.
    Kept,
    /// Nothing written: the draft has no unsaved edits and its file changed since it was read,
    /// so the newer file is kept. `reload` holds it.
    KeptNewer,
}

#[cfg(not(target_family = "wasm"))]
impl SaveOutcome {
    /// The outcome as MCP spells it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Written => "written",
            Self::Kept => "kept",
            Self::KeptNewer => "kept_newer",
        }
    }
}

#[cfg(not(target_family = "wasm"))]
impl ScriptDrafts {
    /// Saves held script `rel` to its file under project `root`, as Studio's Save does for one
    /// script, checked against `expected` and refused with a structured reason: a file another
    /// program or host changed since this draft read it is not written over
    /// (`script_changed_on_disk`; a real save keeps the edits in the script's crash-recovery
    /// copy, as Studio's does), and neither is a file this draft never read
    /// (`script_unchecked_baseline`). A dry run writes nothing, recovery copy included.
    ///
    /// # Errors
    /// No such draft, a stale revision, either refusal above, or the write failed
    /// (`script_save_failed`).
    pub fn save(
        &mut self,
        root: &Path,
        rel: &str,
        expected: Option<u64>,
        dry_run: bool,
    ) -> Result<SaveOutcome, ScriptDraftError> {
        let doc = self.checked(rel, expected)?;
        let failed = |message: String| {
            ScriptDraftError::new(
                "script_save_failed",
                message,
                "path",
                "Check the script's folder exists and can be written, then save again.",
            )
        };
        let path = engine_scene::project_path::confined_join(root, rel)
            .map_err(|reason| failed(format!("Not saving script `{rel}`: {reason}.")))?;
        if doc.on_disk == ScriptOnDisk::Unknown {
            return Err(ScriptDraftError::new(
                "script_unchecked_baseline",
                format!(
                    "Not saving script `{rel}`: this draft was not read from its file, so a newer \
                     file there could not be told apart from its own."
                ),
                "path",
                "Save it in Studio, or copy its text, reload the script and edit it again.",
            ));
        }
        if !doc.is_dirty() && is_present_non_text(&path) {
            return Ok(SaveOutcome::Kept);
        }
        if doc.changed_on_disk(&path).map_err(failed)? {
            if !doc.is_dirty() {
                if !dry_run {
                    self.kept_newer.push(rel.to_owned());
                }
                return Ok(SaveOutcome::KeptNewer);
            }
            let message = if dry_run {
                format!(
                    "Not saving script `{rel}`: the script on disk changed since this draft read \
                     it; another program or an agent saved it."
                )
            } else {
                let doc = self.documents.get_mut(rel).expect("checked above");
                match doc.save_under(root, true, false) {
                    Err(message) => message,
                    Ok(_) => {
                        return Err(failed(format!(
                            "Script `{rel}` changed on disk while it was being saved; save again."
                        )));
                    }
                }
            };
            return Err(ScriptDraftError::new(
                "script_changed_on_disk",
                message,
                "path",
                "Read the script for the newer file's text, then `reload` to hold it (undo brings \
                 your edits back) or save after reloading.",
            ));
        }
        if dry_run {
            return Ok(SaveOutcome::Written);
        }
        let doc = self.documents.get_mut(rel).expect("checked above");
        match doc.save_under(root, true, false).map_err(failed)? {
            Saved::Written => Ok(SaveOutcome::Written),
            Saved::Kept => Ok(SaveOutcome::Kept),
            Saved::KeptNewer => {
                self.kept_newer.push(rel.to_owned());
                Ok(SaveOutcome::KeptNewer)
            }
        }
    }

    /// Holds `text`, read from `rel`'s file just now, as the saved script: an edit to the
    /// held draft when the text differs (so undo brings the draft's own text back), and the
    /// file's text as what its next save is checked against. Its crash-recovery copy goes, as
    /// Studio's Discard removes it. A dry run changes nothing and returns the script as it would
    /// be. Returns whether the held text or its saved state changed.
    ///
    /// # Errors
    /// No such draft, a stale revision, a file over the script size cap or the revision clock
    /// run out.
    pub fn reload(
        &mut self,
        rel: &str,
        expected: Option<u64>,
        text: String,
        dry_run: bool,
    ) -> Result<Applied, ScriptDraftError> {
        let doc = self.checked(rel, expected)?;
        let unchanged =
            doc.source == text && !doc.is_dirty() && doc.on_disk == ScriptOnDisk::text(&text);
        if unchanged {
            return Ok(Applied {
                changed: false,
                document: doc.clone(),
            });
        }
        let mut out = if doc.source == text {
            Applied {
                changed: true,
                document: doc.clone(),
            }
        } else {
            let mut applied = self.apply(
                rel,
                None,
                ScriptOp::Text {
                    span: None,
                    text: text.clone(),
                },
                dry_run,
            )?;
            applied.changed = true;
            applied
        };
        out.document.found_on_disk(&text);
        out.document.saved_source.clone_from(&text);
        out.document.saved_rev = Some(out.document.draft_rev);
        if !dry_run {
            let held = self.documents.get_mut(rel).expect("checked above");
            held.found_on_disk(&text);
            held.saved_source = text;
            held.saved_rev = Some(held.draft_rev);
            self.forget_recovery(rel);
        }
        Ok(out)
    }
}

impl ScriptDrafts {
    /// The held draft `rel`, checked against the revision the caller last read.
    ///
    /// # Errors
    /// No such draft (`script_not_held`), or it is at another revision (`revision_conflict`).
    pub fn checked(
        &self,
        rel: &str,
        expected: Option<u64>,
    ) -> Result<&ScriptDocument, ScriptDraftError> {
        let doc = self.documents.get(rel).ok_or_else(|| {
            ScriptDraftError::new(
                "script_not_held",
                format!("No open script `{rel}`."),
                "path",
                "Read the script first; that opens it for editing.",
            )
        })?;
        match expected {
            Some(expected) if expected != doc.draft_rev => Err(ScriptDraftError::new(
                "revision_conflict",
                format!(
                    "Script `{rel}` is at revision {}, not {expected}: it was edited since.",
                    doc.draft_rev
                ),
                "expected_revision",
                "Read the script again and plan the edit against its current text.",
            )
            .comparing(expected, doc.draft_rev)),
            _ => Ok(doc),
        }
    }

    /// Files made script `rel` with `source` (written to disk when `wrote_disk`): hold it, as
    /// both hosts' Files actions do.
    pub fn created(&mut self, rel: &str, source: &str, wrote_disk: bool) {
        // Creation establishes the original text, even in a memory-only project.
        // Clearing a written template is an edit against that text.
        let mut doc = ScriptDocument::new(rel, source, true, &self.behavior_registry);
        if wrote_disk {
            doc.found_on_disk(source);
        }
        self.documents.insert(rel.to_owned(), doc);
        self.recompile_all_package();
    }

    /// Script `old` was renamed or moved to `new`: its held draft, unsaved edits and record of
    /// its file go with it. Its recovery copy at the old name is removed; the next autosave
    /// writes one at the new name. Returns whether a draft was held.
    pub fn relocated(&mut self, old: &str, new: &str) -> bool {
        let Some(mut doc) = self.documents.remove(old) else {
            return false;
        };
        self.forget_recovery(old);
        doc.asset_path = new.to_owned();
        self.documents.insert(new.to_owned(), doc);
        self.recompile_all_package();
        true
    }

    /// Script `rel` left the project (Trash, or Undo of its creation): its draft is dropped.
    pub fn removed(&mut self, rel: &str) {
        if self.documents.remove(rel).is_some() {
            self.recompile_all_package();
        }
    }

    /// A trashed script `rel` is back with `source`, the text it had held when trashed: held
    /// again, unsaved.
    pub fn restored(&mut self, rel: &str, source: String) {
        let doc = ScriptDocument::new(rel.to_owned(), source, false, &self.behavior_registry);
        self.documents.insert(rel.to_owned(), doc);
        self.recompile_all_package();
    }

    /// Every unsaved script draft, as the unsaved-changes prompt counts it, in path order.
    #[must_use]
    pub fn read_unsaved(&self) -> Vec<engine_scene::drafts::UnsavedDraft> {
        self.documents
            .iter()
            .filter(|(_, d)| d.is_dirty())
            .map(|(rel, d)| engine_scene::drafts::UnsavedDraft::Script {
                path: rel.clone(),
                text: d.source.clone(),
                new_file: d.saved_rev.is_none(),
                revision: d.draft_rev,
            })
            .collect()
    }
}

/// The shared edit path ([`ScriptDrafts::apply`]): every op, every refusal, dry runs and the
/// revision clock. Runs on every target.
#[cfg(test)]
mod apply_tests {
    use super::*;
    use crate::{ScriptCardKind, TALKING_CHARACTER_TEMPLATE};

    const REL: &str = "behaviors/guide.pscript";

    fn store() -> ScriptDrafts {
        let mut registry = BehaviorRegistry::with_patina_defaults();
        registry.freeze();
        let mut drafts = ScriptDrafts::new(registry);
        let doc = ScriptDocument::new(
            REL,
            TALKING_CHARACTER_TEMPLATE,
            true,
            &drafts.behavior_registry,
        );
        drafts.documents.insert(REL.to_owned(), doc);
        drafts.recompile_all_package();
        drafts
    }

    fn rev(d: &ScriptDrafts) -> u64 {
        d.documents[REL].draft_rev
    }

    #[test]
    fn compiling_a_play_preview_keeps_history_and_published_diagnostics() {
        let mut d = store();
        d.apply(
            REL,
            None,
            ScriptOp::Text {
                span: None,
                text: "behavior {".into(),
            },
            false,
        )
        .unwrap();
        let before = rev(&d);
        let undo = d.documents[REL].undo_len();
        let preview = d.compiled_package();
        assert!(!preview[REL].is_ok());
        assert_eq!(rev(&d), before);
        assert_eq!(d.documents[REL].undo_len(), undo);
        assert_eq!(
            d.documents[REL].first_error().unwrap().code,
            preview[REL]
                .diagnostics
                .iter()
                .find(|d| d.severity == DiagnosticSeverity::Error)
                .unwrap()
                .code
        );
        d.apply(REL, Some(before), ScriptOp::Undo, false).unwrap();
        assert!(d.compiled_package()[REL].is_ok());
        d.apply(REL, None, ScriptOp::Redo, false).unwrap();
        assert!(!d.compiled_package()[REL].is_ok());
    }

    fn first_say(d: &ScriptDrafts) -> Span {
        d.documents[REL].cards[0]
            .cards
            .iter()
            .find_map(|c| match &c.kind {
                ScriptCardKind::If { then_cards, .. } => {
                    then_cards.iter().find_map(|c| match &c.kind {
                        ScriptCardKind::Say { literal_span, .. } => *literal_span,
                        _ => None,
                    })
                }
                _ => None,
            })
            .expect("the template's first Say card")
    }

    fn first_bool(d: &ScriptDrafts) -> Span {
        d.documents[REL].cards[0]
            .cards
            .iter()
            .find_map(|c| match &c.kind {
                ScriptCardKind::If { then_cards, .. } => {
                    then_cards.iter().find_map(|c| match &c.kind {
                        ScriptCardKind::SetState { value_span, .. } => Some(*value_span),
                        _ => None,
                    })
                }
                _ => None,
            })
            .expect("the template's set card")
    }

    #[test]
    fn every_op_edits_through_one_path_and_undo_takes_it_back() {
        let mut d = store();
        let r0 = rev(&d);
        let say = first_say(&d);
        let out = d
            .apply(
                REL,
                Some(r0),
                ScriptOp::CardSay {
                    span: say,
                    text: "Hi \"there\"".into(),
                },
                false,
            )
            .unwrap();
        assert!(out.changed);
        assert!(
            d.documents[REL]
                .source
                .contains(r#"say "Hi \"there\"" to player"#)
        );
        let r1 = rev(&d);
        assert!(r1 > r0);
        let set = first_bool(&d);
        d.apply(
            REL,
            Some(r1),
            ScriptOp::CardBool {
                span: set,
                value: false,
            },
            false,
        )
        .unwrap();
        assert!(d.documents[REL].source.contains("set greeted = false"));
        let handler = d.documents[REL].cards[0].span;
        d.apply(
            REL,
            None,
            ScriptOp::CardAppend {
                handler,
                text: "Bye".into(),
            },
            false,
        )
        .unwrap();
        assert!(d.documents[REL].source.contains(r#"say "Bye" to player"#));
        let at = u32::try_from(d.documents[REL].source.find("# Greets").unwrap()).unwrap();
        d.apply(
            REL,
            None,
            ScriptOp::Text {
                span: Some((at, at + 8)),
                text: "# Says hi".into(),
            },
            false,
        )
        .unwrap();
        assert!(d.documents[REL].source.starts_with("# Says hi visitors"));
        assert_eq!(d.documents[REL].undo_len(), 4);
        for _ in 0..4 {
            d.apply(REL, None, ScriptOp::Undo, false).unwrap();
        }
        assert_eq!(d.documents[REL].source, TALKING_CHARACTER_TEMPLATE);
        assert!(
            rev(&d) > r1,
            "an undo is a new revision, never an old one again"
        );
        d.apply(REL, None, ScriptOp::Redo, false).unwrap();
        assert!(d.documents[REL].source.contains("Hi"));
    }

    #[test]
    fn a_quick_fix_is_the_compiler_s_own_replacement() {
        let mut d = store();
        let broken = TALKING_CHARACTER_TEMPLATE.replacen("to player", "to playr", 1);
        d.apply(
            REL,
            None,
            ScriptOp::Text {
                span: None,
                text: broken,
            },
            false,
        )
        .unwrap();
        let diag = d.documents[REL]
            .compile
            .diagnostics
            .iter()
            .find(|g| g.quick_fix.is_some())
            .expect("a typo with a fix")
            .span;
        let wrong = Span {
            start: 0,
            end: 1,
            ..diag
        };
        let refused = d
            .apply(REL, None, ScriptOp::QuickFix { span: wrong }, false)
            .unwrap_err();
        assert_eq!(refused.code, "script_no_quick_fix");
        assert_eq!(
            refused.expected,
            Some(format!("{}..{}", diag.start, diag.end))
        );
        d.apply(REL, None, ScriptOp::QuickFix { span: diag }, false)
            .unwrap();
        assert_eq!(d.documents[REL].source, TALKING_CHARACTER_TEMPLATE);
    }

    #[test]
    fn a_refused_edit_says_why_and_changes_nothing() {
        let mut d = store();
        let r0 = rev(&d);
        let before = d.documents[REL].source.clone();
        let code = |d: &mut ScriptDrafts, expected, op| {
            d.apply(REL, expected, op, false).unwrap_err().code
        };
        let stale = code(&mut d, Some(r0 + 1_000_000), ScriptOp::Undo);
        assert_eq!(stale, "revision_conflict");
        assert_eq!(code(&mut d, None, ScriptOp::Undo), "script_nothing_to_undo");
        assert_eq!(code(&mut d, None, ScriptOp::Redo), "script_nothing_to_redo");
        let len = u32::try_from(before.len()).unwrap();
        let past = ScriptOp::Text {
            span: Some((len, len + 1)),
            text: String::new(),
        };
        assert_eq!(code(&mut d, None, past), "script_span_invalid");
        let backwards = ScriptOp::Text {
            span: Some((5, 4)),
            text: String::new(),
        };
        assert_eq!(code(&mut d, None, backwards), "script_span_invalid");
        let nowhere = Span {
            start: 1,
            end: 2,
            line: 1,
            col: 2,
            end_line: 1,
            end_col: 3,
        };
        let say = ScriptOp::CardSay {
            span: nowhere,
            text: "x".into(),
        };
        assert_eq!(code(&mut d, None, say), "script_card_not_found");
        let flip = ScriptOp::CardBool {
            span: nowhere,
            value: true,
        };
        assert_eq!(code(&mut d, None, flip), "script_card_not_found");
        let append = ScriptOp::CardAppend {
            handler: nowhere,
            text: "x".into(),
        };
        assert_eq!(code(&mut d, None, append), "script_card_not_found");
        let cap = usize::try_from(crate::scene_play::MAX_SCRIPT_BYTES).unwrap();
        let huge = ScriptOp::Text {
            span: None,
            text: "#".repeat(cap + 1),
        };
        let refused = d.apply(REL, None, huge, false).unwrap_err();
        assert_eq!(refused.code, "script_too_large");
        assert_eq!(refused.actual, Some((cap + 1).to_string()));
        let missing = d.apply("behaviors/none.pscript", None, ScriptOp::Undo, false);
        assert_eq!(missing.unwrap_err().code, "script_not_held");
        assert_eq!(d.documents[REL].source, before);
        assert_eq!(rev(&d), r0, "a refusal takes no revision");

        // Cards from before an edit that does not parse are not edited.
        d.apply(
            REL,
            None,
            ScriptOp::Text {
                span: None,
                text: "object".into(),
            },
            false,
        )
        .unwrap();
        let say = first_say(&store());
        assert_eq!(
            code(
                &mut d,
                None,
                ScriptOp::CardSay {
                    span: say,
                    text: "x".into()
                }
            ),
            "script_cards_stale"
        );
    }

    #[test]
    fn a_dry_run_shows_the_result_and_holds_nothing() {
        let mut d = store();
        let r0 = rev(&d);
        let broken = TALKING_CHARACTER_TEMPLATE.replacen("to player", "to playr", 1);
        let out = d
            .apply(
                REL,
                Some(r0),
                ScriptOp::Text {
                    span: None,
                    text: broken.clone(),
                },
                true,
            )
            .unwrap();
        assert!(out.changed);
        assert_eq!(out.document.source, broken);
        assert!(out.document.error_count() > 0, "the would-be diagnostics");
        assert_eq!(d.documents[REL].source, TALKING_CHARACTER_TEMPLATE);
        assert_eq!(rev(&d), r0);
        assert_eq!(d.documents[REL].undo_len(), 0);
        let same = d
            .apply(
                REL,
                Some(r0),
                ScriptOp::Text {
                    span: None,
                    text: TALKING_CHARACTER_TEMPLATE.into(),
                },
                false,
            )
            .unwrap();
        assert!(!same.changed, "the same text is no edit");
        assert_eq!(rev(&d), r0);
    }

    #[test]
    fn a_script_opened_again_never_reuses_a_revision() {
        let mut d = store();
        d.apply(
            REL,
            None,
            ScriptOp::Text {
                span: None,
                text: "object A\nend\n".into(),
            },
            false,
        )
        .unwrap();
        let edited = rev(&d);
        d.documents.remove(REL);
        let doc = ScriptDocument::new(REL, TALKING_CHARACTER_TEMPLATE, true, &d.behavior_registry);
        d.documents.insert(REL.to_owned(), doc);
        assert!(
            rev(&d) > edited,
            "a revision an agent planned against is never seen again"
        );
        let refused = d
            .apply(REL, Some(edited), ScriptOp::Undo, false)
            .unwrap_err();
        assert_eq!(refused.code, "revision_conflict");
    }

    /// An event and the starter snippets go in as Studio's Cards view puts them; a trigger the
    /// registry lacks, one handled already and a script that does not parse are refused with their
    /// codes, changing nothing. (An object `end` sharing its line does not parse either, so
    /// `script_object_unterminated` stays a guard on the text Studio's menu writes.)
    #[test]
    fn add_event_and_snippets_are_checked_edits() {
        let mut d = store();
        d.apply(
            REL,
            None,
            ScriptOp::Text {
                span: None,
                text: "object Npc\n  on interact(player)\n  end\nend\n".into(),
            },
            false,
        )
        .unwrap();
        d.apply(
            REL,
            None,
            ScriptOp::AddEvent {
                trigger: "patina.enter_zone".into(),
            },
            false,
        )
        .unwrap();
        let src = d.documents[REL].source.clone();
        assert!(
            src.ends_with("  end\n  on enter_zone(player)\n  end\nend\n"),
            "{src}"
        );
        let code = |d: &mut ScriptDrafts, op: ScriptOp| {
            let before = d.documents[REL].clone();
            let code = d.apply(REL, None, op, false).unwrap_err().code;
            assert_eq!(d.documents[REL].source, before.source, "{code}");
            assert_eq!(d.documents[REL].draft_rev, before.draft_rev, "{code}");
            code
        };
        let event = |t: &str| ScriptOp::AddEvent { trigger: t.into() };
        assert_eq!(code(&mut d, event("enter_zone")), "script_event_exists");
        assert_eq!(code(&mut d, event("nope")), "script_trigger_unknown");
        d.apply(REL, None, ScriptOp::Snippet(Snippet::Say), false)
            .unwrap();
        assert!(
            d.documents[REL]
                .source
                .contains("    say \"Hello there!\" to player\n  end\nend")
        );
        d.apply(
            REL,
            None,
            ScriptOp::Text {
                span: None,
                text: "object Npc\n  on".into(),
            },
            false,
        )
        .unwrap();
        assert_eq!(
            code(&mut d, event("patina.ui_action")),
            "script_cards_stale"
        );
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
