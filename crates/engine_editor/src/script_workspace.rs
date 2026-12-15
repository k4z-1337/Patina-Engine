//! Headless-testable Patina Script workspace state (`Cards | Text`, `Outline | Problems`,
//! reversible `.pscript` buffer undo/redo, `Draft`/`Saved`/`Running` revision tracking,
//! `SetEntityBehaviorCommand` scene attachment, and offline `F1` manual with disposable `Run example`).

use std::any::Any;
use std::collections::BTreeMap;
#[cfg(not(target_family = "wasm"))]
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use engine_scene::{
    ComponentRegistry, EditorCommand, PrefabRegistry, SceneDocument, SceneEntityId, SceneSdkError,
};
use engine_script::{
    BehaviorRegistry, CompileResult, DiagnosticSeverity, EMPTY_SCRIPT_TEMPLATE, EventCardGroup,
    ExecutionLimits, InteractionIntent, MILESTONE_LEDGER_TEMPLATE, ManualEntry, QuickFix,
    STEWARD_TRIAL_TEMPLATE, ScriptDiagnostic, ScriptRuntime, Span, TALKING_CHARACTER_TEMPLATE,
    TOGGLE_MARKER_TEMPLATE, append_say_card_to_handler, apply_card_bool_toggle,
    apply_card_say_edit, build_cards_from_ast, compile_package, compile_pscript,
};
use serde_json::{Value, json};

/// Active central workspace surface in Patina Studio (`<- Map` vs `Script`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WorkspaceSurface {
    /// Scene map canvas (`Tiles | Place | Inspector`).
    #[default]
    Map,
    /// Dual-view `.pscript` behavior workspace (`Cards | Text` + `Outline | Problems` + `Help F1`).
    Script,
}

/// Active projection inside the Script Workspace (`docs/design/studio-script-editor.md` §One script, two views).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScriptViewMode {
    /// Structured event & action cards editing the underlying `.pscript` source spans.
    #[default]
    Cards,
    /// Full `.pscript` code view with line numbers, diagnostics, and inline `QuickFix`.
    Text,
}

/// Left sidebar tab inside the Script Workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScriptLeftTab {
    /// Attached owner card, parameters, remembered state, events, procedures, and starter snippets.
    #[default]
    Outline,
    /// Script & scene errors/warnings with 1-click span focus.
    Problems,
}

/// Built-in starter behavior templates offered by `+ Add behavior` in the Inspector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BehaviorTemplateKind {
    /// Greets visitors once, then shares a repeat hint (`TALKING_CHARACTER_TEMPLATE`).
    TalkingCharacter,
    /// Gated 3v3 steward trial with 5 guard rules & safe loss retry (`STEWARD_TRIAL_TEMPLATE`).
    StewardTrial,
    /// Seen-based 4-zone milestone ledger (`MILESTONE_LEDGER_TEMPLATE`).
    MilestoneLedger,
    /// Seen-gated approach road tease with Ledger-complete priority (`APPROACH_ANCHOR_TEMPLATE`).
    ApproachAnchor,
    /// 3-click looping turn-back signpost (`APPROACH_SIGNPOST_TEMPLATE`).
    ApproachSignpost,
    /// Coin-checked solo/bundle supply counter (`SUPPLY_COUNTER_TEMPLATE`).
    SupplyCounter,
    /// Free, ungated rest waystation (`REST_WAYSTATION_TEMPLATE`).
    RestWaystation,
    /// Safe-hub party / roster gate with 8 creator fields & 3 beats (`ROSTER_GATE_TEMPLATE`).
    RosterGate,
    /// Reusable "While You Were Away" 5-section reconnect digest (`RECONNECT_DIGEST_TEMPLATE`).
    ReconnectDigest,
    /// Reusable game-agnostic "Errand / Notice Board" recipe (`ERRAND_NOTICE_BOARD_TEMPLATE`).
    ErrandNoticeBoard,
    /// Reusable game-agnostic "Practice Trial / Tactical Challenge" recipe (`PRACTICE_TRIAL_TEMPLATE`).
    PracticeTrial,
    /// Toggles an interactive sign/waystone on and off (`TOGGLE_MARKER_TEMPLATE`).
    ToggleMarker,
    /// Minimal valid `object` skeleton (`EMPTY_SCRIPT_TEMPLATE`).
    EmptyScript,
}

impl BehaviorTemplateKind {
    /// Ordered list of all built-in starter behavior templates.
    pub const ALL: [Self; 13] = [
        Self::TalkingCharacter,
        Self::StewardTrial,
        Self::MilestoneLedger,
        Self::ApproachAnchor,
        Self::ApproachSignpost,
        Self::SupplyCounter,
        Self::RestWaystation,
        Self::RosterGate,
        Self::ReconnectDigest,
        Self::ErrandNoticeBoard,
        Self::PracticeTrial,
        Self::ToggleMarker,
        Self::EmptyScript,
    ];

    /// Human-friendly picker title.
    pub const fn label(self) -> &'static str {
        match self {
            Self::TalkingCharacter => "Talking character",
            Self::StewardTrial => "Gated 3v3 trial",
            Self::MilestoneLedger => "Milestone ledger",
            Self::ApproachAnchor => "Approach anchor",
            Self::ApproachSignpost => "Approach signpost",
            Self::SupplyCounter => "Supply counter",
            Self::RestWaystation => "Rest waystation",
            Self::RosterGate => "Party / Roster gate",
            Self::ReconnectDigest => "Reconnect digest",
            Self::ErrandNoticeBoard => "Errand / Notice Board",
            Self::PracticeTrial => "Practice Trial / Tactical Challenge",
            Self::ToggleMarker => "Toggle a marker",
            Self::EmptyScript => "Empty script",
        }
    }

    /// Short description shown in the `+ Add behavior` menu.
    pub const fn summary(self) -> &'static str {
        match self {
            Self::TalkingCharacter => "Says a welcome line once, then a repeat hint.",
            Self::StewardTrial => "3v3 challenge gated on chain + free roam, 1x first-win reward.",
            Self::MilestoneLedger => "Stamps seen zone milestones up to completion.",
            Self::ApproachAnchor => "Seen-gated road tease with Ledger priority & 0 grants.",
            Self::ApproachSignpost => "3-line signpost cycle (back, rest, unopened notice).",
            Self::SupplyCounter => "Stock + coin check before spend; all-or-nothing bundle.",
            Self::RestWaystation => "Free rest point with zero coin gate and zero quest flags.",
            Self::RosterGate => "Two-pane squad & page swap gate with read-only inspect.",
            Self::ReconnectDigest => "Fixed 5-section While You Were Away panel & resume button.",
            Self::ErrandNoticeBoard => {
                "Board object with offer, accept, return states & read-only log line."
            }
            Self::PracticeTrial => {
                "Prep check, staged practice bouts, safe exit & read-only log line."
            }
            Self::ToggleMarker => "Switches a sign or waystone on and off when inspected.",
            Self::EmptyScript => "Blank object ready for custom state and events.",
        }
    }

    /// Default project-relative `.pscript` path for this template.
    pub const fn default_asset_path(self) -> &'static str {
        match self {
            Self::TalkingCharacter => "behaviors/guide.pscript",
            Self::StewardTrial => "behaviors/steward_trial.pscript",
            Self::MilestoneLedger => "behaviors/milestone_ledger.pscript",
            Self::ApproachAnchor => "behaviors/approach_anchor.pscript",
            Self::ApproachSignpost => "behaviors/approach_signpost.pscript",
            Self::SupplyCounter => "behaviors/supply_counter.pscript",
            Self::RestWaystation => "behaviors/rest_waystation.pscript",
            Self::RosterGate => "behaviors/roster_gate.pscript",
            Self::ReconnectDigest => "behaviors/reconnect_digest.pscript",
            Self::ErrandNoticeBoard => "behaviors/errand_notice_board.pscript",
            Self::PracticeTrial => "behaviors/practice_trial.pscript",
            Self::ToggleMarker => "behaviors/toggle_marker.pscript",
            Self::EmptyScript => "behaviors/custom_behavior.pscript",
        }
    }

    /// Starter `.pscript` source text.
    pub const fn template_source(self) -> &'static str {
        match self {
            Self::TalkingCharacter => TALKING_CHARACTER_TEMPLATE,
            Self::StewardTrial => STEWARD_TRIAL_TEMPLATE,
            Self::MilestoneLedger => MILESTONE_LEDGER_TEMPLATE,
            Self::ApproachAnchor => engine_script::APPROACH_ANCHOR_TEMPLATE,
            Self::ApproachSignpost => engine_script::APPROACH_SIGNPOST_TEMPLATE,
            Self::SupplyCounter => engine_script::SUPPLY_COUNTER_TEMPLATE,
            Self::RestWaystation => engine_script::REST_WAYSTATION_TEMPLATE,
            Self::RosterGate => engine_script::ROSTER_GATE_TEMPLATE,
            Self::ReconnectDigest => engine_script::RECONNECT_DIGEST_TEMPLATE,
            Self::ErrandNoticeBoard => engine_script::ERRAND_NOTICE_BOARD_TEMPLATE,
            Self::PracticeTrial => engine_script::PRACTICE_TRIAL_TEMPLATE,
            Self::ToggleMarker => TOGGLE_MARKER_TEMPLATE,
            Self::EmptyScript => EMPTY_SCRIPT_TEMPLATE,
        }
    }
}

/// Reversible `EditorCommand` that attaches, updates, or removes `"patina.behavior"` on a `SceneEntityId`.
///
/// Studio no longer uses it: its attach and detach run the shared `component.remove` and
/// `component.set` edits MCP sends. It stays public for code that builds it.
#[derive(Debug, Clone)]
pub struct SetEntityBehaviorCommand {
    entity_id: SceneEntityId,
    new_behavior: Option<Value>,
    prev_behavior: Option<Value>,
    has_captured_prev: bool,
    label_text: String,
}

impl SetEntityBehaviorCommand {
    /// Attaches `"patina.behavior"` pointing to `asset_path` on `entity_id`.
    pub fn attach(entity_id: SceneEntityId, asset_path: impl Into<String>) -> Self {
        let asset = asset_path.into();
        Self {
            entity_id,
            new_behavior: Some(json!({ "asset": asset })),
            prev_behavior: None,
            has_captured_prev: false,
            label_text: format!("Attach behavior `{asset}` to #{}", entity_id.0),
        }
    }

    /// Removes `"patina.behavior"` from `entity_id`.
    pub fn detach(entity_id: SceneEntityId) -> Self {
        Self {
            entity_id,
            new_behavior: None,
            prev_behavior: None,
            has_captured_prev: false,
            label_text: format!("Remove behavior from #{}", entity_id.0),
        }
    }
}

impl EditorCommand for SetEntityBehaviorCommand {
    fn label(&self) -> &str {
        &self.label_text
    }

    fn apply(
        &mut self,
        doc: &mut SceneDocument,
        _registry: &ComponentRegistry,
        _prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        let rec = doc
            .entities
            .get_mut(&self.entity_id)
            .ok_or(SceneSdkError::UnknownEntity(self.entity_id.0))?;
        if !self.has_captured_prev {
            self.prev_behavior = rec.components.get("patina.behavior").cloned();
            self.has_captured_prev = true;
        }
        match &self.new_behavior {
            Some(val) => {
                rec.components
                    .insert("patina.behavior".to_owned(), val.clone());
            }
            None => {
                rec.components.remove("patina.behavior");
            }
        }
        Ok(())
    }

    fn undo(
        &mut self,
        doc: &mut SceneDocument,
        _registry: &ComponentRegistry,
        _prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        let rec = doc
            .entities
            .get_mut(&self.entity_id)
            .ok_or(SceneSdkError::UnknownEntity(self.entity_id.0))?;
        match &self.prev_behavior {
            Some(val) => {
                rec.components
                    .insert("patina.behavior".to_owned(), val.clone());
            }
            None => {
                rec.components.remove("patina.behavior");
            }
        }
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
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
pub(crate) enum ScriptOnDisk {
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
    pub(crate) on_disk: ScriptOnDisk,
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
    pub(crate) fn found_on_disk(&mut self, text: &str) {
        self.on_disk = ScriptOnDisk::text(text);
    }

    /// For a draft Studio made without reading its file (a starter template, Files' editable
    /// copy): records what is at its path under `root` now, so a script another host makes or
    /// changes there before this draft is saved is not written over. A draft whose file Studio
    /// already read or wrote keeps that record.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn expect_file_under(&mut self, root: &Path) {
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
    pub(crate) fn changed_on_disk(&self, path: &Path) -> Result<bool, String> {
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
            .and_then(|bytes| crate::draft_recovery::write(path, &bytes))
    }

    /// Which copy of the script this is: a script text box starts afresh when the copy it shows
    /// changes (another script, a script of another project or loaded again, or this one after
    /// a Discard), so its undo never brings back another copy's text or discarded text. Edits,
    /// saving and a rename keep the copy.
    pub fn copy_id(&self) -> u64 {
        self.copy_id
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
        crate::draft_recovery::remove(&path);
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

/// Isolated disposable preview used by `Run example` in the offline `F1` Help manual.
/// Never touches project files, `SceneDocument`, or `UndoStack`!
pub struct DisposableManualPreview {
    /// Symbol whose example is running (`"say"`, `"on interact"`, etc.).
    pub symbol: String,
    /// Example `.pscript` snippet executed in isolation.
    pub example_source: String,
    /// Sandboxed `ScriptRuntime` with strict caps.
    runtime: ScriptRuntime,
    /// Current tick in the throwaway preview.
    pub tick: u64,
    /// Next interaction sequence.
    next_seq: u64,
    /// Latest speaker name (`"Rowan"`).
    pub speaker: String,
    /// Latest dialogue line produced by the disposable example (`None` if no cue emitted yet).
    pub latest_line: Option<String>,
    /// Full log of lines shown in this throwaway preview.
    pub history: Vec<String>,
}

impl DisposableManualPreview {
    /// Compiles and runs `entry.example_pscript` once in a sandboxed throwaway `ScriptRuntime`.
    pub fn start(entry: &ManualEntry, registry: &BehaviorRegistry) -> Result<Self, String> {
        let compiled = compile_pscript("manual/example.pscript", &entry.example_pscript, registry);
        let Some(artifact) = compiled.artifact else {
            let msg = compiled
                .diagnostics
                .first()
                .map(|d| d.message.clone())
                .unwrap_or_else(|| "Example failed to compile.".to_owned());
            return Err(msg);
        };

        let mut runtime = ScriptRuntime::new().with_limits(ExecutionLimits {
            max_instructions: 1_000,
            max_call_depth: 8,
            max_effects_per_invocation: 32,
            max_timers_per_instance: 16,
        });
        runtime.register_behavior(artifact);
        runtime.register_session("manual_viewer", 1);
        runtime.spawn_instance(100, "manual/example.pscript", BTreeMap::new())?;

        let mut preview = Self {
            symbol: entry.symbol.clone(),
            example_source: entry.example_pscript.clone(),
            runtime,
            tick: 1,
            next_seq: 1,
            speaker: "Rowan".to_owned(),
            latest_line: None,
            history: Vec::new(),
        };
        preview.interact_again();
        Ok(preview)
    }

    /// Triggers another `interact(player)` event inside the disposable preview.
    pub fn interact_again(&mut self) {
        let seq = self.next_seq;
        self.next_seq += 1;
        let out = self.runtime.step_tick(
            self.tick,
            &[InteractionIntent {
                session: "manual_viewer".to_owned(),
                sequence: seq,
                target: 100,
            }],
            None,
        );
        self.tick += 1;
        for cue in out.dialogue {
            self.latest_line = Some(cue.text.clone());
            self.history.push(cue.text);
        }
        // Also step 2 follow-up ticks in case the example demonstrates `after 2 ticks emit ...`!
        for _ in 0..2 {
            let timer_out = self.runtime.step_tick(self.tick, &[], None);
            self.tick += 1;
            for cue in timer_out.dialogue {
                self.latest_line = Some(cue.text.clone());
                self.history.push(cue.text);
            }
        }
    }
}

/// Studio-wide `.pscript` workspace, multi-file package compiler, and offline `F1` manual state.
pub struct ScriptWorkspaceState {
    /// Active central surface (`Map` or `Script`).
    pub surface: WorkspaceSurface,
    /// `Cards` vs `Text` mode inside `WorkspaceSurface::Script`.
    pub view_mode: ScriptViewMode,
    /// `Outline` vs `Problems` left sidebar tab.
    pub left_tab: ScriptLeftTab,
    /// Currently open `.pscript` asset path (`Some("behaviors/guide.pscript")`).
    pub active_script: Option<String>,
    /// Scene entity whose Inspector opened the current script (`Some(rowan_id)`).
    pub owner_entity: Option<SceneEntityId>,
    /// Project `.pscript` documents keyed by normalized relative path.
    pub documents: BTreeMap<String, ScriptDocument>,
    /// Frozen game-agnostic `BehaviorRegistry` (`patina.interact`, `patina.show_dialogue`, etc.).
    pub behavior_registry: BehaviorRegistry,
    /// Bundled offline `F1` manual pages.
    pub manual_entries: Vec<ManualEntry>,
    /// Whether the right-hand offline `Help (F1)` drawer is open in the Script Workspace.
    pub help_open: bool,
    /// Compact layouts keep the outline visible until the author explicitly opens Help.
    pub(crate) compact_help_open: bool,
    /// Search query in the offline `Help (F1)` manual.
    pub help_query: String,
    /// Currently displayed `ManualEntry::symbol` (`"say"`, `"on interact"`, etc.).
    pub selected_manual_symbol: String,
    /// Active disposable `Run example` preview inside `Help (F1)`.
    pub example_preview: Option<DisposableManualPreview>,
    /// Preview/confirmation banner shown when `Copy to project` is clicked (`None` until requested).
    pub pending_copy_snippet: Option<(String, String)>,
    /// Synchronized span selection across `Cards`, `Text`, `Outline`, and `Problems`.
    pub selected_span: Option<Span>,
    /// One-shot request to select & scroll `Span` into view inside the `TextEdit::multiline` editor (`#314`).
    pub reveal_span_in_text: Option<Span>,
    /// Index of the focused diagnostic in the active `ScriptDocument`.
    pub selected_diagnostic: Option<usize>,
    /// Red banner displayed when cold `Play (F5)` is blocked by a compile error.
    pub blocked_play_banner: Option<String>,
    /// Find & Replace bar visibility in `Text` view (`Ctrl+F`).
    pub find_open: bool,
    /// Find search term.
    pub find_query: String,
    /// Replace text.
    pub replace_query: String,
    /// Adjustable code & card font size (`12.0..=22.0`, default `15.0`).
    pub font_size_px: f32,
    /// The project folder drafts were last loaded from or recovered into, where their
    /// crash-recovery files live.
    #[cfg(not(target_family = "wasm"))]
    recovery_root: Option<std::path::PathBuf>,
    /// Scripts whose unsaved draft was restored from a crash-recovery file on load, for Studio
    /// to report. Drained by the caller.
    pub recovered_drafts: Vec<String>,
    /// Scripts a save left alone because another host changed their file since Studio read it
    /// and Studio's copy had no unsaved edits, for Studio to log.
    #[cfg(not(target_family = "wasm"))]
    kept_newer: Vec<String>,
}

// A script's crash-recovery file is shared with MCP's `script_read`, which reads it as
// Studio's load does (`engine_sprite::project_checks::open_script`).
#[cfg(not(target_family = "wasm"))]
use engine_scene::document::ScriptRecovery;

impl Default for ScriptWorkspaceState {
    fn default() -> Self {
        Self::new_with_sample()
    }
}

impl ScriptWorkspaceState {
    /// Initializes the Script Workspace with `BehaviorRegistry::with_patina_defaults()`,
    /// the offline manual, and a clean starter `"behaviors/guide.pscript"` asset.
    pub fn new_with_sample() -> Self {
        let mut behavior_registry = BehaviorRegistry::with_patina_defaults();
        behavior_registry.freeze();
        let manual_entries = behavior_registry.offline_manual();

        let mut documents = BTreeMap::new();
        let sample_doc = ScriptDocument::new(
            "behaviors/guide.pscript",
            TALKING_CHARACTER_TEMPLATE,
            true,
            &behavior_registry,
        );
        documents.insert("behaviors/guide.pscript".to_owned(), sample_doc);

        Self {
            surface: WorkspaceSurface::Map,
            view_mode: ScriptViewMode::Cards,
            left_tab: ScriptLeftTab::Outline,
            active_script: Some("behaviors/guide.pscript".to_owned()),
            owner_entity: None,
            documents,
            behavior_registry,
            manual_entries,
            help_open: true,
            compact_help_open: false,
            help_query: String::new(),
            selected_manual_symbol: "say".to_owned(),
            example_preview: None,
            pending_copy_snippet: None,
            selected_span: None,
            reveal_span_in_text: None,
            selected_diagnostic: None,
            blocked_play_banner: None,
            find_open: false,
            find_query: String::new(),
            replace_query: String::new(),
            font_size_px: 15.0,
            #[cfg(not(target_family = "wasm"))]
            recovery_root: None,
            recovered_drafts: Vec::new(),
            #[cfg(not(target_family = "wasm"))]
            kept_newer: Vec::new(),
        }
    }

    /// Write a crash-recovery file for every unsaved script draft under `root`. Returns one
    /// message per draft that could not be written.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn write_recovery_under(&mut self, root: &Path) -> Vec<String> {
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

    /// Holds `doc`, a draft Studio made without reading its file, recording what is at its path
    /// in the project the held scripts belong to ([`ScriptDocument::expect_file_under`]).
    fn hold_new_draft(&mut self, doc: ScriptDocument) {
        #[cfg(not(target_family = "wasm"))]
        let mut doc = doc;
        #[cfg(not(target_family = "wasm"))]
        if let Some(root) = &self.recovery_root {
            doc.expect_file_under(root);
        }
        self.documents.insert(doc.asset_path.clone(), doc);
    }

    /// Scripts a save left alone because their file changed on disk since Studio read it and
    /// Studio's copy had no unsaved edits; Studio logs them.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn take_kept_newer(&mut self) -> Vec<String> {
        std::mem::take(&mut self.kept_newer)
    }

    /// Remove `rel`'s crash-recovery file: its draft was saved or discarded.
    pub(crate) fn forget_recovery(&self, rel: &str) {
        #[cfg(not(target_family = "wasm"))]
        if let Some(path) = self
            .recovery_root
            .as_deref()
            .and_then(|root| engine_scene::project_path::confined_join(root, rel).ok())
        {
            crate::draft_recovery::remove(&path);
        }
        #[cfg(target_family = "wasm")]
        let _ = rel;
    }

    /// Borrows the currently open `ScriptDocument`.
    pub fn active_doc(&self) -> Option<&ScriptDocument> {
        let path = self.active_script.as_deref()?;
        self.documents.get(path)
    }

    /// Mutably borrows the currently open `ScriptDocument`.
    pub fn active_doc_mut(&mut self) -> Option<&mut ScriptDocument> {
        let path = self.active_script.clone()?;
        self.documents.get_mut(&path)
    }

    /// True if any `.pscript` document has unsaved draft changes.
    pub fn has_dirty_scripts(&self) -> bool {
        self.documents.values().any(ScriptDocument::is_dirty)
    }

    /// Applies the project-level Discard decision to surviving script buffers.
    pub(crate) fn discard_dirty_drafts(&mut self) {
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

    /// Re-links all `.pscript` documents together via `compile_package` so `extends` inheritance
    /// and transitive `artifact_hash` invalidation stay synchronized across files!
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

    /// The `asset_path` [`Self::ensure_template_script`] uses for `template`.
    pub fn template_script_path(
        &self,
        template: BehaviorTemplateKind,
        preferred_slug: Option<&str>,
    ) -> String {
        match (template, preferred_slug) {
            (BehaviorTemplateKind::TalkingCharacter, Some(slug)) if !slug.is_empty() => {
                format!("behaviors/{slug}.pscript")
            }
            _ => template.default_asset_path().to_owned(),
        }
    }

    /// Ensures a `.pscript` document exists for `template` (allocating a fresh path if needed when
    /// `EmptyScript` or `ToggleMarker` is chosen) and returns its `asset_path`.
    pub fn ensure_template_script(
        &mut self,
        template: BehaviorTemplateKind,
        preferred_slug: Option<&str>,
    ) -> String {
        let base_path = self.template_script_path(template, preferred_slug);
        if !self.documents.contains_key(&base_path) {
            let doc = ScriptDocument::new(
                base_path.clone(),
                template.template_source(),
                false,
                &self.behavior_registry,
            );
            self.hold_new_draft(doc);
            self.recompile_all_package();
        }
        base_path
    }

    /// Opens `asset_path` inside `WorkspaceSurface::Script` beside/in place of the Map.
    /// A path outside the project is refused: nothing opens, and a warning is logged.
    pub fn open_script(&mut self, asset_path: &str, owner: Option<SceneEntityId>) {
        if let Err(reason) = engine_scene::project_path::validate_rel(asset_path) {
            log::warn!("Not opening script `{asset_path}`: {reason}.");
            return;
        }
        if !self.documents.contains_key(asset_path) {
            let doc = ScriptDocument::new(
                asset_path.to_owned(),
                TALKING_CHARACTER_TEMPLATE,
                false,
                &self.behavior_registry,
            );
            self.hold_new_draft(doc);
            self.recompile_all_package();
        }
        self.active_script = Some(asset_path.to_owned());
        if owner.is_some() {
            self.owner_entity = owner;
        }
        self.surface = WorkspaceSurface::Script;
    }

    /// Returns whether the offline `Help (F1)` manual should be shown (`compact` layouts default closed).
    pub fn help_visible(&self, compact: bool) -> bool {
        if compact {
            self.compact_help_open
        } else {
            self.help_open
        }
    }

    /// Sets both wide and compact `Help (F1)` visibility flags.
    pub fn set_help_open(&mut self, open: bool) {
        self.help_open = open;
        self.compact_help_open = open;
    }

    /// Switches to `ScriptViewMode::Text` and queues selecting + scrolling to `span` (`#314`).
    pub fn reveal_span_in_text_editor(&mut self, span: Span) {
        self.selected_span = Some(span);
        self.reveal_span_in_text = Some(span);
        self.view_mode = ScriptViewMode::Text;
    }

    /// Opens the offline `F1` Help panel focused on `symbol` (falling back to `"say"` if unknown).
    pub fn open_help_for_symbol(&mut self, symbol: &str) {
        self.set_help_open(true);
        let normalized = symbol.trim();
        if let Some(found) = self
            .manual_entries
            .iter()
            .find(|m| m.symbol.eq_ignore_ascii_case(normalized) || normalized.contains(&m.symbol))
        {
            self.selected_manual_symbol = found.symbol.clone();
        }
    }

    /// Runs the currently selected `ManualEntry` inside a throwaway `DisposableManualPreview`!
    pub fn run_selected_manual_example(&mut self) -> Result<(), String> {
        let Some(entry) = self
            .manual_entries
            .iter()
            .find(|m| m.symbol == self.selected_manual_symbol)
            .cloned()
        else {
            return Err("No manual entry selected.".to_owned());
        };
        let preview = DisposableManualPreview::start(&entry, &self.behavior_registry)?;
        self.example_preview = Some(preview);
        Ok(())
    }

    /// Stages a `Copy to project` preview (`destination_path, example_source`) without mutating files until confirmed!
    pub fn request_copy_manual_example_to_project(&mut self) {
        if let Some(entry) = self
            .manual_entries
            .iter()
            .find(|m| m.symbol == self.selected_manual_symbol)
        {
            let slug: String = entry
                .symbol
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() {
                        c.to_ascii_lowercase()
                    } else {
                        '_'
                    }
                })
                .collect();
            let dest = format!("behaviors/example_{slug}.pscript");
            self.pending_copy_snippet = Some((dest, entry.example_pscript.clone()));
        }
    }

    /// Confirms importing the staged manual example as a project `.pscript` asset.
    pub fn confirm_copy_manual_example(&mut self) -> Option<String> {
        let (dest, src) = self.pending_copy_snippet.take()?;
        let doc = ScriptDocument::new(dest.clone(), src, false, &self.behavior_registry);
        self.hold_new_draft(doc);
        self.recompile_all_package();
        Some(dest)
    }

    /// Resolves the project root directory beside a `*.scene.json` file:
    /// checks ancestor directories for `patina.project.json`, or strips `scenes` / `Maps` / `maps`.
    #[cfg(not(target_family = "wasm"))]
    pub fn project_root_for_scene(scene_path: &Path) -> PathBuf {
        let parent = scene_path.parent().unwrap_or_else(|| Path::new("."));
        let mut anc = Some(parent);
        for _ in 0..4 {
            let Some(dir) = anc else { break };
            if dir.join("patina.project.json").exists() {
                return dir.to_path_buf();
            }
            anc = dir.parent();
        }
        if parent
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| matches!(n.to_ascii_lowercase().as_str(), "scenes" | "maps"))
        {
            parent.parent().unwrap_or(parent).to_path_buf()
        } else {
            parent.to_path_buf()
        }
    }

    /// Loads `<root>/patina.project.json` if present, updating `self.behavior_registry` & `self.manual_entries`
    /// and returning the parsed `engine_script::ScriptProjectManifest`.
    #[cfg(not(target_family = "wasm"))]
    pub fn load_project_manifest_from(
        &mut self,
        root: &Path,
    ) -> Option<engine_script::ScriptProjectManifest> {
        let text = crate::project_files::read_project_manifest(root)?;
        let (reg, manifest) = BehaviorRegistry::from_project_manifest_json(&text).ok()?;
        self.manual_entries = reg.offline_manual();
        self.behavior_registry = reg;
        self.recompile_all_package();
        Some(manifest)
    }

    /// Writes all dirty or scene-referenced `.pscript` drafts (including incomplete work with errors!)
    /// to disk under `project_root_for_scene(scene_path)`.
    #[cfg(not(target_family = "wasm"))]
    pub fn save_all_drafts_near(
        &mut self,
        scene_path: &Path,
        referenced_assets: &[String],
    ) -> Result<(), String> {
        self.save_all_drafts_under(
            &Self::project_root_for_scene(scene_path),
            referenced_assets,
            true,
            false,
        )
    }

    /// Saves a named script without changing sibling drafts.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn save_draft_under(&mut self, root: &Path, rel: &str) -> Result<(), String> {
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
    /// ([`ScriptDocument::save_under`]). A draft refused or failed does not stop the others:
    /// every one that can be saved is, and the refusals are returned together.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn save_all_drafts_under(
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
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn save_dirty_drafts_under(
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

    /// Loads any `.pscript` files referenced by `referenced_assets` from `project_root_for_scene(scene_path)`,
    /// preserving invalid/incomplete drafts intact!
    #[cfg(not(target_family = "wasm"))]
    pub fn load_referenced_drafts_near<'a>(
        &mut self,
        scene_path: &Path,
        referenced_assets: impl IntoIterator<Item = &'a str>,
    ) {
        let root = Self::project_root_for_scene(scene_path);
        self.load_referenced_drafts_from(&root, referenced_assets);
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn load_missing_drafts_from(&mut self, root: &Path, paths: &[String]) {
        let missing: Vec<_> = paths
            .iter()
            .filter(|path| !self.documents.contains_key(*path))
            .map(String::as_str)
            .collect();
        if !missing.is_empty() {
            self.load_referenced_drafts_from(root, missing);
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn load_referenced_drafts_from<'a>(
        &mut self,
        root: &Path,
        referenced_assets: impl IntoIterator<Item = &'a str>,
    ) {
        for rel in referenced_assets {
            // Read as MCP's `script_read`, validation and export read a script: inside the
            // project, not a link, within the size cap, UTF-8 text. One they refuse is not held,
            // so opening it, Play and Problems refuse it in their words.
            if let Ok(engine_sprite::project_checks::OpenedScript {
                text, recovered, ..
            }) = engine_sprite::project_checks::open_script(root, rel)
            {
                let mut doc =
                    ScriptDocument::new(rel.to_owned(), &text, true, &self.behavior_registry);
                doc.found_on_disk(&text);
                // A draft that was unsaved when Studio stopped comes back unsaved; the file on
                // disk is untouched until it is saved, and Discard returns to it.
                if let Some(source) = recovered {
                    doc.set_source(source, &self.behavior_registry);
                    self.recovered_drafts.push(rel.to_owned());
                }
                self.documents.insert(rel.to_owned(), doc);
            }
        }
        self.recovery_root = Some(root.to_path_buf());
        self.recompile_all_package();
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod recovery_tests {
    use super::*;
    use std::time::{Duration, SystemTime};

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

    fn loaded(root: &Path) -> ScriptWorkspaceState {
        let mut ws = ScriptWorkspaceState::new_with_sample();
        ws.documents.clear();
        ws.load_missing_drafts_from(root, &[REL.to_owned()]);
        ws
    }

    fn sidecar(root: &Path) -> std::path::PathBuf {
        engine_scene::document::autosave_path_for(&root.join(REL))
    }

    /// A script draft never recovers a copy swapped in after its check: only the checked one.
    /// Unix only, as the swap makes a link.
    #[cfg(unix)]
    #[test]
    fn a_script_draft_never_recovers_a_copy_swapped_in_after_its_check() {
        let dir = project();
        let root = dir.path();
        let body = |source: &str| {
            serde_json::to_string(&ScriptRecovery {
                asset: REL.to_owned(),
                source: source.to_owned(),
            })
            .unwrap()
        };
        let big = root.join("big.json");
        crate::draft_recovery::over_limit_copy(&big, &body("object Big\nend\n"));
        let swap = crate::draft_recovery::swap_after_check(&sidecar(root), &body(EDITED), &big);
        let mut offered = 0u32;
        // At least 5_000 tries, and on until the checked copy is read once, so the check above
        // has run however the threads are scheduled (bounded at a minute).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let mut tries = 0u32;
        while tries < 5_000 || (offered == 0 && std::time::Instant::now() < deadline) {
            tries = tries.saturating_add(1);
            if let Some(source) =
                engine_scene::document::read_script_recovery(root, REL, Some(ON_DISK))
            {
                assert_eq!(source, EDITED, "only the checked copy is recovered");
                offered += 1;
            }
        }
        drop(swap);
        assert!(offered > 0);
    }

    #[test]
    fn an_unsaved_script_draft_survives_a_crash_and_saving_clears_it() {
        let dir = project();
        let root = dir.path();
        let mut ws = loaded(root);
        let registry = ws.behavior_registry.clone();
        ws.documents
            .get_mut(REL)
            .unwrap()
            .set_source(EDITED.to_owned(), &registry);
        assert!(ws.write_recovery_under(root).is_empty());
        assert!(sidecar(root).is_file());

        // Studio stops without saving; the next session gets the draft back, still unsaved.
        let mut next = loaded(root);
        let doc = &next.documents[REL];
        assert_eq!(doc.source, EDITED);
        assert!(doc.is_dirty());
        assert_eq!(next.recovered_drafts, [REL]);
        assert_eq!(std::fs::read_to_string(root.join(REL)).unwrap(), ON_DISK);

        next.save_draft_under(root, REL).unwrap();
        assert!(!sidecar(root).exists());
        assert_eq!(std::fs::read_to_string(root.join(REL)).unwrap(), EDITED);
    }

    #[test]
    fn discarding_a_recovered_draft_returns_to_the_file_and_forgets_it() {
        let dir = project();
        let root = dir.path();
        let mut ws = loaded(root);
        let registry = ws.behavior_registry.clone();
        ws.documents
            .get_mut(REL)
            .unwrap()
            .set_source(EDITED.to_owned(), &registry);
        ws.write_recovery_under(root);
        let mut next = loaded(root);
        next.discard_dirty_drafts();
        assert_eq!(next.documents[REL].source, ON_DISK);
        assert!(!sidecar(root).exists());
        assert!(loaded(root).recovered_drafts.is_empty());
    }

    #[test]
    fn a_draft_older_than_the_script_or_for_another_script_is_ignored() {
        let dir = project();
        let root = dir.path();
        let body = |asset: &str| {
            serde_json::to_string(&ScriptRecovery {
                asset: asset.to_owned(),
                source: EDITED.to_owned(),
            })
            .unwrap()
        };
        std::fs::write(sidecar(root), body(REL)).unwrap();
        // The script was saved (by Studio or another editor) after the draft was written.
        let later = SystemTime::now() + Duration::from_secs(60);
        std::fs::File::options()
            .write(true)
            .open(root.join(REL))
            .unwrap()
            .set_modified(later)
            .unwrap();
        let ws = loaded(root);
        assert_eq!(ws.documents[REL].source, ON_DISK);
        assert!(ws.recovered_drafts.is_empty());

        // A recovery file copied from another script does not apply here.
        std::fs::write(sidecar(root), body("behaviors/other.pscript")).unwrap();
        std::fs::File::options()
            .write(true)
            .open(sidecar(root))
            .unwrap()
            .set_modified(later + Duration::from_secs(60))
            .unwrap();
        assert!(loaded(root).recovered_drafts.is_empty());
    }
}
