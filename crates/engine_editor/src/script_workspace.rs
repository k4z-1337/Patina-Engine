//! Headless-testable Patina Script workspace state (`Cards | Text`, `Outline | Problems`,
//! reversible `.pscript` buffer undo/redo, `Draft`/`Saved`/`Running` revision tracking,
//! `SetEntityBehaviorCommand` scene attachment, and offline `F1` manual with disposable `Run example`).

use std::any::Any;
use std::collections::BTreeMap;
#[cfg(not(target_family = "wasm"))]
use std::path::{Path, PathBuf};

use engine_scene::{
    ComponentRegistry, EditorCommand, PrefabRegistry, SceneDocument, SceneEntityId, SceneSdkError,
};
use engine_script::{
    BehaviorRegistry, EMPTY_SCRIPT_TEMPLATE, ExecutionLimits, InteractionIntent,
    MILESTONE_LEDGER_TEMPLATE, ManualEntry, STEWARD_TRIAL_TEMPLATE, ScriptRuntime, Span,
    TALKING_CHARACTER_TEMPLATE, TOGGLE_MARKER_TEMPLATE, compile_pscript,
};
use serde_json::{Value, json};

pub use engine_script::drafts::{ScriptDocument, ScriptDrafts};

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
    /// The held `.pscript` drafts and the behavior registry they compile against, shared with
    /// MCP ([`ScriptDrafts`]).
    pub drafts: ScriptDrafts,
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
}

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

        let sample_doc = ScriptDocument::new(
            "behaviors/guide.pscript",
            TALKING_CHARACTER_TEMPLATE,
            true,
            &behavior_registry,
        );
        let mut drafts = ScriptDrafts::new(behavior_registry);
        drafts
            .documents
            .insert("behaviors/guide.pscript".to_owned(), sample_doc);

        Self {
            surface: WorkspaceSurface::Map,
            view_mode: ScriptViewMode::Cards,
            left_tab: ScriptLeftTab::Outline,
            active_script: Some("behaviors/guide.pscript".to_owned()),
            owner_entity: None,
            drafts,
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
        }
    }

    /// Write a crash-recovery file for every unsaved script draft under `root`. Returns one
    /// message per draft that could not be written.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn write_recovery_under(&mut self, root: &Path) -> Vec<String> {
        self.drafts.write_recovery_under(root)
    }

    /// Holds `doc`, a draft Studio made without reading its file
    /// ([`ScriptDrafts::hold_new_draft`]).
    fn hold_new_draft(&mut self, doc: ScriptDocument) {
        self.drafts.hold_new_draft(doc);
    }

    /// Scripts a save left alone because their file changed on disk since Studio read it and
    /// Studio's copy had no unsaved edits; Studio logs them.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn take_kept_newer(&mut self) -> Vec<String> {
        self.drafts.take_kept_newer()
    }

    /// Remove `rel`'s crash-recovery file: its draft was saved or discarded.
    pub(crate) fn forget_recovery(&self, rel: &str) {
        self.drafts.forget_recovery(rel);
    }

    /// Borrows the currently open `ScriptDocument`.
    pub fn active_doc(&self) -> Option<&ScriptDocument> {
        let path = self.active_script.as_deref()?;
        self.drafts.documents.get(path)
    }

    /// Mutably borrows the currently open `ScriptDocument`.
    pub fn active_doc_mut(&mut self) -> Option<&mut ScriptDocument> {
        let path = self.active_script.clone()?;
        self.drafts.documents.get_mut(&path)
    }

    /// True if any `.pscript` document has unsaved draft changes.
    pub fn has_dirty_scripts(&self) -> bool {
        self.drafts.has_dirty_scripts()
    }

    /// Applies the project-level Discard decision to surviving script buffers.
    pub(crate) fn discard_dirty_drafts(&mut self) {
        self.drafts.discard_dirty_drafts();
    }

    /// Re-links all `.pscript` documents together via `compile_package` so `extends` inheritance
    /// and transitive `artifact_hash` invalidation stay synchronized across files!
    pub fn recompile_all_package(&mut self) {
        self.drafts.recompile_all_package();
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
        if !self.drafts.documents.contains_key(&base_path) {
            let doc = ScriptDocument::new(
                base_path.clone(),
                template.template_source(),
                false,
                &self.drafts.behavior_registry,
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
        if !self.drafts.documents.contains_key(asset_path) {
            let doc = ScriptDocument::new(
                asset_path.to_owned(),
                TALKING_CHARACTER_TEMPLATE,
                false,
                &self.drafts.behavior_registry,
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
        let preview = DisposableManualPreview::start(&entry, &self.drafts.behavior_registry)?;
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
        let doc = ScriptDocument::new(dest.clone(), src, false, &self.drafts.behavior_registry);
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

    /// Loads `<root>/patina.project.json` if present, updating `self.drafts.behavior_registry` & `self.manual_entries`
    /// and returning the parsed `engine_script::ScriptProjectManifest`.
    #[cfg(not(target_family = "wasm"))]
    pub fn load_project_manifest_from(
        &mut self,
        root: &Path,
    ) -> Option<engine_script::ScriptProjectManifest> {
        let text = crate::project_files::read_project_manifest(root)?;
        let (reg, manifest) = BehaviorRegistry::from_project_manifest_json(&text).ok()?;
        self.manual_entries = reg.offline_manual();
        self.drafts.behavior_registry = reg;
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
        self.drafts.save_draft_under(root, rel)
    }

    /// Writes every dirty, scene-referenced or already-present draft under `root`
    /// ([`ScriptDrafts::save_all_drafts_under`]).
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn save_all_drafts_under(
        &mut self,
        root: &Path,
        referenced_assets: &[String],
        own_files: bool,
        adopt: bool,
    ) -> Result<(), String> {
        self.drafts
            .save_all_drafts_under(root, referenced_assets, own_files, adopt)
    }

    /// Writes only changed scripts and new files needed by the saved project.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn save_dirty_drafts_under(
        &mut self,
        root: &Path,
        required: &[String],
    ) -> Result<(), String> {
        self.drafts.save_dirty_drafts_under(root, required)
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
            .filter(|path| !self.drafts.documents.contains_key(*path))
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
                self.drafts.hold_loaded(rel, &text, recovered);
            }
        }
        self.drafts.loaded_from(root);
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod recovery_tests {
    use super::*;
    use engine_scene::document::ScriptRecovery;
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

    fn loaded(root: &Path) -> ScriptWorkspaceState {
        let mut ws = ScriptWorkspaceState::new_with_sample();
        ws.drafts.documents.clear();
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
        let registry = ws.drafts.behavior_registry.clone();
        ws.drafts
            .documents
            .get_mut(REL)
            .unwrap()
            .set_source(EDITED.to_owned(), &registry);
        assert!(ws.write_recovery_under(root).is_empty());
        assert!(sidecar(root).is_file());

        // Studio stops without saving; the next session gets the draft back, still unsaved.
        let mut next = loaded(root);
        let doc = &next.drafts.documents[REL];
        assert_eq!(doc.source, EDITED);
        assert!(doc.is_dirty());
        assert_eq!(next.drafts.recovered_drafts, [REL]);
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
        let registry = ws.drafts.behavior_registry.clone();
        ws.drafts
            .documents
            .get_mut(REL)
            .unwrap()
            .set_source(EDITED.to_owned(), &registry);
        ws.write_recovery_under(root);
        let mut next = loaded(root);
        next.discard_dirty_drafts();
        assert_eq!(next.drafts.documents[REL].source, ON_DISK);
        assert!(!sidecar(root).exists());
        assert!(loaded(root).drafts.recovered_drafts.is_empty());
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
        assert_eq!(ws.drafts.documents[REL].source, ON_DISK);
        assert!(ws.drafts.recovered_drafts.is_empty());

        // A recovery file copied from another script does not apply here.
        std::fs::write(sidecar(root), body("behaviors/other.pscript")).unwrap();
        std::fs::File::options()
            .write(true)
            .open(sidecar(root))
            .unwrap()
            .set_modified(later + Duration::from_secs(60))
            .unwrap();
        assert!(loaded(root).drafts.recovered_drafts.is_empty());
    }
}
