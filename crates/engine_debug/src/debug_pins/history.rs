//! One undoable history of local DBG-* pin changes, shared by every door that changes pins.
//!
//! Studio keeps one [`PinHistory`] and lends it to the agent sessions it hosts, so the person's
//! Comments dock and an agent's `debug_pins` record into, undo from and redo onto the same
//! entries; a standalone `patina-mcp` keeps its own. The history lives in memory only: it is
//! lost when Studio restarts, a standalone session exits or another project opens, and nothing
//! of it is written to disk.
//!
//! Each entry remembers what its change left on disk, named by the SHA-256 of `comment.json`
//! (see [`super::store::comment_digest`]), and its inverse. An undo or redo first checks that the
//! pin is still exactly as the entry left it; a pin changed elsewhere (another process, or a hand
//! edit) is refused `pin_changed_elsewhere` and the entry stays where it is. Undo of a create
//! moves the pin to Trash and redo restores it, so no pin is ever deleted and no ID is rewritten.
//!
//! Counters are `u64` and move with checked arithmetic: a full counter refuses
//! `pins_revision_exhausted` with nothing written. Lengths stay in memory as `usize` and are
//! never sent; the wire carries revisions and entries as decimal strings.

use std::collections::VecDeque;
use std::path::Path;

use serde_json::{Value, json};

use super::bundle::{CommentJsonV1, PinCategory, comment_json_bytes, sha256_hex};
use super::store::{self, PinPlace, StoredPin};

/// The most undo steps kept; the oldest is dropped past it. An in-memory count only.
pub const PIN_HISTORY_LIMIT: usize = 256;

/// The most recent changes kept for [`PinHistory::changes_since`] readers (Studio's console).
const PIN_CHANGES_LIMIT: usize = 64;

/// A pin command, as the audit log and an agent name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinCommand {
    /// Studio Play's paused tick, pinned by either door.
    CreateLive,
    /// An isolated debugger pin, or the map at tick 0 without one.
    Create,
    Edit,
    Trash,
    Restore,
    Undo,
    Redo,
}

impl PinCommand {
    /// The stable command ID.
    pub const fn id(self) -> &'static str {
        match self {
            Self::CreateLive => "debug_pin.create_live",
            Self::Create => "debug_pin.create",
            Self::Edit => "debug_pin.edit",
            Self::Trash => "debug_pin.trash",
            Self::Restore => "debug_pin.restore",
            Self::Undo => "debug_pin.undo",
            Self::Redo => "debug_pin.redo",
        }
    }
}

/// The text of a pin an edit changes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinText {
    pub note: String,
    pub category: PinCategory,
}

impl PinText {
    /// The note and category `comment` holds.
    pub fn of(comment: &CommentJsonV1) -> Self {
        Self {
            note: comment.note.clone(),
            category: comment.category,
        }
    }

    fn apply(&self, comment: &mut CommentJsonV1) {
        comment.note.clone_from(&self.note);
        comment.category = self.category;
    }
}

/// What an entry left on disk, and so what its undo and redo do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PinStep {
    /// Live after. Undo moves it to Trash; redo restores it.
    Created { digest: String },
    /// Live after, with `after`'s text. Undo writes back the exact `comment.json` bytes the
    /// edit replaced, and redo the exact bytes it wrote, so a value a parse and rewrite would
    /// not keep byte for byte (a float off by one ULP) never makes an earlier step look
    /// changed elsewhere. Each is at most [`store::MAX_COMMENT_JSON_BYTES`].
    Edited {
        before: PinText,
        after: PinText,
        before_digest: String,
        after_digest: String,
        before_bytes: Vec<u8>,
        after_bytes: Vec<u8>,
    },
    /// In Trash after. Undo restores it; redo moves it to Trash again.
    Trashed { digest: String },
    /// Live after. Undo moves it to Trash; redo restores it.
    Restored { digest: String },
}

/// Where a pin is: live or in its session's Trash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Spot {
    Live,
    Trash,
}

impl Spot {
    fn describe(self) -> &'static str {
        match self {
            Self::Live => "live",
            Self::Trash => "in Trash",
        }
    }
}

impl PinStep {
    /// Where and as what the change left the pin.
    fn done(&self) -> (Spot, &str) {
        match self {
            Self::Created { digest } | Self::Restored { digest } => (Spot::Live, digest),
            Self::Trashed { digest } => (Spot::Trash, digest),
            Self::Edited { after_digest, .. } => (Spot::Live, after_digest),
        }
    }

    /// Where and as what undoing the change leaves the pin.
    fn undone(&self) -> (Spot, &str) {
        match self {
            Self::Created { digest } | Self::Restored { digest } => (Spot::Trash, digest),
            Self::Trashed { digest } => (Spot::Live, digest),
            Self::Edited { before_digest, .. } => (Spot::Live, before_digest),
        }
    }
}

/// One change in the history.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinEntry {
    /// The entry's stable ID, from 1, never reused while the history lives.
    pub entry: u64,
    pub actor: String,
    pub command: PinCommand,
    pub pin_id: String,
    pub step: PinStep,
    pub label: String,
}

impl PinEntry {
    /// The entry as an agent or the dock names it.
    pub fn reference(&self) -> PinEntryRef {
        PinEntryRef {
            entry: self.entry,
            actor: self.actor.clone(),
            command: self.command,
            pin_id: self.pin_id.clone(),
            label: self.label.clone(),
        }
    }
}

/// An entry without its step: what a list, an undo result or a conflict names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinEntryRef {
    pub entry: u64,
    pub actor: String,
    pub command: PinCommand,
    pub pin_id: String,
    pub label: String,
}

impl PinEntryRef {
    /// `{entry, actor, command, id, label}`, the entry a decimal string.
    pub fn wire(&self) -> Value {
        json!({
            "entry": self.entry.to_string(), "actor": self.actor, "command": self.command.id(),
            "id": self.pin_id, "label": self.label,
        })
    }
}

/// One change, for a reader that follows them (Studio's console names each with its actor).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinChange {
    /// The revision the change made.
    pub revision: u64,
    pub actor: String,
    pub label: String,
}

/// Who asks, against which store, and how.
#[derive(Clone, Copy, Debug)]
pub struct PinCall<'a> {
    pub data_root: &'a Path,
    pub project_root: &'a Path,
    pub actor: &'a str,
    /// The revision the caller read; another refuses `revision_conflict`.
    pub expected_revision: Option<u64>,
    /// Check and report, writing nothing and moving no counter.
    pub dry_run: bool,
}

/// Which entry an undo or redo takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinTarget<'a> {
    /// The newest, whoever made it.
    Newest,
    /// The newest this actor made: an actor's plain undo or redo, the person's Undo pin
    /// change and an agent's `undo` alike.
    NewestBy(&'a str),
    /// This entry.
    Entry(u64),
}

/// What a change did, or for a dry run would do.
#[derive(Clone, Debug)]
pub struct PinOutcome {
    pub command: PinCommand,
    /// The entry recorded (create, edit, trash, restore) or moved (undo, redo); `None` on a dry
    /// run.
    pub entry: Option<u64>,
    /// The entry an undo or redo took.
    pub step: Option<PinEntryRef>,
    /// The pin as the change leaves it.
    pub pin: StoredPin,
    /// Whether the change leaves the pin in Trash.
    pub trashed: bool,
    /// The text an edit replaced.
    pub before: Option<PinText>,
    /// The revision after the change (unchanged by a dry run).
    pub revision: u64,
    pub dry_run: bool,
    pub label: String,
}

/// A refused change: nothing was written and no counter moved. Its fields are read through
/// [`PinRefusalDetail`]; the detail is boxed so every `Result` carrying a refusal stays small.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinRefusal(Box<PinRefusalDetail>);

/// What a [`PinRefusal`] says, as an agent reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinRefusalDetail {
    pub code: &'static str,
    pub path: &'static str,
    pub message: String,
    pub expected: String,
    pub got: String,
    pub hint: &'static str,
    /// The entry an undo or redo named or took.
    pub entry: Option<u64>,
    /// The entries an `undo_conflict` (dependents) or `redo_conflict` (needs) names.
    pub related: Vec<PinEntryRef>,
}

impl std::ops::Deref for PinRefusal {
    type Target = PinRefusalDetail;

    fn deref(&self) -> &PinRefusalDetail {
        &self.0
    }
}

impl std::ops::DerefMut for PinRefusal {
    fn deref_mut(&mut self) -> &mut PinRefusalDetail {
        &mut self.0
    }
}

impl PinRefusal {
    pub fn new(
        code: &'static str,
        path: &'static str,
        message: impl Into<String>,
        expected: impl Into<String>,
        got: impl Into<String>,
        hint: &'static str,
    ) -> Self {
        Self(Box::new(PinRefusalDetail {
            code,
            path,
            message: message.into(),
            expected: expected.into(),
            got: got.into(),
            hint,
            entry: None,
            related: Vec::new(),
        }))
    }

    /// The refusal's detail, owned.
    pub fn into_detail(self) -> PinRefusalDetail {
        *self.0
    }

    fn with_entry(mut self, entry: u64) -> Self {
        self.entry = Some(entry);
        self
    }

    /// What the dock's banner shows.
    pub fn banner(&self) -> String {
        format!("{} {}", self.message, self.hint)
    }

    /// The refusal as an agent reads it, with `mutated: false`.
    pub fn wire(&self) -> Value {
        let mut v = json!({
            "code": self.code, "path": self.path, "mutated": false, "message": self.message,
            "expected": self.expected, "got": self.got, "hint": self.hint,
        });
        if let Some(entry) = self.entry {
            v["entry"] = json!(entry.to_string());
        }
        if !self.related.is_empty() {
            let key = if self.code == "redo_conflict" {
                "needs"
            } else {
                "dependents"
            };
            v[key] = self.related.iter().map(PinEntryRef::wire).collect();
        }
        v
    }
}

impl From<PinRefusal> for Value {
    fn from(refusal: PinRefusal) -> Self {
        refusal.wire()
    }
}

/// The label a create is recorded, logged and reported with: "pinned DBG-… at tick N".
pub fn create_label(comment: &CommentJsonV1) -> String {
    format!(
        "pinned {} at tick {}",
        comment.comment_id, comment.paused_at_fixed_tick
    )
}

fn exhausted() -> PinRefusal {
    PinRefusal::new(
        "pins_revision_exhausted",
        "op",
        "The pin history's counter is exhausted.",
        "a pins_revision below u64::MAX",
        u64::MAX.to_string(),
        "Restart Studio or patina-mcp to start a new pin history.",
    )
}

/// The pins history: an undo stack, a redo stack and a revision that moves once per change.
#[derive(Debug, Default)]
pub struct PinHistory {
    revision: u64,
    next_entry: u64,
    undo: Vec<PinEntry>,
    redo: Vec<PinEntry>,
    changes: VecDeque<PinChange>,
}

fn revision_conflict(expected: u64, got: u64) -> PinRefusal {
    PinRefusal::new(
        "revision_conflict",
        "expected_pins_revision",
        "Pins changed since this pins_revision was read.",
        expected.to_string(),
        got.to_string(),
        "Read debug_pins list again and send its pins_revision.",
    )
}

/// A pin that is not as its entry left it: the entry stays, for a later try.
fn changed_elsewhere(entry: &PinEntry, expected: String, got: String) -> PinRefusal {
    PinRefusal::new(
        "pin_changed_elsewhere",
        "id",
        format!(
            "Pin {} changed outside this history since entry {}",
            entry.pin_id, entry.entry
        ),
        expected,
        got,
        "Read the pin with debug_pins list or read, then edit, trash or restore it directly; \
         this step stays in the history.",
    )
    .with_entry(entry.entry)
}

/// Which way an undo or redo runs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Way {
    Undo,
    Redo,
}

impl Way {
    const fn name(self) -> &'static str {
        match self {
            Self::Undo => "undo",
            Self::Redo => "redo",
        }
    }
}

/// `pin` as it would be at `spot`: the same session, ID and bytes.
fn at(pin: &StoredPin, spot: Spot) -> StoredPin {
    let dir = match spot {
        Spot::Live => store::LIVE_DIR,
        Spot::Trash => store::TRASH_DIR,
    };
    StoredPin {
        comment_dir: pin.session_dir.join(dir).join(&pin.comment.comment_id),
        ..pin.clone()
    }
}

impl PinHistory {
    /// The revision: it moves once for every change, from any door.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// The revision the next change will make, or `pins_revision_exhausted`. Check it before
    /// writing anything the history will record.
    pub fn next_revision(&self) -> Result<u64, PinRefusal> {
        self.revision.checked_add(1).ok_or_else(exhausted)
    }

    fn next_entry_id(&self) -> Result<u64, PinRefusal> {
        self.next_entry.checked_add(1).ok_or_else(exhausted)
    }

    /// Checks a call's revision, then that a change can be counted.
    fn begin(&self, c: &PinCall<'_>) -> Result<u64, PinRefusal> {
        if let Some(expected) = c.expected_revision
            && expected != self.revision
        {
            return Err(revision_conflict(expected, self.revision));
        }
        self.next_revision()
    }

    fn note_change(&mut self, revision: u64, actor: &str, label: &str) {
        self.revision = revision;
        self.changes.push_back(PinChange {
            revision,
            actor: actor.to_owned(),
            label: label.to_owned(),
        });
        while self.changes.len() > PIN_CHANGES_LIMIT {
            self.changes.pop_front();
        }
    }

    /// Records a new change: it drops the redo steps the change makes unreachable
    /// ([`Self::prune_redo`]) and keeps the newest [`PIN_HISTORY_LIMIT`] steps.
    fn push(&mut self, revision: u64, entry: PinEntry) {
        self.next_entry = entry.entry;
        self.note_change(revision, &entry.actor, &entry.label);
        self.prune_redo(&entry.actor, &entry.pin_id);
        self.undo.push(entry);
        if self.undo.len() > PIN_HISTORY_LIMIT {
            let over = self.undo.len() - PIN_HISTORY_LIMIT;
            self.undo.drain(..over);
        }
    }

    /// Redo is per actor, as the map's history (ADR-0014 (g)): a new change by `actor` on pin
    /// `pin_id` drops that actor's own undone steps, every undone step on `pin_id`, and every
    /// undone step built on a dropped one (on the same pin and undone before it, so made after
    /// it). Another actor's undone step on another pin stays redoable.
    fn prune_redo(&mut self, actor: &str, pin_id: &str) {
        let mut keep: Vec<bool> = self
            .redo
            .iter()
            .map(|e| e.actor != actor && e.pin_id != pin_id)
            .collect();
        let mut dropped: Vec<usize> = (0..keep.len()).filter(|&k| !keep[k]).collect();
        while let Some(d) = dropped.pop() {
            let pin = &self.redo[d].pin_id;
            for (k, (kept, e)) in keep.iter_mut().zip(&self.redo).enumerate().take(d) {
                if *kept && &e.pin_id == pin {
                    *kept = false;
                    dropped.push(k);
                }
            }
        }
        let mut k = 0;
        self.redo.retain(|_| {
            k += 1;
            keep[k - 1]
        });
    }

    /// Records a pin just written by `cmd` ([`PinCommand::Create`] or
    /// [`PinCommand::CreateLive`]): its revision and entry. The digest comes from the bytes the
    /// writer wrote ([`comment_json_bytes`]), so the file is not read again. Call
    /// [`Self::next_revision`] before writing, so a full counter refuses with nothing written.
    pub fn record_create(
        &mut self,
        actor: &str,
        cmd: PinCommand,
        pin: &StoredPin,
    ) -> Result<(u64, u64), PinRefusal> {
        if !matches!(cmd, PinCommand::Create | PinCommand::CreateLive) {
            return Err(PinRefusal::new(
                "invalid_arguments",
                "command",
                format!("{} is not a pin create", cmd.id()),
                "debug_pin.create or debug_pin.create_live",
                cmd.id(),
                "Record only a create here.",
            ));
        }
        let (revision, entry) = (self.next_revision()?, self.next_entry_id()?);
        let digest = sha256_hex(&comment_json_bytes(&pin.comment).map_err(store::store_failed)?);
        let id = &pin.comment.comment_id;
        let label = create_label(&pin.comment);
        self.push(
            revision,
            PinEntry {
                entry,
                actor: actor.to_owned(),
                command: cmd,
                pin_id: id.clone(),
                step: PinStep::Created { digest },
                label,
            },
        );
        Ok((revision, entry))
    }

    /// The live pin `id`, or why it cannot be changed as one.
    fn live_pin(c: &PinCall<'_>, id: &str) -> Result<StoredPin, PinRefusal> {
        match store::place_of(c.data_root, c.project_root, id)? {
            PinPlace::Live(pin) => Ok(pin),
            PinPlace::Trashed(_) => Err(store::in_trash(id)),
            PinPlace::Both => Err(store::in_both(id)),
            PinPlace::Absent => Err(store::not_found(id)),
        }
    }

    fn digest(pin: &StoredPin) -> Result<String, PinRefusal> {
        store::comment_digest(&pin.comment_dir).map_err(store::store_failed)
    }

    /// Changes a live pin's note and/or category, recording the text it replaced.
    pub fn edit(
        &mut self,
        c: &PinCall<'_>,
        id: &str,
        note: Option<&str>,
        category: Option<PinCategory>,
    ) -> Result<PinOutcome, PinRefusal> {
        let revision = self.begin(c)?;
        let entry = self.next_entry_id()?;
        if note.is_none() && category.is_none() {
            return Err(PinRefusal::new(
                "invalid_arguments",
                "note",
                "An edit needs a new note or category",
                "note or category",
                "neither",
                "Send note, category or both.",
            ));
        }
        let note = note
            .map(|n| {
                store::checked_note(n).map_err(|_| {
                    PinRefusal::new(
                        "invalid_arguments",
                        "note",
                        "A pin note must be 1 to 4096 bytes after trimming",
                        "1..=4096 bytes after trimming",
                        format!("{} bytes", n.trim().len()),
                        "Describe the observed issue in at most 4096 bytes.",
                    )
                })
            })
            .transpose()?;
        let mut pin = Self::live_pin(c, id)?;
        let before = PinText::of(&pin.comment);
        let mut after = before.clone();
        if let Some(note) = note {
            note.clone_into(&mut after.note);
        }
        if let Some(category) = category {
            after.category = category;
        }
        let before_bytes = store::comment_bytes(&pin.comment_dir).map_err(store::store_failed)?;
        after.apply(&mut pin.comment);
        let label = format!("edited {id}");
        let mut outcome = PinOutcome {
            command: PinCommand::Edit,
            entry: None,
            step: None,
            pin,
            trashed: false,
            before: Some(before.clone()),
            revision: self.revision,
            dry_run: c.dry_run,
            label: label.clone(),
        };
        if c.dry_run {
            return Ok(outcome);
        }
        let bytes = store::replace_comment_json(&outcome.pin.comment_dir, &outcome.pin.comment)
            .map_err(store::store_failed)?;
        self.push(
            revision,
            PinEntry {
                entry,
                actor: c.actor.to_owned(),
                command: PinCommand::Edit,
                pin_id: id.to_owned(),
                step: PinStep::Edited {
                    before,
                    after,
                    before_digest: sha256_hex(&before_bytes),
                    after_digest: sha256_hex(&bytes),
                    before_bytes,
                    after_bytes: bytes,
                },
                label,
            },
        );
        outcome.entry = Some(entry);
        outcome.revision = revision;
        Ok(outcome)
    }

    /// Moves a live pin to its session's Trash. Restore or undo brings it back.
    pub fn trash(&mut self, c: &PinCall<'_>, id: &str) -> Result<PinOutcome, PinRefusal> {
        self.move_pin(c, id, Spot::Trash)
    }

    /// Moves a pin in Trash back among the live pins.
    pub fn restore(&mut self, c: &PinCall<'_>, id: &str) -> Result<PinOutcome, PinRefusal> {
        self.move_pin(c, id, Spot::Live)
    }

    fn move_pin(&mut self, c: &PinCall<'_>, id: &str, to: Spot) -> Result<PinOutcome, PinRefusal> {
        let revision = self.begin(c)?;
        let entry = self.next_entry_id()?;
        let (planned, command, label) = match to {
            Spot::Trash => (
                store::preview_trash_project_pin(c.data_root, c.project_root, id)?,
                PinCommand::Trash,
                format!("moved {id} to Trash"),
            ),
            Spot::Live => (
                store::preview_restore_project_pin(c.data_root, c.project_root, id)?,
                PinCommand::Restore,
                format!("restored {id} from Trash"),
            ),
        };
        let digest = Self::digest(&planned.pin)?;
        let mut outcome = PinOutcome {
            command,
            entry: None,
            step: None,
            pin: planned.moved(),
            trashed: to == Spot::Trash,
            before: None,
            revision: self.revision,
            dry_run: c.dry_run,
            label: label.clone(),
        };
        if c.dry_run {
            return Ok(outcome);
        }
        let (pin, step) = match to {
            Spot::Trash => (
                store::trash_project_pin(c.data_root, c.project_root, id)?,
                PinStep::Trashed { digest },
            ),
            Spot::Live => (
                store::restore_project_pin(c.data_root, c.project_root, id)?,
                PinStep::Restored { digest },
            ),
        };
        self.push(
            revision,
            PinEntry {
                entry,
                actor: c.actor.to_owned(),
                command,
                pin_id: id.to_owned(),
                step,
                label,
            },
        );
        outcome.pin = pin;
        outcome.entry = Some(entry);
        outcome.revision = revision;
        Ok(outcome)
    }

    /// Undoes the entry `t` names, if no later entry changes the same pin and the pin is still
    /// as the entry left it.
    pub fn undo(&mut self, c: &PinCall<'_>, t: PinTarget<'_>) -> Result<PinOutcome, PinRefusal> {
        self.step(c, t, Way::Undo)
    }

    /// Redoes the undone entry `t` names, if no entry undone after it changes the same pin and
    /// the pin is still as its undo left it.
    pub fn redo(&mut self, c: &PinCall<'_>, t: PinTarget<'_>) -> Result<PinOutcome, PinRefusal> {
        self.step(c, t, Way::Redo)
    }

    fn pick(&self, t: PinTarget<'_>, way: Way) -> Result<usize, PinRefusal> {
        let (stack, name) = match way {
            Way::Undo => (&self.undo, way.name()),
            Way::Redo => (&self.redo, way.name()),
        };
        let empty = |who: String| {
            PinRefusal::new(
                "empty_history",
                "op",
                format!("{who} no pin change to {name}"),
                format!("a pin change to {name}"),
                "none",
                "Read debug_pins list's undo and redo, and name another actor's step with entry.",
            )
        };
        match t {
            PinTarget::Newest => stack
                .len()
                .checked_sub(1)
                .ok_or_else(|| empty("There is".into())),
            PinTarget::NewestBy(actor) => stack
                .iter()
                .rposition(|e| e.actor == actor)
                .ok_or_else(|| empty(format!("{actor} has"))),
            PinTarget::Entry(entry) => {
                stack.iter().position(|e| e.entry == entry).ok_or_else(|| {
                    PinRefusal::new(
                        "unknown_entry",
                        "entry",
                        format!("No pin step {entry} can be {name}ne now"),
                        format!("an entry from debug_pins list's {name}"),
                        entry.to_string(),
                        "Read debug_pins list: undo takes an entry from undo, redo one from redo.",
                    )
                    .with_entry(entry)
                })
            }
        }
    }

    fn step(
        &mut self,
        c: &PinCall<'_>,
        t: PinTarget<'_>,
        way: Way,
    ) -> Result<PinOutcome, PinRefusal> {
        let revision = self.begin(c)?;
        let i = self.pick(t, way)?;
        let stack = match way {
            Way::Undo => &self.undo,
            Way::Redo => &self.redo,
        };
        let entry = &stack[i];
        // Later on the undo stack: built on this entry. Later on the redo stack: undone after
        // it, so it builds on them.
        let related: Vec<_> = stack[i + 1..]
            .iter()
            .filter(|e| e.pin_id == entry.pin_id)
            .map(PinEntry::reference)
            .collect();
        if !related.is_empty() {
            let n = related.len();
            let mut refusal = match way {
                Way::Undo => PinRefusal::new(
                    "undo_conflict",
                    "entry",
                    format!(
                        "Pin step {} cannot be undone: {n} later step(s) change {}",
                        entry.entry, entry.pin_id
                    ),
                    "no later step on this pin",
                    format!("{n} later step(s)"),
                    "Undo the dependents first, newest first.",
                ),
                Way::Redo => PinRefusal::new(
                    "redo_conflict",
                    "entry",
                    format!(
                        "Pin step {} cannot be redone: it needs {n} undone step(s) on {} first",
                        entry.entry, entry.pin_id
                    ),
                    "no undone step it builds on",
                    format!("{n} undone step(s)"),
                    "Redo the needed steps first.",
                ),
            }
            .with_entry(entry.entry);
            refusal.related = related;
            return Err(refusal);
        }
        let (from, to) = match way {
            Way::Undo => (entry.step.done(), entry.step.undone()),
            Way::Redo => (entry.step.undone(), entry.step.done()),
        };
        let ((from_spot, from_digest), to_spot) = (from, to.0);
        let expected = format!("{} with sha256 {from_digest}", from_spot.describe());
        let (spot, pin) =
            match store::locate_project_pin(c.data_root, c.project_root, &entry.pin_id)
                .map_err(store::store_failed)?
            {
                PinPlace::Live(pin) => (Spot::Live, pin),
                PinPlace::Trashed(pin) => (Spot::Trash, pin),
                PinPlace::Both => {
                    return Err(changed_elsewhere(
                        entry,
                        expected,
                        "live and in Trash".into(),
                    ));
                }
                PinPlace::Absent => {
                    return Err(changed_elsewhere(entry, expected, "absent".into()));
                }
            };
        let digest = Self::digest(&pin)?;
        if spot != from_spot || digest != from_digest {
            let got = format!("{} with sha256 {digest}", spot.describe());
            return Err(changed_elsewhere(entry, expected, got));
        }
        let reference = entry.reference();
        // An edit's undo or redo writes back exact bytes, with the text they hold.
        let text = match (&entry.step, way) {
            (
                PinStep::Edited {
                    before,
                    before_bytes,
                    ..
                },
                Way::Undo,
            ) => Some((before.clone(), before_bytes.clone())),
            (
                PinStep::Edited {
                    after, after_bytes, ..
                },
                Way::Redo,
            ) => Some((after.clone(), after_bytes.clone())),
            _ => None,
        };
        let label = match way {
            Way::Undo => format!("undid {}", entry.label),
            Way::Redo => format!("redid {}", entry.label),
        };
        let mut planned = at(&pin, to_spot);
        if let Some((text, _)) = &text {
            text.apply(&mut planned.comment);
        }
        let command = match way {
            Way::Undo => PinCommand::Undo,
            Way::Redo => PinCommand::Redo,
        };
        let mut outcome = PinOutcome {
            command,
            entry: None,
            step: Some(reference.clone()),
            pin: planned,
            trashed: to_spot == Spot::Trash,
            before: None,
            revision: self.revision,
            dry_run: c.dry_run,
            label: label.clone(),
        };
        if c.dry_run {
            return Ok(outcome);
        }
        let id = &reference.pin_id;
        match (from_spot, to_spot, text) {
            (Spot::Live, Spot::Trash, _) => {
                outcome.pin = store::trash_project_pin(c.data_root, c.project_root, id)?;
            }
            (Spot::Trash, Spot::Live, _) => {
                outcome.pin = store::restore_project_pin(c.data_root, c.project_root, id)?;
            }
            (_, _, Some((_, bytes))) => {
                store::replace_comment_bytes(&outcome.pin.comment_dir, &bytes)
                    .map_err(store::store_failed)?;
                if let Ok(comment) = serde_json::from_slice(&bytes) {
                    outcome.pin.comment = comment;
                }
            }
            // No step leaves a pin where it found it without new text.
            (_, _, None) => {}
        }
        let moved = match way {
            Way::Undo => self.undo.remove(i),
            Way::Redo => self.redo.remove(i),
        };
        self.note_change(revision, c.actor, &label);
        match way {
            Way::Undo => self.redo.push(moved),
            Way::Redo => self.undo.push(moved),
        }
        outcome.entry = Some(reference.entry);
        outcome.revision = revision;
        Ok(outcome)
    }

    /// The newest entry, whoever made it.
    pub fn next_undo(&self) -> Option<&PinEntry> {
        self.undo.last()
    }

    /// The most recently undone entry, whoever made it.
    pub fn next_redo(&self) -> Option<&PinEntry> {
        self.redo.last()
    }

    /// The newest entry `actor` made: what that actor's plain undo takes (Studio's Undo pin
    /// change for the person, an agent's `undo` without `entry`).
    pub fn next_undo_by(&self, actor: &str) -> Option<&PinEntry> {
        self.undo.iter().rev().find(|e| e.actor == actor)
    }

    /// The most recently undone entry `actor` made: what that actor's plain redo takes.
    pub fn next_redo_by(&self, actor: &str) -> Option<&PinEntry> {
        self.redo.iter().rev().find(|e| e.actor == actor)
    }

    /// The entries that can be undone, oldest first.
    pub fn undo_entries(&self) -> &[PinEntry] {
        &self.undo
    }

    /// The undone entries that can be redone, the first undone first.
    pub fn redo_entries(&self) -> &[PinEntry] {
        &self.redo
    }

    /// The kept changes after `revision`, oldest first.
    pub fn changes_since(&self, revision: u64) -> impl Iterator<Item = &PinChange> {
        self.changes.iter().filter(move |c| c.revision > revision)
    }

    /// Drops every entry (another project opened). The revision moves when anything is
    /// dropped, so no reader takes the new history for the one it read; at `u64::MAX` it
    /// stays, where every change already refuses `pins_revision_exhausted`.
    pub fn forget(&mut self) {
        if self.undo.is_empty() && self.redo.is_empty() && self.revision == 0 {
            return;
        }
        self.undo.clear();
        self.redo.clear();
        self.revision = self.revision.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::debug_pins::store::fixture::{Roots, snapshot};
    use crate::debug_pins::store::{
        edit_project_pin, find_project_pin, list_trashed_pins, trash_project_pin,
    };
    use std::fs;

    fn call<'a>(r: &'a Roots, actor: &'a str) -> PinCall<'a> {
        PinCall {
            data_root: &r.data,
            project_root: &r.project,
            actor,
            expected_revision: None,
            dry_run: false,
        }
    }

    /// A pin written and recorded as `actor`'s Studio Play pin.
    fn created(h: &mut PinHistory, r: &Roots, actor: &str, note: &str) -> (String, u64) {
        let pin = r.pin(note);
        let (_, entry) = h
            .record_create(actor, PinCommand::CreateLive, &pin)
            .unwrap();
        (pin.comment.comment_id, entry)
    }

    /// `Some(true)` live, `Some(false)` in Trash, `None` absent.
    fn live(r: &Roots, id: &str) -> Option<bool> {
        match store::locate_project_pin(&r.data, &r.project, id).unwrap() {
            PinPlace::Live(_) => Some(true),
            PinPlace::Trashed(_) => Some(false),
            PinPlace::Both => panic!("{id} is in both places"),
            PinPlace::Absent => None,
        }
    }

    fn note(r: &Roots, id: &str) -> String {
        find_project_pin(&r.data, &r.project, id)
            .unwrap()
            .comment
            .note
    }

    fn entries(stack: &[PinEntry]) -> Vec<u64> {
        stack.iter().map(|e| e.entry).collect()
    }

    #[test]
    fn each_step_undoes_and_redoes() {
        let r = Roots::new("each_step");
        let mut h = PinHistory::default();
        let c = call(&r, "studio");
        let (id, entry) = created(&mut h, &r, "studio", "First");
        assert_eq!((h.revision(), entry), (1, 1));
        assert_eq!(
            h.next_undo().map(|e| e.command),
            Some(PinCommand::CreateLive)
        );

        // Undo of a create moves the pin to Trash; redo restores it. The ID never changes.
        let undone = h.undo(&c, PinTarget::Newest).unwrap();
        assert_eq!((undone.command, undone.entry), (PinCommand::Undo, Some(1)));
        assert!(undone.trashed);
        assert_eq!(undone.step.as_ref().map(|s| s.entry), Some(1));
        assert_eq!((live(&r, &id), h.revision()), (Some(false), 2));
        assert_eq!(h.next_redo().map(|e| e.entry), Some(1));
        assert!(h.next_undo().is_none());
        let redone = h.redo(&c, PinTarget::Newest).unwrap();
        assert!(!redone.trashed);
        assert_eq!(redone.pin.comment.comment_id, id);
        assert_eq!((live(&r, &id), h.revision()), (Some(true), 3));

        let edited = h
            .edit(&c, &id, Some(" Second "), Some(PinCategory::Ui))
            .unwrap();
        assert_eq!(
            edited.before.as_ref().map(|b| b.note.as_str()),
            Some("First")
        );
        assert_eq!(edited.pin.comment.note, "Second");
        assert_eq!((note(&r, &id), h.revision()), ("Second".into(), 4));
        h.undo(&c, PinTarget::Newest).unwrap();
        let pin = find_project_pin(&r.data, &r.project, &id).unwrap();
        assert_eq!(
            (
                pin.comment.note.as_str(),
                pin.comment.category,
                h.revision()
            ),
            ("First", PinCategory::Visual, 5)
        );
        h.redo(&c, PinTarget::Newest).unwrap();
        let pin = find_project_pin(&r.data, &r.project, &id).unwrap();
        assert_eq!(
            (
                pin.comment.note.as_str(),
                pin.comment.category,
                h.revision()
            ),
            ("Second", PinCategory::Ui, 6)
        );

        let trashed = h.trash(&c, &id).unwrap();
        assert!(trashed.trashed);
        assert_eq!(trashed.command, PinCommand::Trash);
        assert_eq!((live(&r, &id), h.revision()), (Some(false), 7));
        h.undo(&c, PinTarget::Newest).unwrap();
        assert_eq!((live(&r, &id), h.revision()), (Some(true), 8));
        h.redo(&c, PinTarget::Newest).unwrap();
        assert_eq!((live(&r, &id), h.revision()), (Some(false), 9));

        let restored = h.restore(&c, &id).unwrap();
        assert!(!restored.trashed);
        assert_eq!((live(&r, &id), h.revision()), (Some(true), 10));
        h.undo(&c, PinTarget::Newest).unwrap();
        assert_eq!((live(&r, &id), h.revision()), (Some(false), 11));
        h.redo(&c, PinTarget::Newest).unwrap();
        assert_eq!((live(&r, &id), h.revision()), (Some(true), 12));
        assert_eq!(entries(h.undo_entries()), [1, 2, 3, 4]);

        // A new change clears what could be redone.
        h.undo(&c, PinTarget::Newest).unwrap();
        assert_eq!(entries(h.redo_entries()), [4]);
        assert_eq!(live(&r, &id), Some(false));
        h.restore(&c, &id).unwrap();
        assert!(h.redo_entries().is_empty());
        assert_eq!(entries(h.undo_entries()), [1, 2, 3, 5]);
        assert_eq!(h.revision(), 14);
        let labels: Vec<_> = h.changes_since(12).map(|c| c.revision).collect();
        assert_eq!(labels, [13, 14]);
        assert_eq!(
            h.changes_since(0).next().map(|c| c.label.clone()),
            Some(format!("pinned {id} at tick 3"))
        );
    }

    #[test]
    fn undo_takes_the_actors_newest_or_a_named_entry() {
        let r = Roots::new("by_actor");
        let mut h = PinHistory::default();
        let (p, _) = created(&mut h, &r, "studio", "P");
        let (q, q_entry) = created(&mut h, &r, "stdio:artist", "Q");
        let (s, _) = created(&mut h, &r, "studio", "S");

        let artist = call(&r, "stdio:artist");
        let undone = h
            .undo(&artist, PinTarget::NewestBy("stdio:artist"))
            .unwrap();
        assert_eq!(undone.entry, Some(q_entry));
        assert_eq!(
            (live(&r, &p), live(&r, &q), live(&r, &s)),
            (Some(true), Some(false), Some(true))
        );
        // An agent's plain undo never takes another actor's entry...
        let none = h
            .undo(&artist, PinTarget::NewestBy("stdio:artist"))
            .unwrap_err();
        assert_eq!((none.code, none.path), ("empty_history", "op"));
        // ...but it may name one.
        h.undo(&artist, PinTarget::Entry(1)).unwrap();
        assert_eq!(live(&r, &p), Some(false));
        let unknown = h.undo(&artist, PinTarget::Entry(99)).unwrap_err();
        assert_eq!(
            (unknown.code, unknown.path, unknown.entry),
            ("unknown_entry", "entry", Some(99))
        );
        assert_eq!(unknown.wire()["entry"], "99");
        // An undone entry is not undone again.
        assert_eq!(
            h.undo(&artist, PinTarget::Entry(q_entry)).unwrap_err().code,
            "unknown_entry"
        );
        h.undo(&call(&r, "studio"), PinTarget::Newest).unwrap();
        assert_eq!(live(&r, &s), Some(false));
        assert!(h.undo_entries().is_empty());

        // Redo by actor takes the newest that actor made, by entry the one named.
        assert_eq!(entries(h.redo_entries()), [2, 1, 3]);
        let redone = h.redo(&artist, PinTarget::NewestBy("studio")).unwrap();
        assert_eq!(redone.entry, Some(3));
        h.redo(&artist, PinTarget::Entry(q_entry)).unwrap();
        assert_eq!(
            (live(&r, &p), live(&r, &q), live(&r, &s)),
            (Some(false), Some(true), Some(true))
        );
        let empty = PinHistory::default()
            .redo(&artist, PinTarget::Newest)
            .unwrap_err();
        assert_eq!((empty.code, empty.path), ("empty_history", "op"));
    }

    /// Redo is per actor, as the map's history (ADR-0014 (g)): a new change drops only the redo
    /// steps it makes unreachable, the changer's own, those on the pin it changed and those built
    /// on a dropped one. Another actor's undone step on another pin can still be redone.
    #[test]
    fn a_new_change_keeps_another_actors_redo_on_another_pin() {
        let r = Roots::new("per_actor_redo");
        let mut h = PinHistory::default();
        let (artist, person) = (call(&r, "stdio:artist"), call(&r, "studio"));
        let (p, _) = created(&mut h, &r, "studio", "P");
        let (q, _) = created(&mut h, &r, "studio", "Q");
        let (s, _) = created(&mut h, &r, "studio", "S");
        let edit = h.edit(&artist, &p, Some("P by artist"), None).unwrap();
        let edit = edit.entry.unwrap();
        h.undo(&artist, PinTarget::NewestBy("stdio:artist"))
            .unwrap();
        assert_eq!(entries(h.redo_entries()), [edit]);

        // The person's change of another pin leaves the agent's redo, from either target.
        h.trash(&person, &q).unwrap();
        assert_eq!(entries(h.redo_entries()), [edit]);
        h.redo(&artist, PinTarget::NewestBy("stdio:artist"))
            .unwrap();
        assert_eq!(note(&r, &p), "P by artist");

        // A change of the same pin drops it, whoever makes it.
        h.undo(&artist, PinTarget::Entry(edit)).unwrap();
        h.edit(&person, &p, Some("P by person"), None).unwrap();
        assert!(h.redo_entries().is_empty());

        // The changer's own undone steps go, and another actor's step built on one of them
        // goes with it; an unrelated step stays.
        let person_s = h.edit(&person, &s, Some("S by person"), None).unwrap();
        let person_s = person_s.entry.unwrap();
        let artist_q = h.restore(&artist, &q).unwrap().entry.unwrap();
        let person_q = h.edit(&person, &q, Some("Q by person"), None).unwrap();
        let person_q = person_q.entry.unwrap();
        for entry in [person_s, person_q, artist_q] {
            h.undo(&person, PinTarget::Entry(entry)).unwrap();
        }
        assert_eq!(entries(h.redo_entries()), [person_s, person_q, artist_q]);
        let (other, _) = created(&mut h, &r, "stdio:artist", "Other");
        assert_eq!(live(&r, &other), Some(true));
        assert_eq!(entries(h.redo_entries()), [person_s]);
        h.redo(&person, PinTarget::NewestBy("studio")).unwrap();
        assert_eq!(note(&r, &s), "S by person");
    }

    #[test]
    fn same_pin_steps_refuse_undo_conflict_and_redo_conflict() {
        let r = Roots::new("conflicts");
        let mut h = PinHistory::default();
        let c = call(&r, "studio");
        let (id, created_entry) = created(&mut h, &r, "studio", "One");
        let (other, _) = created(&mut h, &r, "studio", "Other");
        let edit = h.edit(&c, &id, Some("Two"), None).unwrap().entry.unwrap();
        let untouched = snapshot(&r.data);

        // The create cannot be undone under the edit built on it; the other pin's does not count.
        let refused = h.undo(&c, PinTarget::Entry(created_entry)).unwrap_err();
        assert_eq!(
            (refused.code, refused.path, refused.entry),
            ("undo_conflict", "entry", Some(created_entry))
        );
        assert_eq!(
            refused.related.iter().map(|e| e.entry).collect::<Vec<_>>(),
            [edit]
        );
        let wire = refused.wire();
        assert_eq!(wire["mutated"], false);
        assert_eq!(wire["dependents"][0]["entry"], edit.to_string());
        assert_eq!(wire["dependents"][0]["command"], "debug_pin.edit");
        assert_eq!((snapshot(&r.data), h.revision()), (untouched, 3));
        h.undo(&c, PinTarget::Entry(2)).unwrap();
        assert_eq!(live(&r, &other), Some(false));

        h.undo(&c, PinTarget::Entry(edit)).unwrap();
        h.undo(&c, PinTarget::Entry(created_entry)).unwrap();
        assert_eq!(live(&r, &id), Some(false));
        let undone = snapshot(&r.data);
        let revision = h.revision();
        // The edit cannot come back before the pin it edits.
        let refused = h.redo(&c, PinTarget::Entry(edit)).unwrap_err();
        assert_eq!(
            (refused.code, refused.path, refused.entry),
            ("redo_conflict", "entry", Some(edit))
        );
        assert_eq!(
            refused.wire()["needs"][0]["entry"],
            created_entry.to_string()
        );
        assert_eq!((snapshot(&r.data), h.revision()), (undone, revision));
        h.redo(&c, PinTarget::Entry(created_entry)).unwrap();
        h.redo(&c, PinTarget::Entry(edit)).unwrap();
        assert_eq!(note(&r, &id), "Two");
    }

    #[test]
    fn a_pin_changed_out_of_process_refuses_undo_and_redo_and_keeps_the_step() {
        let r = Roots::new("drift");
        let mut h = PinHistory::default();
        let c = call(&r, "studio");
        let (rewritten, _) = created(&mut h, &r, "studio", "Rewritten elsewhere");
        let (renamed, _) = created(&mut h, &r, "studio", "Moved elsewhere");
        let (deleted, _) = created(&mut h, &r, "studio", "Deleted elsewhere");

        let check = |h: &mut PinHistory, target: u64, got: &str| {
            let (revision, undo, redo) = (
                h.revision(),
                entries(h.undo_entries()),
                entries(h.redo_entries()),
            );
            let refused = h.undo(&c, PinTarget::Entry(target)).unwrap_err();
            assert_eq!(
                (refused.code, refused.path, refused.entry),
                ("pin_changed_elsewhere", "id", Some(target))
            );
            assert!(
                refused.expected.starts_with("live with sha256 "),
                "{refused:?}"
            );
            assert!(refused.got.starts_with(got), "{refused:?}");
            assert_eq!(revision, h.revision());
            assert_eq!(
                (undo, redo),
                (entries(h.undo_entries()), entries(h.redo_entries()))
            );
        };
        // Another process edits the file, moves the folder to Trash, or deletes it.
        edit_project_pin(&r.data, &r.project, &rewritten, Some("Another note"), None).unwrap();
        check(&mut h, 1, "live with sha256 ");
        trash_project_pin(&r.data, &r.project, &renamed).unwrap();
        check(&mut h, 2, "in Trash with sha256 ");
        let dir = find_project_pin(&r.data, &r.project, &deleted)
            .unwrap()
            .comment_dir;
        fs::remove_dir_all(&dir).unwrap();
        check(&mut h, 3, "absent");
        assert_eq!(live(&r, &deleted), None);

        // A redo checks the same way: an undone create whose Trash copy is gone stays undone.
        let (again, entry) = created(&mut h, &r, "studio", "Undone, then deleted");
        h.undo(&c, PinTarget::Entry(entry)).unwrap();
        let trashed = list_trashed_pins(&r.data, &r.project)
            .unwrap()
            .into_iter()
            .find(|p| p.comment.comment_id == again)
            .unwrap();
        fs::remove_dir_all(&trashed.comment_dir).unwrap();
        let revision = h.revision();
        let refused = h.redo(&c, PinTarget::Entry(entry)).unwrap_err();
        assert_eq!(refused.code, "pin_changed_elsewhere");
        assert!(
            refused.expected.starts_with("in Trash with sha256 "),
            "{refused:?}"
        );
        assert_eq!(refused.got, "absent");
        assert_eq!(
            (h.revision(), entries(h.redo_entries())),
            (revision, vec![entry])
        );
    }

    #[test]
    fn stale_revision_refuses_and_every_dry_run_writes_nothing() {
        let r = Roots::new("dry_runs");
        let mut h = PinHistory::default();
        let (id, _) = created(&mut h, &r, "studio", "Dry");
        let (gone, _) = created(&mut h, &r, "studio", "Already in Trash");
        trash_project_pin(&r.data, &r.project, &gone).unwrap();
        let before = snapshot(&r.data);
        let revision = h.revision();

        let stale = PinCall {
            expected_revision: Some(revision + 5),
            ..call(&r, "studio")
        };
        let results = [
            h.edit(&stale, &id, Some("Stale"), None).map(|_| ()),
            h.trash(&stale, &id).map(|_| ()),
            h.restore(&stale, &gone).map(|_| ()),
            h.undo(&stale, PinTarget::Newest).map(|_| ()),
            h.redo(&stale, PinTarget::Newest).map(|_| ()),
        ];
        for refused in results {
            let refused = refused.unwrap_err();
            assert_eq!(
                (refused.code, refused.path),
                ("revision_conflict", "expected_pins_revision")
            );
            assert_eq!(
                (refused.expected.as_str(), refused.got.as_str()),
                ("7", "2")
            );
        }

        let dry = PinCall {
            dry_run: true,
            expected_revision: Some(revision),
            ..call(&r, "studio")
        };
        let edit = h.edit(&dry, &id, Some("Not written"), None).unwrap();
        assert_eq!(edit.pin.comment.note, "Not written");
        assert_eq!(edit.before.as_ref().map(|b| b.note.as_str()), Some("Dry"));
        let trash = h.trash(&dry, &id).unwrap();
        assert!(trash.trashed);
        let restore = h.restore(&dry, &gone).unwrap();
        assert!(!restore.trashed);
        // Entry 2's pin went to Trash outside the history; entry 1's is as it left it.
        let undo = h.undo(&dry, PinTarget::Entry(1)).unwrap();
        assert_eq!(undo.step.as_ref().map(|s| s.entry), Some(1));
        assert!(undo.trashed);
        for (entry, dry_run, rev) in [
            (edit.entry, edit.dry_run, edit.revision),
            (trash.entry, trash.dry_run, trash.revision),
            (restore.entry, restore.dry_run, restore.revision),
            (undo.entry, undo.dry_run, undo.revision),
        ] {
            assert_eq!((entry, dry_run, rev), (None, true, revision));
        }
        assert_eq!(snapshot(&r.data), before);
        assert_eq!(h.revision(), revision);
        assert_eq!(entries(h.undo_entries()), [1, 2]);
        assert!(h.redo_entries().is_empty());
        assert_eq!(h.changes_since(revision).count(), 0);
    }

    #[test]
    fn the_revision_never_wraps() {
        let r = Roots::new("wrap");
        let mut h = PinHistory::default();
        let (id, _) = created(&mut h, &r, "studio", "Near the end");
        let unrecorded = r.pin("Written, never recorded");
        h.revision = u64::MAX;
        let before = snapshot(&r.data);
        let c = call(&r, "studio");
        let refusals = [
            h.next_revision().map(|_| ()),
            h.record_create("studio", PinCommand::Create, &unrecorded)
                .map(|_| ()),
            h.edit(&c, &id, Some("Never"), None).map(|_| ()),
            h.trash(&c, &id).map(|_| ()),
            h.undo(&c, PinTarget::Newest).map(|_| ()),
        ];
        for refused in refusals {
            let refused = refused.unwrap_err();
            assert_eq!(
                (refused.code, refused.path),
                ("pins_revision_exhausted", "op")
            );
        }
        assert_eq!(snapshot(&r.data), before);
        assert_eq!(h.revision(), u64::MAX);
        assert_eq!(entries(h.undo_entries()), [1]);
        // Forgetting at the end leaves the counter there, where every change still refuses.
        h.forget();
        assert_eq!(h.revision(), u64::MAX);
        assert_eq!(
            h.next_revision().unwrap_err().code,
            "pins_revision_exhausted"
        );
    }

    #[test]
    fn the_history_keeps_its_newest_256_steps() {
        let r = Roots::new("limit");
        let mut h = PinHistory::default();
        let pin = r.pin("Recorded many times");
        for _ in 0..300 {
            h.record_create("studio", PinCommand::Create, &pin).unwrap();
        }
        assert_eq!(h.revision(), 300);
        assert_eq!(h.undo_entries().len(), PIN_HISTORY_LIMIT);
        assert_eq!(h.undo_entries().first().map(|e| e.entry), Some(45));
        assert_eq!(h.next_undo().map(|e| e.entry), Some(300));
        // The change feed keeps fewer: a reader that falls behind reads the store again.
        assert_eq!(h.changes_since(0).count(), PIN_CHANGES_LIMIT);
        assert_eq!(h.changes_since(0).next().map(|c| c.revision), Some(237));
        // Forgetting moves the revision, so no reader mistakes the new history for the old.
        h.forget();
        assert_eq!(h.revision(), 301);
        assert!(h.undo_entries().is_empty() && h.redo_entries().is_empty());
        let mut fresh = PinHistory::default();
        fresh.forget();
        assert_eq!(fresh.revision(), 0);
    }

    /// A `comment.json` whose float does not survive a parse and rewrite byte for byte (serde
    /// JSON's default float parse can move `save_latency_ms` by one ULP): undoing an edit puts
    /// back the exact bytes the edit replaced, so the create before it still undoes.
    #[test]
    fn an_edit_undo_restores_the_exact_bytes_so_earlier_steps_still_undo() {
        let r = Roots::new("exact_bytes");
        let mut h = PinHistory::default();
        let c = call(&r, "studio");
        let mut pin = r.pin("First");
        pin.comment.save_latency_ms = 0.974_248_999_999_999_9;
        let original = comment_json_bytes(&pin.comment).unwrap();
        fs::write(pin.comment_dir.join("comment.json"), &original).unwrap();
        let reparsed: CommentJsonV1 = serde_json::from_slice(&original).unwrap();
        assert_ne!(
            comment_json_bytes(&reparsed).unwrap(),
            original,
            "the fixture's float must not round-trip"
        );
        h.record_create("studio", PinCommand::CreateLive, &pin)
            .unwrap();
        let id = pin.comment.comment_id.clone();
        h.edit(&c, &id, Some("Second"), None).unwrap();
        let edited = fs::read(pin.comment_dir.join("comment.json")).unwrap();
        h.undo(&c, PinTarget::Newest).unwrap();
        assert_eq!(
            fs::read(pin.comment_dir.join("comment.json")).unwrap(),
            original
        );
        h.redo(&c, PinTarget::Newest).unwrap();
        assert_eq!(
            fs::read(pin.comment_dir.join("comment.json")).unwrap(),
            edited
        );
        h.undo(&c, PinTarget::Newest).unwrap();
        h.undo(&c, PinTarget::Newest).unwrap();
        assert_eq!(live(&r, &id), Some(false), "the create undid to Trash");
    }
}
