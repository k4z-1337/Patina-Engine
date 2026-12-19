//! The only way a Studio panel changes an existing pin: through the pin history Studio shares
//! with the agents it hosts ([`StudioState::pin_history`]), so every change is one undoable,
//! counted step whichever door made it. Native only, like the Comments dock.
//!
//! Studio has no audit log of its own: each change is logged to the console with its actor
//! ([`StudioState::log_pin_changes`]), the person's and every hosted agent's alike.
use crate::{StudioState, state::LogLevel};
use engine_debug::{
    PinCategory,
    debug_pins::history::{PinCall, PinOutcome, PinRefusal, PinTarget},
};

/// Which pin change a Studio call makes.
enum Change<'a> {
    Edit(&'a str, Option<&'a str>, Option<PinCategory>),
    Trash(&'a str),
    Restore(&'a str),
    /// `Some(entry)` names a step; `None` takes the actor's own newest.
    Undo(Option<u64>),
    Redo(Option<u64>),
}

/// Step `entry` when named, else `actor`'s own newest.
fn target(entry: Option<u64>, actor: &str) -> PinTarget<'_> {
    entry.map_or(PinTarget::NewestBy(actor), PinTarget::Entry)
}

impl StudioState {
    /// Makes `change` as `actor` through the shared history, then logs what changed.
    fn change_pin(
        &mut self,
        change: Change<'_>,
        actor: &str,
        dry_run: bool,
    ) -> Result<PinOutcome, PinRefusal> {
        let (data_root, project_root) = (self.pin_data_root(), self.pin_project_root());
        let call = PinCall {
            data_root: &data_root,
            project_root: &project_root,
            actor,
            expected_revision: None,
            dry_run,
        };
        let history = &mut self.pin_history;
        let outcome = match change {
            Change::Edit(id, note, category) => history.edit(&call, id, note, category),
            Change::Trash(id) => history.trash(&call, id),
            Change::Restore(id) => history.restore(&call, id),
            // Like Ctrl+Z on the map (ADR-0014 (g)): the actor's own newest step, so the
            // person never takes back an agent's change without naming it; Pin history names
            // any step by entry, as an agent's `undo` with `entry` does.
            Change::Undo(entry) => history.undo(&call, target(entry, actor)),
            Change::Redo(entry) => history.redo(&call, target(entry, actor)),
        };
        self.log_pin_changes();
        outcome
    }

    /// Edit pin `id`'s note and/or category as `actor`; a dry run checks and writes nothing.
    pub(crate) fn edit_pin(
        &mut self,
        id: &str,
        note: Option<&str>,
        category: Option<PinCategory>,
        actor: &str,
        dry_run: bool,
    ) -> Result<PinOutcome, PinRefusal> {
        self.change_pin(Change::Edit(id, note, category), actor, dry_run)
    }

    /// Move live pin `id` to its session's Trash as `actor` (destructive, `debug_pin.trash`).
    pub(crate) fn trash_pin(
        &mut self,
        id: &str,
        actor: &str,
        dry_run: bool,
    ) -> Result<PinOutcome, PinRefusal> {
        self.change_pin(Change::Trash(id), actor, dry_run)
    }

    /// Move pin `id` back from its session's Trash as `actor`.
    pub(crate) fn restore_pin(
        &mut self,
        id: &str,
        actor: &str,
        dry_run: bool,
    ) -> Result<PinOutcome, PinRefusal> {
        self.change_pin(Change::Restore(id), actor, dry_run)
    }

    /// Undo `actor`'s own newest pin change: the dock's Undo pin change, as Ctrl+Z.
    pub(crate) fn undo_pin_change(&mut self, actor: &str) -> Result<PinOutcome, PinRefusal> {
        self.change_pin(Change::Undo(None), actor, false)
    }

    /// Redo `actor`'s own most recently undone pin change: the dock's Redo pin change.
    pub(crate) fn redo_pin_change(&mut self, actor: &str) -> Result<PinOutcome, PinRefusal> {
        self.change_pin(Change::Redo(None), actor, false)
    }

    /// Undo pin step `entry`, whoever made it, as `actor`: a Pin history row's Undo, as an
    /// agent's `undo` with `entry`. Later steps on the same pin refuse `undo_conflict`.
    pub(crate) fn undo_pin_entry(
        &mut self,
        entry: u64,
        actor: &str,
    ) -> Result<PinOutcome, PinRefusal> {
        self.change_pin(Change::Undo(Some(entry)), actor, false)
    }

    /// Redo undone pin step `entry`, whoever made it, as `actor`: a Pin history row's Redo.
    pub(crate) fn redo_pin_entry(
        &mut self,
        entry: u64,
        actor: &str,
    ) -> Result<PinOutcome, PinRefusal> {
        self.change_pin(Change::Redo(Some(entry)), actor, false)
    }

    /// Logs `"{actor} {label}"` for every pin change since the last call, from either door.
    pub(crate) fn log_pin_changes(&mut self) {
        let lines: Vec<String> = self
            .pin_history
            .changes_since(self.pins_logged)
            .map(|c| format!("{} {}", c.actor, c.label))
            .collect();
        self.pins_logged = self.pin_history.revision();
        for line in lines {
            self.log(LogLevel::Info, line);
        }
    }
}
