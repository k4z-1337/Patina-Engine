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
    Undo,
    Redo,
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
            // Like Ctrl+Z: the newest step, whoever made it.
            Change::Undo => history.undo(&call, PinTarget::Newest),
            Change::Redo => history.redo(&call, PinTarget::Newest),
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

    /// Undo the newest pin change, whichever door made it, as `actor`: the dock's Undo pin
    /// change.
    pub(crate) fn undo_pin_change(&mut self, actor: &str) -> Result<PinOutcome, PinRefusal> {
        self.change_pin(Change::Undo, actor, false)
    }

    /// Redo the newest undone pin change as `actor`: the dock's Redo pin change.
    pub(crate) fn redo_pin_change(&mut self, actor: &str) -> Result<PinOutcome, PinRefusal> {
        self.change_pin(Change::Redo, actor, false)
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
