//! The only way a Studio panel changes an existing pin: through the pin history Studio shares
//! with the agents it hosts ([`StudioState::pin_history`]), so every change is one undoable,
//! counted step whichever door made it. Native only, like the Comments dock.
use crate::StudioState;
use engine_debug::{
    PinCategory,
    debug_pins::history::{PinCall, PinOutcome, PinRefusal},
};

impl StudioState {
    /// Edit pin `id`'s note and/or category as `actor`; a dry run checks and writes nothing.
    pub(crate) fn edit_pin(
        &mut self,
        id: &str,
        note: Option<&str>,
        category: Option<PinCategory>,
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
        self.pin_history.edit(&call, id, note, category)
    }
}
