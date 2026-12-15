//! A pause the game itself holds, such as its pause menu, separate from the window-occlusion
//! pause, so showing the window again never resumes a game paused under its menu.

use crate::resources::Resources;

/// Whether the game holds simulation time paused (its pause menu is open).
///
/// `engine_platform` keeps [`crate::Time`] paused while this is held, whatever the window's
/// visibility does; `engine_platform::hold_game_pause` holds and releases it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GamePause {
    /// `true` while the game holds the pause.
    pub held: bool,
}

impl GamePause {
    /// Whether `res` holds a game pause.
    #[inline]
    pub fn is_active(res: &Resources) -> bool {
        res.get::<Self>().is_some_and(|p| p.held)
    }
}
