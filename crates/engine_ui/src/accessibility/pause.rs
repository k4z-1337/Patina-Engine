//! A scene's game menu as a pause menu: the one host the exported game and Studio's Play both
//! drive. The game opens it with Esc or a gamepad's Start, Studio's Play with F1; while it is
//! open the host pauses the game, so no fixed or script tick runs.
use super::menu::{Item, MenuDef, MenuSession};
use super::{Input, Request};
use crate::{UiEvent, UiTree};

/// What one input did to the menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuChange {
    /// The menu opened on its starting page.
    Opened,
    /// Another page shows: a button led there, or Back returned to it.
    Page,
    /// The menu closed.
    Closed,
}

impl MenuChange {
    /// `opened`, `page` or `closed`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Opened => "opened",
            Self::Page => "page",
            Self::Closed => "closed",
        }
    }
}

/// A scene's game menu ([`MenuDef`]) opened over the paused game.
///
/// Back returns to the page shown before; on the starting page it closes the menu. Values typed
/// into text inputs stay in the menu, kept across pages and openings. Hosts can read them on close.
pub struct PauseMenu {
    session: MenuSession,
    /// Pages shown before the current one since the menu last showed its starting page.
    trail: Vec<String>,
}

impl PauseMenu {
    /// A closed menu over `def`.
    ///
    /// # Errors
    /// `def`'s validation error.
    pub fn new(def: MenuDef) -> Result<Self, String> {
        Ok(Self {
            session: MenuSession::hidden(def)?,
            trail: Vec::new(),
        })
    }

    /// Whether the menu is open.
    #[must_use]
    pub fn is_open(&self) -> bool {
        self.session.is_shown()
    }

    /// The page shown, or shown last.
    #[must_use]
    pub fn page(&self) -> &str {
        self.session.page()
    }

    /// The menu's session, for its definition, items and kept values.
    #[must_use]
    pub fn session(&self) -> &MenuSession {
        &self.session
    }

    /// Opens the menu in `tree` on its starting page. Nothing when it is open.
    pub fn open(&mut self, tree: &mut UiTree) -> Option<MenuChange> {
        if self.is_open() {
            return None;
        }
        let start = self.session.definition().start.clone();
        self.trail.clear();
        // The starting page is a page of the validated definition.
        self.session.show(tree, &start).ok()?;
        Some(MenuChange::Opened)
    }

    /// Closes the menu, keeping what was typed. Nothing when it is closed.
    pub fn close(&mut self, tree: &mut UiTree) -> Option<MenuChange> {
        if !self.is_open() {
            return None;
        }
        self.session.hide(tree);
        self.trail.clear();
        Some(MenuChange::Closed)
    }

    /// Back: the page shown before this one, or closing on the starting page. Nothing when the
    /// menu is closed.
    pub fn back(&mut self, tree: &mut UiTree) -> Option<MenuChange> {
        if !self.is_open() {
            return None;
        }
        if self.page() == self.session.definition().start {
            return self.close(tree);
        }
        let to = self
            .trail
            .pop()
            .unwrap_or_else(|| self.session.definition().start.clone());
        self.session.show(tree, &to).ok()?;
        Some(MenuChange::Page)
    }

    /// The pause key (Esc, a gamepad's Start, Studio's F1): opens a closed menu, and is Back
    /// in an open one.
    pub fn pause_key(&mut self, tree: &mut UiTree) -> Option<MenuChange> {
        if self.is_open() {
            self.back(tree)
        } else {
            self.open(tree)
        }
    }

    /// `event` from `tree`: a button of the page shown leads to its page.
    pub fn handle(&mut self, tree: &mut UiTree, event: &UiEvent) -> Option<MenuChange> {
        if !self.is_open() {
            return None;
        }
        let before = self.page().to_owned();
        if !self.session.activate(tree, event) {
            return None;
        }
        if self.page() == self.session.definition().start {
            self.trail.clear();
        } else {
            self.trail.push(before);
        }
        Some(MenuChange::Page)
    }

    /// Performs `input` on item `key` of the page shown, as assistive technology or Studio's
    /// drawn menu does, and handles what the tree reports.
    ///
    /// # Errors
    /// The menu is closed, the page has no item `key`, or the item does not take `input`.
    pub fn act(
        &mut self,
        tree: &mut UiTree,
        key: &str,
        input: Input,
    ) -> Result<Option<MenuChange>, String> {
        if !self.is_open() {
            return Err("the game menu is closed".into());
        }
        let id = self
            .session
            .id(key)
            .ok_or_else(|| format!("page {} has no item {key}", self.page()))?;
        if !tree.accessible_action(Request {
            id: id.access_id(),
            input,
        }) {
            return Err(format!(
                "item {key} on page {} does not take that",
                self.page()
            ));
        }
        let mut change = None;
        for event in tree.drain_events() {
            change = self.handle(tree, &event).or(change);
        }
        Ok(change)
    }

    /// The sound cues of the captions on the page shown. Nothing plays them yet: a scene cannot
    /// name the sound a menu cue is, so hosts report each as not played.
    #[must_use]
    pub fn cues(&self) -> Vec<&str> {
        if !self.is_open() {
            return Vec::new();
        }
        self.session.definition().pages[self.page()]
            .items
            .iter()
            .filter_map(|item| match item {
                Item::Caption { cue: Some(cue), .. } => Some(cue.as_str()),
                _ => None,
            })
            .collect()
    }
}

/// A [`PauseMenu`] in a tree of its own, laid out with the grid font [`super::menu::preview`]
/// uses: the host for a client that draws the menu itself, as Studio's Play does, through the
/// same pages, Back, kept values and cues as the game.
pub struct DetachedMenu {
    menu: PauseMenu,
    tree: UiTree,
    theme: crate::UiTheme,
    fonts: engine_text::Fonts,
    settings: crate::UiSettings,
}

impl DetachedMenu {
    /// A closed menu over `def`.
    ///
    /// # Errors
    /// `def`'s validation error.
    pub fn new(def: MenuDef) -> Result<Self, String> {
        let menu = PauseMenu::new(def)?;
        let (theme, fonts) = super::menu::layout_kit(menu.session(), false)?;
        Ok(Self {
            menu,
            tree: UiTree::new(),
            theme,
            fonts,
            settings: crate::UiSettings::default(),
        })
    }

    /// The menu.
    #[must_use]
    pub fn menu(&self) -> &PauseMenu {
        &self.menu
    }

    /// The menu's tree, laid out.
    #[must_use]
    pub fn tree(&self) -> &UiTree {
        &self.tree
    }

    /// The value item `key` of the page shown holds, if it is a text input.
    #[must_use]
    pub fn value(&self, key: &str) -> Option<&str> {
        self.tree.text_value(self.menu.session().id(key)?)
    }

    fn lay_out(&mut self, change: Option<MenuChange>) -> Option<MenuChange> {
        let ctx = crate::UiContext {
            theme: &self.theme,
            fonts: &self.fonts,
            assets: None,
            settings: &self.settings,
        };
        self.tree.update(0., &crate::UiInput::default(), &ctx);
        change
    }

    /// See [`PauseMenu::pause_key`].
    pub fn pause_key(&mut self) -> Option<MenuChange> {
        let change = self.menu.pause_key(&mut self.tree);
        self.lay_out(change)
    }

    /// See [`PauseMenu::back`].
    pub fn back(&mut self) -> Option<MenuChange> {
        let change = self.menu.back(&mut self.tree);
        self.lay_out(change)
    }

    /// See [`PauseMenu::close`].
    pub fn close(&mut self) -> Option<MenuChange> {
        let change = self.menu.close(&mut self.tree);
        self.lay_out(change)
    }

    /// See [`PauseMenu::act`].
    ///
    /// # Errors
    /// As [`PauseMenu::act`].
    pub fn act(&mut self, key: &str, input: Input) -> Result<Option<MenuChange>, String> {
        let change = self.menu.act(&mut self.tree, key, input)?;
        Ok(self.lay_out(change))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn harbor() -> MenuDef {
        serde_json::from_str(include_str!("../../../../testdata/accessibility/menu.json")).unwrap()
    }

    /// Open, change page, Back, close on the starting page; typed values stay; cues are named.
    #[test]
    fn the_pause_key_opens_back_steps_and_closes_on_the_start_page() {
        let mut m = DetachedMenu::new(harbor()).unwrap();
        let nodes = |m: &DetachedMenu| m.tree().accessibility_tree("t").nodes.len();
        assert!(!m.menu().is_open());
        assert_eq!(nodes(&m), 0, "nothing shown");
        assert_eq!(m.back(), None, "Back does nothing while closed");
        assert_eq!(m.pause_key(), Some(MenuChange::Opened));
        assert_eq!(m.menu().page(), "welcome");
        assert_eq!(m.menu().cues(), Vec::<&str>::new());
        let typed = Input::SetValue {
            value: "Mira".into(),
        };
        assert_eq!(m.act("name", typed), Ok(None));
        assert_eq!(m.act("speak", Input::Activate), Ok(Some(MenuChange::Page)));
        assert_eq!(m.menu().page(), "ferry");
        assert_eq!(m.menu().cues(), ["bell"]);
        assert_eq!(m.pause_key(), Some(MenuChange::Page));
        assert_eq!(
            m.menu().page(),
            "welcome",
            "Back returns to the page before"
        );
        assert_eq!(m.pause_key(), Some(MenuChange::Closed));
        assert!(!m.menu().is_open());
        assert_eq!(nodes(&m), 0, "the tree is empty");
        assert_eq!(
            m.act("speak", Input::Activate),
            Err("the game menu is closed".into())
        );
        // Reopened, the typed name is still there.
        assert_eq!(m.pause_key(), Some(MenuChange::Opened));
        assert_eq!(m.value("name"), Some("Mira"));
        assert_eq!(m.menu().session().answer("welcome", "name"), Some("Mira"));
    }

    /// A button back to the starting page empties the trail, so Back there closes.
    #[test]
    fn back_on_the_start_page_closes_however_it_was_reached() {
        let mut m = DetachedMenu::new(harbor()).unwrap();
        m.pause_key();
        m.act("speak", Input::Activate).unwrap();
        assert_eq!(m.act("back", Input::Activate), Ok(Some(MenuChange::Page)));
        assert_eq!(m.menu().page(), "welcome");
        assert_eq!(m.back(), Some(MenuChange::Closed));
        assert_eq!(m.pause_key(), Some(MenuChange::Opened), "it reopens");
        assert_eq!(m.menu().page(), "welcome", "on its starting page");
        assert_eq!(
            m.act("missing", Input::Activate),
            Err("page welcome has no item missing".into())
        );
    }
}
