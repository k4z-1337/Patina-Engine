//! Authored menu pages represented by real retained widgets. Commands are handled by
//! UiTree so keyboard, gamepad, screen-reader activation and headless preview agree.
use super::*;
use crate::{Arrange, Dim, Insets, UiEvent};
pub use engine_core::accessible_menu::{Item, MenuDef};
use std::collections::BTreeMap;

pub struct MenuSession {
    def: MenuDef,
    page: String,
    root: Option<UiId>,
    items: BTreeMap<String, UiId>,
    answers: BTreeMap<(String, String), String>,
}
impl MenuSession {
    pub fn new(def: MenuDef, tree: &mut UiTree) -> Result<Self, String> {
        let mut s = Self::hidden(def)?;
        s.install(tree);
        Ok(s)
    }
    /// A session over `def` on its starting page that adds nothing to a tree until
    /// [`Self::show`].
    ///
    /// # Errors
    /// `def`'s validation error.
    pub fn hidden(def: MenuDef) -> Result<Self, String> {
        def.validate()?;
        Ok(Self {
            page: def.start.clone(),
            def,
            root: None,
            items: Default::default(),
            answers: Default::default(),
        })
    }
    /// Whether the menu is in a tree.
    pub fn is_shown(&self) -> bool {
        self.root.is_some()
    }
    /// Shows `page` in `tree`, in place of the page shown, whose typed values are kept.
    ///
    /// # Errors
    /// `page` is not one of the menu's pages.
    pub fn show(&mut self, tree: &mut UiTree, page: &str) -> Result<(), String> {
        if !self.def.pages.contains_key(page) {
            return Err(format!("the menu has no page {page}"));
        }
        self.keep_answers(tree);
        page.clone_into(&mut self.page);
        self.install(tree);
        Ok(())
    }
    /// Takes the menu out of `tree`, keeping what was typed on the page shown.
    pub fn hide(&mut self, tree: &mut UiTree) {
        self.keep_answers(tree);
        if let Some(root) = self.root.take() {
            tree.remove(root);
        }
        self.items.clear();
    }
    /// Text kept on leaving each page, keyed by (page ID, input ID). Includes
    /// unchanged defaults and cleared fields. Live edits stay in the widget tree.
    #[must_use]
    pub fn answers(&self) -> &BTreeMap<(String, String), String> {
        &self.answers
    }
    /// The last value kept for text input `key` of `page`, if any.
    pub fn answer(&self, page: &str, key: &str) -> Option<&str> {
        self.answers
            .get(&(page.to_owned(), key.to_owned()))
            .map(String::as_str)
    }
    fn keep_answers(&mut self, tree: &UiTree) {
        if self.root.is_none() {
            return;
        }
        for (key, id) in &self.items {
            if let Some(text) = tree.text_value(*id) {
                self.answers
                    .insert((self.page.clone(), key.clone()), text.into());
            }
        }
    }
    pub fn page(&self) -> &str {
        &self.page
    }
    pub fn definition(&self) -> &MenuDef {
        &self.def
    }
    pub fn id(&self, key: &str) -> Option<UiId> {
        self.items.get(key).copied()
    }
    pub fn activate(&mut self, tree: &mut UiTree, event: &UiEvent) -> bool {
        let UiEvent::Activated(id) = event else {
            return false;
        };
        let dest = self.def.pages[&self.page]
            .items
            .iter()
            .find_map(|item| match item {
                Item::Button { id: key, to, .. } if self.id(key) == Some(*id) => Some(to.clone()),
                _ => None,
            });
        if let Some(dest) = dest {
            self.keep_answers(tree);
            self.page = dest;
            self.install(tree);
            true
        } else {
            false
        }
    }
    fn install(&mut self, tree: &mut UiTree) {
        if let Some(root) = self.root.take() {
            tree.remove(root);
        }
        self.items.clear();
        let page = &self.def.pages[&self.page];
        let root = tree.add_root(
            Node::panel("access_menu")
                .arrange(Arrange::Column { gap: 7 })
                .padding(Insets::all(8))
                .size(Dim::Fill, Dim::Fill)
                .accessible_label(&page.heading),
        );
        self.root = Some(root);
        let label = |s: &str| Node::label(s.replace('[', "[["), "access_text").wrap(true);
        tree.add(Some(root), label(&page.heading));
        for item in &page.items {
            let id = match item {
                Item::Button { label: text, .. } => {
                    let id = tree.add(
                        Some(root),
                        Node::button("access_button")
                            .size(Dim::Fill, Dim::Auto)
                            .padding(Insets::all(4)),
                    );
                    tree.add(Some(id), label(text));
                    id
                }
                Item::TextInput {
                    id,
                    label: text,
                    value,
                } => {
                    tree.add(Some(root), label(text));
                    let v = self
                        .answers
                        .get(&(self.page.clone(), id.clone()))
                        .unwrap_or(value);
                    tree.add(
                        Some(root),
                        Node::text_input(text, v, "access_text")
                            .size(Dim::Fill, Dim::Auto)
                            .padding(Insets::all(3)),
                    )
                }
                Item::Caption { speaker, text, .. } => tree.add(
                    Some(root),
                    label(&format!("{speaker}: {text}")).live_region(),
                ),
            };
            self.items.insert(item.id().into(), id);
        }
    }
    pub fn apply_palette(&self, theme: &mut crate::UiTheme) {
        self.apply_palette_for(theme, false);
    }
    pub fn apply_palette_for(&self, theme: &mut crate::UiTheme, high_contrast: bool) {
        let (ink, paper) = self.def.colors(high_contrast);
        let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
        let text = theme.text_styles.entry("access_text".into()).or_default();
        text.color = hex(ink);
        let panel = theme.panels.entry("access_menu".into()).or_default();
        panel.color = Some(hex(paper));
    }
}

/// The theme and the 6 x 10 grid font (no glyph images) a menu is laid out with away from a
/// game: in [`preview`] and Studio's Play.
pub(crate) fn layout_kit(
    menu: &MenuSession,
    high_contrast: bool,
) -> Result<(crate::UiTheme, engine_text::Fonts), String> {
    let mut theme = crate::UiTheme::default();
    menu.apply_palette_for(&mut theme, high_contrast);
    let metrics = engine_text::BmFont::fixed_grid(&engine_text::FixedGridFont {
        page: "preview".into(),
        cell_size: glam::UVec2::new(6, 10),
        columns: 16,
        ..Default::default()
    })
    .map_err(|err| err.to_string())?;
    let mut fonts = engine_text::Fonts::new();
    fonts.insert("preview", engine_text::Font::new(metrics, vec![]));
    theme
        .text_styles
        .entry("access_text".into())
        .or_default()
        .font = "preview".into();
    Ok((theme, fonts))
}

/// One isolated run of the retained menu for authoring clients. The same UiTree receives
/// semantic actions from desktop assistive technology and native browser controls.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MenuAction {
    pub target: String,
    pub input: Input,
}
pub fn preview(
    def: MenuDef,
    actions: &[MenuAction],
    settings: &crate::UiSettings,
) -> Result<serde_json::Value, String> {
    if actions.len() > 256 {
        return Err("use at most 256 menu actions".into());
    }
    let (ink, paper) = def.colors(settings.high_contrast);
    let contrast = if settings.high_contrast {
        21.
    } else {
        def.contrast_ratio()
    };
    let [protanopia, deuteranopia, tritanopia] =
        engine_core::accessible_menu::palette::simulated_contrast(ink, paper)
            .map(|ratio| (ratio * 1000.).round() as u32);
    let mut tree = UiTree::new();
    let mut menu = MenuSession::new(def, &mut tree)?;
    let (theme, fonts) = layout_kit(&menu, settings.high_contrast)?;
    let ctx = crate::UiContext {
        theme: &theme,
        fonts: &fonts,
        assets: None,
        settings,
    };
    tree.update(0., &crate::UiInput::default(), &ctx);
    for (i, a) in actions.iter().enumerate() {
        let id = menu
            .id(&a.target)
            .ok_or_else(|| format!("action {i}: no target {} on page {}", a.target, menu.page()))?;
        if !tree.accessible_action(Request {
            id: id.access_id(),
            input: a.input.clone(),
        }) {
            return Err(format!("action {i}: unsupported action on {}", a.target));
        }
        for e in tree.drain_events() {
            menu.activate(&mut tree, &e);
        }
        tree.update(0., &crate::UiInput::default(), &ctx);
    }
    let snapshot = tree.accessibility_tree(&menu.def.title);
    let labels: Vec<_> = snapshot
        .nodes
        .iter()
        .filter(|n| n.focusable && n.label.trim().is_empty())
        .map(|n| n.id.clone())
        .collect();
    Ok(
        serde_json::json!({"page":menu.page(),"tree":snapshot,"contrast_ratio":contrast,"normal_text_contrast_pass":contrast>=4.5,
        "simulated_contrast_milli":{"protanopia":protanopia,"deuteranopia":deuteranopia,"tritanopia":tritanopia},"missing_control_labels":labels,"reduced_motion":settings.reduced_motion,"text_scale":settings.text_scale,
        "focus_pulse_allowed":settings.pulse&&!settings.reduced_motion,"button_flash_allowed":settings.flash&&!settings.reduced_motion}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{UiActions, UiContext, UiInputTracker, UiSettings, UiTheme};
    use engine_core::Resources;
    use engine_input::{ActionMap, ActiveInputDevice, GamepadButtonKind, InputBinding, InputState};

    #[test]
    fn harbor_is_navigable_with_only_a_pad_or_a_single_confirm_switch() {
        for switch in [false, true] {
            let mut res = Resources::new();
            res.insert(InputState::default());
            res.insert(ActionMap::default_navigation());
            let mut tree = UiTree::new();
            let mut menu = MenuSession::new(
                serde_json::from_str(include_str!("../../../../testdata/accessibility/menu.json"))
                    .unwrap(),
                &mut tree,
            )
            .unwrap();
            let settings = UiSettings {
                text_scale: 2,
                reduced_motion: true,
                ..Default::default()
            };
            let context = UiContext {
                theme: &UiTheme::default(),
                fonts: &engine_text::Fonts::new(),
                assets: None,
                settings: &settings,
            };
            let mut tracker = UiInputTracker::default();
            tree.update(0., &Default::default(), &context);
            let mut scanner = super::super::preferences::SwitchScan::default();
            if switch {
                scanner.update(Some(500), 0.49, &mut tree);
                assert_eq!(tree.focused(), menu.id("name"));
                scanner.update(Some(500), 0.02, &mut tree);
            }
            let mut input = |button, tree: &mut UiTree, menu: &mut MenuSession| {
                for pressed in [true, false] {
                    let state = res.get_mut::<InputState>().unwrap();
                    state.begin_frame();
                    state.set_binding_state(
                        InputBinding::Gamepad(button),
                        pressed,
                        ActiveInputDevice::Gamepad,
                    );
                    let frame = tracker.build(&res, &UiActions::default(), &settings, 1, 0.016);
                    tree.update(0.016, &frame, &context);
                    for e in tree.drain_events() {
                        menu.activate(tree, &e);
                    }
                }
            };
            if !switch {
                input(GamepadButtonKind::DPadDown, &mut tree, &mut menu);
            }
            assert_eq!(tree.focused(), menu.id("speak"));
            input(GamepadButtonKind::South, &mut tree, &mut menu);
            assert_eq!(menu.page(), "ferry");
            input(GamepadButtonKind::South, &mut tree, &mut menu);
            assert_eq!(menu.page(), "welcome");
        }
    }
}
