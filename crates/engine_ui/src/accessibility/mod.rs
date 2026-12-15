//! Semantic snapshots of the actual retained UI, plus the common activation and editing path.
use crate::{Node, UiId, UiTree, Widget};
pub use engine_platform::ui_access::{AccessNode, AccessTree, Bridge, Input, Request, Role};
mod entry;
pub mod menu;
pub mod pause;
pub mod preferences;
pub use entry::TextEntry;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Semantics {
    pub label: Option<String>,
    pub live: bool,
    pub entry: Option<TextEntry>,
}
impl Node {
    pub fn accessible_label(mut self, s: impl Into<String>) -> Self {
        self.semantics.label = Some(s.into());
        self
    }
    /// A changing caption or speaker line, announced when the complete line changes.
    pub fn live_region(mut self) -> Self {
        self.semantics.live = true;
        self
    }
    pub fn text_input(
        label: impl Into<String>,
        value: impl Into<String>,
        style: impl Into<String>,
    ) -> Self {
        let entry = TextEntry::new(value.into());
        let mut node =
            Self::label(entry.display().replace('[', "[["), style).accessible_label(label);
        node.focusable = true;
        node.semantics.entry = Some(entry);
        node
    }
}
impl UiId {
    pub fn access_id(self) -> String {
        (u64::from(self.generation) << 32 | u64::from(self.index)).to_string()
    }
    fn from_access_id(s: &str) -> Option<Self> {
        let n = s.parse::<u64>().ok()?;
        if n.to_string() != s {
            return None;
        }
        Some(Self {
            index: (n & u64::from(u32::MAX)) as u32,
            generation: (n >> 32) as u32,
        })
    }
}
impl UiTree {
    pub fn accessibility_tree(&self, title: &str) -> AccessTree {
        let mut snapshot = AccessTree {
            title: title.into(),
            nodes: vec![],
            focused: self.focused().map(UiId::access_id),
        };
        let roots = self
            .top_modal()
            .map_or_else(|| self.roots().to_vec(), |r| vec![r]);
        let mut todo: Vec<_> = roots.iter().rev().map(|id| (*id, None, true)).collect();
        let scale = f64::from(self.canvas().scale);
        while let Some((id, parent, parent_enabled)) = todo.pop() {
            let Some(n) = self.get(id) else { continue };
            if !n.visible {
                continue;
            }
            let role = if self.top_modal() == Some(id) {
                Role::Dialog
            } else if n.semantics.entry.is_some() {
                Role::TextInput
            } else if n.semantics.live {
                Role::Status
            } else {
                match &n.widget {
                    Widget::Label(_) => Role::Label,
                    Widget::Button { .. } => Role::Button,
                    Widget::ProgressBar { .. } | Widget::Ring { .. } => Role::Progress,
                    Widget::Icon { .. } => Role::Image,
                    _ => Role::Group,
                }
            };
            let text = |widget: &Widget| match widget {
                Widget::Label(l) => l.plain_chars().into_iter().collect(),
                _ => String::new(),
            };
            let mut label = n.semantics.label.clone().unwrap_or_else(|| text(&n.widget));
            if role == Role::Button && label.is_empty() {
                let mut stack = n.children.clone();
                stack.reverse();
                let mut pieces = Vec::new();
                while let Some(cid) = stack.pop() {
                    if let Some(child) = self.get(cid)
                        && child.visible
                    {
                        let part = text(&child.widget);
                        if !part.is_empty() {
                            pieces.push(part)
                        }
                        stack.extend(child.children.iter().rev().copied());
                    }
                }
                label = pieces.join(" ");
            }
            if role == Role::Image && label.is_empty() {
                continue;
            }
            let value = n
                .semantics
                .entry
                .as_ref()
                .map(|e| e.value().to_owned())
                .unwrap_or_default();
            let range = match &n.widget {
                Widget::ProgressBar { value, max, .. } | Widget::Ring { value, max, .. }
                    if value.is_finite() && max.is_finite() && *max > 0. =>
                {
                    Some([f64::from(value.clamp(0., *max)), f64::from(*max)])
                }
                _ => None,
            };
            let rect = n.rect;
            let x = f64::from(rect.min.x);
            let y = f64::from(rect.min.y);
            let enabled = parent_enabled && n.enabled;
            let key = id.access_id();
            snapshot.nodes.push(AccessNode {
                id: key.clone(),
                parent,
                role,
                label,
                value,
                enabled,
                focusable: n.focusable,
                bounds: [
                    x * scale,
                    y * scale,
                    (x + f64::from(rect.size.x)) * scale,
                    (y + f64::from(rect.size.y)) * scale,
                ],
                range,
            });
            if !matches!(role, Role::Button | Role::TextInput) {
                todo.extend(
                    n.children
                        .iter()
                        .rev()
                        .map(|id| (*id, Some(key.clone()), enabled)),
                );
            }
        }
        if !snapshot
            .nodes
            .iter()
            .any(|n| snapshot.focused.as_ref() == Some(&n.id))
        {
            snapshot.focused = None
        }
        snapshot
    }
    pub fn accessible_action(&mut self, req: Request) -> bool {
        let Some(id) = UiId::from_access_id(&req.id) else {
            return false;
        };
        match req.input {
            Input::FocusNext | Input::FocusPrevious => {
                let controls = self.focus_candidates();
                let Some(index) = controls.iter().position(|(k, _)| *k == id) else {
                    return false;
                };
                let next = if req.input == Input::FocusNext {
                    (index + 1) % controls.len()
                } else {
                    (index + controls.len() - 1) % controls.len()
                };
                self.focus(controls[next].0)
            }
            input => {
                let enabled = self
                    .accessibility_tree("")
                    .nodes
                    .into_iter()
                    .any(|n| n.id == req.id && n.enabled && n.focusable);
                if !enabled {
                    return false;
                }
                match input {
                    Input::Focus => self.focus(id),
                    Input::Activate => self.focus(id) && self.activate(id),
                    other => {
                        if self.focused() != Some(id) && !matches!(other, Input::SetValue { .. }) {
                            return false;
                        }
                        let Some(n) = self.get_mut(id) else {
                            return false;
                        };
                        let Some(entry) = &mut n.semantics.entry else {
                            return false;
                        };
                        if !entry.edit(other) {
                            return false;
                        }
                        let Widget::Label(label) = &mut n.widget else {
                            return false;
                        };
                        label.replace_text(entry.display().replace('[', "[["));
                        true
                    }
                }
            }
        }
    }
    pub fn text_value(&self, id: UiId) -> Option<&str> {
        Some(self.get(id)?.semantics.entry.as_ref()?.value())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{UiContext, UiInput, UiSettings, UiTheme};
    #[test]
    fn omits_background_modal_and_stale_ids_and_uses_descendant_button_name() {
        let mut t = UiTree::new();
        let bg = t.add_root(Node::button("base").size_px(100, 20));
        t.add(Some(bg), Node::label("[c=#fff]Play[/c]", "base"));
        let modal = t.add_root(
            Node::panel("p")
                .size_px(160, 100)
                .accessible_label("Resume"),
        );
        let button = t.add(Some(modal), Node::button("base").size_px(100, 20));
        t.add(Some(button), Node::label("Continue", "base"));
        t.push_modal(modal);
        t.update(
            0.,
            &UiInput::default(),
            &UiContext {
                theme: &UiTheme::default(),
                fonts: &engine_text::Fonts::new(),
                assets: None,
                settings: &UiSettings::default(),
            },
        );
        let snapshot = t.accessibility_tree("Game");
        assert_eq!(snapshot.nodes.len(), 2);
        assert_eq!(snapshot.nodes[0].role, Role::Dialog);
        assert_eq!(snapshot.nodes[1].label, "Continue");
        assert!(!t.accessible_action(Request {
            id: bg.access_id(),
            input: Input::Activate
        }));
        let old = button.access_id();
        t.remove(button);
        t.add(Some(modal), Node::button("b"));
        assert!(!t.accessible_action(Request {
            id: old,
            input: Input::Activate
        }));
    }
    #[test]
    fn middle_of_text_composition_replaces_a_utf16_selection_and_can_be_cancelled() {
        let mut entry = TextEntry::new("A👩‍🚀Z".into());
        entry.edit(Input::Select { start: 1, end: 6 });
        entry.edit(Input::Preedit { text: "し".into() });
        assert_eq!(entry.display(), "AしZ");
        assert_eq!(entry.value(), "A👩‍🚀Z");
        entry.edit(Input::CancelComposition);
        assert_eq!(entry.display(), "A👩‍🚀Z");
        entry.edit(Input::Commit { text: "詩".into() });
        assert_eq!(entry.value(), "A詩Z");
    }
    #[test]
    fn composition_updates_once_and_backspace_uses_whole_graphemes() {
        let mut entry = TextEntry::new("a👩‍🚀".into());
        entry.edit(Input::Preedit { text: "か".into() });
        assert_eq!(entry.value(), "a👩‍🚀");
        entry.edit(Input::Preedit { text: "海".into() });
        assert_eq!(entry.display(), "a👩‍🚀海");
        entry.edit(Input::Commit { text: "海".into() });
        assert_eq!(entry.value(), "a👩‍🚀海");
        entry.edit(Input::Backspace);
        entry.edit(Input::Backspace);
        assert_eq!(entry.value(), "a");
        entry.edit(Input::Preedit { text: "中".into() });
        entry.edit(Input::CancelComposition);
        assert_eq!(entry.display(), "a");
    }
}
