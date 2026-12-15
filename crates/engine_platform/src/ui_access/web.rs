use super::{AccessNode, Bridge, Input, Request, Role};
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};
use wasm_bindgen::{JsCast, JsValue, closure::Closure};
use web_sys::{
    CompositionEvent, Document, Element, Event, HtmlElement, HtmlInputElement, InputEvent,
    KeyboardEvent, KeyboardEventInit,
};

type Listener = (&'static str, Closure<dyn FnMut(Event)>);

// Retain the DOM objects across updates. Replacing a focused input would cancel native IME
// composition and reset the caret, while replacing live regions would repeat announcements.
pub(crate) struct Mirror {
    doc: Document,
    root: Element,
    canvas: Element,
    bridge: Bridge,
    revision: u64,
    elements: BTreeMap<String, (Role, Element)>,
    composing: Rc<RefCell<BTreeSet<String>>>,
    listeners: Vec<Listener>,
    /// Escape handed to the canvas: `keydown` on the mirror, `keyup` on the document.
    escape: Vec<Listener>,
}
impl Mirror {
    pub fn new(bridge: Bridge, canvas_id: &str) -> Result<Self, JsValue> {
        let doc = web_sys::window()
            .and_then(|w| w.document())
            .ok_or("no document")?;
        let canvas = doc.get_element_by_id(canvas_id).ok_or("no game canvas")?;
        let root = doc.create_element("section")?;
        root.set_attribute("data-patina-access", "")?;
        root.set_attribute("style","position:absolute;width:1px;height:1px;padding:0;clip-path:inset(50%);overflow:hidden;white-space:nowrap;")?;
        canvas
            .parent_node()
            .ok_or("detached canvas")?
            .insert_before(&root, canvas.next_sibling().as_ref())?;
        let mut mirror = Self {
            doc,
            root,
            canvas,
            bridge,
            revision: 0,
            elements: BTreeMap::new(),
            composing: Default::default(),
            listeners: Vec::new(),
            escape: Vec::new(),
        };
        for name in [
            "focusin",
            "click",
            "keyup",
            "select",
            "input",
            "compositionstart",
            "compositionupdate",
            "compositionend",
            "focusout",
        ] {
            let bridge = mirror.bridge.clone();
            let composing = mirror.composing.clone();
            let f = Closure::wrap(Box::new(move |e: Event| {
                let Some(el) = e.target().and_then(|t| t.dyn_into::<Element>().ok()) else {
                    return;
                };
                let Some(id) = el.get_attribute("data-patina-node") else {
                    return;
                };
                let input = match name {
                    "focusin" => Input::Focus,
                    "keyup" | "select" if !composing.borrow().contains(&id) => {
                        let Some(field) = el.dyn_ref::<HtmlInputElement>() else {
                            return;
                        };
                        let (Ok(Some(start)), Ok(Some(end))) =
                            (field.selection_start(), field.selection_end())
                        else {
                            return;
                        };
                        Input::Select { start, end }
                    }
                    "click" if el.tag_name() == "BUTTON" => Input::Activate,
                    "compositionstart" => {
                        composing.borrow_mut().insert(id.clone());
                        let Some(field) = el.dyn_ref::<HtmlInputElement>() else {
                            return;
                        };
                        let (Ok(Some(start)), Ok(Some(end))) =
                            (field.selection_start(), field.selection_end())
                        else {
                            return;
                        };
                        Input::Select { start, end }
                    }
                    "compositionupdate" => Input::Preedit {
                        text: e
                            .dyn_ref::<CompositionEvent>()
                            .and_then(|c| c.data())
                            .unwrap_or_default(),
                    },
                    "compositionend" => {
                        composing.borrow_mut().remove(&id);
                        let Some(field) = el.dyn_ref::<HtmlInputElement>() else {
                            return;
                        };
                        Input::SetValue {
                            value: field.value(),
                        }
                    }
                    "input"
                        if !composing.borrow().contains(&id)
                            && !e
                                .dyn_ref::<InputEvent>()
                                .is_some_and(InputEvent::is_composing) =>
                    {
                        let Some(field) = el.dyn_ref::<HtmlInputElement>() else {
                            return;
                        };
                        Input::SetValue {
                            value: field.value(),
                        }
                    }
                    "focusout" => {
                        composing.borrow_mut().remove(&id);
                        Input::CancelComposition
                    }
                    _ => return,
                };
                bridge.send(Request { id, input });
            }) as Box<dyn FnMut(Event)>);
            mirror
                .root
                .add_event_listener_with_callback(name, f.as_ref().unchecked_ref())?;
            mirror.listeners.push((name, f));
        }
        // Escape is the game's own key (a pause menu's Back): pressed on a mirrored control, it
        // is handed to the canvas as the same key, unless it ends an IME composition. Its
        // release is handed on wherever focus is by then, as the control may be gone (the menu
        // closed), so the game never holds a key that is up.
        let held = Rc::new(std::cell::Cell::new(false));
        for name in ["keydown", "keyup"] {
            let canvas = mirror.canvas.clone();
            let held = held.clone();
            let f = Closure::wrap(Box::new(move |e: Event| {
                let Some(key) = e.dyn_ref::<KeyboardEvent>() else {
                    return;
                };
                if key.code() != "Escape" {
                    return;
                }
                if name == "keydown" {
                    if key.is_composing() {
                        return;
                    }
                    held.set(true);
                } else if !held.replace(false) {
                    return;
                }
                let init = KeyboardEventInit::new();
                init.set_key("Escape");
                init.set_code("Escape");
                init.set_repeat(key.repeat());
                if let Ok(forward) = KeyboardEvent::new_with_keyboard_event_init_dict(name, &init) {
                    let _ = canvas.dispatch_event(&forward);
                }
            }) as Box<dyn FnMut(Event)>);
            let target: &web_sys::EventTarget = if name == "keydown" {
                &mirror.root
            } else {
                &mirror.doc
            };
            target.add_event_listener_with_callback(name, f.as_ref().unchecked_ref())?;
            mirror.escape.push((name, f));
        }
        Ok(mirror)
    }
    pub fn sync(&mut self) -> Result<(), JsValue> {
        let (revision, snapshot) = self.bridge.snapshot();
        if revision == self.revision {
            return Ok(());
        }
        let Some(s) = snapshot else { return Ok(()) };
        self.root.set_attribute("aria-label", &s.title)?;
        let ids: BTreeSet<&str> = s.nodes.iter().map(|n| n.id.as_str()).collect();
        let active = self.doc.active_element();
        let focused_in_menu = active.as_ref().is_some_and(|a| self.root.contains(Some(a)));
        let focused_canvas = active.as_ref() == Some(&self.canvas);
        self.elements.retain(|id, (_, el)| {
            if ids.contains(id.as_str()) {
                true
            } else {
                el.remove();
                self.composing.borrow_mut().remove(id);
                false
            }
        });
        for n in &s.nodes {
            let tag = match n.role {
                Role::Button => "button",
                Role::TextInput => "input",
                _ => "div",
            };
            let el = match self.elements.get(&n.id) {
                Some((r, el)) if *r == n.role => el.clone(),
                _ => {
                    if let Some((_, old)) = self.elements.remove(&n.id) {
                        old.remove();
                    }
                    let el = self.doc.create_element(tag)?;
                    el.set_attribute("data-patina-node", &n.id)?;
                    self.elements.insert(n.id.clone(), (n.role, el.clone()));
                    el
                }
            };
            let parent = n
                .parent
                .as_ref()
                .and_then(|p| self.elements.get(p))
                .map_or(&self.root, |(_, el)| el);
            if el.parent_element().as_ref() != Some(parent) {
                parent.append_child(&el)?;
            }
            update(&el, n, self.composing.borrow().contains(&n.id))?;
        }
        if let Some(id) = &s.focused
            && let Some((role, el)) = self.elements.get(id)
            && (focused_in_menu || (focused_canvas && *role == Role::TextInput))
            && active.as_ref() != Some(el)
            && let Some(html) = el.dyn_ref::<HtmlElement>()
        {
            html.focus()?;
        }
        self.revision = revision;
        Ok(())
    }
}
fn update(el: &Element, n: &AccessNode, composing: bool) -> Result<(), JsValue> {
    let role = match n.role {
        Role::Group => "group",
        Role::Button => "button",
        Role::TextInput => "textbox",
        Role::Label => "note",
        Role::Status => "status",
        Role::Progress => "progressbar",
        Role::Image => "img",
        Role::Dialog => "dialog",
    };
    el.set_attribute("role", role)?;
    if n.role == Role::Status {
        el.set_attribute("aria-live", "polite")?;
    }
    if n.role == Role::Dialog {
        el.set_attribute("aria-modal", "true")?;
    }
    if matches!(n.role, Role::Label | Role::Status) {
        if el.text_content().as_deref() != Some(&n.label) {
            el.set_text_content(Some(&n.label));
        }
    } else if n.label.is_empty() {
        el.remove_attribute("aria-label")?;
    } else {
        el.set_attribute("aria-label", &n.label)?;
    }
    if matches!(n.role, Role::Button | Role::TextInput) {
        if n.enabled {
            el.remove_attribute("disabled")?;
        } else {
            el.set_attribute("disabled", "")?;
        }
    }
    if n.focusable {
        el.set_attribute("tabindex", if n.enabled { "0" } else { "-1" })?;
    }
    if let Some([value, max]) = n.range {
        el.set_attribute("aria-valuemin", "0")?;
        el.set_attribute("aria-valuemax", &max.to_string())?;
        el.set_attribute("aria-valuenow", &value.to_string())?;
    }
    if !composing
        && let Some(field) = el.dyn_ref::<HtmlInputElement>()
        && field.value() != n.value
    {
        field.set_value(&n.value);
    }
    Ok(())
}
impl Drop for Mirror {
    fn drop(&mut self) {
        for (name, listener) in &self.listeners {
            let _ = self
                .root
                .remove_event_listener_with_callback(name, listener.as_ref().unchecked_ref());
        }
        for (name, listener) in &self.escape {
            let target: &web_sys::EventTarget = if *name == "keydown" {
                &self.root
            } else {
                &self.doc
            };
            let _ =
                target.remove_event_listener_with_callback(name, listener.as_ref().unchecked_ref());
        }
        self.root.remove();
    }
}
