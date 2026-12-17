#![forbid(unsafe_code)]
//! Cross-device input state, action mapping with JSON rebinding, active-device detection
//! (`KeyboardMouse`, `Gamepad`, `Touch`), and mobile virtual D-pad / touch button helpers.
//!
//! # Focus and visibility loss
//!
//! A key or mouse button that goes up while the window is unfocused or hidden is not always
//! reported. winit synthesizes such releases only for keys, never for mouse buttons, and only
//! on Windows and X11 (where it also synthesizes presses for the keys still down when focus
//! returns); the web, macOS, Wayland and mobile send none. Without help the binding would stay
//! held (a movement or sprint action stuck on) until the key is pressed again. So in a frame
//! whose `Events<WindowLifecycleEvent>` carries `FocusChanged(false)` or
//! `VisibilityChanged(false)`, the [`InputPlugin`] `PreUpdate` system:
//!
//! 1. applies that frame's `RawInputEvent`s as usual;
//! 2. then releases every held [`InputBinding::Key`] and [`InputBinding::Mouse`] binding, each
//!    with a release edge in that frame, so [`InputState::action_just_released`] fires for every
//!    action with such a binding, and [`InputState::action_pressed`] is `false` from that frame
//!    on unless another binding of the action (a gamepad button or a touch button) is still held;
//! 3. forgets the active touches before the virtual touch controls are evaluated, so the D-pad
//!    directions and buttons of enabled [`VirtualTouchControls`] release the same way. A
//!    forgotten contact stays forgotten until it ends: its later `Moved` events (a browser keeps
//!    sending them after a blur) still move the cursor but do not press the controls again. A
//!    new contact (`Started`) presses as usual.
//!
//! [`InputBinding::Gamepad`] bindings are left alone: gamepad polling reports their real state,
//! and a forced release would add a false release-then-press pair. The active device, the cursor
//! position and the left stick do not change either.
//!
//! The two buses do not record how their events interleave within a frame, so the loss wins
//! within its frame: a key or mouse button press reported in the frame of a loss ends released,
//! with both a press and a release edge in that frame (like a press and release inside one
//! frame), even when a regain follows the loss in that frame. A late release of a binding the
//! loss already released gives no second edge.
//!
//! A key still physically down when focus returns stays released until the platform reports a
//! press with `repeat == false` in a later frame than the loss; auto-repeat key-downs stay
//! ignored. winit synthesizes that press on Windows and X11; on every other platform (web,
//! macOS, Wayland, mobile) the key has to be pressed again. A press in the frame of the loss
//! does not count: neither one made just after focus returns, nor winit's synthetic one when
//! focus leaves and returns within one frame or when no frame ran while the window was hidden or
//! minimized. Such a key needs a new press, with one X11 exception: winit forgets its auto-repeat
//! tracking on focus loss, so the first auto-repeat after the return arrives with
//! `repeat == false` and holds an auto-repeating key again; keys that do not auto-repeat, such as
//! Shift, stay released.
//!
//! Only [`InputState`] is covered here. Code that tracks buttons or touches from
//! [`RawInputEvent`] itself must read `Events<WindowLifecycleEvent>` on its own (`engine_ui`'s
//! `UiInputTracker` does so for its pointer and held navigation repeat).
//!
//! A frame without any focus or visibility loss so far (in that frame or an earlier one) is
//! processed exactly as before; so is every frame of an app without an
//! `Events<WindowLifecycleEvent>` bus. After a loss, a later frame differs only in the `Moved`
//! events of the contacts that loss forgot, which no longer make them active (see 3 above).

#[cfg(feature = "local-players")]
pub mod players;
#[cfg(feature = "local-players")]
pub use players::haptics;
mod prompts;
pub use prompts::{ActionPrompt, ControllerFamily};

use std::collections::{HashMap, HashSet};

use engine_core::{App, EventReader, Events, Plugin, Resources, Stage};
pub use engine_platform::gesture::{
    FirstUserGestureEvent, UserGestureUnlock, register_gesture_unlock_callback,
};
use engine_platform::{RawInputEvent, TouchPhaseKind, WindowLifecycleEvent};
use glam::Vec2;
use serde::{Deserialize, Serialize};
pub use winit::event::MouseButton;
pub use winit::keyboard::KeyCode;

/// Last-used physical input device category so UI prompts can dynamically swap icons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ActiveInputDevice {
    /// Keyboard or mouse was used most recently.
    #[default]
    KeyboardMouse,
    /// Hardware controller / Steam Deck controls were used most recently.
    Gamepad,
    /// Touchscreen was used most recently.
    Touch,
}

/// Abstract cross-platform gamepad buttons (mapped from `gilrs` on native and Standard Gamepad layout on web).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GamepadButtonKind {
    /// Bottom face button (A / Cross).
    South,
    /// Right face button (B / Circle).
    East,
    /// Left face button (X / Square).
    West,
    /// Top face button (Y / Triangle).
    North,
    /// Left shoulder bumper (L1 / LB).
    LeftShoulder,
    /// Right shoulder bumper (R1 / RB).
    RightShoulder,
    /// Back / Select / View.
    Select,
    /// Start / Options / Menu.
    Start,
    /// D-Pad Up.
    DPadUp,
    /// D-Pad Down.
    DPadDown,
    /// D-Pad Left.
    DPadLeft,
    /// D-Pad Right.
    DPadRight,
}

/// Serializable binding source mapped to a named game action (e.g. `"move_up"`, `"confirm"`, `"cancel"`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InputBinding {
    /// Physical keyboard key name (using `Debug` representation of `KeyCode`, e.g. `"KeyW"`, `"ArrowUp"`).
    Key(String),
    /// Standard gamepad button.
    Gamepad(GamepadButtonKind),
    /// Mouse button (`"Left"`, `"Right"`, `"Middle"`).
    Mouse(String),
    /// Virtual on-screen touch button identifier (e.g. `"dpad_up"`, `"btn_a"`).
    TouchButton(String),
}

impl InputBinding {
    /// Creates a key binding from `winit::keyboard::KeyCode`.
    pub fn key(code: KeyCode) -> Self {
        Self::Key(format!("{code:?}"))
    }
}

/// Action mapping table binding game-defined string action names to one or more `InputBinding`s.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ActionMap {
    bindings: HashMap<String, Vec<InputBinding>>,
}

impl ActionMap {
    /// Creates an empty `ActionMap`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a sensible default handheld/RPG navigation map (`up`, `down`, `left`, `right`, `confirm`, `cancel`, `menu`).
    pub fn default_navigation() -> Self {
        let mut map = Self::new();
        map.bind_all(
            "up",
            [
                InputBinding::key(KeyCode::KeyW),
                InputBinding::key(KeyCode::ArrowUp),
                InputBinding::Gamepad(GamepadButtonKind::DPadUp),
                InputBinding::TouchButton("dpad_up".into()),
            ],
        );
        map.bind_all(
            "down",
            [
                InputBinding::key(KeyCode::KeyS),
                InputBinding::key(KeyCode::ArrowDown),
                InputBinding::Gamepad(GamepadButtonKind::DPadDown),
                InputBinding::TouchButton("dpad_down".into()),
            ],
        );
        map.bind_all(
            "left",
            [
                InputBinding::key(KeyCode::KeyA),
                InputBinding::key(KeyCode::ArrowLeft),
                InputBinding::Gamepad(GamepadButtonKind::DPadLeft),
                InputBinding::TouchButton("dpad_left".into()),
            ],
        );
        map.bind_all(
            "right",
            [
                InputBinding::key(KeyCode::KeyD),
                InputBinding::key(KeyCode::ArrowRight),
                InputBinding::Gamepad(GamepadButtonKind::DPadRight),
                InputBinding::TouchButton("dpad_right".into()),
            ],
        );
        map.bind_all(
            "confirm",
            [
                InputBinding::key(KeyCode::KeyZ),
                InputBinding::key(KeyCode::Enter),
                InputBinding::key(KeyCode::Space),
                InputBinding::Gamepad(GamepadButtonKind::South),
                InputBinding::TouchButton("btn_confirm".into()),
            ],
        );
        map.bind_all(
            "cancel",
            [
                InputBinding::key(KeyCode::KeyX),
                InputBinding::key(KeyCode::Escape),
                InputBinding::key(KeyCode::Backspace),
                InputBinding::Gamepad(GamepadButtonKind::East),
                InputBinding::TouchButton("btn_cancel".into()),
            ],
        );
        map.bind_all(
            "menu",
            [
                InputBinding::key(KeyCode::Tab),
                InputBinding::Gamepad(GamepadButtonKind::Start),
                InputBinding::TouchButton("btn_menu".into()),
            ],
        );
        map
    }

    /// Replaces all bindings for `action`.
    pub fn bind_all(
        &mut self,
        action: impl Into<String>,
        bindings: impl IntoIterator<Item = InputBinding>,
    ) {
        self.bindings
            .insert(action.into(), bindings.into_iter().collect());
    }

    /// Adds a single binding to `action` without removing existing bindings.
    pub fn add_binding(&mut self, action: impl Into<String>, binding: InputBinding) {
        let list = self.bindings.entry(action.into()).or_default();
        if !list.contains(&binding) {
            list.push(binding);
        }
    }

    /// Replaces a specific slot or rebinds `action` at runtime.
    pub fn rebind(&mut self, action: &str, new_bindings: Vec<InputBinding>) {
        self.bindings.insert(action.to_owned(), new_bindings);
    }

    /// Serializes this `ActionMap` to JSON for saving in `LocalStorage`.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Restores an `ActionMap` from JSON.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    /// Returns the bindings registered for `action`.
    pub fn bindings_for(&self, action: &str) -> &[InputBinding] {
        self.bindings.get(action).map(Vec::as_slice).unwrap_or(&[])
    }
}

/// Configurable virtual touch D-pad and touch action regions for mobile browsers.
#[derive(Debug, Clone, Default)]
pub struct VirtualTouchControls {
    /// Whether virtual touch controls are enabled.
    pub enabled: bool,
    /// Center of the virtual D-pad in physical pixels, if active.
    pub dpad_center: Vec2,
    /// Dead-zone radius in physical pixels.
    pub dpad_deadzone: f32,
    /// Outer radius of the virtual D-pad in physical pixels.
    pub dpad_radius: f32,
    /// Named circular touch buttons `(button_id, center_px, radius_px)`.
    pub buttons: Vec<(String, Vec2, f32)>,
    /// Optional tap-to-move destination recorded when touching outside virtual controls.
    pub last_world_tap_px: Option<Vec2>,
}

/// Per-frame aggregated input state stored in `Resources`.
///
/// When the window loses focus or is hidden, [`InputPlugin`] releases the held keyboard and
/// mouse bindings and forgets the active touches; gamepad bindings stay as polled. See the crate
/// docs, [*Focus and visibility loss*](crate#focus-and-visibility-loss), for the edges and the
/// same-frame ordering.
#[derive(Debug, Default)]
pub struct InputState {
    held_bindings: HashSet<InputBinding>,
    just_pressed_bindings: HashSet<InputBinding>,
    just_released_bindings: HashSet<InputBinding>,
    cursor_position: Vec2,
    scroll_delta: Vec2,
    left_stick: Vec2,
    active_touches: HashMap<u64, Vec2>,
    active_device: ActiveInputDevice,
    controller_family: ControllerFamily,
    prompt_lock: Option<ControllerFamily>,
}

impl InputState {
    /// Returns `true` while any binding for `action` is held down.
    pub fn action_pressed(&self, map: &ActionMap, action: &str) -> bool {
        map.bindings_for(action)
            .iter()
            .any(|b| self.held_bindings.contains(b))
    }

    /// Returns `true` on the exact frame an action transitions from released to pressed.
    pub fn action_just_pressed(&self, map: &ActionMap, action: &str) -> bool {
        map.bindings_for(action)
            .iter()
            .any(|b| self.just_pressed_bindings.contains(b))
    }

    /// Returns `true` on the exact frame an action transitions from pressed to released.
    pub fn action_just_released(&self, map: &ActionMap, action: &str) -> bool {
        map.bindings_for(action)
            .iter()
            .any(|b| self.just_released_bindings.contains(b))
    }

    /// Computes a digital/analog 2D movement vector in `[-1.0, 1.0]^2` from `"left"`, `"right"`, `"up"`, `"down"`
    /// combined with the gamepad left stick.
    pub fn movement_axis(&self, map: &ActionMap) -> Vec2 {
        let mut v = Vec2::ZERO;
        if self.action_pressed(map, "left") {
            v.x -= 1.0;
        }
        if self.action_pressed(map, "right") {
            v.x += 1.0;
        }
        if self.action_pressed(map, "up") {
            v.y -= 1.0;
        }
        if self.action_pressed(map, "down") {
            v.y += 1.0;
        }
        if v == Vec2::ZERO && self.left_stick.length_squared() > 0.04 {
            v = self.left_stick;
        }
        v.clamp_length_max(1.0)
    }

    /// Returns `true` if physical `key` is currently held.
    pub fn key_pressed(&self, key: KeyCode) -> bool {
        self.held_bindings.contains(&InputBinding::key(key))
    }

    /// Returns `true` if physical `key` was pressed this frame.
    pub fn key_just_pressed(&self, key: KeyCode) -> bool {
        self.just_pressed_bindings.contains(&InputBinding::key(key))
    }

    /// Current cursor position in physical window pixels.
    pub fn cursor_position(&self) -> Vec2 {
        self.cursor_position
    }

    /// Mouse wheel delta accumulated this frame.
    pub fn scroll_delta(&self) -> Vec2 {
        self.scroll_delta
    }

    /// Most recently used input device (`KeyboardMouse`, `Gamepad`, or `Touch`).
    pub fn active_device(&self) -> ActiveInputDevice {
        self.active_device
    }

    /// Current gamepad left-stick vector in `[-1.0, 1.0]^2` (up is negative Y).
    pub fn left_stick(&self) -> Vec2 {
        self.left_stick
    }

    /// Programmatically sets the gamepad left-stick vector (used by headless gamepad tests).
    pub fn set_left_stick(&mut self, stick: Vec2) {
        if stick.length_squared() > 0.04 {
            self.active_device = ActiveInputDevice::Gamepad;
        }
        self.left_stick = stick;
    }

    /// Programmatically injects a binding state transition (used by `@codex` headless bot tests and virtual touch buttons).
    pub fn set_binding_state(
        &mut self,
        binding: InputBinding,
        pressed: bool,
        device: ActiveInputDevice,
    ) {
        self.active_device = device;
        if pressed {
            if self.held_bindings.insert(binding.clone()) {
                self.just_pressed_bindings.insert(binding);
            }
        } else if self.held_bindings.remove(&binding) {
            self.just_released_bindings.insert(binding);
        }
    }

    /// Clears single-frame edge sets at the start of `PreUpdate`.
    pub fn begin_frame(&mut self) {
        self.just_pressed_bindings.clear();
        self.just_released_bindings.clear();
        self.scroll_delta = Vec2::ZERO;
    }

    /// Focus or visibility loss: releases every held key and mouse binding with a release edge
    /// and forgets the active touches, adding their ids to `forgotten_touches`. Gamepad and
    /// touch-button bindings and the active device are left alone (virtual touch buttons then
    /// release through their evaluation).
    fn release_on_focus_loss(&mut self, forgotten_touches: &mut HashSet<u64>) {
        let just_released = &mut self.just_released_bindings;
        self.held_bindings.retain(|binding| {
            let release = matches!(binding, InputBinding::Key(_) | InputBinding::Mouse(_));
            if release {
                just_released.insert(binding.clone());
            }
            !release
        });
        forgotten_touches.extend(self.active_touches.drain().map(|(id, _)| id));
    }

    /// Releases every held keyboard, mouse, and gamepad binding, zeroes analog stick deflection,
    /// and forgets active touches while [`engine_core::DebugPause`] is active (`ADR-0011` `S1`).
    fn release_for_debug_pause(&mut self, forgotten_touches: &mut HashSet<u64>) {
        let just_released = &mut self.just_released_bindings;
        self.held_bindings.retain(|binding| {
            let release = matches!(
                binding,
                InputBinding::Key(_) | InputBinding::Mouse(_) | InputBinding::Gamepad(_)
            );
            if release {
                just_released.insert(binding.clone());
            }
            !release
        });
        self.left_stick = Vec2::ZERO;
        forgotten_touches.extend(self.active_touches.drain().map(|(id, _)| id));
    }
}

/// `true` for the lifecycle events after which the platform may never report the release of
/// keys and mouse buttons held at that moment.
fn loses_input_focus(event: &WindowLifecycleEvent) -> bool {
    matches!(
        event,
        WindowLifecycleEvent::FocusChanged(false) | WindowLifecycleEvent::VisibilityChanged(false)
    )
}

/// Plugin registering `InputState`, `ActionMap`, `VirtualTouchControls`, and native/web gamepad polling.
///
/// Its `PreUpdate` system also reads `Events<WindowLifecycleEvent>` (registered by
/// `engine_platform`'s `PlatformPlugin`): a focus or visibility loss releases the held keyboard
/// and mouse bindings and forgets the active touches, as the crate docs,
/// [*Focus and visibility loss*](crate#focus-and-visibility-loss), describe.
#[derive(Debug, Default)]
pub struct InputPlugin;

impl Plugin for InputPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(InputState::default());
        app.insert_resource(ActionMap::default_navigation());
        app.insert_resource(VirtualTouchControls::default());

        let mut reader = EventReader::<RawInputEvent>::default();
        let mut lifecycle_reader = EventReader::<WindowLifecycleEvent>::default();
        // Ids of the touch contacts a focus or visibility loss forgot that have not ended yet:
        // their `Moved` events no longer make them active. Empty until the first loss; kept here,
        // like the readers, so `InputState` is unchanged. An id whose end is never reported
        // stays until a new contact reuses it.
        let mut forgotten_touches: HashSet<u64> = HashSet::new();
        #[cfg(feature = "local-players")]
        app.insert_resource(players::LocalPlayers::default());
        #[cfg(feature = "local-players")]
        let mut output = players::Output::default();
        #[cfg(feature = "local-players")]
        let (mut focused, mut visible) = (true, true);
        let mut was_debug_paused = false;
        #[cfg(not(target_family = "wasm"))]
        let mut gilrs_opt = gilrs::Gilrs::new().ok();

        app.add_system(Stage::PreUpdate, move |_world, res: &mut Resources| {
            let raw_events: Vec<RawInputEvent> = res
                .events::<Events<RawInputEvent>>()
                .into_iter()
                .flat_map(|_| std::iter::empty::<RawInputEvent>())
                .collect();
            let _ = raw_events;

            let collected: Vec<RawInputEvent> =
                if let Some(bus) = res.get::<Events<RawInputEvent>>() {
                    reader.read(bus).cloned().collect()
                } else {
                    Vec::new()
                };

            let mut focus_lost = false;
            if let Some(bus) = res.get::<Events<WindowLifecycleEvent>>() {
                for ev in lifecycle_reader.read(bus) {
                    focus_lost |= loses_input_focus(ev);
                    #[cfg(feature = "local-players")]
                    match ev {
                        WindowLifecycleEvent::FocusChanged(on) => focused = *on,
                        WindowLifecycleEvent::VisibilityChanged(on) => visible = *on,
                        WindowLifecycleEvent::CloseRequested => visible = false,
                        _ => {}
                    }
                }
            }

            let touch_cfg = res
                .get::<VirtualTouchControls>()
                .cloned()
                .unwrap_or_default();
            let debug_paused = engine_core::DebugPause::is_active(res);
            let mut world_tap: Option<Vec2> = None;

            if let Some(input) = res.get_mut::<InputState>() {
                input.begin_frame();

                for ev in collected {
                    match ev {
                        RawInputEvent::Key {
                            key,
                            pressed,
                            repeat,
                        } => {
                            if !repeat {
                                input.set_binding_state(
                                    InputBinding::key(key),
                                    pressed,
                                    ActiveInputDevice::KeyboardMouse,
                                );
                            }
                        }
                        RawInputEvent::MouseButton { button, pressed } => {
                            let name = format!("{button:?}");
                            input.set_binding_state(
                                InputBinding::Mouse(name),
                                pressed,
                                ActiveInputDevice::KeyboardMouse,
                            );
                        }
                        RawInputEvent::CursorMoved { position } => {
                            input.cursor_position = position;
                        }
                        RawInputEvent::MouseWheel { delta } => {
                            input.scroll_delta += delta;
                        }
                        RawInputEvent::Touch {
                            id,
                            phase,
                            position,
                        } => {
                            input.active_device = ActiveInputDevice::Touch;
                            input.cursor_position = position;
                            match phase {
                                TouchPhaseKind::Started => {
                                    // A new contact, also when it reuses a forgotten id.
                                    forgotten_touches.remove(&id);
                                    input.active_touches.insert(id, position);
                                    if !hit_virtual_controls(&touch_cfg, position) {
                                        world_tap = Some(position);
                                    }
                                }
                                TouchPhaseKind::Moved => {
                                    // A contact a loss forgot stays forgotten until it ends.
                                    if !forgotten_touches.contains(&id) {
                                        input.active_touches.insert(id, position);
                                    }
                                }
                                TouchPhaseKind::Ended | TouchPhaseKind::Cancelled => {
                                    input.active_touches.remove(&id);
                                    forgotten_touches.remove(&id);
                                }
                            }
                        }
                    }
                }

                // After this frame's raw events, so a loss wins over a same-frame press, and
                // before the touch evaluation, so virtual touch buttons release with it.
                if debug_paused {
                    input.release_for_debug_pause(&mut forgotten_touches);
                    world_tap = None;
                } else if focus_lost {
                    input.release_on_focus_loss(&mut forgotten_touches);
                }

                if touch_cfg.enabled {
                    evaluate_virtual_touch_controls(input, &touch_cfg);
                }

                #[cfg(not(target_family = "wasm"))]
                if let Some(gilrs) = gilrs_opt.as_mut() {
                    if debug_paused {
                        while gilrs.next_event().is_some() {}
                    } else {
                        if was_debug_paused {
                            resync_native_gamepad_axes(input, gilrs);
                        }
                        poll_native_gamepads(input, gilrs);
                    }
                }

                #[cfg(target_family = "wasm")]
                if !debug_paused {
                    if was_debug_paused {
                        input.left_stick = Vec2::ZERO;
                    }
                    poll_web_gamepads(input);
                }
            }
            #[cfg(feature = "local-players")]
            players::poll(
                res,
                &mut output,
                debug_paused || !visible || !focused || focus_lost,
                #[cfg(not(target_family = "wasm"))]
                gilrs_opt.as_mut(),
            );
            was_debug_paused = debug_paused;

            if let Some(tap) = world_tap
                && let Some(vc) = res.get_mut::<VirtualTouchControls>()
            {
                vc.last_world_tap_px = Some(tap);
            }
        });
    }
}

fn hit_virtual_controls(cfg: &VirtualTouchControls, pos: Vec2) -> bool {
    if !cfg.enabled {
        return false;
    }
    if cfg.dpad_radius > 0.0 && pos.distance(cfg.dpad_center) <= cfg.dpad_radius {
        return true;
    }
    cfg.buttons
        .iter()
        .any(|(_id, center, r)| pos.distance(*center) <= *r)
}

fn evaluate_virtual_touch_controls(input: &mut InputState, cfg: &VirtualTouchControls) {
    let mut dpad_up = false;
    let mut dpad_down = false;
    let mut dpad_left = false;
    let mut dpad_right = false;

    for &pos in input.active_touches.values() {
        if cfg.dpad_radius > 0.0 {
            let delta = pos - cfg.dpad_center;
            let dist = delta.length();
            if dist >= cfg.dpad_deadzone.max(6.0) && dist <= cfg.dpad_radius * 1.35 {
                if delta.x.abs() > delta.y.abs() * 0.5 {
                    if delta.x < 0.0 {
                        dpad_left = true;
                    } else {
                        dpad_right = true;
                    }
                }
                if delta.y.abs() > delta.x.abs() * 0.5 {
                    if delta.y < 0.0 {
                        dpad_up = true;
                    } else {
                        dpad_down = true;
                    }
                }
            }
        }
    }

    for (name, active) in [
        ("dpad_up", dpad_up),
        ("dpad_down", dpad_down),
        ("dpad_left", dpad_left),
        ("dpad_right", dpad_right),
    ] {
        let b = InputBinding::TouchButton(name.to_owned());
        if active {
            if input.held_bindings.insert(b.clone()) {
                input.just_pressed_bindings.insert(b);
            }
        } else if input.held_bindings.remove(&b) {
            input.just_released_bindings.insert(b);
        }
    }

    for (btn_id, center, radius) in &cfg.buttons {
        let hit = input
            .active_touches
            .values()
            .any(|p| p.distance(*center) <= *radius);
        let b = InputBinding::TouchButton(btn_id.clone());
        if hit {
            if input.held_bindings.insert(b.clone()) {
                input.just_pressed_bindings.insert(b);
            }
        } else if input.held_bindings.remove(&b) {
            input.just_released_bindings.insert(b);
        }
    }
}

/// Native gamepad input for a host with its own window loop, such as Studio.
/// Keyboard input stays with the host. Use the game's action bindings, dead
/// zone and stick orientation. Record the returned screen axis for replay.
#[cfg(not(target_family = "wasm"))]
pub struct DesktopGamepad {
    pads: gilrs::Gilrs,
    input: InputState,
    map: ActionMap,
    focused: bool,
}

#[cfg(not(target_family = "wasm"))]
impl DesktopGamepad {
    pub fn new() -> Option<Self> {
        let pads = gilrs::Gilrs::new()
            .inspect_err(|error| log::warn!("Gamepad input unavailable: {error}"))
            .ok()?;
        Some(Self {
            pads,
            input: InputState::default(),
            map: ActionMap::default_navigation(),
            focused: false,
        })
    }

    pub fn movement_axis(&mut self, focused: bool) -> Vec2 {
        self.input.begin_frame();
        if !focused {
            while self.pads.next_event().is_some() {}
            self.input.release_gamepad();
            self.focused = false;
            return Vec2::ZERO;
        }
        poll_native_gamepads(&mut self.input, &mut self.pads);
        if !self.focused {
            resync_native_gamepad_axes(&mut self.input, &self.pads);
            self.focused = true;
        }
        self.input.movement_axis(&self.map)
    }
}

#[cfg(not(target_family = "wasm"))]
impl InputState {
    fn release_gamepad(&mut self) {
        self.left_stick = Vec2::ZERO;
        self.held_bindings.retain(|binding| {
            if matches!(binding, InputBinding::Gamepad(_)) {
                self.just_released_bindings.insert(binding.clone());
                false
            } else {
                true
            }
        });
    }
}

#[cfg(not(target_family = "wasm"))]
fn resync_native_gamepad_axes(input: &mut InputState, gilrs: &gilrs::Gilrs) {
    use gilrs::Axis;
    input.left_stick = Vec2::ZERO;
    for (_id, pad) in gilrs.gamepads() {
        if !pad.is_connected() {
            continue;
        }
        let lx = pad.value(Axis::LeftStickX);
        let ly = -pad.value(Axis::LeftStickY);
        if lx.abs() > 0.2 || ly.abs() > 0.2 {
            input.active_device = ActiveInputDevice::Gamepad;
            input.controller_family = ControllerFamily::classify(pad.name(), pad.vendor_id());
        }
        input.left_stick = Vec2::new(lx, ly);
        break;
    }
}

#[cfg(not(target_family = "wasm"))]
fn poll_native_gamepads(input: &mut InputState, gilrs: &mut gilrs::Gilrs) {
    use gilrs::{Axis, Button, EventType};

    while let Some(gilrs::Event { id, event, .. }) = gilrs.next_event() {
        if let Some(pad) = gilrs.connected_gamepad(id) {
            input.controller_family = ControllerFamily::classify(pad.name(), pad.vendor_id());
        }
        let map_btn = |b: Button| -> Option<GamepadButtonKind> {
            match b {
                Button::South => Some(GamepadButtonKind::South),
                Button::East => Some(GamepadButtonKind::East),
                Button::West => Some(GamepadButtonKind::West),
                Button::North => Some(GamepadButtonKind::North),
                Button::LeftTrigger => Some(GamepadButtonKind::LeftShoulder),
                Button::RightTrigger => Some(GamepadButtonKind::RightShoulder),
                Button::Select => Some(GamepadButtonKind::Select),
                Button::Start => Some(GamepadButtonKind::Start),
                Button::DPadUp => Some(GamepadButtonKind::DPadUp),
                Button::DPadDown => Some(GamepadButtonKind::DPadDown),
                Button::DPadLeft => Some(GamepadButtonKind::DPadLeft),
                Button::DPadRight => Some(GamepadButtonKind::DPadRight),
                _ => None,
            }
        };

        match event {
            EventType::Disconnected => input.release_gamepad(),
            EventType::ButtonPressed(btn, _) => {
                if let Some(kind) = map_btn(btn) {
                    input.set_binding_state(
                        InputBinding::Gamepad(kind),
                        true,
                        ActiveInputDevice::Gamepad,
                    );
                }
            }
            EventType::ButtonReleased(btn, _) => {
                if let Some(kind) = map_btn(btn) {
                    input.set_binding_state(
                        InputBinding::Gamepad(kind),
                        false,
                        ActiveInputDevice::Gamepad,
                    );
                }
            }
            EventType::AxisChanged(Axis::LeftStickX, val, _) => {
                if val.abs() > 0.2 {
                    input.active_device = ActiveInputDevice::Gamepad;
                }
                input.left_stick.x = val;
            }
            EventType::AxisChanged(Axis::LeftStickY, val, _) => {
                if val.abs() > 0.2 {
                    input.active_device = ActiveInputDevice::Gamepad;
                }
                // Invert Y so up is negative screen-Y matching 2D top-down pixel coordinates.
                input.left_stick.y = -val;
            }
            _ => {}
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
#[test]
fn diamond_stick_and_pad_share_the_keyboard_direction_without_stuck_controls() {
    let map = ActionMap::default_navigation();
    let mut input = InputState::default();
    let projection = engine_core::GridProjection::Isometric2to1;
    input.set_left_stick(Vec2::new(0.0, -0.75));
    let axis = projection.logical_direction(input.movement_axis(&map));
    assert!(
        projection
            .to_view(axis)
            .normalize()
            .abs_diff_eq(Vec2::NEG_Y, 1e-6)
    );
    assert!((axis.length() - 0.75).abs() < 1e-6);
    input.set_binding_state(
        InputBinding::Gamepad(GamepadButtonKind::DPadRight),
        true,
        ActiveInputDevice::Gamepad,
    );
    let pad = projection.logical_direction(input.movement_axis(&map));
    assert!(
        projection
            .to_view(pad)
            .normalize()
            .abs_diff_eq(Vec2::X, 1e-6)
    );
    input.release_gamepad();
    assert_eq!(input.movement_axis(&map), Vec2::ZERO);
    input.set_binding_state(
        InputBinding::key(KeyCode::ArrowRight),
        true,
        ActiveInputDevice::KeyboardMouse,
    );
    input.release_gamepad();
    assert_eq!(projection.logical_direction(input.movement_axis(&map)), pad);
}

#[cfg(target_family = "wasm")]
const STANDARD_MAP: [(u32, GamepadButtonKind); 12] = [
    (0, GamepadButtonKind::South),
    (1, GamepadButtonKind::East),
    (2, GamepadButtonKind::West),
    (3, GamepadButtonKind::North),
    (4, GamepadButtonKind::LeftShoulder),
    (5, GamepadButtonKind::RightShoulder),
    (8, GamepadButtonKind::Select),
    (9, GamepadButtonKind::Start),
    (12, GamepadButtonKind::DPadUp),
    (13, GamepadButtonKind::DPadDown),
    (14, GamepadButtonKind::DPadLeft),
    (15, GamepadButtonKind::DPadRight),
];

#[cfg(target_family = "wasm")]
fn poll_web_gamepads(input: &mut InputState) {
    use wasm_bindgen::JsCast;

    let Some(win) = web_sys::window() else {
        return;
    };
    let Ok(pads) = win.navigator().get_gamepads() else {
        return;
    };

    for idx in 0..pads.length() {
        let val = pads.get(idx);
        if val.is_null() || val.is_undefined() {
            continue;
        }
        let Ok(pad) = val.dyn_into::<web_sys::Gamepad>() else {
            continue;
        };
        if !pad.connected() {
            continue;
        }

        input.controller_family = ControllerFamily::classify(&pad.id(), None);
        let buttons = pad.buttons();
        for (btn_idx, kind) in STANDARD_MAP {
            if btn_idx < buttons.length()
                && let Ok(btn) = buttons.get(btn_idx).dyn_into::<web_sys::GamepadButton>()
            {
                let pressed = btn.pressed();
                let binding = InputBinding::Gamepad(kind);
                let was_held = input.held_bindings.contains(&binding);
                if pressed != was_held {
                    input.set_binding_state(binding, pressed, ActiveInputDevice::Gamepad);
                }
            }
        }

        let axes = pad.axes();
        if axes.length() >= 2 {
            let ax = axes.get(0).as_f64().unwrap_or(0.0) as f32;
            let ay = axes.get(1).as_f64().unwrap_or(0.0) as f32;
            if ax.abs() > 0.2 || ay.abs() > 0.2 {
                input.active_device = ActiveInputDevice::Gamepad;
            }
            input.left_stick = Vec2::new(ax, ay);
        }
        break;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_map_rebind_and_device_tracking_work() {
        let mut map = ActionMap::default_navigation();
        let mut state = InputState::default();

        state.set_binding_state(
            InputBinding::key(KeyCode::KeyW),
            true,
            ActiveInputDevice::KeyboardMouse,
        );
        assert!(state.action_pressed(&map, "up"));
        assert!(state.action_just_pressed(&map, "up"));
        assert_eq!(state.movement_axis(&map), Vec2::new(0.0, -1.0));

        state.begin_frame();
        assert!(state.action_pressed(&map, "up"));
        assert!(!state.action_just_pressed(&map, "up"));

        // Rebind "confirm" to Gamepad North and verify JSON roundtrip
        map.rebind(
            "confirm",
            vec![InputBinding::Gamepad(GamepadButtonKind::North)],
        );
        let json = map.to_json().unwrap();
        let restored = ActionMap::from_json(&json).unwrap();

        state.set_binding_state(
            InputBinding::Gamepad(GamepadButtonKind::North),
            true,
            ActiveInputDevice::Gamepad,
        );
        assert!(state.action_just_pressed(&restored, "confirm"));
        assert_eq!(state.active_device(), ActiveInputDevice::Gamepad);
    }

    /// Focus and visibility loss, driven through `PlatformPlugin` + `InputPlugin`, the
    /// `RawInputEvent` and `WindowLifecycleEvent` buses and whole frames (`PreUpdate` included).
    mod focus_loss {
        use super::*;
        use engine_core::AppConfig;
        use engine_core::web_time::Duration;
        use engine_platform::{PlatformPlugin, ScreenOrientationState, WindowLifecycleEvent};
        use glam::UVec2;

        const FOCUS_LOST: WindowLifecycleEvent = WindowLifecycleEvent::FocusChanged(false);
        const FOCUS_GAINED: WindowLifecycleEvent = WindowLifecycleEvent::FocusChanged(true);
        const HIDDEN: WindowLifecycleEvent = WindowLifecycleEvent::VisibilityChanged(false);
        const SHOWN: WindowLifecycleEvent = WindowLifecycleEvent::VisibilityChanged(true);

        fn key(key: KeyCode, pressed: bool) -> RawInputEvent {
            RawInputEvent::Key {
                key,
                pressed,
                repeat: false,
            }
        }

        fn key_repeat(key: KeyCode) -> RawInputEvent {
            RawInputEvent::Key {
                key,
                pressed: true,
                repeat: true,
            }
        }

        fn mouse_left(pressed: bool) -> RawInputEvent {
            RawInputEvent::MouseButton {
                button: MouseButton::Left,
                pressed,
            }
        }

        fn touch(id: u64, phase: TouchPhaseKind, x: f32, y: f32) -> RawInputEvent {
            RawInputEvent::Touch {
                id,
                phase,
                position: Vec2::new(x, y),
            }
        }

        /// Every lifecycle event that is neither a focus loss nor a visibility loss.
        fn non_loss_lifecycle_events() -> Vec<WindowLifecycleEvent> {
            vec![
                WindowLifecycleEvent::Created {
                    physical_size: UVec2::new(640, 360),
                    scale_factor: 1.0,
                },
                FOCUS_GAINED,
                SHOWN,
                WindowLifecycleEvent::Resized {
                    physical_size: UVec2::new(1280, 720),
                    scale_factor: 2.0,
                },
                WindowLifecycleEvent::ScaleFactorChanged {
                    scale_factor: 1.5,
                    physical_size: UVec2::new(960, 540),
                },
                WindowLifecycleEvent::OrientationChanged(ScreenOrientationState::Portrait),
                WindowLifecycleEvent::CloseRequested,
            ]
        }

        /// Every field of `InputState` (sets sorted) plus the recorded world tap.
        #[derive(Debug, PartialEq)]
        struct Snapshot {
            held: Vec<String>,
            just_pressed: Vec<String>,
            just_released: Vec<String>,
            cursor: Vec2,
            scroll: Vec2,
            left_stick: Vec2,
            touches: Vec<(u64, Vec2)>,
            device: ActiveInputDevice,
            world_tap: Option<Vec2>,
        }

        fn sorted(set: &HashSet<InputBinding>) -> Vec<String> {
            let mut list: Vec<String> = set.iter().map(|b| format!("{b:?}")).collect();
            list.sort();
            list
        }

        /// `bindings` listed like a `Snapshot` field.
        fn listed<const N: usize>(bindings: [InputBinding; N]) -> Vec<String> {
            sorted(&HashSet::from(bindings))
        }

        /// A headless app wired like a real one: `PlatformPlugin` registers the event buses
        /// (its winit runner is never started) and `InputPlugin` reads them in `PreUpdate`.
        struct Harness {
            app: App,
        }

        impl Harness {
            fn new() -> Self {
                let mut app = App::new(AppConfig {
                    worker_threads: Some(1),
                    ..AppConfig::default()
                });
                app.add_plugin(PlatformPlugin::default());
                app.add_plugin(InputPlugin);
                app.resources
                    .get_mut::<ActionMap>()
                    .expect("InputPlugin inserts ActionMap")
                    .bind_all("fire", [InputBinding::Mouse("Left".into())]);
                Self { app }
            }

            /// Enables virtual touch controls: a D-pad around (200, 200) ("up" above it) and a
            /// `btn_confirm` touch button at (400, 200).
            fn enable_virtual_controls(&mut self) {
                *self
                    .app
                    .resources
                    .get_mut::<VirtualTouchControls>()
                    .expect("InputPlugin inserts VirtualTouchControls") = VirtualTouchControls {
                    enabled: true,
                    dpad_center: Vec2::new(200.0, 200.0),
                    dpad_deadzone: 8.0,
                    dpad_radius: 60.0,
                    buttons: vec![("btn_confirm".to_owned(), Vec2::new(400.0, 200.0), 30.0)],
                    last_world_tap_px: None,
                };
            }

            /// Sends `lifecycle` and `raw` on their buses (the lifecycle events first, so a
            /// same-frame loss is not helped by send order) and runs one whole frame.
            fn frame(&mut self, raw: &[RawInputEvent], lifecycle: &[WindowLifecycleEvent]) {
                for ev in lifecycle {
                    self.app.resources.send_event(ev.clone());
                }
                for ev in raw {
                    self.app.resources.send_event(ev.clone());
                }
                self.app.tick_frame_with_dt(Duration::from_millis(16));
            }

            fn input(&self) -> &InputState {
                self.app
                    .resources
                    .get::<InputState>()
                    .expect("InputPlugin inserts InputState")
            }

            fn input_mut(&mut self) -> &mut InputState {
                self.app
                    .resources
                    .get_mut::<InputState>()
                    .expect("InputPlugin inserts InputState")
            }

            fn map(&self) -> &ActionMap {
                self.app
                    .resources
                    .get::<ActionMap>()
                    .expect("InputPlugin inserts ActionMap")
            }

            /// Takes the recorded world tap, as a game consuming it would.
            fn take_world_tap(&mut self) -> Option<Vec2> {
                self.app
                    .resources
                    .get_mut::<VirtualTouchControls>()
                    .expect("InputPlugin inserts VirtualTouchControls")
                    .last_world_tap_px
                    .take()
            }

            /// The live lifecycle events: between frames, those sent before or during the last one.
            fn live_lifecycle_events(&self) -> Vec<WindowLifecycleEvent> {
                self.app
                    .resources
                    .events::<WindowLifecycleEvent>()
                    .expect("PlatformPlugin registers Events<WindowLifecycleEvent>")
                    .iter_all_live()
                    .cloned()
                    .collect()
            }

            fn pressed(&self, action: &str) -> bool {
                self.input().action_pressed(self.map(), action)
            }

            fn just_pressed(&self, action: &str) -> bool {
                self.input().action_just_pressed(self.map(), action)
            }

            fn just_released(&self, action: &str) -> bool {
                self.input().action_just_released(self.map(), action)
            }

            fn snapshot(&self) -> Snapshot {
                let input = self.input();
                let mut touches: Vec<(u64, Vec2)> =
                    input.active_touches.iter().map(|(&i, &p)| (i, p)).collect();
                touches.sort_by_key(|&(i, _)| i);
                Snapshot {
                    held: sorted(&input.held_bindings),
                    just_pressed: sorted(&input.just_pressed_bindings),
                    just_released: sorted(&input.just_released_bindings),
                    cursor: input.cursor_position,
                    scroll: input.scroll_delta,
                    left_stick: input.left_stick,
                    touches,
                    device: input.active_device,
                    world_tap: self
                        .app
                        .resources
                        .get::<VirtualTouchControls>()
                        .and_then(|vc| vc.last_world_tap_px),
                }
            }
        }

        /// Holds `KeyW` ("up") for two frames, then sends `loss`.
        fn assert_loss_releases_held_key(loss: WindowLifecycleEvent) {
            let mut h = Harness::new();
            h.frame(&[key(KeyCode::KeyW, true)], &[]);
            assert!(h.pressed("up") && h.just_pressed("up"));
            h.frame(&[], &[]);
            assert!(h.pressed("up") && !h.just_pressed("up") && !h.just_released("up"));

            h.frame(&[], std::slice::from_ref(&loss));
            assert!(!h.pressed("up"), "{loss:?} must release the held key");
            assert!(h.just_released("up"), "{loss:?} must give a release edge");
            assert!(!h.just_pressed("up"));
            assert!(!h.input().key_pressed(KeyCode::KeyW));
            assert_eq!(h.input().movement_axis(h.map()), Vec2::ZERO);

            // The edge lasts one frame; the key stays released.
            h.frame(&[], &[]);
            assert!(!h.pressed("up") && !h.just_released("up") && !h.just_pressed("up"));

            // A release the platform reports late (synthetic or real) gives no second edge.
            h.frame(&[key(KeyCode::KeyW, false)], &[]);
            assert!(!h.pressed("up") && !h.just_released("up"));
        }

        #[test]
        fn focus_loss_releases_a_held_key_with_a_release_edge() {
            assert_loss_releases_held_key(FOCUS_LOST);
        }

        #[test]
        fn visibility_loss_releases_a_held_key_with_a_release_edge() {
            assert_loss_releases_held_key(HIDDEN);
        }

        #[test]
        fn focus_loss_releases_a_held_mouse_button() {
            let mut h = Harness::new();
            h.frame(&[mouse_left(true), key(KeyCode::KeyD, true)], &[]);
            h.frame(&[], &[]);
            assert!(h.pressed("fire") && h.pressed("right"));

            h.frame(&[], &[FOCUS_LOST]);
            assert!(!h.pressed("fire") && h.just_released("fire"));
            assert!(!h.pressed("right") && h.just_released("right"));
            assert_eq!(h.snapshot().held, Vec::<String>::new());

            h.frame(&[], &[]);
            assert!(!h.pressed("fire") && !h.just_released("fire"));
            // The device that was last used does not change.
            assert_eq!(h.input().active_device(), ActiveInputDevice::KeyboardMouse);
        }

        #[test]
        fn key_pressed_in_the_same_frame_as_a_loss_ends_released() {
            for loss in [FOCUS_LOST, HIDDEN] {
                let mut h = Harness::new();
                h.frame(&[key(KeyCode::KeyW, true)], std::slice::from_ref(&loss));
                assert!(!h.pressed("up"), "{loss:?}: the key must end released");
                // Like a press and a release inside one frame: both edges.
                assert!(h.just_pressed("up") && h.just_released("up"));

                // The same edges and state as a press + release in one frame.
                let mut tap = Harness::new();
                tap.frame(&[key(KeyCode::KeyW, true), key(KeyCode::KeyW, false)], &[]);
                assert_eq!(h.snapshot(), tap.snapshot());

                h.frame(&[], &[]);
                assert!(!h.pressed("up") && !h.just_pressed("up") && !h.just_released("up"));
            }

            // A held key whose (synthetic) release lands in the frame of the loss: one edge.
            let mut h = Harness::new();
            h.frame(&[key(KeyCode::KeyW, true)], &[]);
            h.frame(&[key(KeyCode::KeyW, false)], &[FOCUS_LOST]);
            assert!(!h.pressed("up") && h.just_released("up"));
            assert_eq!(
                h.snapshot().just_released,
                vec![format!("{:?}", InputBinding::key(KeyCode::KeyW))]
            );
        }

        #[test]
        fn loss_and_regain_in_one_frame_still_releases() {
            for pair in [
                [FOCUS_LOST, FOCUS_GAINED],
                [FOCUS_GAINED, FOCUS_LOST],
                [HIDDEN, SHOWN],
                [SHOWN, HIDDEN],
            ] {
                let mut h = Harness::new();
                h.frame(&[key(KeyCode::KeyW, true), mouse_left(true)], &[]);
                h.frame(&[], &[]);
                assert!(h.pressed("up") && h.pressed("fire"));

                h.frame(&[], &pair);
                assert!(!h.pressed("up") && h.just_released("up"), "{pair:?}");
                assert!(!h.pressed("fire") && h.just_released("fire"), "{pair:?}");

                h.frame(&[], &[]);
                assert!(!h.pressed("up") && !h.pressed("fire"));
            }
        }

        /// Focus leaves and returns within one frame (or no frame ran while the window was hidden
        /// or minimized): a press in that frame, winit's synthetic one (Windows, X11) or one made
        /// just after the return, does not count.
        #[test]
        fn a_press_in_a_loss_and_regain_frame_does_not_count() {
            let cases: [&[WindowLifecycleEvent]; 2] = [
                &[FOCUS_LOST, FOCUS_GAINED],
                &[FOCUS_LOST, HIDDEN, SHOWN, FOCUS_GAINED],
            ];
            for lifecycle in cases {
                // W held through the loss; winit reports its synthetic release and press.
                let mut h = Harness::new();
                h.frame(&[key(KeyCode::KeyW, true)], &[]);
                h.frame(&[], &[]);
                h.frame(
                    &[key(KeyCode::KeyW, false), key(KeyCode::KeyW, true)],
                    lifecycle,
                );
                assert!(!h.pressed("up"), "{lifecycle:?}: the key must end released");
                assert!(
                    h.just_pressed("up") && h.just_released("up"),
                    "{lifecycle:?}"
                );

                // The auto-repeat of the still-held key does not hold it again ...
                for _ in 0..3 {
                    h.frame(&[key_repeat(KeyCode::KeyW)], &[]);
                    assert!(!h.pressed("up") && !h.just_pressed("up") && !h.just_released("up"));
                }
                // ... a press with `repeat == false` in a later frame does.
                h.frame(&[key(KeyCode::KeyW, true)], &[]);
                assert!(h.pressed("up") && h.just_pressed("up"), "{lifecycle:?}");

                // A fresh press made just after the return, in the same frame: released too.
                let mut h = Harness::new();
                h.frame(&[], &[]);
                h.frame(&[key(KeyCode::KeyW, true)], lifecycle);
                assert!(!h.pressed("up") && h.just_pressed("up") && h.just_released("up"));
                h.frame(&[key_repeat(KeyCode::KeyW)], &[]);
                assert!(!h.pressed("up") && !h.just_pressed("up"), "{lifecycle:?}");
            }
        }

        #[test]
        fn an_action_also_held_through_a_gamepad_button_stays_pressed() {
            let mut h = Harness::new();
            h.frame(&[key(KeyCode::KeyZ, true)], &[]);
            h.input_mut().set_binding_state(
                InputBinding::Gamepad(GamepadButtonKind::South),
                true,
                ActiveInputDevice::Gamepad,
            );
            h.frame(&[], &[]);
            assert!(h.pressed("confirm") && !h.just_pressed("confirm"));

            // "confirm" is bound to KeyZ and to Gamepad South: the key binding gets its release
            // edge, so the action does too, while the gamepad button keeps it pressed.
            h.frame(&[], &[FOCUS_LOST]);
            assert!(h.pressed("confirm") && h.just_released("confirm"));
            assert!(!h.input().key_pressed(KeyCode::KeyZ));

            h.frame(&[], &[]);
            assert!(h.pressed("confirm") && !h.just_released("confirm"));
        }

        #[test]
        fn gamepad_bindings_are_untouched_by_a_loss() {
            let mut h = Harness::new();
            h.frame(&[key(KeyCode::KeyW, true)], &[]);
            // Stand in for gamepad polling reporting South held and a tilted left stick.
            h.input_mut().set_binding_state(
                InputBinding::Gamepad(GamepadButtonKind::South),
                true,
                ActiveInputDevice::Gamepad,
            );
            h.input_mut().left_stick = Vec2::new(0.5, 0.0);
            h.frame(&[], &[]);
            assert!(h.pressed("confirm") && h.pressed("up"));

            h.frame(&[], &[FOCUS_LOST, HIDDEN]);
            assert!(!h.pressed("up") && h.just_released("up"));
            assert!(h.pressed("confirm"), "a gamepad button must stay held");
            assert!(!h.just_released("confirm") && !h.just_pressed("confirm"));
            let snap = h.snapshot();
            assert_eq!(
                snap.held,
                vec![format!(
                    "{:?}",
                    InputBinding::Gamepad(GamepadButtonKind::South)
                )]
            );
            assert_eq!(snap.left_stick, Vec2::new(0.5, 0.0));
            assert_eq!(snap.device, ActiveInputDevice::Gamepad);

            h.frame(&[], &[FOCUS_GAINED, SHOWN]);
            assert!(h.pressed("confirm") && !h.just_pressed("confirm"));
        }

        #[test]
        fn focus_loss_releases_enabled_virtual_touch_buttons() {
            let mut h = Harness::new();
            h.enable_virtual_controls();
            h.frame(
                &[
                    touch(1, TouchPhaseKind::Started, 200.0, 160.0),
                    touch(2, TouchPhaseKind::Started, 400.0, 200.0),
                ],
                &[],
            );
            assert!(h.pressed("up") && h.pressed("confirm"));
            h.frame(&[], &[]);
            assert!(h.pressed("up") && h.pressed("confirm"));

            h.frame(&[], &[FOCUS_LOST]);
            assert!(!h.pressed("up") && h.just_released("up"));
            assert!(!h.pressed("confirm") && h.just_released("confirm"));
            assert!(h.snapshot().touches.is_empty());

            // The forgotten contacts do not come back by themselves.
            h.frame(&[], &[]);
            assert!(!h.pressed("up") && !h.pressed("confirm"));
            assert!(!h.just_pressed("up") && !h.just_pressed("confirm"));
        }

        #[test]
        fn a_forgotten_contact_stays_forgotten_until_it_ends() {
            let mut h = Harness::new();
            h.enable_virtual_controls();
            h.frame(
                &[
                    touch(1, TouchPhaseKind::Started, 200.0, 160.0),
                    touch(2, TouchPhaseKind::Started, 400.0, 200.0),
                ],
                &[],
            );
            h.frame(&[], &[FOCUS_LOST]);
            assert!(!h.pressed("up") && !h.pressed("confirm"));

            // The same fingers keep moving (a browser sends moves after a blur), before and after
            // the regain: no press and no edge, while the cursor follows them.
            let none: &[WindowLifecycleEvent] = &[];
            for lifecycle in [none, &[FOCUS_GAINED], none] {
                h.frame(
                    &[
                        touch(1, TouchPhaseKind::Moved, 200.0, 159.0),
                        touch(2, TouchPhaseKind::Moved, 401.0, 200.0),
                    ],
                    lifecycle,
                );
                assert!(!h.pressed("up") && !h.pressed("confirm"), "{lifecycle:?}");
                assert!(!h.just_pressed("up") && !h.just_pressed("confirm"));
                assert!(!h.just_released("up") && !h.just_released("confirm"));
                let snap = h.snapshot();
                assert!(snap.touches.is_empty());
                assert_eq!(snap.cursor, Vec2::new(401.0, 200.0));
                assert_eq!(snap.device, ActiveInputDevice::Touch);
            }

            // Contact 1 ends, then touches again: it presses as usual and follows its moves.
            h.frame(&[touch(1, TouchPhaseKind::Ended, 200.0, 159.0)], &[]);
            assert!(!h.pressed("up") && !h.just_released("up"));
            h.frame(&[touch(1, TouchPhaseKind::Started, 200.0, 160.0)], &[]);
            assert!(h.pressed("up") && h.just_pressed("up"));
            h.frame(&[touch(1, TouchPhaseKind::Moved, 150.0, 200.0)], &[]);
            assert!(!h.pressed("up") && h.just_released("up"));
            assert!(h.pressed("left") && h.just_pressed("left"));

            // A new contact reusing id 2, whose end was never reported, presses as usual too and
            // follows its moves (here off the button).
            h.frame(&[touch(2, TouchPhaseKind::Started, 400.0, 200.0)], &[]);
            assert!(h.pressed("confirm") && h.just_pressed("confirm"));
            h.frame(&[touch(2, TouchPhaseKind::Moved, 401.0, 200.0)], &[]);
            assert!(h.pressed("confirm") && !h.just_pressed("confirm"));
            assert!(!h.just_released("confirm"));
            h.frame(&[touch(2, TouchPhaseKind::Moved, 600.0, 200.0)], &[]);
            assert!(!h.pressed("confirm") && h.just_released("confirm"));
            assert!(h.pressed("left"), "contact 1 is untouched");
        }

        #[test]
        fn frames_without_a_loss_are_unchanged() {
            let script: Vec<Vec<RawInputEvent>> = vec![
                vec![
                    key(KeyCode::KeyW, true),
                    mouse_left(true),
                    RawInputEvent::CursorMoved {
                        position: Vec2::new(12.0, 34.0),
                    },
                ],
                vec![],
                vec![
                    RawInputEvent::MouseWheel {
                        delta: Vec2::new(0.0, 1.0),
                    },
                    touch(7, TouchPhaseKind::Started, 50.0, 60.0),
                    key_repeat(KeyCode::KeyW),
                ],
                vec![],
                vec![
                    key(KeyCode::KeyD, true),
                    touch(7, TouchPhaseKind::Moved, 55.0, 61.0),
                ],
                vec![],
                vec![key(KeyCode::KeyW, false), mouse_left(false)],
                vec![],
            ];

            let mut plain = Harness::new();
            let mut noisy = Harness::new();
            for (i, raw) in script.iter().enumerate() {
                if i == 1 {
                    // Gamepad state as polling would report it, in both apps.
                    for h in [&mut plain, &mut noisy] {
                        h.input_mut().set_binding_state(
                            InputBinding::Gamepad(GamepadButtonKind::South),
                            true,
                            ActiveInputDevice::Gamepad,
                        );
                    }
                }
                plain.frame(raw, &[]);
                noisy.frame(raw, &non_loss_lifecycle_events());
                assert_eq!(plain.snapshot(), noisy.snapshot(), "frame {i}");
            }

            // Held state survives empty frames with or without non-loss lifecycle events.
            let before = plain.snapshot();
            assert!(
                before
                    .held
                    .contains(&format!("{:?}", InputBinding::key(KeyCode::KeyD)))
            );
            // A contact no loss forgot follows its `Moved` events.
            assert_eq!(before.touches, vec![(7, Vec2::new(55.0, 61.0))]);
            for _ in 0..3 {
                plain.frame(&[], &[]);
                noisy.frame(&[], &non_loss_lifecycle_events());
                assert_eq!(plain.snapshot(), before);
                assert_eq!(noisy.snapshot(), before);
            }
        }

        #[test]
        fn auto_repeat_after_regain_does_not_re_hold() {
            let mut h = Harness::new();
            h.frame(&[key(KeyCode::KeyW, true)], &[]);
            h.frame(&[], &[FOCUS_LOST]);
            h.frame(&[], &[FOCUS_GAINED]);
            assert!(!h.pressed("up"));

            // The key is still physically down: the platform only reports auto-repeat.
            for _ in 0..3 {
                h.frame(&[key_repeat(KeyCode::KeyW)], &[]);
                assert!(!h.pressed("up"), "auto-repeat must not re-hold");
                assert!(!h.just_pressed("up") && !h.just_released("up"));
            }
        }

        #[test]
        fn fresh_press_after_regain_holds_again() {
            let mut h = Harness::new();
            h.frame(&[key(KeyCode::KeyW, true), mouse_left(true)], &[]);
            h.frame(&[], &[HIDDEN]);
            h.frame(&[], &[SHOWN]);
            assert!(!h.pressed("up") && !h.pressed("fire"));

            h.frame(&[key(KeyCode::KeyW, true), mouse_left(true)], &[]);
            assert!(h.pressed("up") && h.just_pressed("up"));
            assert!(h.pressed("fire") && h.just_pressed("fire"));

            h.frame(&[key(KeyCode::KeyW, false)], &[]);
            assert!(!h.pressed("up") && h.just_released("up"));
            assert!(h.pressed("fire"));
        }

        /// The loss is still live on its bus in the next frame (events last two frames), but
        /// `InputPlugin` reads each lifecycle event once: that frame is an ordinary one, so a key
        /// or mouse button pressed in it holds, with one press edge and no second release edge.
        #[test]
        fn a_press_in_the_frame_after_a_loss_holds() {
            for loss in [FOCUS_LOST, HIDDEN] {
                let mut h = Harness::new();
                h.frame(&[key(KeyCode::KeyW, true), mouse_left(true)], &[]);
                h.frame(&[], std::slice::from_ref(&loss));
                assert!(!h.pressed("up") && h.just_released("up"), "{loss:?}");
                assert!(!h.pressed("fire") && h.just_released("fire"), "{loss:?}");
                assert_eq!(h.live_lifecycle_events(), vec![loss.clone()]);

                h.frame(&[key(KeyCode::KeyW, true), mouse_left(true)], &[]);
                assert!(
                    h.pressed("up") && h.pressed("fire"),
                    "{loss:?}: the presses must hold"
                );
                let snap = h.snapshot();
                assert_eq!(
                    snap.just_pressed,
                    listed([
                        InputBinding::key(KeyCode::KeyW),
                        InputBinding::Mouse("Left".into())
                    ]),
                    "{loss:?}"
                );
                assert_eq!(snap.just_released, Vec::<String>::new(), "{loss:?}");

                h.frame(&[], &[]);
                assert!(h.pressed("up") && h.pressed("fire"), "{loss:?}");
                let snap = h.snapshot();
                assert!(snap.just_pressed.is_empty() && snap.just_released.is_empty());
            }
        }

        /// Lifecycle events an `Update` system sends, after `InputPlugin`'s `PreUpdate` system
        /// ran in that frame (a stand-in for anything that reports a loss mid-frame).
        #[derive(Default)]
        struct SendInUpdate(Vec<WindowLifecycleEvent>);

        /// A loss sent during a frame after `InputPlugin`'s `PreUpdate` system has run is applied
        /// in the next frame. The lifecycle bus must rotate once per frame (`PlatformPlugin`
        /// registers it, `InputPlugin` must not register it again), or the loss would be dropped
        /// before the next `PreUpdate`.
        #[test]
        fn a_loss_sent_after_pre_update_releases_in_the_next_frame() {
            for loss in [FOCUS_LOST, HIDDEN] {
                let mut h = Harness::new();
                h.app.insert_resource(SendInUpdate::default());
                h.app
                    .add_system(Stage::Update, |_world, res: &mut Resources| {
                        let pending = res
                            .get_mut::<SendInUpdate>()
                            .map(|send| std::mem::take(&mut send.0))
                            .unwrap_or_default();
                        for ev in pending {
                            res.send_event(ev);
                        }
                    });
                h.frame(&[key(KeyCode::KeyW, true), mouse_left(true)], &[]);
                assert!(h.pressed("up") && h.pressed("fire"));

                h.app
                    .resources
                    .get_mut::<SendInUpdate>()
                    .expect("inserted above")
                    .0
                    .push(loss.clone());
                h.frame(&[], &[]);
                // Sent after `PreUpdate`: not seen in its own frame, still live after it.
                assert!(h.pressed("up") && h.pressed("fire"), "{loss:?}");
                assert_eq!(h.live_lifecycle_events(), vec![loss.clone()]);

                h.frame(&[], &[]);
                assert!(
                    !h.pressed("up") && h.just_released("up"),
                    "{loss:?} must release the key in the next frame"
                );
                assert!(!h.pressed("fire") && h.just_released("fire"), "{loss:?}");

                h.frame(&[], &[]);
                assert!(!h.pressed("up") && !h.just_pressed("up") && !h.just_released("up"));
                assert!(h.live_lifecycle_events().is_empty());
            }
        }

        /// Touch-button bindings are left alone: one the game holds itself, with the virtual
        /// controls disabled (so no evaluation releases it), survives a loss without an edge.
        #[test]
        fn a_touch_button_binding_held_by_the_game_survives_a_loss() {
            for loss in [FOCUS_LOST, HIDDEN] {
                let mut h = Harness::new();
                assert!(
                    !h.app
                        .resources
                        .get::<VirtualTouchControls>()
                        .expect("InputPlugin inserts VirtualTouchControls")
                        .enabled
                );
                h.frame(&[key(KeyCode::KeyW, true)], &[]);
                h.input_mut().set_binding_state(
                    InputBinding::TouchButton("btn_confirm".into()),
                    true,
                    ActiveInputDevice::Touch,
                );
                h.frame(&[], &[]);
                assert!(h.pressed("confirm") && h.pressed("up"));

                h.frame(&[], std::slice::from_ref(&loss));
                assert!(!h.pressed("up") && h.just_released("up"), "{loss:?}");
                assert!(
                    h.pressed("confirm"),
                    "{loss:?}: the touch button must stay held"
                );
                assert!(!h.just_released("confirm") && !h.just_pressed("confirm"));
                let snap = h.snapshot();
                assert_eq!(
                    snap.held,
                    listed([InputBinding::TouchButton("btn_confirm".into())])
                );
                assert_eq!(
                    snap.just_released,
                    listed([InputBinding::key(KeyCode::KeyW)])
                );

                h.frame(&[], &[]);
                assert!(
                    h.pressed("confirm") && !h.just_released("confirm"),
                    "{loss:?}"
                );
            }
        }

        /// Only a `Started` contact outside the virtual controls records a world tap. `Moved`
        /// events never do: neither a live contact's nor those of a contact a loss forgot, with
        /// the virtual controls disabled or enabled.
        #[test]
        fn a_moved_touch_never_sets_the_world_tap() {
            for enabled in [false, true] {
                let mut h = Harness::new();
                if enabled {
                    h.enable_virtual_controls();
                }
                h.frame(&[touch(1, TouchPhaseKind::Started, 600.0, 500.0)], &[]);
                assert_eq!(
                    h.take_world_tap(),
                    Some(Vec2::new(600.0, 500.0)),
                    "enabled: {enabled}"
                );

                h.frame(&[touch(1, TouchPhaseKind::Moved, 610.0, 505.0)], &[]);
                assert_eq!(h.take_world_tap(), None, "enabled: {enabled}");
                assert_eq!(h.snapshot().touches, vec![(1, Vec2::new(610.0, 505.0))]);

                h.frame(&[], &[FOCUS_LOST]);
                let none: &[WindowLifecycleEvent] = &[];
                for lifecycle in [none, &[FOCUS_GAINED], none] {
                    h.frame(&[touch(1, TouchPhaseKind::Moved, 620.0, 510.0)], lifecycle);
                    assert_eq!(
                        h.take_world_tap(),
                        None,
                        "enabled: {enabled}, {lifecycle:?}"
                    );
                    assert_eq!(h.input().cursor_position(), Vec2::new(620.0, 510.0));
                }

                // The contact ends; a new one records a tap again and its moves do not.
                h.frame(&[touch(1, TouchPhaseKind::Ended, 620.0, 510.0)], &[]);
                assert_eq!(h.take_world_tap(), None, "enabled: {enabled}");
                h.frame(&[touch(2, TouchPhaseKind::Started, 650.0, 480.0)], &[]);
                assert_eq!(
                    h.take_world_tap(),
                    Some(Vec2::new(650.0, 480.0)),
                    "enabled: {enabled}"
                );
                h.frame(&[touch(2, TouchPhaseKind::Moved, 660.0, 470.0)], &[]);
                assert_eq!(h.take_world_tap(), None, "enabled: {enabled}");
            }
        }

        /// A loss leaves the cursor where the last mouse move or touch put it.
        #[test]
        fn a_loss_does_not_move_the_cursor() {
            for loss in [FOCUS_LOST, HIDDEN] {
                let mut h = Harness::new();
                h.frame(
                    &[
                        RawInputEvent::CursorMoved {
                            position: Vec2::new(12.0, 34.0),
                        },
                        mouse_left(true),
                    ],
                    &[],
                );
                h.frame(&[], std::slice::from_ref(&loss));
                assert!(!h.pressed("fire") && h.just_released("fire"), "{loss:?}");
                assert_eq!(
                    h.input().cursor_position(),
                    Vec2::new(12.0, 34.0),
                    "{loss:?}"
                );
                h.frame(&[], &[]);
                assert_eq!(
                    h.input().cursor_position(),
                    Vec2::new(12.0, 34.0),
                    "{loss:?}"
                );

                // A cursor move reported in the frame of a loss is kept.
                h.frame(
                    &[RawInputEvent::CursorMoved {
                        position: Vec2::new(56.0, 78.0),
                    }],
                    std::slice::from_ref(&loss),
                );
                assert_eq!(
                    h.input().cursor_position(),
                    Vec2::new(56.0, 78.0),
                    "{loss:?}"
                );

                // Touch: the cursor stays on the contact the loss forgot.
                let mut h = Harness::new();
                h.enable_virtual_controls();
                h.frame(&[touch(1, TouchPhaseKind::Started, 200.0, 160.0)], &[]);
                assert!(h.pressed("up"));
                h.frame(&[], std::slice::from_ref(&loss));
                assert!(!h.pressed("up") && h.just_released("up"), "{loss:?}");
                let snap = h.snapshot();
                assert_eq!(snap.cursor, Vec2::new(200.0, 160.0), "{loss:?}");
                assert_eq!(snap.device, ActiveInputDevice::Touch);
            }
        }

        #[test]
        fn debug_pause_releases_held_gamepad_and_keyboard_bindings() {
            let mut h = Harness::new();
            h.app.insert_resource(engine_core::DebugPause::new());
            {
                let inp = h.app.resources.get_mut::<InputState>().unwrap();
                inp.set_binding_state(
                    InputBinding::Gamepad(GamepadButtonKind::DPadUp),
                    true,
                    ActiveInputDevice::Gamepad,
                );
                inp.set_left_stick(Vec2::new(0.85, -0.45));
            }
            assert!(h.pressed("up"));
            assert_eq!(h.input().left_stick(), Vec2::new(0.85, -0.45));

            {
                let mut dp = h.app.resources.remove::<engine_core::DebugPause>().unwrap();
                dp.pause(h.app.resources.get_mut::<engine_core::Time>());
                h.app.resources.insert(dp);
            }
            h.frame(&[], &[]);
            assert!(!h.pressed("up"));
            assert!(h.just_released("up"));
            assert_eq!(
                h.input().left_stick(),
                Vec2::ZERO,
                "deflected left_stick must reset to zero on DebugPause entry"
            );

            // Advance additional paused frames, then resume DebugPause: left_stick stays zero
            // across resume (resyncing against connected pads, or staying zero with none) until
            // a fresh post-resume stick input arrives!
            h.frame(&[], &[]);
            assert_eq!(h.input().left_stick(), Vec2::ZERO);
            {
                let mut dp = h.app.resources.remove::<engine_core::DebugPause>().unwrap();
                dp.resume(h.app.resources.get_mut::<engine_core::Time>(), false);
                h.app.resources.insert(dp);
            }
            h.frame(&[], &[]);
            assert_eq!(
                h.input().left_stick(),
                Vec2::ZERO,
                "left_stick must not remain latched after resuming from DebugPause"
            );
            let map = h.app.resources.get::<ActionMap>().unwrap();
            assert_eq!(h.input().movement_axis(map), Vec2::ZERO);

            // Fresh stick input after resume drives movement normally again.
            h.app
                .resources
                .get_mut::<InputState>()
                .unwrap()
                .set_left_stick(Vec2::new(-0.75, 0.25));
            let map = h.app.resources.get::<ActionMap>().unwrap();
            assert_eq!(h.input().movement_axis(map), Vec2::new(-0.75, 0.25));
        }
    }
}
