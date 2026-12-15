#![forbid(unsafe_code)]
//! Cross-platform `winit` window lifecycle, desktop fullscreen/borderless/Steam Deck presets,
//! web `<canvas>` auto-attachment, `visibilitychange` tab-hidden pause, raw input forwarding,
//! and synchronous browser user-gesture unlock hooks (`engine-seams-v1` seams `(d)` & `(f)`).
//! The [`prefers_reduced_motion`] query reports the OS or browser reduced-motion request.

mod accessibility;
pub mod gesture;

use std::sync::{Arc, Mutex};

use engine_core::{App, AppConfig, DebugPause, GamePause, Plugin, Resources, Stage, Time};
use glam::{UVec2, Vec2};
use serde::{Deserialize, Serialize};
use winit::application::ApplicationHandler;
#[cfg(not(target_family = "wasm"))]
use winit::dpi::LogicalSize;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
#[cfg(not(target_family = "wasm"))]
use winit::window::Fullscreen;
use winit::window::{Window, WindowAttributes, WindowId};

#[cfg(feature = "ui-accessibility")]
pub mod ui_access;
pub use accessibility::prefers_reduced_motion;
pub use gesture::{FirstUserGestureEvent, UserGestureUnlock, register_gesture_unlock_callback};
/// Re-exported raw `winit` window type so `engine_render` and examples don't need a separate direct `winit` import just to name `Arc<WinitWindow>`.
pub use winit::window::Window as WinitWindow;

/// Desktop window presentation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum WindowMode {
    /// Resizable OS window.
    #[default]
    Windowed,
    /// Borderless fullscreen on the current monitor (ideal for Steam / Steam Deck).
    BorderlessFullscreen,
    /// Exclusive fullscreen (falls back to borderless where unsupported).
    ExclusiveFullscreen,
}

/// Device screen orientation state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ScreenOrientationState {
    /// Width >= Height.
    #[default]
    Landscape,
    /// Height > Width.
    Portrait,
}

impl ScreenOrientationState {
    /// Infers orientation from `size`.
    pub fn from_size(size: UVec2) -> Self {
        if size.y > size.x {
            Self::Portrait
        } else {
            Self::Landscape
        }
    }
}

/// Configuration for `PlatformPlugin`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowConfig {
    /// Initial logical window size on desktop (`1280×720` default; use `steam_deck()` for `1280×800`).
    pub initial_size: UVec2,
    /// Minimum logical window size.
    pub min_size: UVec2,
    /// Initial window mode.
    pub mode: WindowMode,
    /// Request vertical sync (`PresentMode::Fifo`).
    pub vsync: bool,
    /// Allow window resizing.
    pub resizable: bool,
    /// HTML `<canvas>` element ID to attach or create on `wasm32`.
    pub canvas_id: String,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            initial_size: UVec2::new(1280, 720),
            min_size: UVec2::new(320, 180),
            mode: WindowMode::Windowed,
            vsync: true,
            resizable: true,
            canvas_id: "engine-canvas".to_owned(),
        }
    }
}

impl WindowConfig {
    /// Preset targeting Steam Deck native display (`1280×800`).
    pub fn steam_deck() -> Self {
        Self {
            initial_size: UVec2::new(1280, 800),
            ..Self::default()
        }
    }
}

/// Shared window resource inserted into `App.resources` once the OS/browser window is ready.
///
/// `window` is an `Arc<winit::window::Window>`, which implements `HasWindowHandle + HasDisplayHandle + Send + Sync + 'static`,
/// allowing `engine_render` to call `wgpu::Instance::create_surface(win.window.clone())` in 100% safe Rust!
pub struct WindowResource {
    /// Underlying `winit` window handle.
    pub window: Arc<Window>,
    /// Current backing framebuffer size in physical pixels.
    pub physical_size: UVec2,
    /// Current DPI scale factor.
    pub scale_factor: f64,
    /// Current window mode.
    pub mode: WindowMode,
    /// Requested vsync preference (`engine_render` reads this when configuring `SurfaceConfiguration`).
    pub vsync: bool,
    /// Whether the window currently has input focus.
    pub focused: bool,
    /// Whether the window/tab is currently visible (`false` when minimized or browser tab hidden).
    pub visible: bool,
    /// Current portrait/landscape orientation.
    pub orientation: ScreenOrientationState,
}

impl WindowResource {
    /// Applies a new `WindowMode` at runtime (desktop windowed <-> borderless fullscreen, or web Fullscreen API).
    pub fn set_mode(&mut self, mode: WindowMode) {
        self.mode = mode;
        #[cfg(not(target_family = "wasm"))]
        {
            match mode {
                WindowMode::Windowed => self.window.set_fullscreen(None),
                WindowMode::BorderlessFullscreen | WindowMode::ExclusiveFullscreen => {
                    self.window
                        .set_fullscreen(Some(Fullscreen::Borderless(None)));
                }
            }
        }
        #[cfg(target_family = "wasm")]
        {
            if matches!(
                mode,
                WindowMode::BorderlessFullscreen | WindowMode::ExclusiveFullscreen
            ) && let Some(doc) = web_sys::window().and_then(|w| w.document())
                && let Some(el) = doc.document_element()
            {
                let _ = el.request_fullscreen();
            }
        }
    }
}

/// Lifecycle events emitted into `Events<WindowLifecycleEvent>` (`engine-seams-v1` seam `(d)`).
#[derive(Debug, Clone, PartialEq)]
pub enum WindowLifecycleEvent {
    /// Window and raw surface handle are ready for `engine_render` initialization.
    Created {
        /// Initial physical framebuffer size.
        physical_size: UVec2,
        /// Initial DPI scale factor.
        scale_factor: f64,
    },
    /// Physical framebuffer size changed.
    Resized {
        /// New physical size in pixels (`>= 1×1`).
        physical_size: UVec2,
        /// Current DPI scale factor.
        scale_factor: f64,
    },
    /// Monitor DPI scale factor changed.
    ScaleFactorChanged {
        /// New DPI scale factor.
        scale_factor: f64,
        /// Updated physical size.
        physical_size: UVec2,
    },
    /// Input focus gained or lost.
    FocusChanged(bool),
    /// Window/tab visibility changed (`false` = hidden tab / minimized).
    VisibilityChanged(bool),
    /// Device orientation switched between Portrait and Landscape.
    OrientationChanged(ScreenOrientationState),
    /// User requested window close.
    CloseRequested,
}

/// Raw keyboard, mouse, and touch events forwarded from `winit` into `Events<RawInputEvent>`
/// for consumption by `engine_input`, `engine_ui`, and `engine_debug`.
#[derive(Debug, Clone, PartialEq)]
pub enum RawInputEvent {
    /// Physical keyboard key state change.
    Key {
        /// Physical key code.
        key: KeyCode,
        /// Pressed or released.
        pressed: bool,
        /// True if generated by key auto-repeat.
        repeat: bool,
    },
    /// Mouse button state change.
    MouseButton {
        /// Mouse button.
        button: MouseButton,
        /// Pressed or released.
        pressed: bool,
    },
    /// Cursor moved in physical window coordinates.
    CursorMoved {
        /// Physical pixel position `(x, y)`.
        position: Vec2,
    },
    /// Mouse wheel scrolled.
    MouseWheel {
        /// Scroll delta `(dx, dy)` in lines/pixels.
        delta: Vec2,
    },
    /// Multi-touch contact event.
    Touch {
        /// Unique finger/contact identifier.
        id: u64,
        /// Started, Moved, Ended, or Cancelled.
        phase: TouchPhaseKind,
        /// Physical pixel position `(x, y)`.
        position: Vec2,
    },
}

/// Simplified serializable touch phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TouchPhaseKind {
    /// Finger touched screen.
    Started,
    /// Finger moved across screen.
    Moved,
    /// Finger lifted cleanly.
    Ended,
    /// Touch interrupted by OS/browser.
    Cancelled,
}

/// Disposition returned by a [`WindowEventHook`] before `engine_platform` forwards an input event
/// into `Events<RawInputEvent>` (`ADR-0011` `S1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowEventOutcome {
    /// Forward the event normally into `Events<RawInputEvent>`.
    PassThrough,
    /// Consume the event (e.g. paused pin click/drag or focused note keystrokes) so gameplay
    /// `Events<RawInputEvent>` never receives it.
    Consume,
    /// Consume the event AND emit `WindowLifecycleEvent::FocusChanged(false)` so `InputPlugin`
    /// (`T-158`) and `UiInputTracker` (`T-162`) release all held bindings cleanly.
    ConsumeAndReleaseFocus,
}

/// Constructible window-input envelope used by headless tests to exercise the exact same
/// pre-`send_event` [`WindowEventHook`] interception pipeline without an OS display server.
#[derive(Debug, Clone, PartialEq)]
pub enum PlatformHookInput {
    /// Physical key transition with optional committed character text.
    Key {
        /// Physical key code.
        key: KeyCode,
        /// `true` on press, `false` on release.
        pressed: bool,
        /// OS key-repeat flag.
        repeat: bool,
        /// Optional logical character text (for overlay note typing).
        text: Option<String>,
    },
    /// Mouse button press or release.
    MouseButton {
        /// Button pressed/released.
        button: MouseButton,
        /// `true` on press, `false` on release.
        pressed: bool,
    },
    /// Pointer motion in physical window pixels.
    CursorMoved {
        /// Physical `(x, y)` coordinates.
        position: Vec2,
    },
    /// Scroll wheel delta.
    MouseWheel {
        /// Scroll vector.
        delta: Vec2,
    },
    /// Committed IME / text input string.
    TextCommit(String),
}

/// Pre-`send_event` window-event interceptor interface (`ADR-0011` `S1`).
pub trait PlatformEventInterceptor: Send + 'static {
    /// Inspects a live `winit` [`WindowEvent`] ahead of `send_event`.
    fn on_window_event(
        &mut self,
        window: Option<&Window>,
        event: &WindowEvent,
        res: &mut Resources,
    ) -> WindowEventOutcome;

    /// Inspects a constructible [`PlatformHookInput`] (for headless tests) ahead of `send_event`.
    fn on_synthetic_input(
        &mut self,
        input: &PlatformHookInput,
        res: &mut Resources,
    ) -> WindowEventOutcome;
}

/// Resource storing an active [`PlatformEventInterceptor`] invoked ahead of `send_event`.
#[derive(Clone)]
pub struct WindowEventHook {
    inner: Arc<Mutex<Box<dyn PlatformEventInterceptor>>>,
}

impl WindowEventHook {
    /// Wraps `interceptor` for insertion into `App::resources`.
    pub fn new<I: PlatformEventInterceptor>(interceptor: I) -> Self {
        Self {
            inner: Arc::new(Mutex::new(Box::new(interceptor))),
        }
    }
}

/// Runs any registered [`WindowEventHook`] on `event` ahead of `send_event`.
pub fn dispatch_platform_window_event(
    res: &mut Resources,
    window: Option<&Window>,
    event: &WindowEvent,
) -> WindowEventOutcome {
    let Some(hook) = res.get::<WindowEventHook>().cloned() else {
        return WindowEventOutcome::PassThrough;
    };
    let outcome = hook
        .inner
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .on_window_event(window, event, res);
    if outcome == WindowEventOutcome::ConsumeAndReleaseFocus {
        res.send_event(WindowLifecycleEvent::FocusChanged(false));
    }
    outcome
}

/// Applies window visibility/occlusion (`visible = !occluded`) while respecting [`DebugPause`]
/// and [`GamePause`] so alt-tabbing out and back never unpauses an active debugger pause
/// (`ADR-0011` `S1`) or a game paused under its menu.
pub fn apply_window_visibility(res: &mut Resources, visible: bool) {
    if let Some(win) = res.get_mut::<WindowResource>() {
        win.visible = visible;
    }
    let held = DebugPause::is_active(res) || GamePause::is_active(res);
    if let Some(time) = res.get_mut::<Time>() {
        time.set_paused(!visible || held);
    }
    res.send_event(WindowLifecycleEvent::VisibilityChanged(visible));
}

/// Holds (`true`) or releases the game's own pause ([`GamePause`]), such as while its pause
/// menu is open: `Time` is paused while held, so no fixed step runs. Released, time runs again
/// unless the window is hidden or a debugger pause is active.
pub fn hold_game_pause(res: &mut Resources, held: bool) {
    res.insert(GamePause { held });
    let hidden = res.get::<WindowResource>().is_some_and(|w| !w.visible);
    let keep = held || hidden || DebugPause::is_active(res);
    if let Some(time) = res.get_mut::<Time>() {
        time.set_paused(keep);
    }
}

/// Feeds a synthetic [`PlatformHookInput`] through the exact [`WindowEventHook`] pre-`send_event`
/// pipeline, forwarding unconsumed events into `Events<RawInputEvent>`.
pub fn dispatch_synthetic_window_input(
    res: &mut Resources,
    input: PlatformHookInput,
) -> WindowEventOutcome {
    let outcome = if let Some(hook) = res.get::<WindowEventHook>().cloned() {
        hook.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .on_synthetic_input(&input, res)
    } else {
        WindowEventOutcome::PassThrough
    };

    match outcome {
        WindowEventOutcome::ConsumeAndReleaseFocus => {
            res.send_event(WindowLifecycleEvent::FocusChanged(false));
        }
        WindowEventOutcome::Consume => {}
        WindowEventOutcome::PassThrough => match input {
            PlatformHookInput::Key {
                key,
                pressed,
                repeat,
                ..
            } => {
                if pressed {
                    gesture::notify_user_gesture();
                }
                res.send_event(RawInputEvent::Key {
                    key,
                    pressed,
                    repeat,
                });
            }
            PlatformHookInput::MouseButton { button, pressed } => {
                if pressed {
                    gesture::notify_user_gesture();
                }
                res.send_event(RawInputEvent::MouseButton { button, pressed });
            }
            PlatformHookInput::CursorMoved { position } => {
                res.send_event(RawInputEvent::CursorMoved { position });
            }
            PlatformHookInput::MouseWheel { delta } => {
                res.send_event(RawInputEvent::MouseWheel { delta });
            }
            PlatformHookInput::TextCommit(_) => {}
        },
    }
    outcome
}

/// Platform plugin registering window events, gesture unlock hooks, and the `winit` runner.
#[derive(Debug, Clone, Default)]
pub struct PlatformPlugin {
    /// Window creation settings.
    pub window: WindowConfig,
}

impl Plugin for PlatformPlugin {
    fn build(&self, app: &mut App) {
        let cfg = self.window.clone();
        app.insert_resource(cfg);
        app.insert_resource(UserGestureUnlock::new());
        app.add_event::<WindowLifecycleEvent>();
        app.add_event::<RawInputEvent>();
        app.add_event::<FirstUserGestureEvent>();

        // Flush first-gesture unlock event into ECS Events<FirstUserGestureEvent> in PreUpdate.
        app.add_system(Stage::PreUpdate, |_world, res| {
            let fired = res
                .get_mut::<UserGestureUnlock>()
                .map(UserGestureUnlock::take_newly_unlocked_event)
                .unwrap_or(false);
            if fired {
                res.send_event(FirstUserGestureEvent);
            }

            #[cfg(target_family = "wasm")]
            sync_web_visibility(res);
        });

        app.set_runner(run_winit_app);
    }
}

struct WinitAppHandler {
    app: App,
    window_id: Option<WindowId>,
    #[cfg(all(feature = "ui-accessibility", not(target_family = "wasm")))]
    access: Option<ui_access::desktop::Desktop>,
    #[cfg(all(
        feature = "ui-accessibility",
        target_family = "wasm",
        target_os = "unknown"
    ))]
    access: Option<ui_access::web::Mirror>,
}

impl ApplicationHandler for WinitAppHandler {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.app.resources.contains::<WindowResource>() {
            return;
        }

        let title = self
            .app
            .resources
            .get::<AppConfig>()
            .map(|c| c.title.clone())
            .unwrap_or_else(|| "Engine".to_owned());
        let win_cfg = self
            .app
            .resources
            .get::<WindowConfig>()
            .cloned()
            .unwrap_or_default();

        let mut attrs = WindowAttributes::default()
            .with_title(title)
            .with_resizable(win_cfg.resizable);
        // On web the host page owns CSS layout. Winit observes the canvas device-pixel content box,
        // falling back to its content rect times DPR, and sends WindowEvent::Resized.
        #[cfg(not(target_family = "wasm"))]
        {
            attrs = attrs
                .with_inner_size(LogicalSize::new(
                    f64::from(win_cfg.initial_size.x),
                    f64::from(win_cfg.initial_size.y),
                ))
                .with_min_inner_size(LogicalSize::new(
                    f64::from(win_cfg.min_size.x),
                    f64::from(win_cfg.min_size.y),
                ));
        }

        #[cfg(not(target_family = "wasm"))]
        if matches!(
            win_cfg.mode,
            WindowMode::BorderlessFullscreen | WindowMode::ExclusiveFullscreen
        ) {
            attrs = attrs.with_fullscreen(Some(Fullscreen::Borderless(None)));
        }

        #[cfg(target_family = "wasm")]
        {
            attrs = attach_or_create_web_canvas(attrs, &win_cfg.canvas_id);
            gesture::install_web_dom_gesture_listeners();
        }

        #[cfg(all(feature = "ui-accessibility", not(target_family = "wasm")))]
        if self.app.resources.contains::<ui_access::Bridge>() {
            attrs = attrs.with_visible(false);
        }
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("Failed to create winit window"),
        );
        #[cfg(all(feature = "ui-accessibility", not(target_family = "wasm")))]
        if let Some(bridge) = self.app.resources.get::<ui_access::Bridge>() {
            self.access = Some(ui_access::desktop::Desktop::new(
                event_loop,
                &window,
                bridge.clone(),
            ));
            window.set_visible(true);
        }
        #[cfg(all(
            feature = "ui-accessibility",
            target_family = "wasm",
            target_os = "unknown"
        ))]
        if let Some(bridge) = self.app.resources.get::<ui_access::Bridge>() {
            self.access = ui_access::web::Mirror::new(bridge.clone(), &win_cfg.canvas_id)
                .map_err(|e| log::error!("ARIA mirror: {e:?}"))
                .ok();
        }
        self.window_id = Some(window.id());

        let inner: PhysicalSize<u32> = window.inner_size();
        let physical_size = UVec2::new(inner.width.max(1), inner.height.max(1));
        let scale_factor = window.scale_factor();
        let orientation = ScreenOrientationState::from_size(physical_size);

        self.app.resources.insert(WindowResource {
            window: Arc::clone(&window),
            physical_size,
            scale_factor,
            mode: win_cfg.mode,
            vsync: win_cfg.vsync,
            focused: true,
            visible: true,
            orientation,
        });

        self.app
            .resources
            .send_event(WindowLifecycleEvent::Created {
                physical_size,
                scale_factor,
            });

        self.app.run_startup_if_needed();
        window.request_redraw();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        if self.window_id != Some(window_id) {
            return;
        }

        let win_arc = self
            .app
            .resources
            .get::<WindowResource>()
            .map(|w| Arc::clone(&w.window));
        #[cfg(all(feature = "ui-accessibility", not(target_family = "wasm")))]
        if let (Some(access), Some(w)) = (&mut self.access, win_arc.as_deref()) {
            access.adapter.process_event(w, &event);
        }
        let hook_outcome =
            dispatch_platform_window_event(&mut self.app.resources, win_arc.as_deref(), &event);
        let input_consumed = !matches!(hook_outcome, WindowEventOutcome::PassThrough);
        #[cfg(all(feature = "ui-accessibility", not(target_family = "wasm")))]
        let input_consumed =
            input_consumed || self.access.as_mut().is_some_and(|a| a.input(&event));
        if input_consumed && let Some(win) = win_arc.as_deref() {
            win.request_redraw();
        }

        match event {
            WindowEvent::CloseRequested => {
                self.app
                    .resources
                    .send_event(WindowLifecycleEvent::CloseRequested);
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                let physical_size = UVec2::new(new_size.width.max(1), new_size.height.max(1));
                let mut prev_orientation = ScreenOrientationState::Landscape;
                let mut scale_factor = 1.0;
                if let Some(win) = self.app.resources.get_mut::<WindowResource>() {
                    prev_orientation = win.orientation;
                    win.physical_size = physical_size;
                    scale_factor = win.scale_factor;
                    win.orientation = ScreenOrientationState::from_size(physical_size);
                }
                self.app
                    .resources
                    .send_event(WindowLifecycleEvent::Resized {
                        physical_size,
                        scale_factor,
                    });
                let next_orientation = ScreenOrientationState::from_size(physical_size);
                if next_orientation != prev_orientation {
                    self.app
                        .resources
                        .send_event(WindowLifecycleEvent::OrientationChanged(next_orientation));
                }
            }
            WindowEvent::ScaleFactorChanged {
                scale_factor,
                inner_size_writer: _,
            } => {
                let mut physical_size = UVec2::new(1, 1);
                if let Some(win) = self.app.resources.get_mut::<WindowResource>() {
                    let s = win.window.inner_size();
                    physical_size = UVec2::new(s.width.max(1), s.height.max(1));
                    win.scale_factor = scale_factor;
                    win.physical_size = physical_size;
                }
                self.app
                    .resources
                    .send_event(WindowLifecycleEvent::ScaleFactorChanged {
                        scale_factor,
                        physical_size,
                    });
            }
            WindowEvent::Focused(focused) => {
                if let Some(win) = self.app.resources.get_mut::<WindowResource>() {
                    win.focused = focused;
                }
                self.app
                    .resources
                    .send_event(WindowLifecycleEvent::FocusChanged(focused));
            }
            WindowEvent::Occluded(occluded) => {
                apply_window_visibility(&mut self.app.resources, !occluded);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if !input_consumed && let PhysicalKey::Code(key) = event.physical_key {
                    let pressed = event.state == ElementState::Pressed;
                    if pressed {
                        gesture::notify_user_gesture();
                    }
                    self.app.resources.send_event(RawInputEvent::Key {
                        key,
                        pressed,
                        repeat: event.repeat,
                    });
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if !input_consumed {
                    let pressed = state == ElementState::Pressed;
                    if pressed {
                        gesture::notify_user_gesture();
                    }
                    self.app
                        .resources
                        .send_event(RawInputEvent::MouseButton { button, pressed });
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if !input_consumed {
                    self.app.resources.send_event(RawInputEvent::CursorMoved {
                        position: Vec2::new(position.x as f32, position.y as f32),
                    });
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if !input_consumed {
                    let d = match delta {
                        MouseScrollDelta::LineDelta(x, y) => Vec2::new(x, y),
                        MouseScrollDelta::PixelDelta(p) => Vec2::new(p.x as f32, p.y as f32),
                    };
                    self.app
                        .resources
                        .send_event(RawInputEvent::MouseWheel { delta: d });
                }
            }
            WindowEvent::Touch(touch) => {
                if !input_consumed {
                    if matches!(touch.phase, TouchPhase::Started) {
                        gesture::notify_user_gesture();
                    }
                    let phase = match touch.phase {
                        TouchPhase::Started => TouchPhaseKind::Started,
                        TouchPhase::Moved => TouchPhaseKind::Moved,
                        TouchPhase::Ended => TouchPhaseKind::Ended,
                        TouchPhase::Cancelled => TouchPhaseKind::Cancelled,
                    };
                    self.app.resources.send_event(RawInputEvent::Touch {
                        id: touch.id,
                        phase,
                        position: Vec2::new(touch.location.x as f32, touch.location.y as f32),
                    });
                }
            }
            WindowEvent::RedrawRequested => {
                self.app.tick_frame();
                #[cfg(all(feature = "ui-accessibility", not(target_family = "wasm")))]
                if let (Some(a), Some(w)) = (&mut self.access, win_arc.as_deref()) {
                    a.sync(w);
                }
                #[cfg(all(
                    feature = "ui-accessibility",
                    target_family = "wasm",
                    target_os = "unknown"
                ))]
                if let Some(a) = &mut self.access
                    && let Err(err) = a.sync()
                {
                    log::error!("ARIA mirror: {err:?}");
                }
                if let Some(win) = self.app.resources.get::<WindowResource>()
                    && win.visible
                {
                    win.window.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(win) = self.app.resources.get::<WindowResource>()
            && win.visible
        {
            win.window.request_redraw();
        }
    }
}

fn run_winit_app(app: App) {
    let event_loop = EventLoop::new().expect("Failed to create winit EventLoop");
    event_loop.set_control_flow(ControlFlow::Poll);
    #[cfg(not(target_family = "wasm"))]
    {
        let mut handler = WinitAppHandler {
            app,
            window_id: None,
            #[cfg(all(
                feature = "ui-accessibility",
                any(not(target_family = "wasm"), target_os = "unknown")
            ))]
            access: None,
        };
        event_loop
            .run_app(&mut handler)
            .expect("winit event loop exited with error");
    }

    #[cfg(target_family = "wasm")]
    {
        use winit::platform::web::EventLoopExtWebSys;
        let handler = WinitAppHandler {
            app,
            window_id: None,
            #[cfg(all(
                feature = "ui-accessibility",
                any(not(target_family = "wasm"), target_os = "unknown")
            ))]
            access: None,
        };
        event_loop.spawn_app(handler);
    }
}

#[cfg(target_family = "wasm")]
fn attach_or_create_web_canvas(attrs: WindowAttributes, canvas_id: &str) -> WindowAttributes {
    use wasm_bindgen::JsCast;
    use winit::platform::web::WindowAttributesExtWebSys;

    let Some(window) = web_sys::window() else {
        return attrs;
    };
    let Some(document) = window.document() else {
        return attrs;
    };

    let canvas: Option<web_sys::HtmlCanvasElement> = document
        .get_element_by_id(canvas_id)
        .and_then(|el| el.dyn_into::<web_sys::HtmlCanvasElement>().ok())
        .or_else(|| {
            let el = document.create_element("canvas").ok()?;
            el.set_id(canvas_id);
            let _ = el.set_attribute(
                "style",
                "display:block;width:100vw;height:100vh;touch-action:none;image-rendering:pixelated;outline:none;",
            );
            if let Some(body) = document.body() {
                let _ = body.append_child(&el);
            }
            el.dyn_into::<web_sys::HtmlCanvasElement>().ok()
        });

    attrs.with_canvas(canvas)
}

#[cfg(target_family = "wasm")]
fn sync_web_visibility(res: &mut engine_core::Resources) {
    let Some(web_win) = web_sys::window() else {
        return;
    };
    let Some(doc) = web_win.document() else {
        return;
    };

    let is_visible = doc.visibility_state() != web_sys::VisibilityState::Hidden;
    if res
        .get::<WindowResource>()
        .is_some_and(|win| win.visible != is_visible)
    {
        apply_window_visibility(res, is_visible);
    }
}

#[cfg(test)]
mod debug_hook_tests {
    use super::*;
    use engine_core::Events;

    struct PauseTestHook;
    impl PlatformEventInterceptor for PauseTestHook {
        fn on_window_event(
            &mut self,
            _window: Option<&Window>,
            _event: &WindowEvent,
            _res: &mut Resources,
        ) -> WindowEventOutcome {
            WindowEventOutcome::PassThrough
        }

        fn on_synthetic_input(
            &mut self,
            input: &PlatformHookInput,
            res: &mut Resources,
        ) -> WindowEventOutcome {
            if let PlatformHookInput::Key {
                key: KeyCode::F9,
                pressed: true,
                repeat: false,
                ..
            } = input
            {
                let mut dp = res.remove::<DebugPause>().unwrap_or_default();
                dp.toggle(res.get_mut::<Time>(), false);
                res.insert(dp);
                return WindowEventOutcome::ConsumeAndReleaseFocus;
            }
            if DebugPause::is_active(res) {
                return WindowEventOutcome::Consume;
            }
            WindowEventOutcome::PassThrough
        }
    }

    #[test]
    fn occlusion_restore_does_not_unpause_active_debug_pause() {
        let mut app = App::default();
        app.add_event::<WindowLifecycleEvent>();
        app.add_event::<RawInputEvent>();
        app.insert_resource(DebugPause::new());
        app.insert_resource(WindowEventHook::new(PauseTestHook));

        // Toggle F9 on -> DebugPause active & Time paused.
        let out = dispatch_synthetic_window_input(
            &mut app.resources,
            PlatformHookInput::Key {
                key: KeyCode::F9,
                pressed: true,
                repeat: false,
                text: None,
            },
        );
        assert_eq!(out, WindowEventOutcome::ConsumeAndReleaseFocus);
        assert!(DebugPause::is_active(&app.resources));
        assert!(app.resources.get::<Time>().unwrap().is_paused());
        assert_eq!(
            app.resources
                .get::<Events<RawInputEvent>>()
                .unwrap()
                .iter_all_live()
                .count(),
            0,
            "F9 must be consumed ahead of send_event"
        );

        // Alt-tab out (occluded) and back (visible) -> Time MUST remain paused!
        apply_window_visibility(&mut app.resources, false);
        assert!(app.resources.get::<Time>().unwrap().is_paused());
        apply_window_visibility(&mut app.resources, true);
        assert!(
            app.resources.get::<Time>().unwrap().is_paused(),
            "Occluded(false) must not clear DebugPause"
        );

        // Paused clicks and note keys are consumed ahead of send_event.
        assert_eq!(
            dispatch_synthetic_window_input(
                &mut app.resources,
                PlatformHookInput::MouseButton {
                    button: MouseButton::Left,
                    pressed: true,
                },
            ),
            WindowEventOutcome::Consume
        );
        assert_eq!(
            app.resources
                .get::<Events<RawInputEvent>>()
                .unwrap()
                .iter_all_live()
                .count(),
            0
        );

        // Toggle F9 off -> Time resumes cleanly.
        dispatch_synthetic_window_input(
            &mut app.resources,
            PlatformHookInput::Key {
                key: KeyCode::F9,
                pressed: true,
                repeat: false,
                text: None,
            },
        );
        assert!(!DebugPause::is_active(&app.resources));
        assert!(!app.resources.get::<Time>().unwrap().is_paused());
    }
}

#[cfg(test)]
mod game_pause_tests {
    use super::*;

    /// A game paused under its menu stays paused when its window is hidden and shown again, so
    /// no fixed step runs meanwhile.
    #[test]
    fn showing_the_window_does_not_resume_a_game_paused_under_its_menu() {
        let mut res = Resources::new();
        res.insert(Time::default());
        let paused = |res: &Resources| res.get::<Time>().unwrap().is_paused();
        hold_game_pause(&mut res, true);
        assert!(paused(&res));
        apply_window_visibility(&mut res, false);
        apply_window_visibility(&mut res, true);
        assert!(paused(&res), "showing the window keeps the menu's pause");
        let time = res.get_mut::<Time>().unwrap();
        time.advance_by(std::time::Duration::from_secs(1));
        assert!(!time.consume_fixed_step(), "no fixed step while it is held");
        hold_game_pause(&mut res, false);
        assert!(!paused(&res));
        // A debugger pause outlives the menu's.
        hold_game_pause(&mut res, true);
        res.insert(DebugPause::new());
        let mut debug = res.remove::<DebugPause>().unwrap();
        debug.pause(res.get_mut::<Time>());
        res.insert(debug);
        hold_game_pause(&mut res, false);
        assert!(
            paused(&res),
            "released under a debugger pause, it waits for the debugger"
        );
    }
}
