//! Cross-platform native desktop shell (`Windows`, `macOS`, `Linux`) for **Patina Studio**
//! built on `winit 0.30`, `wgpu 30`, `egui 0.37`, `egui-winit 0.37` (`accesskit` enabled), and `egui-wgpu 0.37`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use egui_winit::accesskit_winit;
use engine_scene::SceneDocument;
use glam::IVec2;
use web_time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::window::{Window, WindowAttributes, WindowId};

use crate::observation::{FrameError, Moment};
use crate::state::{
    GridProjection, SimpleTab, StudioModal, StudioState, StudioTheme, StudioTool, UiMode,
};
use crate::ui::{StudioUiInteraction, draw_studio_ui};
use crate::viewport_gpu::{StudioAtlasData, ViewportRenderTarget, WgpuViewportRenderer};

mod clipboard;
pub(crate) mod gpu_timing;
mod play_pair;
mod stats;

/// Launch configuration for the `patina-studio` desktop application.
#[derive(Debug, Clone, Default)]
pub struct StudioLaunchOptions {
    /// Optional `*.scene.json` file to open on startup.
    pub initial_scene: Option<PathBuf>,
    /// Optional `*.ldtk` file to import on startup (`--import-ldtk <file.ldtk>`).
    pub initial_ldtk: Option<PathBuf>,
    /// Optional project root directory to bootstrap/open on startup (`--project <dir>`).
    pub initial_project: Option<PathBuf>,
    /// Show the Welcome / Start Screen modal on startup.
    pub show_start_screen: bool,
    /// Start in Simple 3-tab mode (default) or opt into Advanced Dock mode (`--advanced`).
    pub start_simple_mode: bool,
    /// Start in Advanced Dock mode (`--advanced`).
    pub start_advanced_mode: bool,
    /// Optional initial Simple-mode tab (`--tab tiles|place|inspector`).
    pub initial_tab: Option<SimpleTab>,
    /// Optional theme override (`--theme dark|light`).
    pub initial_theme: Option<StudioTheme>,
    /// Optional UI scale factor (`--ui-zoom 2.0` for 200% high-DPI capture).
    pub ui_zoom_factor: Option<f32>,
    /// Start viewport in 2:1 Diamond Isometric projection.
    pub start_isometric: bool,
    /// Pre-populate the E1 creator showcase edits.
    pub apply_demo_e1: bool,
    /// Open the gated 3v3 `Trial Courtyard` creator template (`--trial-template`).
    pub start_trial_template: bool,
    /// Open the `Trial Courtyard` creator template directly into `StewardTrial` Cards view (`--trial-cards`).
    pub start_trial_cards_demo: bool,
    /// Open the `Approach Road` creator template (`--approach-template`).
    pub start_approach_template: bool,
    /// Open the `Approach Road` creator template directly into `ApproachAnchor` Cards view (`--approach-cards`).
    pub start_approach_cards_demo: bool,
    /// Open the `Supply Waystation` creator template (`--supply-template`).
    pub start_supply_template: bool,
    /// Open the `Supply Waystation` creator template directly into `SupplyCounter` Cards view (`--supply-cards`).
    pub start_supply_cards_demo: bool,
    /// Open the `Roster Gate` creator template (`--roster-template`).
    pub start_roster_template: bool,
    /// Open the `Roster Gate` creator template directly into `RosterGate` Cards view (`--roster-cards`).
    pub start_roster_cards_demo: bool,
    /// Open the `Reconnect Digest` creator template (`--digest-template`).
    pub start_digest_template: bool,
    /// Open the `Reconnect Digest` creator template directly into `ReconnectDigest` Cards view (`--digest-cards`).
    pub start_digest_cards_demo: bool,
    /// Render the standalone `640x360` `1x` / HD `While You Were Away` banner-fit preview (`--digest-banner`).
    pub start_digest_banner_demo: bool,
    /// Open the in-builder `Errand / Notice Board` recipe scene (`--errand-template`).
    pub start_errand_template: bool,
    /// Open the in-builder `Errand / Notice Board` recipe directly into Cards + `F1` view (`--errand-cards`).
    pub start_errand_cards_demo: bool,
    /// Open the in-builder `Practice Trial / Tactical Challenge` recipe scene (`--practice-trial-template`).
    pub start_practice_trial_template: bool,
    /// Open the in-builder `Practice Trial / Tactical Challenge` recipe directly into Cards + `F1` view (`--practice-trial-cards`).
    pub start_practice_trial_cards_demo: bool,
    /// Open the Patina Script Cards showcase (`--script-cards`).
    pub start_script_cards_demo: bool,
    /// Open the Patina Script Text showcase (`--script-text`).
    pub start_script_text_demo: bool,
    /// Open the Patina Script Broken-Play diagnostic + QuickFix showcase (`--script-broken-play`).
    pub start_script_broken_play_demo: bool,
    /// Open the Studio `Files` + persistent tabs showcase (`--files-demo`).
    pub start_files_demo: bool,
    /// Open the Studio `Files` + side-by-side `Map + Script` showcase (`--files-split-demo`).
    pub start_files_split_demo: bool,
    /// Run live keyboard navigation + paint + place sequence across early frames (`--keyboard-accept`).
    pub run_keyboard_acceptance: bool,
    /// Run live cold-start `Files` tree keyboard navigation + `.pscript` edit + Map tab switch + save & reopen (`--files-keyboard-accept`).
    pub run_files_keyboard_acceptance: bool,
    /// Launch directly into Play-In-Editor (`--play`) after loading the requested scene/project.
    pub start_in_play_mode: bool,
    /// Optional PNG path to capture the rendered native desktop window frame into.
    pub screenshot_path: Option<PathBuf>,
    /// Optional PNG path to capture a pure `640 × 360` game-frame image into: the game's `320 × 180`
    /// view at `2×` (`--screenshot-game-frame`).
    pub screenshot_game_frame_path: Option<PathBuf>,
    /// Exit cleanly right after writing `screenshot_path` (unless `keep_open` is set).
    pub keep_open_after_screenshot: bool,
    /// Render offscreen via `wgpu` + `egui_wgpu` without creating an X11/Wayland OS window (`--headless` / `PATINA_HEADLESS=1`).
    pub headless: bool,
    /// Optional logical window dimensions `(width, height)` (defaults to `1440×900`).
    pub window_logical_size: Option<(f64, f64)>,
    /// Share the opened map with agents on this computer once Studio starts (`--share`,
    /// ADR-0014): `patina-mcp --stdio` on the project then joins Studio's session.
    pub share_with_agents: bool,
}

/// What wakes Studio's window besides the platform: AccessKit, and agent requests for the
/// shared session Studio hosts.
enum StudioEvent {
    Access(accesskit_winit::Event),
    SharedSession,
}

impl From<accesskit_winit::Event> for StudioEvent {
    fn from(event: accesskit_winit::Event) -> Self {
        Self::Access(event)
    }
}

/// Starts sharing when `--share` asked for it. Sharing that cannot start is an error, as a
/// project that cannot open is.
fn share_on_launch(
    studio: &mut StudioState,
    options: &StudioLaunchOptions,
    wake: Arc<dyn Fn() + Send + Sync>,
) -> Result<(), String> {
    studio.set_session_wake(Arc::clone(&wake));
    if options.share_with_agents {
        studio.start_sharing(None, wake)?;
    }
    Ok(())
}

fn directory_holds_existing_project(proj_dir: &Path) -> bool {
    if proj_dir.as_os_str().is_empty() || !proj_dir.is_dir() {
        return false;
    }
    if std::fs::symlink_metadata(proj_dir.join(engine_scene::project::MANIFEST)).is_ok() {
        return true;
    }
    if engine_upgrade::fs::project_read_if_present(proj_dir).is_err() {
        return true;
    }
    if crate::state::discover_any_project_scene(proj_dir).is_some() {
        return true;
    }
    engine_sprite::upgrade::offers_upgrade(proj_dir)
}

fn find_enclosing_project_root(resolved_scene: &Path) -> Option<PathBuf> {
    let max_ancestors = usize::try_from(crate::MAX_PROJECT_SCAN_DEPTH)
        .unwrap_or(32)
        .saturating_add(2);
    for dir in resolved_scene.ancestors().skip(1).take(max_ancestors) {
        if dir.join(engine_upgrade::fs::UPGRADE_DIR).is_dir()
            || std::fs::symlink_metadata(dir.join(engine_scene::project::MANIFEST)).is_ok()
        {
            return Some(if dir.as_os_str().is_empty() {
                PathBuf::from(".")
            } else {
                dir.to_owned()
            });
        }
    }
    for dir in resolved_scene.ancestors().skip(1).take(max_ancestors) {
        if dir
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("scenes") || n.eq_ignore_ascii_case("maps"))
        {
            let parent = dir.parent().unwrap_or(dir);
            let root = if parent.as_os_str().is_empty() {
                PathBuf::from(".")
            } else {
                parent.to_owned()
            };
            if directory_holds_existing_project(&root) {
                return Some(root);
            }
        }
    }
    None
}

pub(crate) fn initial_studio(
    options: &StudioLaunchOptions,
    reduced_motion: Option<bool>,
) -> Result<StudioState, String> {
    let mut studio = StudioState::new_with_sample();
    // Demo paths belong in the examples list. Only real opens enter Recent.
    studio.recent_projects.clear();
    studio.play_reduced_motion = reduced_motion;
    // Interactive opens can report an error and keep the project map. Never
    // share that fallback when the person explicitly requested another map.
    let require_requested_map = options.share_with_agents
        || options.run_keyboard_acceptance
        || options.run_files_keyboard_acceptance
        || options.screenshot_path.is_some()
        || options.screenshot_game_frame_path.is_some()
        || options.start_in_play_mode
        || options.headless;
    let mut startup_open_failed = false;
    if let Some(ref proj_dir) = options.initial_project {
        let has_existing_project = directory_holds_existing_project(proj_dir);
        if has_existing_project {
            let res = studio.open_project_directory(proj_dir);
            if studio.upgrade_recovery_root.is_some() {
                return Ok(studio);
            }
            if let Err(e) = res {
                let newer = engine_scene::project::refuse_newer_project(proj_dir).is_err();
                if options.initial_scene.is_none() || newer {
                    return Err(format!(
                        "Failed to open requested project {}: {e}",
                        proj_dir.display()
                    ));
                }
            }
        } else if options.initial_scene.is_none() {
            let res = studio.bootstrap_and_open_sample_project(proj_dir);
            if studio.upgrade_recovery_root.is_some() {
                return Ok(studio);
            }
            res.map_err(|e| {
                format!(
                    "Failed to open requested project {}: {e}",
                    proj_dir.display()
                )
            })?;
        }
    }
    if let Some(ref path) = options.initial_scene {
        if let Some(ref proj_dir) = options.initial_project {
            let clean_proj = crate::state::clean_absolute_project_root(proj_dir).map_err(|e| {
                format!(
                    "Failed to open requested project {}: {e}",
                    proj_dir.display()
                )
            })?;
            let open_res = if studio.files.project_root.is_some() {
                match crate::state::resolve_scene_inside_project(&clean_proj, path, path, proj_dir)
                {
                    Ok(resolved) => studio.open_scene_from(&resolved),
                    Err(err) => {
                        studio.last_error_banner = Some(err.to_string());
                        Err(err)
                    }
                }
            } else {
                studio.open_project_directory_with_scene(proj_dir, Some(path))
            };
            if let Err(error) = open_res {
                if studio.upgrade_recovery_root.is_some() {
                    return Ok(studio);
                }
                if studio.last_error_banner.is_none() {
                    studio.last_error_banner = Some(error.to_string());
                }
                if require_requested_map || studio.files.project_root.is_none() {
                    return Err(format!(
                        "Failed to open requested scene {}: {error}",
                        path.display()
                    ));
                }
                startup_open_failed = true;
            }
        } else {
            let resolved = studio
                .resolve_user_scene_path(path)
                .unwrap_or_else(|_| path.clone());
            let enclosing = find_enclosing_project_root(&resolved);
            let open_res = if let Some(ref root) = enclosing {
                studio.open_project_directory_with_scene(root, Some(&resolved))
            } else {
                studio.open_scene_from(&resolved)
            };
            if let Err(error) = open_res {
                if studio.upgrade_recovery_root.is_some() {
                    return Ok(studio);
                }
                if studio.last_error_banner.is_none() {
                    studio.last_error_banner = Some(error.to_string());
                }
                let newer = enclosing
                    .as_deref()
                    .is_some_and(|root| engine_scene::project::refuse_newer_project(root).is_err());
                if require_requested_map || newer {
                    return Err(format!(
                        "Failed to open requested scene {}: {error}",
                        path.display()
                    ));
                }
                startup_open_failed = true;
            }
        }
    }
    if let Some(ref ldtk_path) = options.initial_ldtk
        && let Err(error) = studio.import_ldtk_from(ldtk_path, None)
    {
        if require_requested_map {
            return Err(format!(
                "Failed to import requested LDtk file {}: {error}",
                ldtk_path.display()
            ));
        }
        startup_open_failed = true;
    }
    if !options.show_start_screen && !startup_open_failed {
        if options.start_practice_trial_cards_demo {
            studio.apply_practice_trial_cards_showcase();
        } else if options.start_practice_trial_template {
            studio.open_practice_trial_scene();
        } else if options.start_errand_cards_demo {
            studio.apply_errand_recipe_cards_showcase();
        } else if options.start_errand_template {
            studio.open_errand_notice_board_scene();
        } else if options.start_digest_banner_demo {
            studio.apply_digest_banner_preview_showcase();
        } else if options.start_digest_cards_demo {
            studio.apply_digest_template_cards_showcase();
        } else if options.start_digest_template {
            studio.open_digest_template_scene();
        } else if options.start_roster_cards_demo {
            studio.apply_roster_template_cards_showcase();
        } else if options.start_roster_template {
            studio.open_roster_template_scene();
        } else if options.start_supply_cards_demo {
            studio.apply_supply_template_cards_showcase();
        } else if options.start_supply_template {
            studio.open_supply_template_scene();
        } else if options.start_approach_cards_demo {
            studio.apply_approach_template_cards_showcase();
        } else if options.start_approach_template {
            studio.open_approach_template_scene();
        } else if options.start_trial_cards_demo {
            studio.apply_trial_template_cards_showcase();
        } else if options.start_trial_template {
            studio.open_trial_template_scene();
        } else if options.apply_demo_e1 {
            studio.apply_e1_demo_showcase();
        }
        if options.start_script_cards_demo {
            studio.apply_script_showcase(crate::script_workspace::ScriptViewMode::Cards);
        } else if options.start_script_text_demo {
            studio.apply_script_showcase(crate::script_workspace::ScriptViewMode::Text);
        } else if options.start_script_broken_play_demo {
            studio.apply_script_broken_play_showcase();
        } else if options.start_files_demo {
            studio.apply_files_showcase(false);
        } else if options.start_files_split_demo {
            studio.apply_files_showcase(true);
        }
    }
    if options.start_advanced_mode {
        studio.ui_mode = UiMode::Advanced;
    } else if options.start_simple_mode {
        studio.ui_mode = UiMode::Simple;
    }
    if let Some(tab) = options.initial_tab {
        studio.simple_tab = tab;
        if tab == SimpleTab::Inspector {
            studio.active_tool = StudioTool::Select;
        }
    }
    if let Some(theme) = options.initial_theme {
        studio.theme = theme;
    }
    if options.start_isometric {
        studio
            .set_projection(GridProjection::Isometric2to1)
            .map_err(|e| format!("Failed to set isometric projection: {e}"))?;
    }
    if options.show_start_screen {
        studio.open_modal(StudioModal::StartScreen);
    } else {
        if !studio.has_open_workspace() {
            studio.entered_unrooted_workspace = true;
        }
        if options.start_in_play_mode {
            studio
                .start_play()
                .map_err(|e| format!("Failed to start Play-In-Editor: {e}"))?;
        }
        if !startup_open_failed && studio.upgrade_recovery_root.is_none() {
            studio.first_steps.note_opened();
        }
    }

    Ok(studio)
}

/// Runs the native **Patina Studio** desktop window event loop with native OS `AccessKit` tree support.
pub fn run_patina_studio(options: StudioLaunchOptions) -> Result<(), String> {
    let use_headless = options.headless
        || std::env::var("PATINA_HEADLESS")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    // Headless captures are independent of the machine running them.
    let reduced_motion = if use_headless {
        None
    } else {
        engine_platform::prefers_reduced_motion()
    };
    let mut studio = initial_studio(&options, reduced_motion)?;
    if studio.upgrade_recovery_root.is_some()
        && (use_headless
            || options.run_keyboard_acceptance
            || options.run_files_keyboard_acceptance
            || options.screenshot_path.is_some()
            || options.screenshot_game_frame_path.is_some()
            || options.share_with_agents)
    {
        return Err(studio.last_error_banner.clone().unwrap_or_else(|| {
            "Restore the interrupted upgrade in Studio or with project_upgrade before launching.".to_owned()
        }));
    }
    let keyboard_baseline = if options.run_keyboard_acceptance {
        let ground = studio
            .doc
            .layer("Ground")
            .ok_or("Keyboard acceptance needs a Ground layer")?;
        if KEYBOARD_PAINT_CELLS
            .iter()
            .any(|&cell| ground.get_tile(cell) == 3)
        {
            return Err("Keyboard acceptance needs three starting cells without dirt".into());
        }
        Some(studio.doc.clone())
    } else {
        None
    };

    let files_keyboard_case = if options.run_files_keyboard_acceptance {
        let owns_temp = options.initial_project.is_none();
        let proj_dir = options.initial_project.clone().unwrap_or_else(|| {
            std::env::temp_dir().join(format!("patina_files_kbd_accept_{}", std::process::id()))
        });
        if owns_temp {
            let _ = std::fs::remove_dir_all(&proj_dir);
            studio
                .bootstrap_and_open_sample_project(&proj_dir)
                .map_err(|e| format!("Failed to bootstrap sample project: {e}"))?;
        }
        studio.selected_tile_id = 3;
        studio
            .paint_tile_at(IVec2::new(-2, 1), None)
            .map_err(|e| format!("Initial map paint failed: {e}"))?;
        studio.cursor_tile = IVec2::new(-2, 1);
        Some(FilesKeyboardCase {
            project_dir: proj_dir,
            owns_temp,
        })
    } else {
        None
    };

    if use_headless {
        return run_headless_patina_studio(studio, keyboard_baseline, files_keyboard_case, options);
    }

    let event_loop = EventLoop::<StudioEvent>::with_user_event()
        .build()
        .map_err(|e| format!("EventLoop init failed: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let proxy = event_loop.create_proxy();
    let waker = std::sync::Mutex::new(proxy.clone());
    let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        if let Ok(proxy) = waker.lock() {
            // A closed event loop has no window left to wake.
            let _ = proxy.send_event(StudioEvent::SharedSession);
        }
    });
    share_on_launch(&mut studio, &options, wake)?;

    let mut app = PatinaStudioDesktopApp {
        keyboard_baseline,
        files_keyboard_case,
        last_accesskit_tree: None,
        keyboard_input_step: 0,
        exit_error: None,
        studio,
        ui_state: StudioUiInteraction::new(),
        options,
        proxy,
        pair: play_pair::Windows::default(),
        gamepad: engine_input::DesktopGamepad::new(),
        gpu: None,
        last_frame_instant: Instant::now(),
        step_since_present: 0.0,
        rendered_frames: 0,
        screenshot_saved: false,
        repaint_at: None,
    };

    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("EventLoop run failed: {e}"))?;
    if let Some(error) = app.exit_error {
        return Err(error);
    }
    if app.keyboard_baseline.is_some() || app.files_keyboard_case.is_some() {
        return Err("Window closed before keyboard acceptance finished".to_owned());
    }
    Ok(())
}

struct FilesKeyboardCase {
    project_dir: PathBuf,
    owns_temp: bool,
}

struct DesktopGpuState {
    last_title: String,
    timing: gpu_timing::GpuTiming,
    measurements: stats::Recorder,
    /// Kept to recreate the surface when the platform reports it lost.
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface_config: wgpu::SurfaceConfiguration,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    clipboard: clipboard::TextClipboard,
    egui_renderer: egui_wgpu::Renderer,
    atlas_egui_tex: egui::TextureHandle,
    icon_egui_tex: egui::TextureHandle,
    viewport_target: ViewportRenderTarget,
    viewport_renderer: WgpuViewportRenderer,
    studio_renderer_3d: crate::renderer3d_gpu::StudioRenderer3d,
}

struct PatinaStudioDesktopApp {
    keyboard_baseline: Option<SceneDocument>,
    files_keyboard_case: Option<FilesKeyboardCase>,
    last_accesskit_tree: Option<egui::accesskit::TreeUpdate>,
    keyboard_input_step: u32,
    exit_error: Option<String>,
    studio: StudioState,
    ui_state: StudioUiInteraction,
    options: StudioLaunchOptions,
    proxy: EventLoopProxy<StudioEvent>,
    pair: play_pair::Windows,
    gamepad: Option<engine_input::DesktopGamepad>,
    gpu: Option<DesktopGpuState>,
    last_frame_instant: Instant,
    /// Update time steps since the last present, including redraws that ran the update
    /// but could not acquire a frame. Compared with the present interval in Stats.
    step_since_present: f32,
    rendered_frames: u32,
    screenshot_saved: bool,
    /// When egui asked to be repainted next (a blinking cursor, a fading tooltip), if it did.
    repaint_at: Option<Instant>,
}

impl PatinaStudioDesktopApp {
    fn pump_agents(&mut self) -> Option<engine_mcp::embed::PumpReport> {
        let Some(gpu) = &mut self.gpu else {
            return self.studio.pump_shared_session();
        };
        let active_glb = self
            .ui_state
            .renderer3d_glb_target
            .as_ref()
            .map(|(p, r)| (p.as_str(), *r));
        self.studio.pump_shared_session_with_renderers(
            &mut gpu.viewport_renderer,
            &mut gpu.studio_renderer_3d,
            active_glb,
            &gpu.device,
            &gpu.queue,
        )
    }
}

impl ApplicationHandler<StudioEvent> for PatinaStudioDesktopApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }

        let (win_w, win_h) = self.options.window_logical_size.unwrap_or((1440.0, 900.0));
        // `accesskit_winit::Adapter` requires creating the window invisible first, attaching AccessKit, then showing it!
        let attrs = WindowAttributes::default()
            .with_title(self.studio.window_title())
            .with_decorations(false)
            .with_inner_size(LogicalSize::new(win_w, win_h))
            .with_min_inner_size(LogicalSize::new(800.0, 540.0))
            .with_visible(false);

        // A missing window or GPU ends Studio with an error message, never a panic.
        let attrs = crate::studio_icon::apply(attrs);
        let window = match event_loop.create_window(attrs) {
            Ok(window) => Arc::new(window),
            Err(e) => {
                self.exit_error = Some(format!("Could not create Patina Studio's window: {e}"));
                event_loop.exit();
                return;
            }
        };

        let gpu = match pollster::block_on(init_desktop_gpu(
            event_loop,
            Arc::clone(&window),
            self.proxy.clone(),
            self.options.ui_zoom_factor,
        )) {
            Ok(gpu) => gpu,
            Err(e) => {
                self.exit_error = Some(e);
                event_loop.exit();
                return;
            }
        };
        log_studio_backend(&gpu.adapter, &mut self.studio);
        self.studio.renderer_3d_runtime_status = Some(gpu.studio_renderer_3d.inactive_status());
        window.set_visible(true);
        self.last_frame_instant = Instant::now();
        window.request_redraw();
        self.gpu = Some(gpu);
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: StudioEvent) {
        let event = match event {
            StudioEvent::Access(event) => event,
            StudioEvent::SharedSession => {
                // Agent requests: answered here, on the UI thread, a bounded batch at a time. A
                // batch that left requests waiting is continued from `about_to_wait`, after the
                // frame and the person's input: woken from here, the platform would deliver it
                // in this same batch of events, and a steady stream of requests would starve both.
                if let Some(report) = self.pump_agents()
                    && (report.answered > 0 || report.closed)
                    && let Some(gpu) = self.gpu.as_ref()
                {
                    gpu.window.request_redraw();
                }
                return;
            }
        };
        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };
        if event.window_id != gpu.window.id() {
            self.pair.access(event);
            return;
        }
        match event.window_event {
            accesskit_winit::WindowEvent::InitialTreeRequested => {
                gpu.egui_ctx.enable_accesskit();
                gpu.window.request_redraw();
            }
            accesskit_winit::WindowEvent::ActionRequested(req) => {
                gpu.egui_state.on_accesskit_action_request(req);
                gpu.window.request_redraw();
            }
            accesskit_winit::WindowEvent::AccessibilityDeactivated => {
                gpu.egui_ctx.disable_accesskit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };

        if window_id != gpu.window.id() {
            self.pair.event(window_id, event, &mut self.studio, gpu);
            return;
        }
        if matches!(event, WindowEvent::Focused(true)) {
            self.pair.blur(&mut self.studio);
        }
        let _ = gpu.egui_state.on_window_event(&gpu.window, &event);

        match event {
            WindowEvent::CloseRequested => {
                // Only the next UI pass can see edits already queued by winit.
                // A minimized window can suppress that pass and hide the prompt.
                self.ui_state.close_requested = true;
                let size = gpu.window.inner_size();
                if size.width == 0
                    || size.height == 0
                    || (!cfg!(target_os = "macos") && gpu.window.is_minimized() == Some(true))
                {
                    gpu.window.set_minimized(false);
                }
                gpu.window.request_redraw();
            }
            WindowEvent::Occluded(true) => gpu.measurements.suspend(),
            WindowEvent::Resized(new_size) => {
                let max = gpu.device.limits().max_texture_dimension_2d;
                if let Some((width, height)) = surface_extent(new_size, max) {
                    gpu.surface_config.width = width;
                    gpu.surface_config.height = height;
                    gpu.surface.configure(&gpu.device, &gpu.surface_config);
                    gpu.window.request_redraw();
                } else {
                    gpu.measurements.suspend();
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame_instant)
                    .as_secs_f32()
                    .clamp(0.0005, 0.1);
                self.last_frame_instant = now;

                let title = self.studio.window_title();
                if title != gpu.last_title {
                    gpu.window.set_title(&title);
                    gpu.last_title = title;
                }

                let phys_size = gpu.window.inner_size();
                if phys_size.width == 0 || phys_size.height == 0 {
                    gpu.measurements.suspend();
                    return;
                }

                // 1. Run egui UI pass to update layout, input, AccessKit tree, and viewport rect!
                let mut raw_input = gpu.egui_state.take_egui_input(&gpu.window);
                let info = raw_input
                    .viewports
                    .entry(egui::ViewportId::ROOT)
                    .or_default();
                // winit can deadlock querying zoom state on a running macOS window.
                if !cfg!(target_os = "macos") || self.rendered_frames == 0 {
                    info.maximized = Some(gpu.window.is_maximized());
                    info.minimized = gpu.window.is_minimized();
                } else {
                    info.maximized.get_or_insert(self.ui_state.window.maximized);
                    info.minimized = info.minimized.or(self.ui_state.window.minimized);
                }
                self.ui_state.window = crate::ui::WindowStatus {
                    maximized: info.maximized.unwrap_or_default(),
                    minimized: info.minimized,
                    focused: raw_input.focused,
                };
                if self.studio.workspace.pending_window.is_none() {
                    use engine_scene::viewport::studio::Window as WindowMode;
                    self.studio.workspace.window = if info.minimized == Some(true) {
                        WindowMode::Minimized
                    } else if info.maximized == Some(true) {
                        WindowMode::Maximized
                    } else {
                        WindowMode::Normal
                    };
                }
                if self.keyboard_baseline.is_some() {
                    inject_keyboard_acceptance_frame(
                        self.keyboard_input_step,
                        &mut raw_input,
                        &mut self.studio,
                        &mut self.ui_state,
                    );
                    // egui consumes this input even when the surface must retry presentation.
                    self.keyboard_input_step = self.keyboard_input_step.saturating_add(1);
                } else if self.files_keyboard_case.is_some() {
                    inject_files_keyboard_acceptance_frame(
                        self.keyboard_input_step,
                        &mut raw_input,
                        self.last_accesskit_tree.as_ref(),
                    );
                    self.keyboard_input_step = self.keyboard_input_step.saturating_add(1);
                }

                self.ui_state.pad_movement =
                    self.gamepad.as_mut().map_or(glam::Vec2::ZERO, |pad| {
                        pad.movement_axis(raw_input.focused && self.studio.pie.is_some())
                    });
                self.ui_state.icon_tex_id = Some(gpu.icon_egui_tex.id());
                self.ui_state.renderer3d_tex_id = gpu.studio_renderer_3d.egui_texture_id();
                let vp_tex_id = gpu.viewport_target.egui_texture_id;
                let r3d_tex_id = gpu.studio_renderer_3d.egui_texture_id();
                let atlas_tex_id = gpu.atlas_egui_tex.id();
                let start_ui = Instant::now();
                let mut full_output = gpu.egui_ctx.run_ui(raw_input, |root_ui| {
                    draw_studio_ui(
                        root_ui,
                        &mut self.studio,
                        &mut self.ui_state,
                        vp_tex_id,
                        atlas_tex_id,
                        dt,
                    );
                });
                self.step_since_present += dt;
                if let Some(ref tree) = full_output.platform_output.accesskit_update {
                    self.last_accesskit_tree = Some(tree.clone());
                }
                // Let the OS own moving, resizing and restoring. All exits, including the
                // custom title button, use request_close_window and its draft checks.
                if let Some(output) = full_output.viewport_output.get_mut(&egui::ViewportId::ROOT) {
                    let info = gpu
                        .egui_state
                        .egui_input_mut()
                        .viewports
                        .entry(egui::ViewportId::ROOT)
                        .or_default();
                    egui_winit::process_viewport_commands(
                        &gpu.egui_ctx,
                        info,
                        output.commands.drain(..),
                        &gpu.window,
                        &mut Vec::new(),
                    );
                }
                // A delayed repaint egui asked for; `about_to_wait` sleeps until then.
                self.repaint_at = full_output
                    .viewport_output
                    .get(&egui::ViewportId::ROOT)
                    .and_then(|v| Instant::now().checked_add(v.repaint_delay));

                // Always drain `textures_delta.set` immediately so epaint's Drop assertion is satisfied on every exit path!
                for (id, deltas) in full_output.textures_delta.set.drain() {
                    for delta in &deltas {
                        gpu.egui_renderer
                            .update_texture(&gpu.device, &gpu.queue, id, delta);
                    }
                }

                if self.studio.should_exit_app {
                    full_output.textures_delta.clear();
                    event_loop.exit();
                    return;
                }

                let copied = gpu
                    .clipboard
                    .publish(&gpu.window, &full_output.platform_output.commands);
                gpu.egui_state
                    .handle_platform_output(&gpu.window, full_output.platform_output);
                self.ui_state
                    .finish_connection_copy(&gpu.egui_ctx, matches!(copied, Ok(true)));
                if let Err(error) = copied {
                    self.studio.last_error_banner = Some(format!(
                        "clipboard_unavailable: Could not copy text to the desktop clipboard ({error}). Check clipboard access and try again."
                    ));
                }

                let ppp = full_output.pixels_per_point.max(0.5);
                let paint_jobs = gpu.egui_ctx.tessellate(full_output.shapes, ppp);
                let ui_ms = start_ui.elapsed().as_secs_f64() * 1000.0;

                // 2. Ensure offscreen viewport texture matches the central panel's exact pixel size!
                let [vp_w, vp_h] = self.ui_state.viewport_pixel_size;
                // The digest can also display the texture without a map canvas.
                // Use the actual draw list to avoid rendering a hidden scene.
                let show_scene = paint_jobs.iter().any(|job| {
                    matches!(&job.primitive, egui::epaint::Primitive::Mesh(m) if m.texture_id == vp_tex_id)
                });
                if show_scene {
                    gpu.viewport_target.ensure_size(
                        &gpu.device,
                        &mut gpu.egui_renderer,
                        vp_w,
                        vp_h,
                    );
                }
                if sync_studio_renderer_3d_for_paint_jobs(
                    &mut self.studio,
                    &self.ui_state,
                    &gpu.egui_ctx,
                    Some(&mut gpu.egui_renderer),
                    &mut gpu.studio_renderer_3d,
                    r3d_tex_id,
                    &paint_jobs,
                ) {
                    self.repaint_at = Some(now);
                }

                // 3. Acquire swapchain frame!
                let acquire = Instant::now();
                let surface_frame = match gpu.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(f) => f,
                    wgpu::CurrentSurfaceTexture::Suboptimal(f) => {
                        gpu.surface.configure(&gpu.device, &gpu.surface_config);
                        f
                    }
                    skipped => {
                        // No frame this time. Release the textures egui freed, then recover
                        // the surface and ask for another frame, or the window would stay
                        // stale until the next input event.
                        for id in full_output.textures_delta.free.drain() {
                            gpu.egui_renderer.free_texture(&id);
                        }
                        match skipped {
                            wgpu::CurrentSurfaceTexture::Outdated => {
                                gpu.surface.configure(&gpu.device, &gpu.surface_config);
                                gpu.window.request_redraw();
                            }
                            wgpu::CurrentSurfaceTexture::Lost => {
                                match gpu.instance.create_surface(Arc::clone(&gpu.window)) {
                                    Ok(surface) => {
                                        gpu.surface = surface;
                                        gpu.surface.configure(&gpu.device, &gpu.surface_config);
                                        gpu.window.request_redraw();
                                    }
                                    Err(e) => log::warn!(
                                        "Patina Studio's window surface was lost and could not \
                                         be recreated: {e}. Resize or move the window to retry."
                                    ),
                                }
                            }
                            wgpu::CurrentSurfaceTexture::Timeout => gpu.window.request_redraw(),
                            wgpu::CurrentSurfaceTexture::Occluded => gpu.measurements.suspend(),
                            // Validation is already reported through the device error handler.
                            _ => {}
                        }
                        return;
                    }
                };

                let encode = Instant::now();
                let acquire_ms = (encode - acquire).as_secs_f64() * 1000.0;
                let surface_view = surface_frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());

                let mut encoder =
                    gpu.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("patina_studio_frame_encoder"),
                        });

                // 4. Render scene into offscreen ViewportRenderTarget BEFORE egui composites it!
                let completed_gpu = gpu.timing.poll(&gpu.device, &gpu.queue);
                let viewport = show_scene.then(|| {
                    gpu.viewport_renderer.render_profiled(
                        &gpu.device,
                        &gpu.queue,
                        &mut encoder,
                        &gpu.viewport_target,
                        &self.studio,
                        self.ui_state.hovered_world_pos,
                        gpu.timing.markers(),
                    )
                });

                // 5. Upload egui mesh buffers!
                let screen_desc = egui_wgpu::ScreenDescriptor {
                    size_in_pixels: [gpu.surface_config.width, gpu.surface_config.height],
                    pixels_per_point: ppp,
                };
                let user_cmd_bufs = gpu.egui_renderer.update_buffers(
                    &gpu.device,
                    &gpu.queue,
                    &mut encoder,
                    &paint_jobs,
                    &screen_desc,
                );

                // 6. Render egui desktop UI onto the window surface!
                paint_window(
                    &mut encoder,
                    &surface_view,
                    &gpu.egui_renderer,
                    &paint_jobs,
                    &screen_desc,
                    gpu.timing.ui_writes(),
                );
                gpu.timing.resolve(&mut encoder, viewport.as_ref());

                if self.rendered_frames >= KEYBOARD_CHECK_FRAME
                    && let Some(before) = self.keyboard_baseline.take()
                {
                    if let Err(error) = verify_keyboard_acceptance(&before, &self.studio) {
                        full_output.textures_delta.clear();
                        self.exit_error = Some(error);
                        event_loop.exit();
                        return;
                    }
                    if self.options.screenshot_path.is_none()
                        && !self.options.keep_open_after_screenshot
                    {
                        full_output.textures_delta.clear();
                        event_loop.exit();
                        return;
                    }
                }

                if self.rendered_frames >= FILES_KEYBOARD_CHECK_FRAME
                    && let Some(case) = self.files_keyboard_case.take()
                {
                    let res = verify_files_keyboard_acceptance(&case, &self.studio);
                    if case.owns_temp {
                        let _ = std::fs::remove_dir_all(&case.project_dir);
                    }
                    if let Err(error) = res {
                        full_output.textures_delta.clear();
                        self.exit_error = Some(error);
                        event_loop.exit();
                        return;
                    }
                    if self.options.screenshot_path.is_none()
                        && !self.options.keep_open_after_screenshot
                    {
                        full_output.textures_delta.clear();
                        event_loop.exit();
                        return;
                    }
                }

                // 7. Optional full-window PNG capture once layout, fit-to-map & optional keyboard sequence settle!
                let capture_frame = if self.options.run_files_keyboard_acceptance {
                    FILES_KEYBOARD_CHECK_FRAME
                } else if self.options.run_keyboard_acceptance {
                    KEYBOARD_CHECK_FRAME
                } else {
                    6
                };
                let should_capture_window = !self.screenshot_saved
                    && self.rendered_frames >= capture_frame
                    && self.options.screenshot_path.is_some();
                let should_capture_game_frame = !self.screenshot_saved
                    && self.rendered_frames >= capture_frame
                    && self.options.screenshot_game_frame_path.is_some();

                let mut capture_tex: Option<wgpu::Texture> = None;
                if should_capture_window {
                    let cap = gpu.device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("patina_studio_screenshot_target"),
                        size: wgpu::Extent3d {
                            width: gpu.surface_config.width,
                            height: gpu.surface_config.height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: gpu.surface_config.format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::COPY_SRC,
                        view_formats: &[],
                    });
                    let cap_view = cap.create_view(&wgpu::TextureViewDescriptor::default());
                    let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("patina_studio_egui_capture_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &cap_view,
                            resolve_target: None,
                            depth_slice: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: 0.075,
                                    g: 0.086,
                                    b: 0.090,
                                    a: 1.0,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    let mut static_pass = pass.forget_lifetime();
                    gpu.egui_renderer
                        .render(&mut static_pass, &paint_jobs, &screen_desc);
                    capture_tex = Some(cap);
                }

                let mut cmd_bufs = user_cmd_bufs;
                cmd_bufs.push(encoder.finish());
                gpu.queue.submit(cmd_bufs);
                let encode_submit_ms = encode.elapsed().as_secs_f64() * 1000.0;
                let frame_id = gpu.measurements.next_frame();
                gpu.timing.submitted(frame_id, viewport.as_ref());
                gpu.queue.present(surface_frame);
                let presented = Instant::now();
                gpu.measurements.record(
                    &mut self.studio,
                    &self.ui_state,
                    stats::Present {
                        time: presented,
                        frame_id,
                        window_px: [phys_size.width, phys_size.height],
                        cpu: engine_debug::studio_stats::Cpu {
                            frame_ms: Some((presented - now).as_secs_f64() * 1000.0),
                            ui_ms: Some(ui_ms),
                            acquire_ms: Some(acquire_ms),
                            encode_submit_ms: Some(encode_submit_ms),
                            update_dt_ms: Some(f64::from(self.step_since_present) * 1000.0),
                        },
                        step: std::time::Duration::try_from_secs_f32(self.step_since_present).ok(),
                        gpu: completed_gpu,
                        counts: viewport.and_then(|v| v.counts),
                    },
                );
                self.step_since_present = 0.0;
                finish_comment_capture(
                    &mut self.ui_state,
                    &mut self.studio,
                    &mut gpu.viewport_renderer,
                    &gpu.device,
                    &gpu.queue,
                );

                for id in full_output.textures_delta.free.drain() {
                    gpu.egui_renderer.free_texture(&id);
                }

                if should_capture_window || should_capture_game_frame {
                    if let (Some(cap), Some(out_path)) =
                        (capture_tex, self.options.screenshot_path.as_deref())
                    {
                        if let Err(err) = save_wgpu_texture_png(
                            &gpu.device,
                            &gpu.queue,
                            &cap,
                            gpu.surface_config.width,
                            gpu.surface_config.height,
                            gpu.surface_config.format,
                            out_path,
                        ) {
                            self.exit_error = Some(format!("Screenshot capture failed: {err}"));
                            event_loop.exit();
                            return;
                        }
                        log::info!(
                            "Saved Patina Studio window screenshot to {}",
                            out_path.display()
                        );
                    }
                    if let Some(gf_path) = self.options.screenshot_game_frame_path.as_deref() {
                        let write_res = save_game_frame(
                            &self.studio,
                            &mut gpu.viewport_renderer,
                            &mut gpu.studio_renderer_3d,
                            &gpu.device,
                            &gpu.queue,
                            gf_path,
                        );
                        if let Err(err) = write_res {
                            self.exit_error =
                                Some(format!("Game-frame screenshot capture failed: {err}"));
                            event_loop.exit();
                            return;
                        }
                        log::info!(
                            "Saved Patina Studio 640x360 game-frame parity PNG to {}",
                            gf_path.display()
                        );
                    }
                    self.screenshot_saved = true;
                    if !self.options.keep_open_after_screenshot {
                        event_loop.exit();
                        return;
                    }
                }

                self.rendered_frames = self.rendered_frames.saturating_add(1);
                if self.rendered_frames < 22 || self.studio.pie.is_some() {
                    gpu.window.request_redraw();
                }
            }
            _ => {
                gpu.window.request_redraw();
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        // A quiet shared session still needs a timed pump when the window is idle.
        if self
            .studio
            .next_lease_heartbeat()
            .is_some_and(|at| at <= Instant::now())
        {
            self.pump_agents();
            if let Some(gpu) = &self.gpu {
                gpu.window.request_redraw();
            }
        }
        // Agent requests the last batch left waiting are answered in the loop's next turn.
        if self.studio.shared_session_has_more() {
            let _ = self.proxy.send_event(StudioEvent::SharedSession);
        }
        let Some(gpu) = &mut self.gpu else {
            return;
        };
        // A minimized window may receive no redraws. Consume the same pending
        // request from either a title button or a hosted command before sleep.
        if let Some(mode) = self.studio.workspace.pending_window.take() {
            use engine_scene::viewport::studio::Window as WindowMode;
            let minimized = mode == WindowMode::Minimized;
            let maximized = mode == WindowMode::Maximized;
            let window = &gpu.window;
            window.set_minimized(minimized);
            if !minimized {
                window.set_maximized(maximized);
            }
            let info = gpu
                .egui_state
                .egui_input_mut()
                .viewports
                .entry(egui::ViewportId::ROOT)
                .or_default();
            info.minimized = Some(minimized);
            if !minimized {
                info.maximized = Some(maximized);
            }
            self.studio.workspace.window = mode;
            if minimized {
                gpu.measurements.suspend();
            } else {
                window.request_redraw();
            }
        }
        // Warm-up frames and Play mode draw continuously. Otherwise Studio sleeps until an
        // input event or the repaint egui asked for, instead of spinning a CPU core.
        let continuous = self.rendered_frames < 22 || self.studio.pie.is_some();
        let now = Instant::now();
        let pair_tick = self
            .pair
            .sync(event_loop, &self.proxy, &mut self.studio, gpu, now);
        let (autosave_due, next_autosave) = autosave_turn(&mut self.studio, now);
        let wake = self
            .repaint_at
            .into_iter()
            .chain(pair_tick)
            .chain(self.studio.next_lease_heartbeat())
            .chain(next_autosave)
            .min();
        let flow = studio_control_flow(continuous, now, wake);
        event_loop.set_control_flow(flow);
        if continuous || autosave_due || self.repaint_at.is_some_and(|at| at <= now) {
            self.repaint_at = None;
            gpu.window.request_redraw();
        }
    }
}

/// An autosave falls due on the wall clock, not on frames: this writes one that is due at
/// `now`, so it is written even while the window is hidden and draws nothing, and returns
/// whether it did (draw once to show its log line) and when the next falls due (wake then).
fn autosave_turn(studio: &mut StudioState, now: Instant) -> (bool, Option<Instant>) {
    let due = studio.next_autosave_at().is_some_and(|at| at <= now);
    if due {
        studio.tick_autosave_at(now);
    }
    (due, studio.next_autosave_at())
}

/// How the event loop waits after a turn: `Poll` while drawing continuously, until egui's next
/// requested repaint if it asked for one, otherwise until the next event.
fn studio_control_flow(continuous: bool, now: Instant, repaint_at: Option<Instant>) -> ControlFlow {
    match repaint_at {
        _ if continuous => ControlFlow::Poll,
        Some(at) if at > now => ControlFlow::WaitUntil(at),
        Some(_) => ControlFlow::Poll,
        None => ControlFlow::Wait,
    }
}

fn push_key(raw_input: &mut egui::RawInput, key: egui::Key) {
    push_key_mods(raw_input, key, egui::Modifiers::NONE);
}

fn push_key_mods(raw_input: &mut egui::RawInput, key: egui::Key, modifiers: egui::Modifiers) {
    raw_input
        .events
        .push(egui::Event::ModifiersChanged(modifiers));
    raw_input.events.push(egui::Event::Key {
        key,
        physical_key: Some(key),
        pressed: true,
        repeat: false,
        modifiers,
    });
    raw_input.events.push(egui::Event::Key {
        key,
        physical_key: Some(key),
        pressed: false,
        repeat: false,
        modifiers,
    });
}

const FILES_KEYBOARD_CHECK_FRAME: u32 = 20;

fn inject_files_keyboard_acceptance_frame(
    frame: u32,
    raw_input: &mut egui::RawInput,
    last_tree: Option<&egui::accesskit::TreeUpdate>,
) {
    use egui::{Key, Modifiers};
    let cmd = Modifiers {
        command: true,
        ctrl: true,
        ..Modifiers::NONE
    };
    let cmd_shift = Modifiers {
        command: true,
        ctrl: true,
        shift: true,
        ..Modifiers::NONE
    };

    // Note: `egui 0.37` `Memory::set_focus_lock_filter` requires `had_focus_last_frame(id)` (`memory/mod.rs:909`),
    // so leave 1 settle frame (`frame 2` & `frame 11`) right after `Ctrl+Shift+E` focuses the tree!
    match frame {
        1 | 10 => push_key_mods(raw_input, Key::E, cmd_shift),
        2 | 11 | 18 => raw_input
            .events
            .push(egui::Event::ModifiersChanged(Modifiers::NONE)),
        3 | 4 => push_key(raw_input, Key::ArrowDown),
        5 | 12 | 15 => push_key(raw_input, Key::Enter),
        7 => {
            if let Some(tree) = last_tree
                && let Some((node_id, _)) = tree
                    .nodes
                    .iter()
                    .find(|(_, n)| n.label() == Some("Dialogue line text"))
            {
                raw_input.events.push(egui::Event::AccessKitActionRequest(
                    egui::accesskit::ActionRequest {
                        action: egui::accesskit::Action::Focus,
                        target_tree: egui::accesskit::TreeId::ROOT,
                        target_node: *node_id,
                        data: None,
                    },
                ));
            }
        }
        8 => push_key_mods(raw_input, Key::A, cmd),
        9 => {
            raw_input
                .events
                .push(egui::Event::ModifiersChanged(Modifiers::NONE));
            raw_input.events.push(egui::Event::Paste(
                "Safe paths from Files keyboard gate!".into(),
            ));
        }
        13 | 14 => push_key(raw_input, Key::ArrowUp),
        17 => push_key_mods(raw_input, Key::S, Modifiers { alt: true, ..cmd }),
        _ => {}
    }
}

fn verify_files_keyboard_acceptance(
    case: &FilesKeyboardCase,
    studio: &StudioState,
) -> Result<(), String> {
    if studio.scripts.surface != crate::script_workspace::WorkspaceSurface::Map {
        return Err(format!(
            "Files keyboard acceptance failed: expected Map surface active, got {:?} (sel={:?}, tabs={:?}, rail={:?})",
            studio.scripts.surface,
            studio.files.selected_row_key,
            studio.files.open_tabs,
            studio.files.rail_mode
        ));
    }
    if studio.files.open_tabs.len() != 2 {
        let rows: Vec<String> = studio
            .build_project_tree_rows()
            .into_iter()
            .map(|r| r.key)
            .collect();
        return Err(format!(
            "Files keyboard acceptance failed: expected 2 deduplicated tabs (Map + guide.pscript), got {} (sel={:?}, tabs={:?}, rows={rows:?})",
            studio.files.open_tabs.len(),
            studio.files.selected_row_key,
            studio.files.open_tabs
        ));
    }
    if studio.cursor_tile != IVec2::new(-2, 1) || studio.undo.undo_len() != 1 {
        return Err(format!(
            "Files keyboard acceptance failed: Map cursor/undo not preserved (cursor={:?}, undo={})",
            studio.cursor_tile,
            studio.undo.undo_len()
        ));
    }
    if studio.has_any_unsaved_changes() {
        return Err(
            "Files keyboard acceptance failed: expected Save All to save all dirty files".into(),
        );
    }

    let mut reopened = StudioState::new_with_sample();
    reopened
        .open_project_directory(&case.project_dir)
        .map_err(|e| format!("Reopen project failed: {e}"))?;
    let reopened_src = reopened
        .scripts
        .drafts
        .documents
        .get("behaviors/guide.pscript")
        .map(|d| d.source.as_str())
        .unwrap_or("");
    if !reopened_src.contains("Safe paths from Files keyboard gate!") {
        return Err(format!(
            "Files keyboard acceptance failed: reopened guide.pscript missing persisted greeting:\n{reopened_src}"
        ));
    }
    let ground = reopened
        .doc
        .layer("Ground")
        .ok_or("Reopened scene missing Ground layer")?;
    if ground.get_tile(IVec2::new(-2, 1)) != 3 {
        return Err(
            "Files keyboard acceptance failed: reopened scene missing persisted tile edit".into(),
        );
    }
    Ok(())
}

const KEYBOARD_PAINT_START: IVec2 = IVec2::new(-3, 1);
const KEYBOARD_PAINT_CELLS: [IVec2; 3] =
    [KEYBOARD_PAINT_START, IVec2::new(-2, 1), IVec2::new(-2, 2)];
const KEYBOARD_PLACE_CELL: IVec2 = IVec2::new(-1, 2);
const KEYBOARD_CHECK_FRAME: u32 = 14;

/// Start at a known cell. Every subsequent movement and edit goes through Studio's input handler.
fn inject_keyboard_acceptance_frame(
    frame: u32,
    raw_input: &mut egui::RawInput,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
) {
    use egui::Key;
    if frame == 1 {
        ui_state.request_map_keyboard_focus = true;
        studio.cursor_tile = KEYBOARD_PAINT_START;
    }
    let key = match frame {
        2 | 11 => Key::B,
        3 | 5 | 7 | 10 => Key::Enter,
        4 | 8 => Key::ArrowRight,
        6 => Key::ArrowDown,
        9 => Key::W,
        12 => Key::ArrowLeft,
        _ => return,
    };
    push_key(raw_input, key);
}

fn verify_keyboard_acceptance(before: &SceneDocument, studio: &StudioState) -> Result<(), String> {
    let ground = studio
        .doc
        .layer("Ground")
        .ok_or("Missing edited Ground layer")?;
    if KEYBOARD_PAINT_CELLS
        .iter()
        .any(|&cell| ground.get_tile(cell) != 3)
    {
        return Err(
            "Keyboard acceptance failed: expected the dirt brush to change the three Ground cells"
                .into(),
        );
    }
    let entity = studio
        .selected_entity
        .and_then(|id| studio.doc.entity(id))
        .ok_or("Keyboard acceptance failed: no placed entity selected")?;
    if studio.doc.entities.len() != before.entities.len() + 1
        || before.entities.contains_key(&entity.id)
        || entity.prefab.as_deref() != Some("npc.villager")
    {
        return Err("Keyboard acceptance failed: expected one new selected Town Villager".into());
    }
    let components = entity
        .resolve_components(&studio.registry, &studio.prefabs)
        .map_err(|err| err.to_string())?;
    let cell = studio
        .world_to_tile(crate::state::extract_xy(&components))
        .ok_or("Keyboard acceptance failed: the villager is beyond the map's cells")?;
    if cell != KEYBOARD_PLACE_CELL
        || studio.cursor_tile != IVec2::new(-2, 2)
        || studio.active_tool != StudioTool::Brush
        || !studio.undo.is_dirty()
    {
        return Err(format!(
            "Keyboard acceptance failed: villager at {cell:?}, brush at {:?}",
            studio.cursor_tile
        ));
    }
    Ok(())
}

// Separate instances keep a discrete GL adapter from outranking a usable primary one.
// A surface belongs to its instance, so retry the whole window setup before creating UI.
async fn with_gl_fallback<T>(
    target: &str,
    mut open: impl AsyncFnMut(wgpu::Backends) -> Result<T, String>,
) -> Result<T, String> {
    let primary = match open(wgpu::Backends::PRIMARY).await {
        Ok(gpu) => return Ok(gpu),
        Err(reason) => reason,
    };
    log::info!("Patina Studio primary GPU unavailable ({primary}), trying GL");
    open(wgpu::Backends::GL).await.map_err(|gl| {
        format!(
            "{target}. Patina Studio needs a usable Vulkan, Metal, Direct3D 12 or OpenGL \
             adapter and device. PRIMARY: {primary}. GL: {gl}."
        )
    })
}

async fn studio_instance(backends: wgpu::Backends, window: Option<&Arc<Window>>) -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    };
    // EGL must use the window's display for presentation. Headless GL uses no display.
    if backends == wgpu::Backends::GL
        && let Some(window) = window
    {
        desc = desc.with_display_handle(Box::new(Arc::clone(window)));
    }
    wgpu::util::new_instance_with_webgpu_detection(desc).await
}

// An adapter can be enumerated but unable to open the device Studio requires.
// Check first: wgpu permits request_device to panic on unsupported limits.
fn studio_limits(backend: wgpu::Backend, available: &wgpu::Limits) -> Result<wgpu::Limits, String> {
    // The viewport and egui use render passes, with no compute or storage bindings.
    let required = match backend {
        wgpu::Backend::Gl => {
            wgpu::Limits::downlevel_webgl2_defaults().using_resolution(available.clone())
        }
        _ => wgpu::Limits::default(),
    };
    let mut refusal = None;
    required.check_limits_with_fail_fn(available, true, |name, want, got| {
        refusal = Some(format!(
            "device limit {name} requires {want}, adapter offers {got}"
        ));
    });
    match refusal {
        Some(reason) => Err(reason),
        None => Ok(required),
    }
}

async fn studio_device(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), String> {
    let options = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: surface,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    };
    let adapter = match instance.request_adapter(&options).await {
        Ok(adapter) => adapter,
        Err(error) if surface.is_none() => instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                force_fallback_adapter: true,
                ..options
            })
            .await
            .map_err(|fallback| format!("adapter: {error}, software adapter: {fallback}"))?,
        Err(error) => return Err(format!("window adapter: {error}")),
    };
    let info = adapter.get_info();
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some(if surface.is_some() {
                "patina_studio_device"
            } else {
                "patina_studio_headless_device"
            }),
            required_features: if surface.is_some() && info.backend != wgpu::Backend::Gl {
                adapter.features() & wgpu::Features::TIMESTAMP_QUERY
            } else {
                wgpu::Features::empty()
            },
            required_limits: studio_limits(info.backend, &adapter.limits())?,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        })
        .await
        .map_err(|e| format!("{:?} device: {e}", info.backend))?;
    Ok((adapter, device, queue))
}

/// Logs the backend Studio chose and records it for agents (`session_info.host_gpu`).
fn log_studio_backend(adapter: &wgpu::Adapter, studio: &mut StudioState) {
    let info = adapter.get_info();
    log::info!(
        "Patina Studio GPU backend: {:?} ({})",
        info.backend,
        info.name
    );
    studio.set_host_gpu(info.backend.to_str(), &info.name);
}

async fn init_desktop_gpu(
    event_loop: &ActiveEventLoop,
    window: Arc<Window>,
    proxy: EventLoopProxy<StudioEvent>,
    ui_zoom_factor: Option<f32>,
) -> Result<DesktopGpuState, String> {
    let (instance, surface, adapter, device, queue, surface_config) =
        with_gl_fallback("No GPU can draw Patina Studio's window", async |backends| {
            let instance = studio_instance(backends, Some(&window)).await;
            let surface = instance
                .create_surface(Arc::clone(&window))
                .map_err(|e| format!("window surface: {e}"))?;
            let (adapter, device, queue) = studio_device(&instance, Some(&surface)).await?;
            let config = configure_window(&window, &surface, &adapter, &device)?;
            Ok((instance, surface, adapter, device, queue, config))
        })
        .await?;
    let (egui_ctx, egui_state, mut egui_renderer) = window_ui(
        event_loop,
        &window,
        proxy,
        &device,
        surface_config.format,
        ui_zoom_factor,
    );

    let atlas = StudioAtlasData::build();
    let atlas_egui_tex = egui_ctx.load_texture(
        "patina_studio_pixel_atlas",
        atlas.to_egui_color_image(),
        egui::TextureOptions::NEAREST,
    );
    let icon_egui_tex = egui_ctx.load_texture(
        "patina_studio_icon_atlas",
        crate::theme::load_icon_atlas_image(),
        egui::TextureOptions::LINEAR,
    );

    let viewport_target = ViewportRenderTarget::new(&device, &mut egui_renderer, 960, 560);
    let viewport_renderer = WgpuViewportRenderer::new(&device, &queue, &atlas);
    let studio_renderer_3d = crate::renderer3d_gpu::StudioRenderer3d::new(
        instance.clone(),
        adapter.clone(),
        device.clone(),
        queue.clone(),
        Some(&mut egui_renderer),
        960,
        560,
    );

    let timing = gpu_timing::GpuTiming::new(&device);
    Ok(DesktopGpuState {
        last_title: String::new(),
        timing,
        measurements: stats::Recorder::new(&adapter),
        instance,
        adapter,
        window,
        surface,
        device,
        queue,
        surface_config,
        egui_ctx,
        egui_state,
        clipboard: clipboard::TextClipboard::default(),
        egui_renderer,
        atlas_egui_tex,
        icon_egui_tex,
        viewport_target,
        viewport_renderer,
        studio_renderer_3d,
    })
}

fn configure_window(
    window: &Window,
    surface: &wgpu::Surface<'_>,
    adapter: &wgpu::Adapter,
    device: &wgpu::Device,
) -> Result<wgpu::SurfaceConfiguration, String> {
    let max = device.limits().max_texture_dimension_2d;
    let (width, height) = surface_extent(window.inner_size(), max).unwrap_or((1, 1));
    let mut surface_config = surface
        .get_default_config(adapter, width, height)
        .ok_or("Patina Studio's window surface is not supported by this GPU adapter.")?;

    // egui_wgpu prefers a gamma-space framebuffer (Rgba8Unorm or Bgra8Unorm) for crisp UI colors!
    let caps = surface.get_capabilities(adapter);
    if let Some(gamma_fmt) = caps.formats.iter().copied().find(|f| {
        matches!(
            f,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm
        )
    }) {
        surface_config.format = gamma_fmt;
    }
    surface_config.present_mode = wgpu::PresentMode::AutoVsync;
    // Surface configuration reports errors to the device, not through its return value.
    // A failed first configuration must still allow the other backend to try.
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    surface.configure(device, &surface_config);
    for scope in [memory, internal, validation] {
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(format!("window surface configuration: {error}"));
        }
    }
    Ok(surface_config)
}

fn window_ui(
    event_loop: &ActiveEventLoop,
    window: &Arc<Window>,
    proxy: EventLoopProxy<StudioEvent>,
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    ui_zoom_factor: Option<f32>,
) -> (egui::Context, egui_winit::State, egui_wgpu::Renderer) {
    let egui_ctx = egui::Context::default();
    egui_ctx.enable_accesskit();
    crate::theme::install_studio_fonts(&egui_ctx);
    {
        let repaint_win = Arc::clone(window);
        // Immediate repaints wake the loop now; delayed ones are honoured through
        // `repaint_delay` and `about_to_wait`, so a blinking cursor does not redraw every frame.
        egui_ctx.set_request_repaint_callback(move |info| {
            if info.delay.is_zero() {
                repaint_win.request_redraw();
            }
        });
    }
    if let Some(z) = ui_zoom_factor {
        egui_ctx.set_zoom_factor(z.clamp(0.75, 3.0));
    }

    let mut egui_state = egui_winit::State::new(
        egui_ctx.clone(),
        egui::ViewportId::ROOT,
        event_loop,
        Some(window.scale_factor() as f32),
        window.theme(),
        Some(device.limits().max_texture_dimension_2d as usize),
    );
    egui_state.init_accesskit(event_loop, window, proxy);

    let egui_renderer =
        egui_wgpu::Renderer::new(device, format, egui_wgpu::RendererOptions::default());
    (egui_ctx, egui_state, egui_renderer)
}

fn paint_window(
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    renderer: &egui_wgpu::Renderer,
    jobs: &[egui::epaint::ClippedPrimitive],
    screen: &egui_wgpu::ScreenDescriptor,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
) {
    let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("patina_studio_egui_window_pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color {
                    r: 0.075,
                    g: 0.086,
                    b: 0.090,
                    a: 1.0,
                }),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    renderer.render(&mut pass.forget_lifetime(), jobs, screen);
}

/// The surface size for a window of `size` on a device whose textures are at most `max` pixels
/// wide: the window's size, clamped to `max`, or `None` while the window has no area.
fn surface_extent(size: winit::dpi::PhysicalSize<u32>, max: u32) -> Option<(u32, u32)> {
    if size.width == 0 || size.height == 0 {
        return None;
    }
    let (width, height) = (size.width.min(max), size.height.min(max));
    if (width, height) != (size.width, size.height) {
        log::warn!(
            "Window {}x{} exceeds this GPU's {max}px texture limit; drawing at {width}x{height}.",
            size.width,
            size.height
        );
    }
    Some((width, height))
}

/// A headless capture's side in pixels: `logical * zoom`, at least `min`. Refuses sizes that
/// are not finite, not positive, or beyond `u32`.
fn headless_extent(logical: f64, zoom: f32, min: u32) -> Result<u32, String> {
    let px = (logical * f64::from(zoom)).round();
    if !px.is_finite() || px <= 0.0 || px > f64::from(u32::MAX) {
        return Err(format!(
            "Headless window size {logical} at zoom {zoom} is not a usable pixel size."
        ));
    }
    // In 1..=u32::MAX and whole, checked above, so the conversion is exact.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "bounded to 1..=u32::MAX and rounded above"
    )]
    let px = px as u32;
    Ok(px.max(min))
}

impl StudioState {
    /// [`Self::pump_shared_session`] with the host's live 2D GPU renderer only.
    /// Desktop and headless Studio use [`Self::pump_shared_session_with_renderers`] so both 2D
    /// `game_frame` and M7 3D `viewport` `capture_3d` execute on Studio's live GPU.
    pub fn pump_shared_session_with_renderer(
        &mut self,
        renderer: &mut WgpuViewportRenderer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<engine_mcp::embed::PumpReport> {
        let mut frame = |studio: &StudioState| {
            read_game_frame(Moment::live(studio), renderer, None, device, queue)
                .map_err(|err| err.to_string())
        };
        self.pump_with_host(Some(&mut frame))
    }

    /// [`Self::pump_shared_session`] with both Studio's 2D `WgpuViewportRenderer` (`game_frame`)
    /// and embedded M7 `StudioRenderer3d` (`game_frame` 3D + `viewport {"capture_3d": ...}`).
    pub fn pump_shared_session_with_renderers(
        &mut self,
        renderer: &mut WgpuViewportRenderer,
        renderer_3d: &mut crate::renderer3d_gpu::StudioRenderer3d,
        active_glb_target: Option<(&str, crate::CameraRig3d)>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<engine_mcp::embed::PumpReport> {
        struct StudioGpuRenderHost<'a> {
            renderer: &'a mut WgpuViewportRenderer,
            renderer_3d: &'a mut crate::renderer3d_gpu::StudioRenderer3d,
            active_glb_target: Option<(&'a str, crate::CameraRig3d)>,
            device: &'a wgpu::Device,
            queue: &'a wgpu::Queue,
        }

        impl crate::live_session::SharedRenderHost for StudioGpuRenderHost<'_> {
            fn render_game_frame(
                &mut self,
                moment: Moment<'_>,
            ) -> Result<engine_debug::RgbaImage, FrameError> {
                read_game_frame(
                    moment,
                    self.renderer,
                    Some(self.renderer_3d),
                    self.device,
                    self.queue,
                )
            }

            fn supports_3d_game_frame(&self) -> bool {
                true
            }

            fn supports_capture_3d(&self) -> bool {
                true
            }

            fn render_capture_3d(
                &mut self,
                studio: &StudioState,
                is_active_tab: bool,
                call: engine_mcp::embed::Capture3dCall<'_>,
            ) -> Result<
                (
                    engine_mcp::renderer3d::Capture3dRaw,
                    engine_scene::viewport::Camera3dState,
                ),
                serde_json::Value,
            > {
                capture_studio_3d_for_mcp(
                    studio,
                    self.renderer_3d,
                    is_active_tab,
                    self.active_glb_target,
                    call,
                )
            }
        }

        let mut host = StudioGpuRenderHost {
            renderer,
            renderer_3d,
            active_glb_target,
            device,
            queue,
        };
        self.pump_with_host(Some(&mut host))
    }
}

/// Evaluates whether `paint_jobs` samples `r3d_tex_id` this frame, rendering Studio's 3D Viewport
/// Stage or `.glb` Inspector when visible or resetting `studio.renderer_3d_runtime_status` to
/// [`crate::renderer3d_gpu::StudioRenderer3d::inactive_status`] when leaving 3D view / starting
/// Play / closing the `.glb` tab. Requests an immediate repaint and returns `true` whenever the
/// published runtime status changed.
pub fn sync_studio_renderer_3d_for_paint_jobs(
    studio: &mut StudioState,
    ui_state: &StudioUiInteraction,
    egui_ctx: &egui::Context,
    egui_renderer: Option<&mut egui_wgpu::Renderer>,
    studio_renderer_3d: &mut crate::renderer3d_gpu::StudioRenderer3d,
    r3d_tex_id: Option<egui::TextureId>,
    paint_jobs: &[egui::ClippedPrimitive],
) -> bool {
    let show_3d = r3d_tex_id.is_some_and(|id| {
        paint_jobs.iter().any(
            |job| matches!(&job.primitive, egui::epaint::Primitive::Mesh(m) if m.texture_id == id),
        )
    });
    let next_status = if show_3d {
        let target_px = ui_state.renderer3d_pixel_size;
        let glb_ref = ui_state
            .renderer3d_glb_target
            .as_ref()
            .map(|(p, r)| (p.as_str(), *r));
        studio_renderer_3d.render_studio_3d(egui_renderer, studio, target_px, glb_ref)
    } else {
        studio_renderer_3d.inactive_status()
    };
    if !studio.playing_3d() {
        studio_renderer_3d.end_game();
    }
    let refused = studio_renderer_3d.game_refused();
    let refusal_changed = studio.game_frame_refused_3d.as_ref() != refused;
    if refusal_changed {
        studio.game_frame_refused_3d = refused.cloned();
        if let Some(refused) = refused {
            studio.log(
                crate::state::LogLevel::Error,
                format!("The 3D game cannot be drawn: {refused}"),
            );
        }
    }
    if refusal_changed || studio.renderer_3d_runtime_status.as_ref() != Some(&next_status) {
        studio.renderer_3d_runtime_status = Some(next_status);
        egui_ctx.request_repaint();
        true
    } else {
        false
    }
}

fn capture_studio_3d_for_mcp(
    studio: &StudioState,
    renderer_3d: &mut crate::renderer3d_gpu::StudioRenderer3d,
    is_active_tab: bool,
    active_glb_target: Option<(&str, crate::CameraRig3d)>,
    call: engine_mcp::embed::Capture3dCall<'_>,
) -> Result<
    (
        engine_mcp::renderer3d::Capture3dRaw,
        engine_scene::viewport::Camera3dState,
    ),
    serde_json::Value,
> {
    use engine_mcp::renderer3d::{
        apply_ephemeral_camera_3d_patch, frame_camera_for_glb, validate_project_glb_for_capture,
    };
    use engine_scene::viewport::Camera3dFrameTarget;
    use engine_scene::viewport::gizmo3d::frame_camera_3d_target;
    use serde_json::json;

    let project_root =
        studio.files.project_root.clone().unwrap_or_else(|| {
            crate::ScriptWorkspaceState::project_root_for_scene(&studio.scene_path)
        });

    if let Some(rel_path) = call.glb {
        let report = validate_project_glb_for_capture(&project_root, rel_path).map_err(|f| {
            json!({
                "code": f.code,
                "path": f.path,
                "mutated": false,
                "message": f.message,
                "expected": f.expected,
                "got": f.got,
                "hint": f.hint,
            })
        })?;
        let mut rig = if is_active_tab
            && let Some((open_path, open_rig)) = active_glb_target
            && open_path == rel_path
        {
            open_rig
        } else {
            let mut framed = crate::CameraRig3d::default();
            framed.apply_state(frame_camera_for_glb(&report));
            framed
        };
        if let Some(patch) = call.camera_patch {
            let frame_target = (patch.frame_selection == Some(true)).then(|| {
                report
                    .scene_bounds
                    .as_ref()
                    .map_or(Camera3dFrameTarget::DefaultPose, |b| {
                        Camera3dFrameTarget::Sphere {
                            center_m: [
                                f64::from(b.center_m[0]),
                                f64::from(b.center_m[1]),
                                f64::from(b.center_m[2]),
                            ],
                            radius_m: glam::DVec3::new(
                                f64::from(b.size_m[0]) * 0.5,
                                f64::from(b.size_m[1]) * 0.5,
                                f64::from(b.size_m[2]) * 0.5,
                            )
                            .length()
                            .max(0.4),
                        }
                    })
            });
            let next_cam = apply_ephemeral_camera_3d_patch(rig.state(), patch, frame_target)?;
            rig.apply_state(next_cam);
        }
        let cam_state = rig.state();
        let raw = renderer_3d
            .capture_studio_3d_png(studio, call.size, call.crop, Some((rel_path, rig)), None)
            .map_err(|f| {
                json!({
                    "code": f.code,
                    "path": f.path,
                    "mutated": false,
                    "message": f.message,
                    "expected": f.expected,
                    "got": f.got,
                    "hint": f.hint,
                })
            })?;
        Ok((raw, cam_state))
    } else {
        let mut rig = *studio.rig_3d();
        if let Some(patch) = call.camera_patch {
            let mut selected = Vec::new();
            if let Some(p) = studio.selected_entity {
                selected.push(p);
            }
            for &s in &studio.secondary_selection {
                if !selected.contains(&s) {
                    selected.push(s);
                }
            }
            let frame_target = (patch.frame_selection == Some(true)).then(|| {
                frame_camera_3d_target(&studio.doc, &studio.registry, &studio.prefabs, &selected)
            });
            let next_cam = apply_ephemeral_camera_3d_patch(rig.state(), patch, frame_target)?;
            rig.apply_state(next_cam);
        }
        let cam_state = rig.state();
        let raw = renderer_3d
            .capture_studio_3d_png(studio, call.size, call.crop, None, Some(rig))
            .map_err(|f| {
                json!({
                    "code": f.code,
                    "path": f.path,
                    "mutated": false,
                    "message": f.message,
                    "expected": f.expected,
                    "got": f.got,
                    "hint": f.hint,
                })
            })?;
        Ok((raw, cam_state))
    }
}

/// Shared with offscreen journeys. The renderer takes a read-only Studio
/// borrow and never advances input, simulation or the editor layout.
pub(crate) fn read_game_frame(
    moment: Moment<'_>,
    renderer: &mut WgpuViewportRenderer,
    renderer_3d: Option<&mut crate::renderer3d_gpu::StudioRenderer3d>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<engine_debug::RgbaImage, FrameError> {
    let [width, height] = engine_mcp::embed::GAME_FRAME_SIZE;
    let limit = device.limits().max_texture_dimension_2d;
    if width.max(height) > limit {
        return Err(FrameError::Host(format!(
            "Game frame {width}x{height} exceeds the GPU's {limit}px limit."
        )));
    }
    if let Some((game, shown)) = moment.game_3d() {
        let renderer = renderer_3d
            .ok_or_else(|| FrameError::Host("this host has no 3D renderer".to_owned()))?;
        return Ok(renderer.capture_game_frame_3d(game, shown, [width, height])?);
    }
    let studio = moment.studio;
    let texture = renderer.render_game_frame_to_texture(device, queue, studio, width, height);
    let pixels = read_wgpu_rgba(device, queue, &texture, width, height, texture.format())?;
    Ok(engine_debug::RgbaImage::from_raw(width, height, pixels)?)
}

/// `--screenshot-game-frame`: the frame `game_frame` reads, as a PNG file.
fn save_game_frame(
    studio: &StudioState,
    renderer: &mut WgpuViewportRenderer,
    renderer_3d: &mut crate::renderer3d_gpu::StudioRenderer3d,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    path: &std::path::Path,
) -> Result<(), String> {
    let frame = crate::observation::still(studio, &mut |moment| {
        read_game_frame(moment, renderer, Some(renderer_3d), device, queue)
    })
    .map_err(|refused| refused.to_string())?;
    let png = frame.encode_png()?;
    if let Some(folder) = path.parent()
        && !folder.as_os_str().is_empty()
    {
        std::fs::create_dir_all(folder).map_err(|e| e.to_string())?;
    }
    std::fs::write(path, png).map_err(|e| e.to_string())
}

fn finish_comment_capture(
    ui: &mut StudioUiInteraction,
    studio: &mut StudioState,
    renderer: &mut crate::viewport_gpu::WgpuViewportRenderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) {
    if !ui.comments.capture_requested() {
        return;
    }
    let result = read_game_frame(Moment::live(studio), renderer, None, device, queue)
        .map_err(|err| err.to_string())
        .and_then(|frame| {
            ui.comments
                .save(studio, &frame)
                .map(|_| ())
                .map_err(|e| e.banner())
        });
    if let Err(e) = result {
        studio.last_error_banner = Some(e);
    }
}

// GL can expose texture dimensions larger than a single readback buffer can hold.
// Check the padded copy size before asking wgpu to allocate it.
fn readback_layout(width: u32, height: u32, limit: u64) -> Result<(u32, u64), String> {
    let overflow = || format!("Capture {width}x{height} is too large for PNG readback.");
    let stride = u64::from(width)
        .checked_mul(4)
        .and_then(|row| row.checked_next_multiple_of(u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)))
        .ok_or_else(overflow)?;
    let size = stride.checked_mul(u64::from(height)).ok_or_else(overflow)?;
    if size > limit {
        return Err(format!(
            "Capture {width}x{height} needs {size} bytes for PNG readback, but the GPU's \
             max_buffer_size is {limit} bytes. Use a smaller capture size or zoom."
        ));
    }
    Ok((u32::try_from(stride).map_err(|_| overflow())?, size))
}

fn read_wgpu_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> Result<Vec<u8>, String> {
    let (padded_row, size) = readback_layout(width, height, device.limits().max_buffer_size)?;

    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("patina_studio_png_readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("patina_studio_png_copy_encoder"),
    });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(enc.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("Capture device poll failed: {e}"))?;
    rx.recv()
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;

    let mapped = slice.get_mapped_range().map_err(|e| e.to_string())?;
    let is_bgra = matches!(
        format,
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
    );
    let stride = usize::try_from(padded_row).map_err(|_| "Capture row exceeds address space")?;
    let row_bytes =
        usize::try_from(u64::from(width) * 4).map_err(|_| "Capture row exceeds address space")?;
    let rows = mapped.chunks_exact(stride);
    // Removing the padding can only reduce the mapped byte count.
    let mut rgba = Vec::with_capacity(rows.len() * row_bytes);
    for row in rows {
        for px in row[..row_bytes].as_chunks::<4>().0 {
            if is_bgra {
                rgba.extend_from_slice(&[px[2], px[1], px[0], 255]);
            } else {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
    }
    drop(mapped);
    readback.unmap();

    Ok(rgba)
}

fn save_wgpu_texture_png(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    path: &Path,
) -> Result<(), String> {
    let rgba = read_wgpu_rgba(device, queue, texture, width, height, format)?;
    write_rgba_png(path, width, height, &rgba)
}

/// Writes `rgba` to `path` as a PNG. The image is encoded whole first, then put in place of
/// any earlier file in one step, so a failed capture keeps the previous one and a full disk is
/// an error, not a torn file reported as written. A device or pipe at `path` (`/dev/stdout`,
/// a FIFO) is written into, as before, never replaced by a file.
fn write_rgba_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    let mut png_bytes = Vec::new();
    let mut png_encoder = png::Encoder::new(&mut png_bytes, width, height);
    png_encoder.set_color(png::ColorType::Rgba);
    png_encoder.set_depth(png::BitDepth::Eight);
    let mut writer = png_encoder.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(rgba).map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let cannot = |e: std::io::Error| format!("Cannot write `{}`: {e}", path.display());
    // Through links: `/dev/stdout` is a link to the stream it names.
    if std::fs::metadata(path).is_ok_and(|m| !m.is_file() && !m.is_dir()) {
        let mut stream = std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(cannot)?;
        return std::io::Write::write_all(&mut stream, &png_bytes)
            .and_then(|()| std::io::Write::flush(&mut stream))
            .map_err(cannot);
    }
    engine_scene::document::write_replacement(path, |file| {
        std::io::Write::write_all(file, &png_bytes)
    })
    .map_err(cannot)
}

/// Initializes Studio's offscreen `wgpu` `(instance, adapter, device, queue)` tuple honoring
/// `WGPU_BACKEND` when set and falling back cleanly from primary backends to GL otherwise.
pub fn offscreen_device_with_instance()
-> Result<(wgpu::Instance, wgpu::Adapter, wgpu::Device, wgpu::Queue), String> {
    // Honor an explicitly selected offscreen backend without silently
    // substituting another. Otherwise preserve Studio's primary → GL order.
    if std::env::var_os("WGPU_BACKEND").is_some() {
        let desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        return pollster::block_on(async {
            let instance = studio_instance(desc.backends, None).await;
            let (adapter, device, queue) = studio_device(&instance, None).await?;
            Ok((instance, adapter, device, queue))
        });
    }
    pollster::block_on(with_gl_fallback(
        "No headless wgpu adapter could draw Patina Studio",
        async |backends| {
            let instance = studio_instance(backends, None).await;
            let (adapter, device, queue) = studio_device(&instance, None).await?;
            Ok((instance, adapter, device, queue))
        },
    ))
}

fn run_headless_patina_studio(
    mut studio: StudioState,
    mut keyboard_baseline: Option<SceneDocument>,
    mut files_keyboard_case: Option<FilesKeyboardCase>,
    options: StudioLaunchOptions,
) -> Result<(), String> {
    let (log_w, log_h) = options.window_logical_size.unwrap_or((1440.0, 900.0));
    let zoom = options.ui_zoom_factor.unwrap_or(1.0).clamp(0.75, 3.0);
    let width = headless_extent(log_w, zoom, 320)?;
    let height = headless_extent(log_h, zoom, 240)?;

    let (instance, adapter, device, queue) = offscreen_device_with_instance()?;
    log_studio_backend(&adapter, &mut studio);
    let max = device.limits().max_texture_dimension_2d;
    if width > max || height > max {
        return Err(format!(
            "Headless capture {width}x{height} exceeds this GPU's {max}px texture limit; \
             use a smaller --size or zoom."
        ));
    }

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let egui_ctx = egui::Context::default();
    egui_ctx.enable_accesskit();
    crate::theme::install_studio_fonts(&egui_ctx);
    egui_ctx.set_pixels_per_point(zoom);

    let mut egui_renderer =
        egui_wgpu::Renderer::new(&device, format, egui_wgpu::RendererOptions::default());
    let atlas = StudioAtlasData::build();
    let atlas_egui_tex = egui_ctx.load_texture(
        "patina_studio_pixel_atlas",
        atlas.to_egui_color_image(),
        egui::TextureOptions::NEAREST,
    );
    let icon_egui_tex = egui_ctx.load_texture(
        "patina_studio_icon_atlas",
        crate::theme::load_icon_atlas_image(),
        egui::TextureOptions::LINEAR,
    );
    let mut viewport_target = ViewportRenderTarget::new(&device, &mut egui_renderer, 960, 560);
    let mut viewport_renderer = WgpuViewportRenderer::new(&device, &queue, &atlas);
    let mut studio_renderer_3d = crate::renderer3d_gpu::StudioRenderer3d::new(
        instance.clone(),
        adapter.clone(),
        device.clone(),
        queue.clone(),
        Some(&mut egui_renderer),
        960,
        560,
    );
    studio.renderer_3d_runtime_status = Some(studio_renderer_3d.inactive_status());

    let capture_frame = if options.run_files_keyboard_acceptance {
        FILES_KEYBOARD_CHECK_FRAME
    } else if options.run_keyboard_acceptance {
        KEYBOARD_CHECK_FRAME
    } else {
        6
    };

    let mut ui_state = StudioUiInteraction::new();
    let mut last_accesskit_tree: Option<egui::accesskit::TreeUpdate> = None;
    let mut keyboard_step = 0u32;
    // Headless frames are drawn back to back, so each one answers waiting agent requests.
    share_on_launch(&mut studio, &options, Arc::new(|| {}))?;

    for frame_idx in 0..=capture_frame {
        let active_glb = ui_state
            .renderer3d_glb_target
            .as_ref()
            .map(|(p, r)| (p.as_str(), *r));
        studio.pump_shared_session_with_renderers(
            &mut viewport_renderer,
            &mut studio_renderer_3d,
            active_glb,
            &device,
            &queue,
        );
        let mut raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(width as f32 / zoom, height as f32 / zoom),
            )),
            time: Some(f64::from(frame_idx) / 60.0),
            predicted_dt: 1.0 / 60.0,
            ..Default::default()
        };
        raw_input
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(zoom);

        // Exercise keyboard authoring with a stationary mouse over the map, as on desktop.
        if frame_idx == 0
            && (keyboard_baseline.is_some() || files_keyboard_case.is_some())
            && let Some(bounds) = raw_input.screen_rect
        {
            raw_input
                .events
                .push(egui::Event::PointerMoved(bounds.center()));
        }
        if keyboard_baseline.is_some() {
            inject_keyboard_acceptance_frame(
                keyboard_step,
                &mut raw_input,
                &mut studio,
                &mut ui_state,
            );
            keyboard_step = keyboard_step.saturating_add(1);
        } else if files_keyboard_case.is_some() {
            inject_files_keyboard_acceptance_frame(
                keyboard_step,
                &mut raw_input,
                last_accesskit_tree.as_ref(),
            );
            keyboard_step = keyboard_step.saturating_add(1);
        }

        ui_state.icon_tex_id = Some(icon_egui_tex.id());
        ui_state.renderer3d_tex_id = studio_renderer_3d.egui_texture_id();
        let vp_tex_id = viewport_target.egui_texture_id;
        let r3d_tex_id = studio_renderer_3d.egui_texture_id();
        let atlas_tex_id = atlas_egui_tex.id();
        let mut full_output = egui_ctx.run_ui(raw_input, |root_ui| {
            draw_studio_ui(
                root_ui,
                &mut studio,
                &mut ui_state,
                vp_tex_id,
                atlas_tex_id,
                1.0 / 60.0,
            );
        });
        if let Some(ref tree) = full_output.platform_output.accesskit_update {
            last_accesskit_tree = Some(tree.clone());
        }
        for (id, deltas) in full_output.textures_delta.set.drain() {
            for delta in &deltas {
                egui_renderer.update_texture(&device, &queue, id, delta);
            }
        }
        let ppp = full_output.pixels_per_point.max(0.5);
        let paint_jobs = egui_ctx.tessellate(full_output.shapes, ppp);
        let show_scene = paint_jobs.iter().any(|job| {
            matches!(&job.primitive, egui::epaint::Primitive::Mesh(m) if m.texture_id == vp_tex_id)
        });
        let [vp_w, vp_h] = ui_state.viewport_pixel_size;
        if show_scene {
            viewport_target.ensure_size(&device, &mut egui_renderer, vp_w, vp_h);
        }
        let _ = sync_studio_renderer_3d_for_paint_jobs(
            &mut studio,
            &ui_state,
            &egui_ctx,
            Some(&mut egui_renderer),
            &mut studio_renderer_3d,
            r3d_tex_id,
            &paint_jobs,
        );

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("patina_studio_headless_frame_encoder"),
        });
        if show_scene {
            viewport_renderer.render(
                &device,
                &queue,
                &mut encoder,
                &viewport_target,
                &studio,
                ui_state.hovered_world_pos,
            );
        }

        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point: ppp,
        };
        let user_cmd_bufs =
            egui_renderer.update_buffers(&device, &queue, &mut encoder, &paint_jobs, &screen_desc);

        if frame_idx >= KEYBOARD_CHECK_FRAME
            && let Some(before) = keyboard_baseline.take()
        {
            verify_keyboard_acceptance(&before, &studio)?;
        }
        if frame_idx >= FILES_KEYBOARD_CHECK_FRAME
            && let Some(case) = files_keyboard_case.take()
        {
            let res = verify_files_keyboard_acceptance(&case, &studio);
            if case.owns_temp {
                let _ = std::fs::remove_dir_all(&case.project_dir);
            }
            res?;
        }

        let mut capture_tex: Option<wgpu::Texture> = None;
        if frame_idx == capture_frame && options.screenshot_path.is_some() {
            let cap = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("patina_studio_headless_capture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let cap_view = cap.create_view(&wgpu::TextureViewDescriptor::default());
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("patina_studio_headless_egui_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &cap_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.075,
                            g: 0.086,
                            b: 0.090,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut static_pass = pass.forget_lifetime();
            egui_renderer.render(&mut static_pass, &paint_jobs, &screen_desc);
            capture_tex = Some(cap);
        }

        let mut cmd_bufs = user_cmd_bufs;
        cmd_bufs.push(encoder.finish());
        queue.submit(cmd_bufs);
        finish_comment_capture(
            &mut ui_state,
            &mut studio,
            &mut viewport_renderer,
            &device,
            &queue,
        );

        for id in full_output.textures_delta.free.drain() {
            egui_renderer.free_texture(&id);
        }

        if let (Some(cap), Some(out_path)) = (capture_tex, options.screenshot_path.as_deref()) {
            save_wgpu_texture_png(&device, &queue, &cap, width, height, format, out_path)?;
            log::info!(
                "Saved headless Patina Studio screenshot to {}",
                out_path.display()
            );
        }
        if frame_idx == capture_frame
            && let Some(gf_path) = options.screenshot_game_frame_path.as_deref()
        {
            save_game_frame(
                &studio,
                &mut viewport_renderer,
                &mut studio_renderer_3d,
                &device,
                &queue,
                gf_path,
            )?;
            log::info!(
                "Saved headless Patina Studio 640x360 game-frame PNG to {}",
                gf_path.display()
            );
        }
    }

    Ok(())
}

#[test]
fn interrupted_launch_offers_recovery_before_opening_or_playing() {
    use engine_upgrade::fs::{Fault, apply_with_fault, inspect};
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    let scene = "scenes/meadowbrook.scene.json";
    std::fs::create_dir(root.join("scenes")).unwrap();
    std::fs::copy(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/upgrade/preview1/meadowbrook")
            .join(scene),
        root.join(scene),
    )
    .unwrap();
    let registry = engine_sprite::upgrade::project_registry().unwrap();
    let plan = inspect(root, &registry).unwrap().plan;
    apply_with_fault(
        root,
        &registry,
        &plan.plan_id,
        "test",
        Fault::StopAfterRenames(1),
    )
    .unwrap();
    for initial_project in [Some(root.to_owned()), None] {
        let mut studio = initial_studio(
            &StudioLaunchOptions {
                initial_project,
                initial_scene: Some(root.join(scene)),
                start_in_play_mode: true,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(studio.upgrade_recovery_root.as_deref(), Some(root));
        assert!(studio.files.project_root.is_none());
        assert!(studio.pie.is_none());
        assert!(studio.take_project_upgrade_prompt());
        assert_eq!(studio.project_upgrade_offer().unwrap().interrupted[0].id, 1);
    }
}

#[test]
fn sharing_requires_the_requested_scene_or_ldtk_import_to_succeed() {
    let project = tempfile::tempdir().unwrap();
    let base = StudioLaunchOptions {
        initial_project: Some(project.path().to_owned()),
        ..Default::default()
    };
    let fallback = initial_studio(&base, None).unwrap().scene_path.clone();
    assert!(fallback.is_file());
    for (scene, ldtk, expected) in [
        (
            Some(project.path().join("missing.scene.json")),
            None,
            "Failed to open requested scene",
        ),
        (
            None,
            Some(project.path().join("missing.ldtk")),
            "Failed to import requested LDtk file",
        ),
    ] {
        let mut options = StudioLaunchOptions {
            initial_scene: scene,
            initial_ldtk: ldtk,
            share_with_agents: true,
            ..base.clone()
        };
        let Err(error) = initial_studio(&options, None) else {
            panic!("a failed request would have shared the fallback map");
        };
        assert!(
            error.starts_with(expected) && error.contains("missing."),
            "{error}"
        );

        options.share_with_agents = false;
        let interactive = initial_studio(&options, None).unwrap();
        assert_eq!(interactive.scene_path, fallback);
        assert!(interactive.last_error_banner.is_some());
    }
}

#[test]
fn viewport_tests_iso_launch_before_play_has_its_own_history() {
    use engine_scene::viewport::ViewportOp;

    let mut studio = initial_studio(
        &StudioLaunchOptions {
            start_isometric: true,
            start_in_play_mode: true,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert!(studio.pie.is_some());
    assert_eq!(studio.camera().projection, GridProjection::Isometric2to1);
    studio.stop_play();
    assert_eq!(studio.view_revision(), 1);
    let scene_revision = studio.undo.revision();
    studio
        .apply_viewport(&[ViewportOp::Undo {}], 1, false)
        .unwrap();
    assert_eq!(studio.camera().projection, GridProjection::Orthogonal);
    assert_eq!(studio.undo.revision(), scene_revision);
}

#[cfg(test)]
mod backend_tests {
    use super::*;
    use wgpu::{Backend, Backends, Limits};

    #[test]
    fn gl_accepts_an_adapter_with_only_webgl2_limits() {
        let available = Limits::downlevel_webgl2_defaults();
        assert_eq!(studio_limits(Backend::Gl, &available), Ok(available));
    }

    #[test]
    fn primary_backends_still_require_exactly_the_default_limits() {
        let available = Limits {
            max_texture_dimension_2d: 16384,
            ..Limits::default()
        };
        let below = Limits {
            max_storage_buffers_per_shader_stage: 0,
            ..Limits::default()
        };
        for backend in [Backend::Vulkan, Backend::Metal, Backend::Dx12] {
            assert_eq!(studio_limits(backend, &available), Ok(Limits::default()));
            assert!(studio_limits(backend, &below).is_err());
        }
    }

    #[test]
    fn gl_reports_the_limit_below_the_webgl2_floor() {
        let available = Limits {
            max_bind_groups: 3,
            ..Limits::downlevel_webgl2_defaults()
        };
        assert_eq!(
            studio_limits(Backend::Gl, &available),
            Err("device limit max_bind_groups requires 4, adapter offers 3".to_owned())
        );
    }

    #[test]
    fn usable_primary_never_opens_gl() {
        let selected = pollster::block_on(with_gl_fallback("window", async |backends| {
            assert_eq!(backends, Backends::PRIMARY);
            Ok(backends)
        }));
        assert_eq!(selected, Ok(Backends::PRIMARY));
    }

    #[test]
    fn an_adapter_below_the_device_limits_allows_gl_to_try() {
        let mut attempts = Vec::new();
        let result = pollster::block_on(with_gl_fallback("window", async |backends| {
            attempts.push(backends);
            let mut available = Limits::default();
            if backends == Backends::PRIMARY {
                available.max_texture_dimension_2d = 2048;
                return studio_limits(Backend::Vulkan, &available);
            }
            studio_limits(Backend::Gl, &available)
        }));
        assert_eq!(attempts, [Backends::PRIMARY, Backends::GL]);
        assert_eq!(
            result,
            Ok(Limits::downlevel_webgl2_defaults().using_resolution(Limits::default()))
        );
    }

    #[test]
    fn neither_backend_can_draw_reports_both_causes() {
        let error = pollster::block_on(with_gl_fallback("window", async |backends| {
            let reason = if backends == Backends::PRIMARY {
                "no compatible adapter"
            } else {
                "could not open device"
            };
            Err::<(), _>(reason.to_owned())
        }))
        .unwrap_err();
        assert!(error.contains("PRIMARY: no compatible adapter"), "{error}");
        assert!(error.contains("GL: could not open device"), "{error}");
    }
}

#[cfg(test)]
mod control_flow_tests {
    use super::*;
    use std::time::Duration;

    /// An idle window with unsaved edits wakes a minute after its last tick and writes the
    /// recovery copy without drawing a frame; with nothing unsaved it sleeps.
    #[test]
    fn an_idle_window_wakes_to_write_a_due_autosave_without_drawing() {
        let project = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .bootstrap_and_open_sample_project(project.path())
            .unwrap();
        let now = Instant::now();
        let start = now - Duration::from_secs(61);
        studio.tick_autosave_at(start);
        assert_eq!(
            autosave_turn(&mut studio, now),
            (false, None),
            "nothing unsaved"
        );
        studio
            .paint_specific_tile_at("Ground", glam::IVec2::new(400, 300), 1, None)
            .unwrap();
        let copy = engine_scene::document::autosave_path_for(&studio.scene_path);
        // The first tick that finds the edit starts its minute.
        studio.tick_autosave_at(start);
        let (due, wake) = autosave_turn(&mut studio, now);
        assert!(due);
        assert_eq!(
            engine_scene::document::recover_map(&studio.scene_path).unwrap(),
            studio.doc
        );
        let wake = wake.unwrap();
        assert!(wake > now + Duration::from_secs(59) && wake <= now + Duration::from_secs(61));
        std::fs::remove_file(&copy).unwrap();
        assert!(!autosave_turn(&mut studio, now).0, "not due again yet");
        assert!(!copy.exists());
    }

    #[test]
    fn studio_sleeps_unless_it_has_something_to_draw() {
        let now = Instant::now();
        let soon = now + Duration::from_millis(500);
        assert_eq!(studio_control_flow(true, now, None), ControlFlow::Poll);
        assert_eq!(
            studio_control_flow(true, now, Some(soon)),
            ControlFlow::Poll
        );
        assert_eq!(studio_control_flow(false, now, None), ControlFlow::Wait);
        assert_eq!(
            studio_control_flow(false, now, Some(soon)),
            ControlFlow::WaitUntil(soon)
        );
        // A repaint already due runs now.
        assert_eq!(
            studio_control_flow(false, soon, Some(now)),
            ControlFlow::Poll
        );
    }
}

#[cfg(test)]
mod size_tests {
    use super::*;
    use winit::dpi::PhysicalSize;

    /// A capture that cannot be encoded keeps the previous file at its path. A device written
    /// to is written into and stays a device; when it is full the capture is an error, not
    /// reported as written.
    #[test]
    fn a_failed_capture_keeps_the_previous_file_and_is_reported() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shots/frame.png");
        let red = [255, 0, 0, 255].repeat(4);
        write_rgba_png(&path, 2, 2, &red).unwrap();
        let first = std::fs::read(&path).unwrap();
        let mut reader = png::Decoder::new(std::io::Cursor::new(&first))
            .read_info()
            .unwrap();
        assert_eq!((reader.info().width, reader.info().height), (2, 2));
        let mut pixels = vec![0; 16];
        reader.next_frame(&mut pixels).unwrap();
        assert_eq!(pixels, red);
        // One pixel short of a 2x2 image.
        assert!(write_rgba_png(&path, 2, 2, &red[..12]).is_err());
        assert_eq!(
            std::fs::read(&path).unwrap(),
            first,
            "the previous capture is kept"
        );

        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::FileTypeExt;
            let device = |p: &str| std::fs::metadata(p).unwrap().file_type().is_char_device();
            let full = write_rgba_png(Path::new("/dev/full"), 2, 2, &red).unwrap_err();
            assert!(full.contains("/dev/full"), "{full}");
            write_rgba_png(Path::new("/dev/null"), 2, 2, &red).unwrap();
            assert!(device("/dev/full") && device("/dev/null"));
        }
    }

    #[test]
    fn readback_checks_the_padded_buffer_against_the_device_limit() {
        let limit = 268_435_456;
        assert_eq!(
            readback_layout(8192, 8191, limit),
            Ok((32_768, 268_402_688))
        );
        assert_eq!(readback_layout(8192, 8192, limit), Ok((32_768, limit)));
        assert!(readback_layout(8192, 8192, limit - 1).is_err());

        // One extra pixel adds a full 256-byte block to every copied row.
        assert_eq!(
            readback_layout(8193, 8192, 270_532_608),
            Ok((33_024, 270_532_608))
        );
        let error = readback_layout(8193, 8192, limit).unwrap_err();
        for detail in ["8193x8192", "270532608", "max_buffer_size", "268435456"] {
            assert!(error.contains(detail), "{error}");
        }
    }

    #[test]
    fn readback_refuses_a_row_or_total_that_cannot_be_represented() {
        // Alignment takes a row just below 2^32 past the u32 bytes_per_row range.
        assert!(readback_layout(u32::MAX / 4, 1, u64::MAX).is_err());
        assert!(readback_layout(u32::MAX, u32::MAX, u64::MAX).is_err());
    }

    #[test]
    fn the_surface_never_exceeds_the_device_texture_limit() {
        let ext = |w, h| surface_extent(PhysicalSize::new(w, h), 8192);
        assert_eq!(ext(10_000, 600), Some((8192, 600)));
        assert_eq!(ext(600, 10_000), Some((600, 8192)));
        assert_eq!(ext(800, 600), Some((800, 600)));
        assert_eq!(ext(0, 600), None);
        assert_eq!(ext(600, 0), None);
    }

    #[test]
    fn headless_sizes_must_be_real_pixel_counts() {
        assert_eq!(headless_extent(1440.0, 1.0, 320), Ok(1440));
        assert_eq!(headless_extent(100.0, 1.0, 320), Ok(320));
        assert_eq!(headless_extent(1000.0, 1.5, 320), Ok(1500));
        for bad in [f64::INFINITY, f64::NAN, -5.0, 0.0, 1e12] {
            assert!(headless_extent(bad, 1.0, 320).is_err(), "{bad}");
        }
    }

    #[test]
    fn studio_project_flag_refuses_nonempty_and_linked_destinations_like_mcp() {
        let parent = tempfile::tempdir().unwrap();

        let occupied = parent.path().join("occupied");
        std::fs::create_dir(&occupied).unwrap();
        let sentinel = occupied.join("notes.txt");
        std::fs::write(&sentinel, b"keep me").unwrap();
        let err = match initial_studio(
            &StudioLaunchOptions {
                initial_project: Some(occupied.clone()),
                ..Default::default()
            },
            None,
        ) {
            Ok(_) => panic!("non-empty non-project folder must be refused"),
            Err(err) => err,
        };
        assert!(
            err.contains("Choose a new or empty project directory."),
            "{err}"
        );
        assert_eq!(std::fs::read(&sentinel).unwrap(), b"keep me");
        assert!(!occupied.join("patina.project.json").exists());
        assert!(!occupied.join("scenes").exists());

        let empty_scenes = parent.path().join("empty_scenes");
        std::fs::create_dir_all(empty_scenes.join("scenes")).unwrap();
        let err = match initial_studio(
            &StudioLaunchOptions {
                initial_project: Some(empty_scenes.clone()),
                ..Default::default()
            },
            None,
        ) {
            Ok(_) => panic!("folder with empty scenes/ and no maps/manifest must be refused"),
            Err(err) => err,
        };
        assert!(
            err.contains("Choose a new or empty project directory."),
            "{err}"
        );
        assert!(!empty_scenes.join("patina.project.json").exists());

        let dotdot = parent.path().join("nested").join("..").join("fresh_dotdot");
        let err = match initial_studio(
            &StudioLaunchOptions {
                initial_project: Some(dotdot),
                ..Default::default()
            },
            None,
        ) {
            Ok(_) => panic!("path with .. must be refused by check_destination"),
            Err(err) => err,
        };
        assert!(err.contains("Choose a named project directory."), "{err}");
        assert!(!parent.path().join("fresh_dotdot").exists());

        #[cfg(unix)]
        {
            let target = parent.path().join("real_empty");
            std::fs::create_dir(&target).unwrap();
            let alias = parent.path().join("linked_empty");
            std::os::unix::fs::symlink(&target, &alias).unwrap();
            let err = match initial_studio(
                &StudioLaunchOptions {
                    initial_project: Some(alias),
                    ..Default::default()
                },
                None,
            ) {
                Ok(_) => panic!("symlink destination must be refused by check_destination"),
                Err(err) => err,
            };
            assert!(
                err.contains("Choose a new or empty project directory."),
                "{err}"
            );
            assert!(std::fs::read_dir(&target).unwrap().next().is_none());
        }
    }

    #[test]
    fn loose_scene_flag_outside_any_project_persists_edits_on_ctrl_s() {
        let dir = tempfile::tempdir().unwrap();
        let loose_scene = dir.path().join("loose_map.scene.json");
        let seed = SceneDocument::new_template("Loose Map", 32);
        std::fs::write(&loose_scene, seed.to_json_pretty().unwrap()).unwrap();

        let mut studio = initial_studio(
            &StudioLaunchOptions {
                initial_scene: Some(loose_scene.clone()),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert!(
            studio.files.project_root.is_none(),
            "loose --scene outside any project keeps project_root None"
        );
        assert_eq!(studio.scene_path, loose_scene);
        let cell = IVec2::new(2, 3);
        studio
            .paint_specific_tile_at("Ground", cell, 5, None)
            .unwrap();
        assert!(studio.has_any_unsaved_changes());

        // Trigger the exact Ctrl+S command action (`CommandAction::SaveScene`).
        studio.execute_command_action(crate::state::CommandAction::SaveScene);
        assert!(
            studio.last_error_banner.is_none(),
            "unexpected save error: {:?}",
            studio.last_error_banner
        );
        assert!(!studio.has_any_unsaved_changes());

        let reloaded =
            SceneDocument::from_json(&std::fs::read_to_string(&loose_scene).unwrap()).unwrap();
        assert_eq!(
            reloaded.layer("Ground").unwrap().get_tile(cell),
            5,
            "disk bytes must contain the edited tile after Ctrl+S"
        );
    }

    #[test]
    fn scene_flag_inside_existing_project_opens_project_and_surfaces_newer_manifest_errors() {
        let proj = tempfile::tempdir().unwrap();
        let scene_path = proj
            .path()
            .join("scenes")
            .join("act1")
            .join("gate.scene.json");
        std::fs::create_dir_all(scene_path.parent().unwrap()).unwrap();
        let seed = SceneDocument::new_template("Act 1 Gate", 32);
        std::fs::write(&scene_path, seed.to_json_pretty().unwrap()).unwrap();
        std::fs::write(
            proj.path().join("patina.project.json"),
            r#"{"name":"ActProject","format_version":999,"default_scene":"scenes/act1/gate.scene.json"}"#,
        )
        .unwrap();

        // Headless/required-map launch surfaces the newer-manifest refusal as an error.
        let headless_err = match initial_studio(
            &StudioLaunchOptions {
                initial_scene: Some(scene_path.clone()),
                headless: true,
                ..Default::default()
            },
            None,
        ) {
            Ok(_) => panic!("newer manifest must be refused"),
            Err(err) => err,
        };
        assert!(
            headless_err.contains("newer") || headless_err.contains("999"),
            "{headless_err}"
        );

        // Interactive launch also refuses a newer-manifest project consistently with `--project`.
        let interactive_err = match initial_studio(
            &StudioLaunchOptions {
                initial_scene: Some(scene_path.clone()),
                ..Default::default()
            },
            None,
        ) {
            Ok(_) => panic!("interactive --scene inside newer-manifest project must be refused"),
            Err(err) => err,
        };
        assert!(
            interactive_err.contains("newer") || interactive_err.contains("999"),
            "{interactive_err}"
        );

        // With a current manifest, `--scene` opens both the enclosing project and the nested map, and Ctrl+S saves cleanly.
        std::fs::write(
            proj.path().join("patina.project.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "ActProject",
                "format_version": engine_scene::upgrade::MANIFEST_FORMAT_VERSION,
                "default_scene": "scenes/act1/gate.scene.json",
            }))
            .unwrap(),
        )
        .unwrap();
        let mut studio = initial_studio(
            &StudioLaunchOptions {
                initial_scene: Some(scene_path.clone()),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(studio.files.project_root.as_deref(), Some(proj.path()));
        assert_eq!(studio.scene_path, scene_path);
        let cell = IVec2::new(-1, 2);
        studio
            .paint_specific_tile_at("Ground", cell, 6, None)
            .unwrap();
        studio.execute_command_action(crate::state::CommandAction::SaveScene);
        assert!(!studio.has_any_unsaved_changes());
        let on_disk =
            SceneDocument::from_json(&std::fs::read_to_string(&scene_path).unwrap()).unwrap();
        assert_eq!(on_disk.layer("Ground").unwrap().get_tile(cell), 6);
    }

    #[test]
    fn project_flag_opens_manifestless_layouts_case_variants_and_upgrade_only_folders() {
        let base = tempfile::tempdir().unwrap();
        let seed = SceneDocument::new_template("Legacy Layout", 32)
            .to_json_pretty()
            .unwrap();

        for (slug, rel) in [
            ("root_map", "legacy_root.scene.json"),
            ("levels_map", "levels/stage1.scene.json"),
            ("nested_scene", "scenes/act1/opening.scene.json"),
            ("mixed_case", "scenes/Town.Scene.Json"),
        ] {
            let proj = base.path().join(slug);
            let target = proj.join(rel);
            std::fs::create_dir_all(target.parent().unwrap()).unwrap();
            std::fs::write(&target, &seed).unwrap();
            let studio = initial_studio(
                &StudioLaunchOptions {
                    initial_project: Some(proj.clone()),
                    ..Default::default()
                },
                None,
            )
            .unwrap_or_else(|e| panic!("{slug} ({rel}) failed to open: {e}"));
            assert_eq!(studio.files.project_root.as_deref(), Some(proj.as_path()));
            assert_eq!(studio.scene_path, target);
            assert!(
                !proj.join("patina.project.json").exists(),
                "{slug}: opening an existing manifest-less project must never bootstrap Meadowbrook over it"
            );
        }

        // Upgrade-only folder without any map (`testdata/upgrade/constructed/sound-loop-v0`) opens
        // into the Project upgrade offer (matching `patina-mcp --project`), never refused as a destination!
        let sound_fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/upgrade/constructed/sound-loop-v0");
        let sound_copy = base.path().join("sound_loop_v0");
        std::fs::create_dir_all(sound_copy.join("sounds")).unwrap();
        std::fs::copy(
            sound_fixture.join("sounds").join("bell.wav.meta.json"),
            sound_copy.join("sounds").join("bell.wav.meta.json"),
        )
        .unwrap();
        let mut studio = initial_studio(
            &StudioLaunchOptions {
                initial_project: Some(sound_copy.clone()),
                ..Default::default()
            },
            None,
        )
        .expect("upgrade-only sound-loop-v0 folder must hand off to Project upgrade instead of check_destination");
        assert_eq!(
            studio.upgrade_recovery_root.as_deref(),
            Some(sound_copy.as_path())
        );
        let plan_id = studio
            .project_upgrade_offer()
            .expect("upgrade offer populated for sound-loop-v0")
            .plan
            .plan_id
            .clone();
        let receipt = studio
            .apply_project_upgrade(&plan_id)
            .expect("applying upgrade on mapless sound-loop-v0 succeeds");
        assert_eq!(receipt.files.len(), 1);
        studio
            .restore_project_upgrade(receipt.record)
            .expect("restoring upgrade on mapless sound-loop-v0 succeeds");
    }

    #[test]
    fn relative_project_flag_and_symlink_to_existing_project_open_without_double_prefixing() {
        // Item D: Relative `--project <rel>` (the QUICKSTART spelling) works with no `--scene`,
        // with a relative `--scene`, and with an absolute `--scene`, adopts a clean-absolute
        // `project_root`, and `save_scene_to(&studio.scene_path)` (as Save Scene As prefills it)
        // never creates a nested `<rel>/<rel>/...` duplicate!
        let rel_holder = tempfile::Builder::new()
            .prefix("patina_rel_cli_")
            .tempdir_in(std::env::current_dir().unwrap())
            .unwrap();
        let rel_parent = Path::new(rel_holder.path().file_name().unwrap());
        let rel_proj = rel_parent.join("mygame");
        let abs_proj = rel_holder.path().join("mygame");

        let mut booted = initial_studio(
            &StudioLaunchOptions {
                initial_project: Some(rel_proj.clone()),
                ..Default::default()
            },
            None,
        )
        .expect("relative --project bootstrap must succeed");
        assert_eq!(
            booted.files.project_root.as_deref(),
            Some(abs_proj.as_path()),
            "adopted project_root must be clean-absolute"
        );
        assert!(booted.scene_path.is_absolute());
        let second_map = abs_proj.join("scenes/town.scene.json");
        std::fs::write(
            &second_map,
            SceneDocument::new_template("Town", 32)
                .to_json_pretty()
                .unwrap(),
        )
        .unwrap();

        // Save Scene As prefill (`save_scene_to(&booted.scene_path.clone())`) writes in place, never `mygame/mygame/...`.
        let prefill = booted.scene_path.clone();
        booted.save_scene_to(&prefill).unwrap();
        assert!(
            !abs_proj.join("mygame").exists(),
            "Save Scene As prefill must never double-prefix relative project root"
        );

        // Relative `--project` + relative `--scene`
        let with_rel_scene = initial_studio(
            &StudioLaunchOptions {
                initial_project: Some(rel_proj.clone()),
                initial_scene: Some(PathBuf::from("scenes/town.scene.json")),
                headless: true,
                ..Default::default()
            },
            None,
        )
        .expect("relative --project + relative --scene must succeed");
        assert_eq!(with_rel_scene.scene_path, second_map);

        // Relative `--project` + absolute `--scene` inside the project
        let with_abs_scene = initial_studio(
            &StudioLaunchOptions {
                initial_project: Some(rel_proj.clone()),
                initial_scene: Some(second_map.clone()),
                headless: true,
                ..Default::default()
            },
            None,
        )
        .expect("relative --project + absolute --scene inside project must succeed");
        assert_eq!(with_abs_scene.scene_path, second_map);

        // Leading `./` relative `--project` also cleans to the same clean-absolute root.
        let dot_slash_proj = Path::new(".").join(&rel_proj);
        let via_dot_slash = initial_studio(
            &StudioLaunchOptions {
                initial_project: Some(dot_slash_proj),
                headless: true,
                ..Default::default()
            },
            None,
        )
        .expect("leading ./ relative --project must open");
        assert_eq!(
            via_dot_slash.files.project_root.as_deref(),
            Some(abs_proj.as_path())
        );

        // Relative `--project` + `--scene ../outside.scene.json` is refused in headless mode
        // and keeps the fallback map with an error banner in interactive mode.
        let outside_scene = rel_holder.path().join("outside.scene.json");
        std::fs::write(
            &outside_scene,
            SceneDocument::new_template("Outside", 32)
                .to_json_pretty()
                .unwrap(),
        )
        .unwrap();
        let headless_outside = initial_studio(
            &StudioLaunchOptions {
                initial_project: Some(rel_proj.clone()),
                initial_scene: Some(PathBuf::from("../outside.scene.json")),
                headless: true,
                ..Default::default()
            },
            None,
        )
        .err()
        .expect("headless --project + --scene ../outside.scene.json must fail");
        assert!(
            headless_outside.contains("is outside project"),
            "unexpected error: {headless_outside}"
        );
        let interactive_outside = initial_studio(
            &StudioLaunchOptions {
                initial_project: Some(rel_proj.clone()),
                initial_scene: Some(PathBuf::from("../outside.scene.json")),
                headless: false,
                ..Default::default()
            },
            None,
        )
        .expect("interactive --project + --scene ../outside.scene.json falls back with banner");
        assert_eq!(
            interactive_outside.files.project_root.as_deref(),
            Some(abs_proj.as_path())
        );
        assert!(
            interactive_outside
                .last_error_banner
                .as_deref()
                .is_some_and(|b| b.contains("is outside project")),
            "expected outside-project error banner, got {:?}",
            interactive_outside.last_error_banner
        );

        // Item F: `--project` through a symlink to an existing project opens cleanly (matching
        // `3eea7d81` and `patina-mcp`), preserving the symlink root spelling!
        #[cfg(unix)]
        {
            let link_parent = tempfile::tempdir().unwrap();
            let linked_proj = link_parent.path().join("linked_mygame");
            std::os::unix::fs::symlink(&abs_proj, &linked_proj).unwrap();
            let via_link = initial_studio(
                &StudioLaunchOptions {
                    initial_project: Some(linked_proj.clone()),
                    headless: true,
                    ..Default::default()
                },
                None,
            )
            .expect("--project through a symlink to an existing project must open");
            assert_eq!(
                via_link.files.project_root.as_deref(),
                Some(linked_proj.as_path())
            );

            let via_link_rel_scene = initial_studio(
                &StudioLaunchOptions {
                    initial_project: Some(linked_proj.clone()),
                    initial_scene: Some(PathBuf::from("scenes/town.scene.json")),
                    headless: true,
                    ..Default::default()
                },
                None,
            )
            .expect("symlink --project + relative --scene must open");
            assert_eq!(
                via_link_rel_scene.scene_path,
                linked_proj.join("scenes/town.scene.json")
            );
            assert_eq!(
                via_link_rel_scene.current_map_path(),
                "scenes/town.scene.json"
            );

            let via_link_real_scene = initial_studio(
                &StudioLaunchOptions {
                    initial_project: Some(linked_proj.clone()),
                    initial_scene: Some(second_map.clone()),
                    headless: true,
                    ..Default::default()
                },
                None,
            )
            .expect("symlink --project + canonical --scene must re-root under symlink");
            assert_eq!(
                via_link_real_scene.scene_path,
                linked_proj.join("scenes/town.scene.json")
            );
            assert_eq!(
                via_link_real_scene.current_map_path(),
                "scenes/town.scene.json"
            );
        }
    }
}
