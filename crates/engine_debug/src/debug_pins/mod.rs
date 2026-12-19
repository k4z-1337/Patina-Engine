//! `ADR-0011` `S1` Local-Only In-Context Debugger & World-Comment Pinning (`DebugPinsPlugin`).
//!
//! Coordinates:
//! - [`engine_core::DebugPause`] simulation freeze (`F9`), immune to window occlusion restore.
//! - [`engine_platform::WindowEventHook`] pre-`send_event` interception consuming `F9`, pin
//!   clicks/drags, and focused note keystrokes before `Events<RawInputEvent>` ever sees them.
//! - Window-size clean frame capture via [`engine_render::Renderer::render_to_external`] (which
//!   excludes [`engine_render::RenderPhase::DebugOverlay`]) -> pure-Rust annotated PNG.
//! - Exact 2D `plane_xy`, sprite/entity `foot_contact_xy`, and explicit `h_assumption` (`0.0`
//!   ground default unless supplied by [`PinDescriber`]; never `Transform.z` or `YSort.elevation`).
//! - Strict allow-listed `comment.json` v1, `DBG-YYYYMMDD-<base32>` clipboard ID, and pure-Rust
//!   **`Export Bundle (.zip)`** with automated privacy verification.

pub mod annotate;
pub mod bundle;
#[cfg(not(target_family = "wasm"))]
pub mod history;
#[cfg(all(feature = "egui_overlay", not(target_family = "wasm")))]
pub mod overlay;
#[cfg(not(target_family = "wasm"))]
pub mod rolling;
#[cfg(not(target_family = "wasm"))]
pub mod store;
pub mod unproject;
pub mod zip_export;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use engine_camera::CameraRig;
use engine_core::{App, DebugPause, Entity, Plugin, Resources, Stage, Time, World};
use engine_platform::{
    PlatformEventInterceptor, PlatformHookInput, WindowEventHook, WindowEventOutcome,
    WindowResource,
};
use engine_render::CameraRigComponent;
#[cfg(not(target_family = "wasm"))]
use engine_render::{ExternalTarget, Renderer, wgpu};
use glam::{UVec2, Vec2};
use web_time::{SystemTime, UNIX_EPOCH};
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::keyboard::{KeyCode, PhysicalKey};

pub use annotate::{AnnotationSpec, RgbaImage, annotate_clean_frame};
pub use bundle::{
    BuildProvenanceV1, BundleArtifactV1, CameraSnapshotV1, ClipboardProvider, CommentJsonV1,
    MemoryClipboard, PinCategory, PinCoordinatesV1, SavedPinReceipt, SystemClipboard,
    WritePinBundleArgs, format_utc_iso8601, generate_comment_id, is_valid_comment_id,
    redact_save_json, resolve_default_data_root, sha256_bytes, sha256_hex, write_local_pin_bundle,
};
#[cfg(not(target_family = "wasm"))]
pub use store::{
    StoredPin, edit_project_pin, export_project_pin_zip, find_project_pin, list_project_pins,
    resolve_data_root, studio_project_prefix,
};
pub use unproject::{
    HAssumptionSource, PinDescriber, PinDescriberResource, PinDescription, PinKind, PinQuery,
    PinSpace, ResolvedPin2d, SpriteHitInfo, Unproject2dParams, unproject_2d_pin,
    world_plane_to_physical_px,
};
pub use zip_export::{
    ALLOWED_BUNDLE_FILENAMES, ZipExportReceipt, export_bundle_zip, inspect_zip_entries,
};

/// Configuration for [`DebugPinsPlugin`].
#[derive(Clone)]
pub struct DebugPinsConfig {
    /// Hotkey toggling [`DebugPause`] (default `KeyCode::F9`).
    pub toggle_hotkey: KeyCode,
    /// Show subtle `REC | F9 Pin` corner pill in `DebugOverlay` while unpaused.
    pub show_recording_pill: bool,
    /// Session directory identifier (`ses-YYYYMMDD-HHMMSS` when omitted).
    pub session_id: String,
    /// Optional local data root override (defaults to `%LOCALAPPDATA%\Patina` on Windows).
    pub data_root_override: Option<PathBuf>,
    /// Fallback capture dimensions when running headlessly without a [`WindowResource`].
    pub fallback_surface_size: UVec2,
    /// Default grid tile width/height in world pixels (`16`).
    pub tile_size_px: u32,
    /// Engine & game git/build provenance written into `comment.json`.
    pub build: BuildProvenanceV1,
    /// Clipboard backend (defaults to [`SystemClipboard`]; tests pass [`MemoryClipboard`]).
    pub clipboard: Arc<dyn ClipboardProvider>,
}

impl std::fmt::Debug for DebugPinsConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DebugPinsConfig")
            .field("toggle_hotkey", &self.toggle_hotkey)
            .field("show_recording_pill", &self.show_recording_pill)
            .field("session_id", &self.session_id)
            .field("data_root_override", &self.data_root_override)
            .field("fallback_surface_size", &self.fallback_surface_size)
            .field("tile_size_px", &self.tile_size_px)
            .field("build", &self.build)
            .finish_non_exhaustive()
    }
}

impl Default for DebugPinsConfig {
    fn default() -> Self {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let iso = format_utc_iso8601(secs)
            .replace(['-', ':'], "")
            .replace('T', "-")
            .trim_end_matches('Z')
            .to_owned();
        Self {
            toggle_hotkey: KeyCode::F9,
            show_recording_pill: true,
            session_id: format!("ses-{iso}"),
            data_root_override: None,
            fallback_surface_size: UVec2::new(1280, 720),
            tile_size_px: 16,
            build: BuildProvenanceV1::default(),
            clipboard: Arc::new(SystemClipboard),
        }
    }
}

impl DebugPinsConfig {
    /// Resolves `<data_root>/debug-sessions/<session_id>`.
    pub fn session_dir(&self) -> PathBuf {
        let root = self
            .data_root_override
            .clone()
            .unwrap_or_else(resolve_default_data_root);
        root.join("debug-sessions").join(&self.session_id)
    }
}

struct SharedPinsState {
    config: DebugPinsConfig,
    cursor_phys: Vec2,
    drag_start_phys: Option<Vec2>,
    pin_start_phys: Option<Vec2>,
    pin_end_phys: Option<Vec2>,
    pin_dirty: bool,
    resolved_pin: Option<ResolvedPin2d>,
    category: PinCategory,
    note: String,
    note_focused: bool,
    ctrl_held: bool,
    pause_toggle_requested: bool,
    save_requested: bool,
    export_zip_for_id: Option<String>,
    clean_frame: Option<RgbaImage>,
    captured_pause_key: Option<(u64, u64)>,
    clean_capture_count: u64,
    saved_receipts: Vec<SavedPinReceipt>,
    exported_zips: Vec<ZipExportReceipt>,
    last_status: Option<String>,
    #[cfg(all(feature = "egui_overlay", not(target_family = "wasm")))]
    pending_synthetic_inputs: Vec<(Vec2, PlatformHookInput)>,
}

/// Shared controller resource coordinating window-event interception, clean-frame capture,
/// 2D pin resolution, local bundle writes, and `.zip` exports.
#[derive(Clone)]
pub struct DebugPinsController {
    inner: Arc<Mutex<SharedPinsState>>,
}

impl DebugPinsController {
    /// Creates a new controller from `config`.
    pub fn new(config: DebugPinsConfig) -> Self {
        let center = config.fallback_surface_size.as_vec2() * 0.5;
        Self {
            inner: Arc::new(Mutex::new(SharedPinsState {
                config,
                cursor_phys: center,
                drag_start_phys: None,
                pin_start_phys: Some(center),
                pin_end_phys: None,
                pin_dirty: true,
                resolved_pin: None,
                category: PinCategory::Visual,
                note: String::new(),
                note_focused: false,
                ctrl_held: false,
                pause_toggle_requested: false,
                save_requested: false,
                export_zip_for_id: None,
                clean_frame: None,
                captured_pause_key: None,
                clean_capture_count: 0,
                saved_receipts: Vec::new(),
                exported_zips: Vec::new(),
                last_status: None,
                #[cfg(all(feature = "egui_overlay", not(target_family = "wasm")))]
                pending_synthetic_inputs: Vec::new(),
            })),
        }
    }

    /// Session directory `<data_root>/debug-sessions/<session_id>`.
    pub fn session_dir(&self) -> PathBuf {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .config
            .session_dir()
    }

    /// Whether the subtle `REC | F9 Pin` pill is enabled while unpaused.
    pub fn show_recording_pill(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .config
            .show_recording_pill
    }

    /// Fallback capture surface size used when headless.
    pub fn fallback_surface_size(&self) -> UVec2 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .config
            .fallback_surface_size
    }

    /// Places a point pin at `physical_px`.
    pub fn set_point_pin(&self, physical_px: Vec2) {
        let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        s.cursor_phys = physical_px;
        s.pin_start_phys = Some(physical_px);
        s.pin_end_phys = None;
        s.pin_dirty = true;
    }

    /// Starts a drag-box pin at `start_phys`.
    pub fn begin_pin_drag(&self, start_phys: Vec2) {
        let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        s.cursor_phys = start_phys;
        s.drag_start_phys = Some(start_phys);
        s.pin_start_phys = Some(start_phys);
        s.pin_end_phys = None;
        s.pin_dirty = true;
    }

    /// Updates the drag-box end corner to `current_phys`.
    pub fn update_pin_drag(&self, current_phys: Vec2) {
        let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        s.cursor_phys = current_phys;
        if s.pin_start_phys.is_none() {
            s.pin_start_phys = Some(current_phys);
        }
        s.pin_end_phys = Some(current_phys);
        s.pin_dirty = true;
    }

    /// Current resolved 2D / UI pin, if computed.
    pub fn current_resolved_pin(&self) -> Option<ResolvedPin2d> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resolved_pin
            .clone()
    }

    /// Current note text.
    pub fn note(&self) -> String {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .note
            .clone()
    }

    /// Sets the draft note text.
    pub fn set_note(&self, note: impl Into<String>) {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).note = note.into();
    }

    /// Appends text directly to the draft note (used by headless/fallback text entry).
    pub fn append_note_text(&self, text: &str) {
        let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        s.note.push_str(text);
    }

    /// Returns `true` while the overlay note editor holds keyboard focus.
    pub fn is_note_focused(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .note_focused
    }

    /// Updates note keyboard-focus tracking.
    pub fn set_note_focused(&self, focused: bool) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .note_focused = focused;
    }

    /// Selected pin category.
    pub fn category(&self) -> PinCategory {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .category
    }

    /// Sets the pin category.
    pub fn set_category(&self, category: PinCategory) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .category = category;
    }

    /// Stores the latest clean window-size capture (`render_to_external` without `DebugOverlay`).
    pub fn set_clean_frame(&self, frame: RgbaImage) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clean_frame = Some(frame);
    }

    /// Records the clean window-size capture for `(pause_epoch, paused_at_frame)` and increments
    /// the monotonic capture counter (`ADR-0011` `S1` Must-Fix 1).
    pub fn record_clean_frame_for_pause(
        &self,
        pause_epoch: u64,
        paused_at_frame: u64,
        frame: RgbaImage,
    ) {
        let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        s.clean_frame = Some(frame);
        s.captured_pause_key = Some((pause_epoch, paused_at_frame));
        s.clean_capture_count += 1;
    }

    /// Returns `true` if a clean frame is stored for the active pause, without cloning the RGBA8 buffer.
    pub fn has_clean_frame(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clean_frame
            .is_some()
    }

    /// Returns `true` if a clean frame has already been captured for `(pause_epoch, paused_at_frame)`,
    /// without cloning the RGBA8 buffer.
    pub fn has_clean_frame_for_pause(&self, pause_epoch: u64, paused_at_frame: u64) -> bool {
        let s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        s.clean_frame.is_some() && s.captured_pause_key == Some((pause_epoch, paused_at_frame))
    }

    /// Total number of `render_to_external` clean-frame captures executed across this session.
    pub fn clean_capture_count(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clean_capture_count
    }

    /// Returns a cloned copy of the currently captured clean frame for the active pause, if available.
    pub fn clean_frame(&self) -> Option<RgbaImage> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clean_frame
            .clone()
    }

    /// Queues a pause/resume toggle to apply on the next frame update.
    pub fn request_pause_toggle(&self) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pause_toggle_requested = true;
    }

    /// Queues a bundle save + clipboard copy.
    pub fn request_save(&self) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .save_requested = true;
    }

    /// Queues an `Export Bundle (.zip)` for the most recently saved pin (saving current draft first if none saved yet).
    pub fn request_export_latest_zip(&self) {
        let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(last) = s.saved_receipts.last() {
            s.export_zip_for_id = Some(last.comment_id.clone());
        } else {
            s.save_requested = true;
            s.export_zip_for_id = Some("__LATEST__".to_owned());
        }
    }

    /// Queues an `Export Bundle (.zip)` for `comment_id`.
    pub fn request_export_zip_for_id(&self, comment_id: &str) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .export_zip_for_id = Some(comment_id.to_owned());
    }

    /// Copies `comment_id` to the configured clipboard provider.
    pub fn copy_id_to_clipboard(&self, comment_id: &str) {
        let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let _ = s.config.clipboard.set_text(comment_id);
        s.last_status = Some(format!("Copied {comment_id} to clipboard"));
    }

    /// Latest status line displayed in the HUD.
    pub fn last_status_message(&self) -> Option<String> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_status
            .clone()
    }

    /// Summary `(comment_id, category, note_snippet)` of pins saved in this session.
    pub fn saved_history_summary(&self) -> Vec<(String, PinCategory, String)> {
        let s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        s.saved_receipts
            .iter()
            .map(|r| {
                let snippet: String = r.comment.note.chars().take(28).collect();
                (r.comment_id.clone(), r.comment.category, snippet)
            })
            .collect()
    }

    /// All receipts saved during this session.
    pub fn saved_receipts(&self) -> Vec<SavedPinReceipt> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .saved_receipts
            .clone()
    }

    /// All `.zip` export receipts produced during this session.
    pub fn exported_zips(&self) -> Vec<ZipExportReceipt> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .exported_zips
            .clone()
    }

    /// Re-evaluates [`unproject_2d_pin`] against live `world` and `res`.
    pub fn refresh_resolved_pin(&self, world: &World, res: &Resources) -> Option<ResolvedPin2d> {
        let (fallback_size, tile_size_px, start_opt, end_opt) = {
            let s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (
                s.config.fallback_surface_size,
                s.config.tile_size_px,
                s.pin_start_phys,
                s.pin_end_phys,
            )
        };
        let start = start_opt?;
        let params =
            Unproject2dParams::from_world_and_resources(world, res, fallback_size, tile_size_px);
        let resolved = unproject_2d_pin(world, res, &params, start, end_opt);
        let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        s.resolved_pin = Some(resolved.clone());
        s.pin_dirty = false;
        Some(resolved)
    }

    /// Immediately resolves and writes the current draft pin bundle to local disk and copies its
    /// `DBG-YYYYMMDD-<base32>` ID to the clipboard.
    pub fn save_current_pin(
        &self,
        world: &World,
        res: &Resources,
    ) -> Result<SavedPinReceipt, String> {
        let resolved = self
            .refresh_resolved_pin(world, res)
            .ok_or_else(|| "no pin coordinate selected".to_owned())?;
        let (
            session_dir,
            session_id,
            build,
            category,
            note,
            clean_frame,
            clipboard,
            fallback_sz,
            tile_px,
        ) = {
            let s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let clean = s.clean_frame.clone().unwrap_or_else(|| {
                RgbaImage::solid(
                    s.config.fallback_surface_size.x.max(1),
                    s.config.fallback_surface_size.y.max(1),
                    [20, 24, 34, 255],
                )
            });
            (
                s.config.session_dir(),
                s.config.session_id.clone(),
                s.config.build.clone(),
                s.category,
                s.note.clone(),
                clean,
                Arc::clone(&s.config.clipboard),
                s.config.fallback_surface_size,
                s.config.tile_size_px,
            )
        };

        let params = Unproject2dParams::from_world_and_resources(world, res, fallback_sz, tile_px);
        let rig_look_at_xyh = find_rig_look_at_xyh(world, res);
        let camera = CameraSnapshotV1 {
            position: [params.camera.position.x, params.camera.position.y],
            zoom: params.camera.zoom.max(1),
            zoom_steps: resolved.effective_zoom_steps,
            viewport_logical_size: [
                resolved.drawn_layout.logical_size.x,
                resolved.drawn_layout.logical_size.y,
            ],
            viewport_surface_size: [
                resolved.drawn_layout.surface_size.x,
                resolved.drawn_layout.surface_size.y,
            ],
            viewport_scale: resolved.drawn_layout.scale,
            scene_density: resolved.drawn_layout.scene_density,
            rig_look_at_xyh,
        };
        let (paused_at_frame, paused_at_fixed_tick) =
            res.get::<DebugPause>().map_or((0, 0), |dp| {
                (dp.paused_at_frame(), dp.paused_at_fixed_tick())
            });

        #[cfg(not(target_family = "wasm"))]
        let video = res.get::<rolling::FrozenClip>().and_then(|c| {
            res.get::<DebugPause>()
                .and_then(|p| c.path(p.pause_epoch()))
        });
        #[cfg(target_family = "wasm")]
        let video: Option<PathBuf> = None;
        let receipt = bundle::write_pin_with_video(
            WritePinBundleArgs {
                session_dir: &session_dir,
                session_id: &session_id,
                build,
                paused_at_frame,
                paused_at_fixed_tick,
                resolved_pin: &resolved,
                camera,
                category,
                note: &note,
                clean_frame: &clean_frame,
                clipboard: clipboard.as_ref(),
            },
            video.as_deref(),
        )?;

        let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        s.last_status = Some(format!(
            "Saved {} ({:.1} ms, ID copied)",
            receipt.comment_id, receipt.elapsed_ms
        ));
        s.saved_receipts.push(receipt.clone());
        Ok(receipt)
    }

    /// Exports `comment_id` into `<session_dir>/exports/<comment_id>.zip` using the strict
    /// [`ALLOWED_BUNDLE_FILENAMES`] allow-list.
    pub fn export_pin_zip(&self, comment_id: &str) -> Result<ZipExportReceipt, String> {
        let session_dir = self.session_dir();
        let comment_dir = session_dir.join("comments").join(comment_id);
        let out_zip = session_dir
            .join("exports")
            .join(format!("{comment_id}.zip"));
        self.export_pin_zip_to(comment_id, &comment_dir, &out_zip)
    }

    /// Exports `comment_dir` + session allow-listed files to an explicit `out_zip_path`.
    pub fn export_pin_zip_to(
        &self,
        comment_id: &str,
        comment_dir: &Path,
        out_zip_path: &Path,
    ) -> Result<ZipExportReceipt, String> {
        let session_dir = self.session_dir();
        let receipt = export_bundle_zip(comment_dir, Some(&session_dir), out_zip_path)?;
        let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        s.last_status = Some(format!(
            "Exported {}.zip ({} files)",
            comment_id,
            receipt.included_files.len()
        ));
        s.exported_zips.push(receipt.clone());
        Ok(receipt)
    }

    #[cfg(all(feature = "egui_overlay", not(target_family = "wasm")))]
    pub(crate) fn drain_egui_events(&self, ppp: f32) -> Vec<egui::Event> {
        let pending = {
            let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut s.pending_synthetic_inputs)
        };
        let mut out = Vec::new();
        for (cursor, item) in pending {
            out.extend(overlay::translate_synthetic_to_egui_events(
                cursor, ppp, &item,
            ));
        }
        out
    }
}

fn find_rig_look_at_xyh(world: &World, res: &Resources) -> Option<[f32; 3]> {
    let mut best: Option<(u32, [f32; 3])> = None;
    for (entity, rig_comp) in world.query::<(Entity, &CameraRigComponent)>().iter() {
        if best.is_none_or(|(id, _)| entity.id() < id) {
            let p = rig_comp.0.pose().look_at;
            best = Some((entity.id(), [p.x, p.y, p.z]));
        }
    }
    if let Some((_, xyh)) = best {
        return Some(xyh);
    }
    res.get::<CameraRig>().map(|r| {
        let p = r.pose().look_at;
        [p.x, p.y, p.z]
    })
}

struct DebugPinsEventInterceptor {
    controller: DebugPinsController,
}

impl DebugPinsEventInterceptor {
    fn toggle_pause_in_resources(&self, res: &mut Resources) {
        let window_occluded = res.get::<WindowResource>().is_some_and(|w| !w.visible);
        let mut dp = res.remove::<DebugPause>().unwrap_or_default();
        let now_paused = dp.toggle(res.get_mut::<Time>(), window_occluded);
        res.insert(dp);
        let mut s = self
            .controller
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        s.note_focused = false;
        if now_paused {
            s.pin_dirty = true;
            if s.pin_start_phys.is_none() {
                s.pin_start_phys = Some(s.cursor_phys);
            }
        } else {
            s.drag_start_phys = None;
            s.clean_frame = None;
            s.captured_pause_key = None;
        }
    }
}

impl PlatformEventInterceptor for DebugPinsEventInterceptor {
    fn on_window_event(
        &mut self,
        window: Option<&engine_platform::WinitWindow>,
        event: &WindowEvent,
        res: &mut Resources,
    ) -> WindowEventOutcome {
        let toggle_key = self
            .controller
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .config
            .toggle_hotkey;

        if let WindowEvent::ModifiersChanged(mods) = event {
            let mut s = self
                .controller
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            s.ctrl_held = mods.state().control_key() || mods.state().super_key();
        }

        if let WindowEvent::CursorMoved { position, .. } = event {
            let mut s = self
                .controller
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let pos = Vec2::new(position.x as f32, position.y as f32);
            s.cursor_phys = pos;
            if s.drag_start_phys.is_some() {
                s.pin_end_phys = Some(pos);
                s.pin_dirty = true;
            }
        }

        if let WindowEvent::KeyboardInput { event: kev, .. } = event
            && let PhysicalKey::Code(code) = kev.physical_key
            && code == toggle_key
        {
            if kev.state == ElementState::Pressed && !kev.repeat {
                self.toggle_pause_in_resources(res);
                return WindowEventOutcome::ConsumeAndReleaseFocus;
            }
            return WindowEventOutcome::Consume;
        }

        let paused = DebugPause::is_active(res);
        #[cfg(all(feature = "egui_overlay", not(target_family = "wasm")))]
        if let Some(win) = window {
            let egui_consumed = overlay::feed_winit_event_to_egui(win, event);
            if !paused && egui_consumed && matches!(event, WindowEvent::MouseInput { .. }) {
                return WindowEventOutcome::Consume;
            }
        }
        #[cfg(not(all(feature = "egui_overlay", not(target_family = "wasm"))))]
        let _ = window;

        if !paused {
            return WindowEventOutcome::PassThrough;
        }

        // While `DebugPause` is active, intercept pointer clicks/drags and keyboard/IME events
        // ahead of `send_event` so zero clicks or note keys reach gameplay `InputState`!
        match event {
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                #[cfg(not(all(feature = "egui_overlay", not(target_family = "wasm"))))]
                {
                    let mut s = self
                        .controller
                        .inner
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    let cur = s.cursor_phys;
                    if *state == ElementState::Pressed {
                        s.drag_start_phys = Some(cur);
                        s.pin_start_phys = Some(cur);
                        s.pin_end_phys = None;
                        s.pin_dirty = true;
                    } else if let Some(start) = s.drag_start_phys.take() {
                        if (cur - start).length() >= 4.0 {
                            s.pin_end_phys = Some(cur);
                        }
                        s.pin_dirty = true;
                    }
                }
                #[cfg(all(feature = "egui_overlay", not(target_family = "wasm")))]
                let _ = state;
                WindowEventOutcome::Consume
            }
            WindowEvent::MouseInput { .. }
            | WindowEvent::CursorMoved { .. }
            | WindowEvent::MouseWheel { .. }
            | WindowEvent::Touch(_)
            | WindowEvent::Ime(_)
            | WindowEvent::KeyboardInput { .. } => WindowEventOutcome::Consume,
            _ => WindowEventOutcome::PassThrough,
        }
    }

    fn on_synthetic_input(
        &mut self,
        input: &PlatformHookInput,
        res: &mut Resources,
    ) -> WindowEventOutcome {
        let toggle_key = self
            .controller
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .config
            .toggle_hotkey;

        if let PlatformHookInput::CursorMoved { position } = input {
            let mut s = self
                .controller
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            s.cursor_phys = *position;
            if s.drag_start_phys.is_some() {
                s.pin_end_phys = Some(*position);
                s.pin_dirty = true;
            }
        }

        if let PlatformHookInput::Key {
            key,
            pressed,
            repeat,
            ..
        } = input
            && *key == toggle_key
        {
            if *pressed && !*repeat {
                self.toggle_pause_in_resources(res);
                return WindowEventOutcome::ConsumeAndReleaseFocus;
            }
            return WindowEventOutcome::Consume;
        }

        if !DebugPause::is_active(res) {
            return WindowEventOutcome::PassThrough;
        }

        // Paused: queue for headless `egui_overlay` AND update controller draft directly so both
        // headless GPU overlay tests and non-egui unit tests work identically!
        {
            let mut s = self
                .controller
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let cursor = s.cursor_phys;
            #[cfg(all(feature = "egui_overlay", not(target_family = "wasm")))]
            s.pending_synthetic_inputs.push((cursor, input.clone()));

            match input {
                PlatformHookInput::MouseButton {
                    button: MouseButton::Left,
                    pressed,
                } => {
                    if *pressed {
                        s.drag_start_phys = Some(cursor);
                        s.pin_start_phys = Some(cursor);
                        s.pin_end_phys = None;
                        s.pin_dirty = true;
                    } else if let Some(start) = s.drag_start_phys.take() {
                        if (cursor - start).length() >= 4.0 {
                            s.pin_end_phys = Some(cursor);
                        }
                        s.pin_dirty = true;
                    }
                }
                PlatformHookInput::Key {
                    key,
                    pressed: true,
                    text,
                    ..
                } => {
                    if matches!(key, KeyCode::ControlLeft | KeyCode::ControlRight) {
                        s.ctrl_held = true;
                    } else if *key == KeyCode::Enter && s.ctrl_held {
                        s.save_requested = true;
                    } else if *key == KeyCode::Backspace && s.note_focused {
                        s.note.pop();
                    } else if s.note_focused
                        && let Some(t) = text
                    {
                        s.note.push_str(t);
                    }
                }
                PlatformHookInput::Key {
                    key: KeyCode::ControlLeft | KeyCode::ControlRight,
                    pressed: false,
                    ..
                } => {
                    s.ctrl_held = false;
                }
                PlatformHookInput::TextCommit(t) if s.note_focused => {
                    s.note.push_str(t);
                }
                _ => {}
            }
        }

        WindowEventOutcome::Consume
    }
}

/// Plugin installing `ADR-0011` `S1` local-only world-comment pinning (`DebugPause`,
/// `WindowEventHook`, clean window-size `render_to_external` capture, and `OverlayPass`).
///
/// Register `DebugPinsPlugin` **after** `RenderPlugin` so the clean-capture render system can
/// access `Renderer` on the frame `DebugPause` activates.
#[derive(Debug, Clone, Default)]
pub struct DebugPinsPlugin {
    /// Session, hotkey, build provenance, and storage configuration.
    pub config: DebugPinsConfig,
}

impl DebugPinsPlugin {
    /// Creates a `DebugPinsPlugin` with `config`.
    pub fn new(config: DebugPinsConfig) -> Self {
        Self { config }
    }
}

impl Plugin for DebugPinsPlugin {
    fn build(&self, app: &mut App) {
        let controller = DebugPinsController::new(self.config.clone());
        app.insert_resource(DebugPause::new());
        app.insert_resource(controller.clone());
        app.insert_resource(WindowEventHook::new(DebugPinsEventInterceptor {
            controller: controller.clone(),
        }));

        #[cfg(all(feature = "egui_overlay", not(target_family = "wasm")))]
        app.insert_render_resource(engine_render::OverlayPassHook::new(
            overlay::EguiDebugOverlayPass::new(),
        ));

        #[cfg(not(target_family = "wasm"))]
        rolling::install(app, &self.config);
        let post_update_ctrl = controller.clone();
        app.add_system(Stage::PostUpdate, move |world, res| {
            // Apply any HUD button click requesting pause/resume toggle.
            let toggle_req = {
                let mut s = post_update_ctrl
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let req = s.pause_toggle_requested;
                s.pause_toggle_requested = false;
                req
            };
            if toggle_req {
                let window_occluded = res.get::<WindowResource>().is_some_and(|w| !w.visible);
                let mut dp = res.remove::<DebugPause>().unwrap_or_default();
                let now_paused = dp.toggle(res.get_mut::<Time>(), window_occluded);
                res.insert(dp);
                res.send_event(engine_platform::WindowLifecycleEvent::FocusChanged(false));
                if !now_paused {
                    let mut s = post_update_ctrl
                        .inner
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    s.note_focused = false;
                    s.clean_frame = None;
                    s.captured_pause_key = None;
                }
            }

            let Some((pause_epoch, paused_at_frame, capture_pending)) =
                res.get::<DebugPause>().and_then(|dp| {
                    dp.is_paused().then_some((
                        dp.pause_epoch(),
                        dp.paused_at_frame(),
                        dp.is_capture_pending(),
                    ))
                })
            else {
                return;
            };
            if capture_pending
                && post_update_ctrl.has_clean_frame_for_pause(pause_epoch, paused_at_frame)
                && let Some(dp) = res.get_mut::<DebugPause>()
            {
                dp.clear_capture_pending();
            }

            let needs_refresh = {
                let s = post_update_ctrl
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                s.pin_dirty || s.resolved_pin.is_none()
            };
            if needs_refresh {
                let _ = post_update_ctrl.refresh_resolved_pin(world, res);
            }

            let (do_save, export_target) = {
                let mut s = post_update_ctrl
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                #[cfg(not(target_family = "wasm"))]
                let pending_clip = res
                    .get::<rolling::FrozenClip>()
                    .is_some_and(|c| c.pending(pause_epoch));
                #[cfg(target_family = "wasm")]
                let pending_clip = false;
                let save = s.save_requested && s.clean_frame.is_some() && !pending_clip;
                if save {
                    s.save_requested = false;
                }
                let exp = if !s.save_requested {
                    s.export_zip_for_id.take()
                } else {
                    None
                };
                (save, exp)
            };

            let mut newest_id: Option<String> = None;
            if do_save {
                match post_update_ctrl.save_current_pin(world, res) {
                    Ok(receipt) => newest_id = Some(receipt.comment_id),
                    Err(err) => {
                        post_update_ctrl
                            .inner
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .last_status = Some(format!("Save error: {err}"));
                    }
                }
            }

            if let Some(target_id) = export_target {
                let resolved_id = if target_id == "__LATEST__" {
                    newest_id.or_else(|| {
                        post_update_ctrl
                            .saved_receipts()
                            .last()
                            .map(|r| r.comment_id.clone())
                    })
                } else {
                    Some(target_id)
                };
                if let Some(cid) = resolved_id
                    && let Err(err) = post_update_ctrl.export_pin_zip(&cid)
                {
                    post_update_ctrl
                        .inner
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .last_status = Some(format!("Zip error: {err}"));
                }
            }
        });

        #[cfg(not(target_family = "wasm"))]
        {
            let render_ctrl = controller;
            app.add_render_system(move |render_world, res, render_res| {
                let Some((pause_epoch, paused_at_frame)) = res.get::<DebugPause>().and_then(|dp| {
                    (dp.is_paused()
                        && dp.is_capture_pending()
                        && !render_ctrl
                            .has_clean_frame_for_pause(dp.pause_epoch(), dp.paused_at_frame()))
                    .then_some((dp.pause_epoch(), dp.paused_at_frame()))
                }) else {
                    return;
                };
                let Some(renderer) = render_res.get_mut::<Renderer>() else {
                    return;
                };
                let size = res
                    .get::<WindowResource>()
                    .map_or_else(|| render_ctrl.fallback_surface_size(), |w| w.physical_size)
                    .max(UVec2::ONE);
                let format = wgpu::TextureFormat::Rgba8Unorm;
                let texture = renderer
                    .gpu()
                    .device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("engine_debug_clean_capture"),
                        size: wgpu::Extent3d {
                            width: size.x,
                            height: size.y,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::COPY_SRC,
                        view_formats: &[],
                    });
                let ext = ExternalTarget {
                    view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
                    size,
                    format,
                };
                // `render_to_external` omits `RenderPhase::DebugOverlay` (`ADR-0011` R3 Fix 3)
                // and runs strictly once per pause entry (`ADR-0011` S1 Must-Fix 1)!
                renderer.render_to_external(render_world, res, &ext);
                if let Ok(rgba) = engine_render::read_texture_rgba8(renderer.gpu(), &texture)
                    && let Ok(img) = RgbaImage::from_raw(size.x, size.y, rgba)
                {
                    render_ctrl.record_clean_frame_for_pause(pause_epoch, paused_at_frame, img);
                }
            });
        }
    }
}
