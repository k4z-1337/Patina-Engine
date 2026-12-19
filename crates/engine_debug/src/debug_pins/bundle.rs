//! Strict allow-list `comment.json` v1 schema, pure-Rust SHA-256, collision-free
//! `DBG-YYYYMMDD-<base32>` ID generator, starting-save redactor, atomic local bundle writer,
//! and clipboard provider (`ADR-0011` R3 `S1`).
//!
//! Security & privacy invariants:
//! - `0` `.env` file reads, `0` Hub tokens or credentials read or stored.
//! - `CommentJsonV1` and all nested records enforce `#[serde(deny_unknown_fields)]`.
//! - Until `S4` lands Hub publishing, `DBG-YYYYMMDD-<base32>` IDs resolve strictly on the local
//!   machine (`local_resolution_only: true`); remote collaborators use `Export Bundle (.zip)`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use web_time::{Instant, SystemTime, UNIX_EPOCH};

use crate::debug_pins::annotate::{AnnotationSpec, RgbaImage, annotate_clean_frame};
use crate::debug_pins::unproject::{
    HAssumptionSource, PinDescription, PinKind, PinSpace, ResolvedPin2d,
};

static ID_NONCE: AtomicU64 = AtomicU64::new(1);

const CROCKFORD_BASE32: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";

const FORBIDDEN_SAVE_KEY_SUBSTRINGS: &[&str] = &[
    "token",
    "secret",
    "password",
    "passwd",
    "cookie",
    "credential",
    "bearer",
    "api_key",
    "apikey",
    "private_key",
    "auth",
    "session_key",
    "env",
];

/// Tag category assigned to a world-comment pin in the overlay HUD.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PinCategory {
    /// Rendering, sprite, tile, shader, lighting, or colour defect.
    #[default]
    Visual,
    /// Camera follow, snap, bounds, shake, or zoom defect.
    Camera,
    /// Hitbox, tile blocker, trigger, or overlap defect.
    Collision,
    /// Clip playback, pivot, frame timing, or transition defect.
    Animation,
    /// HUD layout, focus, text clipping, or letterbox bar defect.
    Ui,
    /// Simulation rule, interaction, or state machine defect.
    Gameplay,
    /// Frame pacing, hitch, or draw-call spike.
    Perf,
}

impl PinCategory {
    /// Ordered list of all selectable pin categories.
    pub const ALL: [Self; 7] = [
        Self::Visual,
        Self::Camera,
        Self::Collision,
        Self::Animation,
        Self::Ui,
        Self::Gameplay,
        Self::Perf,
    ];

    /// Short HUD pill label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Visual => "visual",
            Self::Camera => "camera",
            Self::Collision => "collision",
            Self::Animation => "animation",
            Self::Ui => "ui",
            Self::Gameplay => "gameplay",
            Self::Perf => "perf",
        }
    }
}

/// Strict allow-listed build provenance in `comment.json` v1 (`ADR-0011` R3 Fix 5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuildProvenanceV1 {
    /// Git commit SHA of the engine repository (`"unknown"` when unset).
    pub engine_git_sha: String,
    /// Git commit SHA of the adopting game repository (`"unknown"` when unset).
    pub game_git_sha: String,
    /// Whether the working tree had uncommitted modifications at build time.
    pub git_dirty: bool,
    /// `"debug"` or `"release"`.
    pub build_profile: String,
}

impl Default for BuildProvenanceV1 {
    fn default() -> Self {
        Self {
            engine_git_sha: "unknown".to_owned(),
            game_git_sha: "unknown".to_owned(),
            git_dirty: false,
            build_profile: if cfg!(debug_assertions) {
                "debug".to_owned()
            } else {
                "release".to_owned()
            },
        }
    }
}

/// Strict allow-listed 2D / UI coordinate block in `comment.json` v1 (`ADR-0011` R3 Fix 4 & 5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinCoordinatesV1 {
    /// `Point` or `RegionBox`.
    pub kind: PinKind,
    /// Physical window pixel `[x, y]`.
    pub window_physical_px: [f32; 2],
    /// Logical window pixel `[x, y]`.
    pub window_logical_px: [f32; 2],
    /// Optional `[min_px, max_px]` physical coordinates for `RegionBox`.
    pub region_box_physical_px: Option<[[f32; 2]; 2]>,
    /// Sampled `SceneTarget` texel `[x, y]` (`None` when `pin_space == PinSpace::Ui`).
    pub scene_texel: Option<[i32; 2]>,
    /// Exact 2D world-plane coordinate `[x, y]` (`None` when `pin_space == PinSpace::Ui`).
    pub plane_xy: Option<[f32; 2]>,
    /// Entity/sprite foot contact `[x, y]` on the 2D world plane, if available.
    pub foot_contact_xy: Option<[f32; 2]>,
    /// Explicit height assumption `H` in world px (never `Transform.z` or `YSort::elevation`).
    pub h_assumption: f32,
    /// Provenance of `h_assumption` (`ground_zero` or `pin_describer`).
    pub h_assumption_source: HAssumptionSource,
    /// `world_space::from_plane(plane_xy, h_assumption)` (`None` when `pin_space == PinSpace::Ui`).
    pub world_xyh: Option<[f32; 3]>,
    /// Grid tile coordinate `[tile_x, tile_y]`, if in `World2d`.
    pub tile_coord: Option<[i32; 2]>,
}

/// Strict allow-listed camera & viewport snapshot in `comment.json` v1 (`ADR-0011` R3 Fix 5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraSnapshotV1 {
    /// `Camera2d::position` `[x, y]` in world pixels.
    pub position: [f32; 2],
    /// `Camera2d::zoom` (`>= 1`).
    pub zoom: u32,
    /// Active integer composite zoom steps (`0` when unzoomed).
    pub zoom_steps: u32,
    /// Logical scene size `[width, height]` in world units.
    pub viewport_logical_size: [u32; 2],
    /// Physical output surface size `[width, height]` in pixels.
    pub viewport_surface_size: [u32; 2],
    /// Integer upscale factor `S`.
    pub viewport_scale: u32,
    /// Internal `SceneTarget` density `D` (`1` or `2`).
    pub scene_density: u32,
    /// Optional `CameraRig` look-at pose `[X, Y, H]` when an `engine_camera::CameraRig` is active.
    pub rig_look_at_xyh: Option<[f32; 3]>,
}

/// Allow-listed artifact manifest entry with SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleArtifactV1 {
    /// Relative filename inside the comment or exported `.zip` bundle.
    pub filename: String,
    /// Exact byte size.
    pub bytes: u64,
    /// Lowercase 64-character hex SHA-256 digest.
    pub sha256: String,
}

/// Stable Studio scene identity, independent of transient preview ECS handles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StudioSceneRef {
    pub map: String,
    pub scene_entity_id: Option<u64>,
    /// Reason this local pin has no deterministic journal attachment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_unavailable: Option<String>,
}

/// Strict closed allow-list `comment.json` schema v1 (`ADR-0011` R3 Fix 5 & Fix 6).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommentJsonV1 {
    /// Schema version (`1`).
    pub schema_version: u32,
    /// Collision-free identifier (`DBG-YYYYMMDD-<base32>`).
    pub comment_id: String,
    /// ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`).
    pub created_at_utc: String,
    /// Local debug session directory identifier.
    pub session_id: String,
    /// Always `true` in `S1`–`S3`: reminds consumers that `DBG-` IDs resolve only on the local PC
    /// until `S4` Hub publishing lands (remote agents require `Export Bundle (.zip)`).
    pub local_resolution_only: bool,
    /// Engine & game build provenance.
    pub build: BuildProvenanceV1,
    ///Paused frame & fixed tick counters.
    pub paused_at_frame: u64,
    /// Paused fixed simulation tick counter.
    pub paused_at_fixed_tick: u64,
    /// `World2d` or `Ui`.
    pub pin_space: PinSpace,
    /// 2D / UI coordinate details (`plane_xy`, `foot_contact_xy`, `h_assumption`).
    pub pin: PinCoordinatesV1,
    /// Camera and viewport layout snapshot.
    pub camera: CameraSnapshotV1,
    /// Category pill selected in the HUD.
    pub category: PinCategory,
    /// Free-form user note text.
    pub note: String,
    /// Optional domain description supplied by the game's `PinDescriber`.
    pub describer: Option<PinDescription>,
    /// Measured local bundle save + PNG encode latency in milliseconds (`< 50 ms` design target).
    pub save_latency_ms: f64,
    /// Allow-listed bundle files and SHA-256 digests.
    pub artifacts: Vec<BundleArtifactV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub studio_scene: Option<StudioSceneRef>,
}

/// The exact `comment.json` bytes the store writes for `comment`: every door that writes the
/// file (a new bundle, an edit, an undone edit) writes these, so one digest names one state.
pub fn comment_json_bytes(comment: &CommentJsonV1) -> Result<Vec<u8>, String> {
    serde_json::to_vec_pretty(comment).map_err(|e| format!("failed serializing comment.json: {e}"))
}

/// Abstraction over system clipboard copy so tests remain hermetic and CI-safe.
pub trait ClipboardProvider: Send + Sync + 'static {
    /// Copies `text` to the clipboard.
    fn set_text(&self, text: &str) -> Result<(), String>;
}

/// In-memory clipboard used by unit and headless GPU tests.
#[derive(Debug, Clone, Default)]
pub struct MemoryClipboard {
    last: Arc<Mutex<Option<String>>>,
}

impl MemoryClipboard {
    /// Creates an empty [`MemoryClipboard`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the most recently copied string, if any.
    pub fn get_text(&self) -> Option<String> {
        self.last.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl ClipboardProvider for MemoryClipboard {
    fn set_text(&self, text: &str) -> Result<(), String> {
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = Some(text.to_owned());
        Ok(())
    }
}

/// Native OS clipboard helper (`clip.exe` on Windows; best-effort `pbcopy`/`wl-copy`/`xclip` on Unix).
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClipboard;

impl ClipboardProvider for SystemClipboard {
    fn set_text(&self, text: &str) -> Result<(), String> {
        #[cfg(target_os = "windows")]
        {
            use std::io::Write;
            use std::os::windows::process::CommandExt;
            use std::process::{Command, Stdio};
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            let mut child = Command::new("clip")
                .creation_flags(CREATE_NO_WINDOW)
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| format!("failed to spawn clip.exe: {e}"))?;
            if let Some(mut stdin) = child.stdin.take() {
                stdin
                    .write_all(text.as_bytes())
                    .map_err(|e| format!("failed writing to clip.exe: {e}"))?;
            }
            let status = child
                .wait()
                .map_err(|e| format!("clip.exe wait failed: {e}"))?;
            if status.success() {
                Ok(())
            } else {
                Err(format!("clip.exe exited with {status}"))
            }
        }
        #[cfg(all(not(target_os = "windows"), not(target_family = "wasm")))]
        {
            use std::io::Write;
            use std::process::{Command, Stdio};
            for (bin, args) in [
                ("pbcopy", &[][..]),
                ("wl-copy", &[][..]),
                ("xclip", &["-selection", "clipboard"][..]),
            ] {
                if let Ok(mut child) = Command::new(bin)
                    .args(args)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                {
                    if let Some(mut stdin) = child.stdin.take() {
                        let _ = stdin.write_all(text.as_bytes());
                    }
                    if child.wait().is_ok_and(|s| s.success()) {
                        return Ok(());
                    }
                }
            }
            // Non-fatal on headless Linux servers without an X11/Wayland clipboard daemon.
            Ok(())
        }
        #[cfg(target_family = "wasm")]
        {
            let _ = text;
            Ok(())
        }
    }
}

/// Receipt returned after atomically saving a local pin bundle.
#[derive(Debug, Clone)]
pub struct SavedPinReceipt {
    /// Generated `DBG-YYYYMMDD-<base32>` identifier.
    pub comment_id: String,
    /// Local directory `<session_dir>/comments/<comment_id>/`.
    pub comment_dir: PathBuf,
    /// Parent `<session_dir>` directory.
    pub session_dir: PathBuf,
    /// Parsed allow-listed `comment.json` payload written to disk.
    pub comment: CommentJsonV1,
    /// Wall-clock duration of the local save + clipboard operation in milliseconds.
    pub elapsed_ms: f64,
}

/// Generates a collision-free `DBG-YYYYMMDD-<base32>` identifier (`6` Crockford Base32 chars).
pub fn generate_comment_id(unix_secs: u64) -> String {
    let (year, month, day, _, _, _) = unix_secs_to_utc_ymd_hms(unix_secs);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    #[cfg(not(target_family = "wasm"))]
    let pid = u64::from(std::process::id());
    #[cfg(target_family = "wasm")]
    let pid = 0x5741_534Du64;
    let seq = ID_NONCE.fetch_add(1, Ordering::Relaxed);
    let mixed = splitmix64(
        unix_secs
            ^ nanos.rotate_left(17)
            ^ pid.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ seq.wrapping_mul(0xBF58_476D_1CE4_E5B9),
    );

    let mut suffix = [0u8; 6];
    let mut v = mixed;
    for slot in &mut suffix {
        *slot = CROCKFORD_BASE32[(v & 0x1F) as usize];
        v >>= 5;
    }
    let suffix_str = std::str::from_utf8(&suffix).unwrap_or("000000");
    format!("DBG-{year:04}{month:02}{day:02}-{suffix_str}")
}

/// Validates that `id` matches `^DBG-\d{8}-[0-9A-HJ-NP-TV-Z]{6}$`.
pub fn is_valid_comment_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    if bytes.len() != 19 || &bytes[0..4] != b"DBG-" || bytes[12] != b'-' {
        return false;
    }
    bytes[4..12].iter().all(u8::is_ascii_digit)
        && bytes[13..19].iter().all(|b| CROCKFORD_BASE32.contains(b))
}

/// Copies only `allowed_keys` from `raw_save` (and strips any key matching credential/secret
/// substrings), producing a redacted JSON object suitable for `starting_save_redacted.json`.
pub fn redact_save_json(raw_save: &Value, allowed_keys: &[&str]) -> Value {
    let allow: BTreeSet<&str> = allowed_keys.iter().copied().collect();
    let mut out = Map::new();
    if let Some(obj) = raw_save.as_object() {
        for (k, v) in obj {
            let lower = k.to_ascii_lowercase();
            let forbidden = FORBIDDEN_SAVE_KEY_SUBSTRINGS
                .iter()
                .any(|sub| lower.contains(sub));
            if !forbidden && allow.contains(k.as_str()) {
                out.insert(k.clone(), strip_forbidden_nested(v));
            }
        }
    }
    Value::Object(out)
}

fn strip_forbidden_nested(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut clean = Map::new();
            for (k, v) in map {
                let lower = k.to_ascii_lowercase();
                if !FORBIDDEN_SAVE_KEY_SUBSTRINGS
                    .iter()
                    .any(|sub| lower.contains(sub))
                {
                    clean.insert(k.clone(), strip_forbidden_nested(v));
                }
            }
            Value::Object(clean)
        }
        Value::Array(items) => Value::Array(items.iter().map(strip_forbidden_nested).collect()),
        other => other.clone(),
    }
}

/// Resolves the local Patina debug data root (`%LOCALAPPDATA%\Patina` on Windows,
/// `$XDG_DATA_HOME/patina` or `$HOME/.local/share/patina` on Unix/macOS) without reading any `.env`.
pub fn resolve_default_data_root() -> PathBuf {
    #[cfg(not(target_family = "wasm"))]
    {
        if cfg!(target_os = "windows")
            && let Ok(local_app_data) = std::env::var("LOCALAPPDATA")
            && !local_app_data.trim().is_empty()
        {
            return PathBuf::from(local_app_data).join("Patina");
        }
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME")
            && !xdg.trim().is_empty()
        {
            return PathBuf::from(xdg).join("patina");
        }
        if let Ok(home) = std::env::var("HOME")
            && !home.trim().is_empty()
        {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("patina");
        }
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA")
            && !local_app_data.trim().is_empty()
        {
            return PathBuf::from(local_app_data).join("Patina");
        }
        std::env::temp_dir().join("patina")
    }
    #[cfg(target_family = "wasm")]
    {
        PathBuf::from("patina")
    }
}

/// Input arguments for [`write_local_pin_bundle`].
pub struct WritePinBundleArgs<'a> {
    /// Root session directory `<data_root>/debug-sessions/<session_id>`.
    pub session_dir: &'a Path,
    /// Session slug.
    pub session_id: &'a str,
    /// Build provenance.
    pub build: BuildProvenanceV1,
    /// Frame counter when paused.
    pub paused_at_frame: u64,
    /// Fixed simulation tick counter when paused.
    pub paused_at_fixed_tick: u64,
    /// Resolved 2D / UI pin coordinates and describer info.
    pub resolved_pin: &'a ResolvedPin2d,
    /// Camera & viewport snapshot.
    pub camera: CameraSnapshotV1,
    /// Selected pin category.
    pub category: PinCategory,
    /// User note text.
    pub note: &'a str,
    /// Clean window-size capture without `DebugOverlay`.
    pub clean_frame: &'a RgbaImage,
    /// Clipboard target receiving the generated `DBG-YYYYMMDD-<base32>` ID.
    pub clipboard: &'a dyn ClipboardProvider,
}

/// Atomically writes `frame_clean.png`, `frame_annotated.png`, and strict allow-listed
/// `comment.json` under `<session_dir>/comments/<DBG-ID>/` and copies `<DBG-ID>` to `clipboard`.
pub fn write_local_pin_bundle(args: WritePinBundleArgs<'_>) -> Result<SavedPinReceipt, String> {
    write_pin_with_video(args, None)
}

pub(super) fn write_pin_with_video(
    args: WritePinBundleArgs<'_>,
    video: Option<&Path>,
) -> Result<SavedPinReceipt, String> {
    write_bundle(args, video, None)
}
/// Save a 20 Hz Studio preview pin using the same strict atomic bundle and journal prefix.
pub fn write_studio_pin_bundle(
    args: WritePinBundleArgs<'_>,
    scene: StudioSceneRef,
) -> Result<SavedPinReceipt, String> {
    write_bundle(args, None, Some(scene))
}
fn write_bundle(
    args: WritePinBundleArgs<'_>,
    video: Option<&Path>,
    studio_scene: Option<StudioSceneRef>,
) -> Result<SavedPinReceipt, String> {
    let started = Instant::now();
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let comment_id = generate_comment_id(now_secs);
    let created_at_utc = format_utc_iso8601(now_secs);

    let badge_text = match args.resolved_pin.plane_xy {
        Some([px, py]) => format!(
            "{} | ({:.1}, {:.1}) H={:.1}",
            comment_id, px, py, args.resolved_pin.h_assumption
        ),
        None => format!(
            "{} | UI ({:.0}, {:.0})",
            comment_id,
            args.resolved_pin.window_physical_px[0],
            args.resolved_pin.window_physical_px[1]
        ),
    };
    let annotation_spec = AnnotationSpec {
        kind: args.resolved_pin.kind,
        anchor_px: args.resolved_pin.window_physical_px,
        region_box_px: args.resolved_pin.region_box_physical_px,
        hit_aabb_px: args.resolved_pin.sprite_hit.as_ref().map(|h| h.screen_aabb),
        foot_contact_px: args
            .resolved_pin
            .sprite_hit
            .as_ref()
            .map(|h| h.foot_contact_screen_px),
        badge_text,
    };
    let annotated_frame = annotate_clean_frame(args.clean_frame, &annotation_spec);

    let clean_png = args.clean_frame.encode_png()?;
    let annotated_png = annotated_frame.encode_png()?;

    let comments_root = args.session_dir.join("comments");
    std::fs::create_dir_all(&comments_root).map_err(|e| {
        format!(
            "failed creating comments dir {}: {e}",
            comments_root.display()
        )
    })?;

    let nonce = ID_NONCE.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = comments_root.join(format!(".tmp-{comment_id}-{nonce}"));
    let final_dir = comments_root.join(&comment_id);
    std::fs::create_dir_all(&tmp_dir)
        .map_err(|e| format!("failed creating temp bundle dir {}: {e}", tmp_dir.display()))?;

    let write_result = (|| -> Result<CommentJsonV1, String> {
        let clean_path = tmp_dir.join("frame_clean.png");
        let annotated_path = tmp_dir.join("frame_annotated.png");
        std::fs::write(&clean_path, &clean_png)
            .map_err(|e| format!("failed writing frame_clean.png: {e}"))?;
        std::fs::write(&annotated_path, &annotated_png)
            .map_err(|e| format!("failed writing frame_annotated.png: {e}"))?;

        let mut artifacts = vec![
            BundleArtifactV1 {
                filename: "frame_clean.png".to_owned(),
                bytes: clean_png.len() as u64,
                sha256: sha256_hex(&clean_png),
            },
            BundleArtifactV1 {
                filename: "frame_annotated.png".to_owned(),
                bytes: annotated_png.len() as u64,
                sha256: sha256_hex(&annotated_png),
            },
        ];

        if let Some(source) = video {
            let bytes = std::fs::read(source).map_err(|e| e.to_string())?;
            let filename = "clip_30s.mp4";
            std::fs::write(tmp_dir.join(filename), &bytes).map_err(|e| e.to_string())?;
            artifacts.push(BundleArtifactV1 {
                filename: filename.into(),
                bytes: bytes.len() as u64,
                sha256: sha256_hex(&bytes),
            });
        }

        // Reference session-level allow-listed files by exact byte length and SHA-256 up to this
        // pause point WITHOUT copying them into `comments/<DBG-ID>/` (`ADR-0011` S1 Must-Fix 4).
        // `Export Bundle (.zip)` slices `0..bytes` from `session_dir` and verifies `sha256` on export.
        let has_replay = studio_scene
            .as_ref()
            .is_none_or(|s| s.replay_unavailable.is_none());
        for session_file in ["session_journal.jsonl", "starting_save_redacted.json"]
            .into_iter()
            .filter(|_| has_replay)
        {
            let src = args.session_dir.join(session_file);
            if src.is_file() {
                let bytes = std::fs::read(&src)
                    .map_err(|e| format!("failed reading {session_file}: {e}"))?;
                artifacts.push(BundleArtifactV1 {
                    filename: session_file.to_owned(),
                    bytes: bytes.len() as u64,
                    sha256: sha256_hex(&bytes),
                });
            }
        }

        let elapsed_so_far_ms = started.elapsed().as_secs_f64() * 1000.0;
        let comment = CommentJsonV1 {
            schema_version: 1,
            comment_id: comment_id.clone(),
            created_at_utc,
            session_id: args.session_id.to_owned(),
            local_resolution_only: true,
            build: args.build,
            paused_at_frame: args.paused_at_frame,
            paused_at_fixed_tick: args.paused_at_fixed_tick,
            pin_space: args.resolved_pin.pin_space,
            pin: PinCoordinatesV1 {
                kind: args.resolved_pin.kind,
                window_physical_px: args.resolved_pin.window_physical_px,
                window_logical_px: args.resolved_pin.window_logical_px,
                region_box_physical_px: args.resolved_pin.region_box_physical_px,
                scene_texel: args.resolved_pin.scene_texel,
                plane_xy: args.resolved_pin.plane_xy,
                foot_contact_xy: args.resolved_pin.foot_contact_xy,
                h_assumption: args.resolved_pin.h_assumption,
                h_assumption_source: args.resolved_pin.h_assumption_source,
                world_xyh: args.resolved_pin.world_xyh,
                tile_coord: args.resolved_pin.tile_coord,
            },
            camera: args.camera,
            category: args.category,
            note: args.note.to_owned(),
            describer: args.resolved_pin.describer.clone(),
            save_latency_ms: elapsed_so_far_ms,
            artifacts,
            studio_scene,
        };

        let json_bytes = comment_json_bytes(&comment)?;
        std::fs::write(tmp_dir.join("comment.json"), &json_bytes)
            .map_err(|e| format!("failed writing comment.json: {e}"))?;
        std::fs::rename(&tmp_dir, &final_dir).map_err(|e| {
            format!(
                "failed atomic rename {} -> {}: {e}",
                tmp_dir.display(),
                final_dir.display()
            )
        })?;
        Ok(comment)
    })();

    let comment = match write_result {
        Ok(c) => c,
        Err(err) => {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            return Err(err);
        }
    };

    let _ = args.clipboard.set_text(&comment_id);
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

    Ok(SavedPinReceipt {
        comment_id,
        comment_dir: final_dir,
        session_dir: args.session_dir.to_path_buf(),
        comment,
        elapsed_ms,
    })
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Formats Unix epoch seconds into `YYYY-MM-DDTHH:MM:SSZ` using Howard Hinnant's civil-from-days.
pub fn format_utc_iso8601(unix_secs: u64) -> String {
    let (y, m, d, hh, mm, ss) = unix_secs_to_utc_ymd_hms(unix_secs);
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

fn unix_secs_to_utc_ymd_hms(unix_secs: u64) -> (i32, u32, u32, u32, u32, u32) {
    let days = (unix_secs / 86_400) as i64;
    let rem = (unix_secs % 86_400) as u32;
    let hh = rem / 3_600;
    let mm = (rem % 3_600) / 60;
    let ss = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (y + i64::from(m <= 2)) as i32;
    (year, m, d, hh, mm, ss)
}

// ---------------- Pure-Rust FIPS 180-4 SHA-256 (`#![forbid(unsafe_code)]`) ----------------

pub use engine_core::digest::{sha256_bytes, sha256_hex};
