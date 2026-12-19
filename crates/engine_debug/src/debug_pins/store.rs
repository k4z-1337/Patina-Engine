//! Shared project-scoped local world-comment pin store (`DBG-YYYYMMDD-<base32>`).
//!
//! Used identically by Studio's Comments dock and `patina-mcp` so human and agent edits,
//! lookups by copied bug ID, and allow-listed `.zip` bundle exports operate on one local store.
//!
//! Layout, under the local debugger data root (never inside the project):
//! `debug-sessions/<session>/comments/<DBG-ID>/` holds each live pin, and
//! `debug-sessions/<session>/comments-trash/<DBG-ID>/` each pin moved to Trash. A move to Trash
//! and a restore are one directory rename within the session, so the ID, `comment.json` and
//! every artifact stay byte for byte as they were. Only [`list_trashed_pins`],
//! [`find_trashed_pin`], [`locate_project_pin`] and the restore functions read
//! `comments-trash`; listing, finding, exporting and replaying read `comments` alone, as older
//! Patina does, so the Trash is invisible to them by construction. The folder is local
//! debugger data, not a project file, so it has no format version or upgrade step.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

pub use super::bundle::comment_json_bytes;
use super::bundle::{
    CommentJsonV1, PinCategory, is_valid_comment_id, resolve_default_data_root, sha256_hex,
};
use super::history::{PinRefusal, PinText};
use super::zip_export::{ZipExportReceipt, export_bundle_zip};

/// The folder of a session that holds its live pins.
pub const LIVE_DIR: &str = "comments";

/// The folder of a session that holds its pins moved to Trash.
pub const TRASH_DIR: &str = "comments-trash";

/// The largest `comment.json`, in bytes, the store digests: a policy cap, raised by decision.
pub const MAX_COMMENT_JSON_BYTES: u64 = 1 << 20;

/// The longest pin note, in bytes after trimming, that the store keeps.
pub const MAX_NOTE_BYTES: usize = 4096;

/// One validated local world-comment pin stored under `<data_root>/debug-sessions/<session>/comments/<id>`.
#[derive(Debug, Clone)]
pub struct StoredPin {
    /// Directory containing `comment.json` and frame PNGs.
    pub comment_dir: PathBuf,
    /// Owning debug session directory containing `session_journal.jsonl` and `starting_save_redacted.json`.
    pub session_dir: PathBuf,
    /// Validated `comment.json` payload.
    pub comment: CommentJsonV1,
}

impl StoredPin {
    /// True when the pin references a recorded fixed-tick replay journal.
    pub fn has_replay(&self) -> bool {
        self.comment
            .artifacts
            .iter()
            .any(|a| a.filename == "session_journal.jsonl")
    }

    /// True when Studio Play recorded the pin's journal: its starting save carries
    /// `studio_project_digest`, so `patina-studio --verify-replay` replays it. Otherwise an
    /// agent's isolated debugger (`debug_session`) recorded it. Both doors' Verify replay pick
    /// their verifier by this one test, so they give one pin one verdict.
    pub fn is_studio_play(&self) -> bool {
        [
            self.session_dir.join("starting_save_redacted.json"),
            self.comment_dir.join("starting_save_redacted.json"),
        ]
        .into_iter()
        .find(|p| p.is_file())
        .and_then(|p| fs::read(p).ok())
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .is_some_and(|v| v.get("studio_project_digest").is_some())
    }
}

/// Resolves the local debugger data root, honouring `PATINA_DEBUG_DATA_ROOT` when set.
pub fn resolve_data_root() -> PathBuf {
    std::env::var_os("PATINA_DEBUG_DATA_ROOT")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(resolve_default_data_root)
}

/// Deterministic project-scoped session directory prefix (`studio-<sha256[..20]>-`).
pub fn studio_project_prefix(project_root: &Path) -> String {
    let normalized = project_root
        .canonicalize()
        .unwrap_or_else(|_| project_root.to_path_buf());
    format!(
        "studio-{}-",
        &sha256_hex(normalized.to_string_lossy().as_bytes())[..20]
    )
}

/// Lists all validated Studio/MCP world-comment pins for `project_root`, sorted newest-first.
pub fn list_project_pins(data_root: &Path, project_root: &Path) -> Result<Vec<StoredPin>, String> {
    list_in(data_root, project_root, LIVE_DIR)
}

/// Lists the project's pins in Trash, checked as [`list_project_pins`] checks live ones.
pub fn list_trashed_pins(data_root: &Path, project_root: &Path) -> Result<Vec<StoredPin>, String> {
    list_in(data_root, project_root, TRASH_DIR)
}

/// The validated pins in each project session's `dir` folder, sorted newest-first.
fn list_in(data_root: &Path, project_root: &Path, dir: &str) -> Result<Vec<StoredPin>, String> {
    let prefix = studio_project_prefix(project_root);
    let sessions_dir = data_root.join("debug-sessions");
    let sessions = match fs::read_dir(&sessions_dir) {
        Ok(v) => v,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e.to_string()),
    };
    let mut out = Vec::new();
    for ses in sessions
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with(&prefix))
    {
        if !ses.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        let session_dir = ses.path();
        let Ok(children) = fs::read_dir(session_dir.join(dir)) else {
            continue;
        };
        for entry in children.flatten() {
            let id = entry.file_name().to_string_lossy().into_owned();
            if !entry.file_type().is_ok_and(|t| t.is_dir()) || !is_valid_comment_id(&id) {
                continue;
            }
            let comment_dir = entry.path();
            if let Ok(f) = File::open(comment_dir.join("comment.json"))
                && let Ok(comment) = serde_json::from_reader::<_, CommentJsonV1>(f)
                && comment.comment_id == id
                && comment.session_id == ses.file_name().to_string_lossy()
                && comment.studio_scene.is_some()
            {
                out.push(StoredPin {
                    comment_dir,
                    session_dir: session_dir.clone(),
                    comment,
                });
            }
        }
    }
    out.sort_by(|a, b| {
        b.comment
            .created_at_utc
            .cmp(&a.comment.created_at_utc)
            .then_with(|| b.comment.comment_id.cmp(&a.comment.comment_id))
    });
    Ok(out)
}

/// Resolves one local world-comment pin for `project_root` by its copied `DBG-YYYYMMDD-<base32>` ID.
pub fn find_project_pin(
    data_root: &Path,
    project_root: &Path,
    comment_id: &str,
) -> Result<StoredPin, String> {
    if !is_valid_comment_id(comment_id) {
        return Err(format!("invalid debugger comment ID `{comment_id}`"));
    }
    list_project_pins(data_root, project_root)?
        .into_iter()
        .find(|p| p.comment.comment_id == comment_id)
        .ok_or_else(|| format!("debugger pin `{comment_id}` not found in local project sessions"))
}

/// Resolves one pin in the project's Trash by its ID.
pub fn find_trashed_pin(
    data_root: &Path,
    project_root: &Path,
    comment_id: &str,
) -> Result<StoredPin, String> {
    if !is_valid_comment_id(comment_id) {
        return Err(format!("invalid debugger comment ID `{comment_id}`"));
    }
    list_trashed_pins(data_root, project_root)?
        .into_iter()
        .find(|p| p.comment.comment_id == comment_id)
        .ok_or_else(|| format!("debugger pin `{comment_id}` is not in the project's Trash"))
}

/// Where a pin is: live, in Trash, in both (which no move leaves, so it was copied by hand),
/// or nowhere in this project.
#[derive(Debug, Clone)]
pub enum PinPlace {
    Live(StoredPin),
    Trashed(StoredPin),
    Both,
    Absent,
}

/// Where the pin `comment_id` of `project_root` is, reading live pins and the Trash.
pub fn locate_project_pin(
    data_root: &Path,
    project_root: &Path,
    comment_id: &str,
) -> Result<PinPlace, String> {
    if !is_valid_comment_id(comment_id) {
        return Err(format!("invalid debugger comment ID `{comment_id}`"));
    }
    let pick = |pins: Vec<StoredPin>| {
        pins.into_iter()
            .find(|p| p.comment.comment_id == comment_id)
    };
    let live = pick(list_project_pins(data_root, project_root)?);
    let trashed = pick(list_trashed_pins(data_root, project_root)?);
    Ok(match (live, trashed) {
        (Some(pin), None) => PinPlace::Live(pin),
        (None, Some(pin)) => PinPlace::Trashed(pin),
        (Some(_), Some(_)) => PinPlace::Both,
        (None, None) => PinPlace::Absent,
    })
}

/// The SHA-256 of the pin's `comment.json` as it is on disk, refused past
/// [`MAX_COMMENT_JSON_BYTES`] before more than that is read.
pub fn comment_digest(comment_dir: &Path) -> Result<String, String> {
    comment_bytes(comment_dir).map(|bytes| sha256_hex(&bytes))
}

/// The pin's `comment.json` bytes as they are on disk, refused past [`MAX_COMMENT_JSON_BYTES`]
/// before more than that is read.
pub(super) fn comment_bytes(comment_dir: &Path) -> Result<Vec<u8>, String> {
    let path = comment_dir.join("comment.json");
    let len = fs::metadata(&path)
        .map_err(|e| format!("failed reading {}: {e}", path.display()))?
        .len();
    if len > MAX_COMMENT_JSON_BYTES {
        return Err(format!(
            "comment.json is {len} bytes, over the {MAX_COMMENT_JSON_BYTES}-byte cap"
        ));
    }
    let mut bytes = Vec::new();
    File::open(&path)
        .and_then(|f| {
            f.take(MAX_COMMENT_JSON_BYTES.saturating_add(1))
                .read_to_end(&mut bytes)
        })
        .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
    if u64::try_from(bytes.len()).map_or(true, |n| n > MAX_COMMENT_JSON_BYTES) {
        return Err(format!(
            "comment.json grew past the {MAX_COMMENT_JSON_BYTES}-byte cap while it was read"
        ));
    }
    Ok(bytes)
}

/// Replaces the `comment.json` in `comment_dir` with `comment`'s bytes atomically (a temporary
/// file, then a rename) and returns the bytes written.
pub(super) fn replace_comment_json(
    comment_dir: &Path,
    comment: &CommentJsonV1,
) -> Result<Vec<u8>, String> {
    let bytes = comment_json_bytes(comment)?;
    replace_comment_bytes(comment_dir, &bytes)?;
    Ok(bytes)
}

/// Replaces the `comment.json` in `comment_dir` with exactly `bytes`, atomically (a temporary
/// file, then a rename).
pub(super) fn replace_comment_bytes(comment_dir: &Path, bytes: &[u8]) -> Result<(), String> {
    let target = comment_dir.join("comment.json");
    let tmp = comment_dir.join(format!(".comment.json.tmp-{}", std::process::id()));
    fs::write(&tmp, bytes).map_err(|e| format!("failed writing temp comment.json: {e}"))?;
    fs::rename(&tmp, &target).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("failed replacing comment.json: {e}")
    })
}

/// Updates `note` and/or `category` on an existing local pin atomically, preserving its ID,
/// coordinates, provenance, and verified artifact digests. Returns the pin as written and the
/// note and category it replaced.
pub fn edit_project_pin(
    data_root: &Path,
    project_root: &Path,
    comment_id: &str,
    note: Option<&str>,
    category: Option<PinCategory>,
) -> Result<(StoredPin, PinText), String> {
    let (stored, before) =
        preview_edit_project_pin(data_root, project_root, comment_id, note, category)?;
    replace_comment_json(&stored.comment_dir, &stored.comment)?;
    Ok((stored, before))
}

/// The pin [`edit_project_pin`] would leave, and the text it would replace, checked the same
/// way, with nothing written.
pub fn preview_edit_project_pin(
    data_root: &Path,
    project_root: &Path,
    comment_id: &str,
    note: Option<&str>,
    category: Option<PinCategory>,
) -> Result<(StoredPin, PinText), String> {
    let mut stored = find_project_pin(data_root, project_root, comment_id)?;
    let before = PinText::of(&stored.comment);
    if note.is_none() && category.is_none() {
        return Err("provide a new note or category to edit a pin".into());
    }
    if let Some(text) = note {
        stored.comment.note = checked_note(text)?.to_owned();
    }
    if let Some(cat) = category {
        stored.comment.category = cat;
    }
    Ok((stored, before))
}

/// The trimmed note every door keeps: 1 to [`MAX_NOTE_BYTES`] bytes.
pub(super) fn checked_note(text: &str) -> Result<&str, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("pin note cannot be empty".into());
    }
    if trimmed.len() > MAX_NOTE_BYTES {
        return Err(format!("pin note exceeds {MAX_NOTE_BYTES} bytes"));
    }
    Ok(trimmed)
}

/// A checked move of one pin between its session's live folder and its Trash.
#[derive(Debug, Clone)]
pub struct PinMove {
    /// The pin where it is now.
    pub pin: StoredPin,
    /// Its directory after the move.
    pub to: PathBuf,
}

impl PinMove {
    /// The pin as the move leaves it: the same ID, bytes and session, in its new folder.
    pub fn moved(&self) -> StoredPin {
        StoredPin {
            comment_dir: self.to.clone(),
            ..self.pin.clone()
        }
    }
}

fn invalid_id(id: &str) -> PinRefusal {
    PinRefusal::new(
        "invalid_arguments",
        "id",
        format!("`{id}` is not a DBG-* pin ID"),
        "DBG-YYYYMMDD- and 6 Crockford base32 characters",
        id,
        "Copy the ID from debug_pins list.",
    )
}

/// A store read or write that failed for a reason outside the request.
pub(super) fn store_failed(e: String) -> PinRefusal {
    PinRefusal::new(
        "debug_pin_error",
        "id",
        "The local pin store could not be read or written.",
        "a readable, writable local data folder",
        e,
        "Check local data permissions.",
    )
}

/// Where `id` is, refused plainly when the ID is malformed or the store cannot be read.
pub(super) fn place_of(
    data_root: &Path,
    project_root: &Path,
    id: &str,
) -> Result<PinPlace, PinRefusal> {
    if !is_valid_comment_id(id) {
        return Err(invalid_id(id));
    }
    locate_project_pin(data_root, project_root, id).map_err(store_failed)
}

pub(super) fn not_found(id: &str) -> PinRefusal {
    PinRefusal::new(
        "pin_not_found",
        "id",
        format!("No pin {id} in this project's local sessions or their Trash"),
        "a pin of this project",
        "absent",
        "Call debug_pins(op=\"list\") first.",
    )
}

/// `pin_trashed`: pin `id` is in Trash, where only restore, undo and redo reach it.
pub fn in_trash(id: &str) -> PinRefusal {
    PinRefusal::new(
        "pin_trashed",
        "id",
        format!("Pin {id} is in Trash"),
        "a live pin",
        "in Trash",
        "Restore it from Trash first.",
    )
}

fn pin_exists(id: &str, message: String, got: &str) -> PinRefusal {
    PinRefusal::new(
        "pin_exists",
        "id",
        message,
        format!("{id} in only one place"),
        got,
        "Read the pin with debug_pins list (include_trashed) and remove the stray copy by hand.",
    )
}

pub(super) fn in_both(id: &str) -> PinRefusal {
    pin_exists(
        id,
        format!("Pin {id} is both live and in Trash, so neither copy is moved"),
        "live and in Trash",
    )
}

/// Whether anything, a directory or a stray file, is at `path`.
fn occupied(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok()
}

/// The move [`trash_project_pin`] would make, checked the same way, with nothing written.
pub fn preview_trash_project_pin(
    data_root: &Path,
    project_root: &Path,
    comment_id: &str,
) -> Result<PinMove, PinRefusal> {
    let pin = match place_of(data_root, project_root, comment_id)? {
        PinPlace::Live(pin) => pin,
        PinPlace::Trashed(_) => return Err(in_trash(comment_id)),
        PinPlace::Both => return Err(in_both(comment_id)),
        PinPlace::Absent => return Err(not_found(comment_id)),
    };
    let to = pin.session_dir.join(TRASH_DIR).join(comment_id);
    if occupied(&to) {
        return Err(pin_exists(
            comment_id,
            format!("Something is already at {} in Trash", to.display()),
            "an entry in Trash with this ID",
        ));
    }
    Ok(PinMove { pin, to })
}

/// Moves a live pin to its session's Trash with one directory rename. Its ID and bytes stay.
pub fn trash_project_pin(
    data_root: &Path,
    project_root: &Path,
    comment_id: &str,
) -> Result<StoredPin, PinRefusal> {
    let planned = preview_trash_project_pin(data_root, project_root, comment_id)?;
    let trash = planned.pin.session_dir.join(TRASH_DIR);
    fs::create_dir_all(&trash)
        .map_err(|e| store_failed(format!("failed creating {}: {e}", trash.display())))?;
    move_pin(&planned)
}

/// The move [`restore_project_pin`] would make, checked the same way, with nothing written.
pub fn preview_restore_project_pin(
    data_root: &Path,
    project_root: &Path,
    comment_id: &str,
) -> Result<PinMove, PinRefusal> {
    let pin = match place_of(data_root, project_root, comment_id)? {
        PinPlace::Trashed(pin) => pin,
        PinPlace::Live(_) => {
            return Err(pin_exists(
                comment_id,
                format!("Pin {comment_id} is live, not in Trash"),
                "live",
            ));
        }
        PinPlace::Both => return Err(in_both(comment_id)),
        PinPlace::Absent => return Err(not_found(comment_id)),
    };
    let to = pin.session_dir.join(LIVE_DIR).join(comment_id);
    if occupied(&to) {
        return Err(pin_exists(
            comment_id,
            format!("Something is already at {}", to.display()),
            "a live entry with this ID",
        ));
    }
    Ok(PinMove { pin, to })
}

/// Moves a pin back from its session's Trash with one directory rename. Its ID and bytes stay.
pub fn restore_project_pin(
    data_root: &Path,
    project_root: &Path,
    comment_id: &str,
) -> Result<StoredPin, PinRefusal> {
    let planned = preview_restore_project_pin(data_root, project_root, comment_id)?;
    let live = planned.pin.session_dir.join(LIVE_DIR);
    fs::create_dir_all(&live)
        .map_err(|e| store_failed(format!("failed creating {}: {e}", live.display())))?;
    move_pin(&planned)
}

/// The one rename of a checked move; the destination is checked again just before it.
fn move_pin(planned: &PinMove) -> Result<StoredPin, PinRefusal> {
    let id = &planned.pin.comment.comment_id;
    if occupied(&planned.to) {
        return Err(pin_exists(
            id,
            format!(
                "Something appeared at {} before the move",
                planned.to.display()
            ),
            "an entry with this ID at the destination",
        ));
    }
    fs::rename(&planned.pin.comment_dir, &planned.to).map_err(|e| {
        store_failed(format!(
            "failed moving {} to {}: {e}",
            planned.pin.comment_dir.display(),
            planned.to.display()
        ))
    })?;
    Ok(planned.moved())
}

/// Exports the allow-listed, privacy-verified `.zip` bundle for `comment_id`.
pub fn export_project_pin_zip(
    data_root: &Path,
    project_root: &Path,
    comment_id: &str,
) -> Result<ZipExportReceipt, String> {
    let stored = find_project_pin(data_root, project_root, comment_id)?;
    let out = stored
        .session_dir
        .join("exports")
        .join(format!("{}.zip", stored.comment.comment_id));
    export_bundle_zip(&stored.comment_dir, Some(&stored.session_dir), &out)
}

#[cfg(test)]
pub(super) mod fixture {
    //! Pins written as Studio writes them, in a throwaway data root.
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{StoredPin, studio_project_prefix};
    use crate::debug_pins::annotate::RgbaImage;
    use crate::debug_pins::bundle::{
        BuildProvenanceV1, CameraSnapshotV1, MemoryClipboard, PinCategory, StudioSceneRef,
        WritePinBundleArgs, write_studio_pin_bundle,
    };
    use crate::debug_pins::unproject::unproject_2d_pin;

    static NEXT: AtomicU64 = AtomicU64::new(1);

    /// A data root and a project root under the system temp folder, removed on drop.
    pub(crate) struct Roots {
        pub(crate) data: PathBuf,
        pub(crate) project: PathBuf,
        base: PathBuf,
    }

    impl Roots {
        pub(crate) fn new(tag: &str) -> Self {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let base = std::env::temp_dir()
                .join(format!("patina_pin_store_{tag}_{}_{n}", std::process::id()));
            let _ = fs::remove_dir_all(&base);
            let (data, project) = (base.join("data"), base.join("project"));
            fs::create_dir_all(&project).unwrap();
            Self {
                data,
                project,
                base,
            }
        }

        /// A new pin, in a session of its own, written by the bundle writer Studio uses.
        pub(crate) fn pin(&self, note: &str) -> StoredPin {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let session_id = format!("{}test-{n}", studio_project_prefix(&self.project));
            let session_dir = self.data.join("debug-sessions").join(&session_id);
            let mut res = engine_core::Resources::new();
            res.insert(engine_core::ViewportConfig {
                internal_size: glam::UVec2::new(8, 8),
                ..Default::default()
            });
            let world = engine_core::World::new();
            let resolved = unproject_2d_pin(
                &world,
                &res,
                &Default::default(),
                glam::Vec2::new(4.0, 4.0),
                None,
            );
            let saved = write_studio_pin_bundle(
                WritePinBundleArgs {
                    session_dir: &session_dir,
                    session_id: &session_id,
                    build: BuildProvenanceV1::default(),
                    paused_at_frame: 3,
                    paused_at_fixed_tick: 3,
                    resolved_pin: &resolved,
                    camera: CameraSnapshotV1 {
                        position: [0.0, 0.0],
                        zoom: 1,
                        zoom_steps: 0,
                        viewport_logical_size: [8, 8],
                        viewport_surface_size: [8, 8],
                        viewport_scale: 1,
                        scene_density: 1,
                        rig_look_at_xyh: None,
                    },
                    category: PinCategory::Visual,
                    note,
                    clean_frame: &RgbaImage::solid(8, 8, [10, 20, 30, 255]),
                    clipboard: &MemoryClipboard::new(),
                },
                StudioSceneRef {
                    map: "scenes/a.scene.json".into(),
                    scene_entity_id: None,
                    replay_unavailable: Some("A store test pin.".into()),
                },
            )
            .unwrap();
            StoredPin {
                comment_dir: saved.comment_dir,
                session_dir: saved.session_dir,
                comment: saved.comment,
            }
        }
    }

    impl Drop for Roots {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.base);
        }
    }

    /// Every directory (`None`) and file (its bytes) under `dir`, by path relative to it.
    pub(crate) fn snapshot(dir: &Path) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
        fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, Option<Vec<u8>>>) {
            let Ok(entries) = fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                let rel = path.strip_prefix(root).unwrap().to_path_buf();
                if entry.file_type().unwrap().is_dir() {
                    out.insert(rel, None);
                    walk(root, &path, out);
                } else {
                    out.insert(rel, Some(fs::read(&path).unwrap()));
                }
            }
        }
        let mut out = BTreeMap::new();
        walk(dir, dir, &mut out);
        out
    }

    /// A byte-for-byte copy of the flat pin directory `from` at `to`.
    pub(crate) fn copy_dir(from: &Path, to: &Path) {
        fs::create_dir_all(to).unwrap();
        for entry in fs::read_dir(from).unwrap().flatten() {
            fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::{Roots, copy_dir, snapshot};
    use super::*;

    type Op = fn(&Path, &Path, &str) -> Result<StoredPin, PinRefusal>;

    fn ids(pins: &[StoredPin]) -> Vec<&str> {
        pins.iter().map(|p| p.comment.comment_id.as_str()).collect()
    }

    fn refused(result: Result<StoredPin, PinRefusal>) -> (&'static str, &'static str) {
        let e = result.unwrap_err();
        (e.code, e.path)
    }

    /// Pin `id` as the store reads it back. A moved pin is compared with this, not with the
    /// comment the writer held: serde JSON's default float parse can move `save_latency_ms` by
    /// one ULP from the value written, while the bytes on disk stay the same.
    fn read_back(r: &Roots, id: &str) -> StoredPin {
        find_project_pin(&r.data, &r.project, id).unwrap()
    }

    #[test]
    fn trash_then_restore_keeps_the_pin_byte_identical() {
        let r = Roots::new("trash_restore");
        let written = r.pin("A crate floats");
        let id = written.comment.comment_id.clone();
        let pin = read_back(&r, &id);
        let bytes = snapshot(&pin.comment_dir);
        assert!(bytes.contains_key(Path::new("comment.json")), "{bytes:?}");
        assert!(
            bytes.contains_key(Path::new("frame_clean.png")),
            "{bytes:?}"
        );

        let trashed = trash_project_pin(&r.data, &r.project, &id).unwrap();
        assert_eq!(
            trashed.comment_dir,
            pin.session_dir.join(TRASH_DIR).join(&id)
        );
        assert_eq!(trashed.session_dir, pin.session_dir);
        assert_eq!(trashed.comment, pin.comment);
        assert!(!pin.comment_dir.exists());
        assert_eq!(snapshot(&trashed.comment_dir), bytes);
        assert!(list_project_pins(&r.data, &r.project).unwrap().is_empty());
        assert_eq!(
            ids(&list_trashed_pins(&r.data, &r.project).unwrap()),
            [id.as_str()]
        );

        let restored = restore_project_pin(&r.data, &r.project, &id).unwrap();
        assert_eq!(restored.comment_dir, pin.comment_dir);
        assert_eq!(restored.comment, pin.comment);
        assert_eq!(snapshot(&restored.comment_dir), bytes);
        assert_eq!(
            ids(&list_project_pins(&r.data, &r.project).unwrap()),
            [id.as_str()]
        );
        assert!(list_trashed_pins(&r.data, &r.project).unwrap().is_empty());
    }

    #[test]
    fn trash_and_restore_refuse_with_code_and_path() {
        let r = Roots::new("refusals");
        let pin = r.pin("Live");
        let id = pin.comment.comment_id.clone();
        let trash_dir = pin.session_dir.join(TRASH_DIR).join(&id);
        let ops: [Op; 2] = [trash_project_pin, restore_project_pin];
        let untouched = snapshot(&r.data);
        for op in ops {
            assert_eq!(
                refused(op(&r.data, &r.project, "DBG-nope")),
                ("invalid_arguments", "id")
            );
            assert_eq!(
                refused(op(&r.data, &r.project, "DBG-20261219-000000")),
                ("pin_not_found", "id")
            );
        }
        assert_eq!(
            refused(restore_project_pin(&r.data, &r.project, &id)),
            ("pin_exists", "id")
        );
        assert_eq!(snapshot(&r.data), untouched);

        trash_project_pin(&r.data, &r.project, &id).unwrap();
        let in_trash = snapshot(&r.data);
        assert_eq!(
            refused(trash_project_pin(&r.data, &r.project, &id)),
            ("pin_trashed", "id")
        );
        assert!(edit_project_pin(&r.data, &r.project, &id, Some("Edited"), None).is_err());
        assert_eq!(snapshot(&r.data), in_trash);

        // A copy in both places, which no move leaves: neither is moved.
        copy_dir(&trash_dir, &pin.comment_dir);
        let both = snapshot(&r.data);
        for op in ops {
            assert_eq!(refused(op(&r.data, &r.project, &id)), ("pin_exists", "id"));
        }
        assert_eq!(snapshot(&r.data), both);

        // A stray entry where the pin would go is never replaced, even an empty folder, which a
        // rename would quietly replace.
        fs::remove_dir_all(&pin.comment_dir).unwrap();
        fs::create_dir_all(&pin.comment_dir).unwrap();
        let stray = snapshot(&r.data);
        assert_eq!(
            refused(restore_project_pin(&r.data, &r.project, &id)),
            ("pin_exists", "id")
        );
        assert_eq!(snapshot(&r.data), stray);
    }

    #[test]
    fn list_find_export_and_verify_skip_comments_trash() {
        let r = Roots::new("skip_trash");
        let live = r.pin("Live");
        let gone = r.pin("Trashed");
        let (live_id, gone_id) = (&live.comment.comment_id, &gone.comment.comment_id);
        trash_project_pin(&r.data, &r.project, gone_id).unwrap();
        // Junk in a Trash: a file, a folder that is no pin ID, and a pin folder that does not parse.
        let trash = gone.session_dir.join(TRASH_DIR);
        fs::write(trash.join("notes.txt"), b"junk").unwrap();
        fs::create_dir_all(trash.join("not-a-pin")).unwrap();
        let junk = "DBG-20261219-ZZZZZZ";
        fs::create_dir_all(trash.join(junk)).unwrap();
        fs::write(trash.join(junk).join("comment.json"), b"{").unwrap();

        assert_eq!(
            ids(&list_project_pins(&r.data, &r.project).unwrap()),
            [live_id.as_str()]
        );
        assert_eq!(
            ids(&list_trashed_pins(&r.data, &r.project).unwrap()),
            [gone_id.as_str()]
        );
        // Finding, exporting and replaying (which finds first) read live pins only.
        assert!(find_project_pin(&r.data, &r.project, gone_id).is_err());
        assert!(export_project_pin_zip(&r.data, &r.project, gone_id).is_err());
        assert!(!gone.session_dir.join("exports").exists());
        assert!(find_project_pin(&r.data, &r.project, live_id).is_ok());
        export_project_pin_zip(&r.data, &r.project, live_id).unwrap();
        assert_eq!(
            find_trashed_pin(&r.data, &r.project, gone_id)
                .unwrap()
                .comment_dir,
            trash.join(gone_id)
        );
        assert!(find_trashed_pin(&r.data, &r.project, live_id).is_err());

        let place = |id: &str| locate_project_pin(&r.data, &r.project, id).unwrap();
        assert!(matches!(place(live_id), PinPlace::Live(p) if p.comment_dir == live.comment_dir));
        assert!(
            matches!(place(gone_id), PinPlace::Trashed(p) if p.comment_dir == trash.join(gone_id))
        );
        assert!(matches!(place(junk), PinPlace::Absent));
        assert!(locate_project_pin(&r.data, &r.project, "not-a-pin").is_err());
    }

    #[test]
    fn a_store_without_comments_trash_lists_as_before_and_reads_create_nothing() {
        let r = Roots::new("no_trash");
        // No data root at all: every read answers, and none creates one.
        assert!(list_trashed_pins(&r.data, &r.project).unwrap().is_empty());
        assert!(matches!(
            locate_project_pin(&r.data, &r.project, "DBG-20261219-000000"),
            Ok(PinPlace::Absent)
        ));
        assert!(!r.data.exists());

        let pin = read_back(&r, &r.pin("Only live").comment.comment_id);
        let id = &pin.comment.comment_id;
        let before = snapshot(&r.data);
        assert_eq!(
            ids(&list_project_pins(&r.data, &r.project).unwrap()),
            [id.as_str()]
        );
        assert!(list_trashed_pins(&r.data, &r.project).unwrap().is_empty());
        assert!(find_trashed_pin(&r.data, &r.project, id).is_err());
        assert!(matches!(
            locate_project_pin(&r.data, &r.project, id),
            Ok(PinPlace::Live(_))
        ));
        let planned = preview_trash_project_pin(&r.data, &r.project, id).unwrap();
        assert_eq!(planned.to, pin.session_dir.join(TRASH_DIR).join(id));
        assert_eq!(planned.moved().comment, pin.comment);
        assert_eq!(
            preview_restore_project_pin(&r.data, &r.project, id)
                .unwrap_err()
                .code,
            "pin_exists"
        );
        comment_digest(&pin.comment_dir).unwrap();
        preview_edit_project_pin(&r.data, &r.project, id, Some("Not written"), None).unwrap();
        assert_eq!(snapshot(&r.data), before);
        assert!(!pin.session_dir.join(TRASH_DIR).exists());
    }

    #[test]
    fn edit_returns_the_text_it_replaced() {
        let r = Roots::new("edit_text");
        let pin = r.pin("First words");
        let id = &pin.comment.comment_id;
        let digest = comment_digest(&pin.comment_dir).unwrap();
        // One definition of the bytes: the writer's file digests as the store would write it.
        assert_eq!(
            digest,
            sha256_hex(&comment_json_bytes(&pin.comment).unwrap())
        );

        let (preview, before) = preview_edit_project_pin(
            &r.data,
            &r.project,
            id,
            Some("  Second  "),
            Some(PinCategory::Gameplay),
        )
        .unwrap();
        assert_eq!(
            before,
            PinText {
                note: "First words".into(),
                category: PinCategory::Visual
            }
        );
        assert_eq!(preview.comment.note, "Second");
        assert_eq!(comment_digest(&pin.comment_dir).unwrap(), digest);

        let (edited, before) =
            edit_project_pin(&r.data, &r.project, id, Some("Second"), None).unwrap();
        assert_eq!(before.note, "First words");
        assert_eq!(edited.comment.note, "Second");
        let (edited, before) =
            edit_project_pin(&r.data, &r.project, id, None, Some(PinCategory::Camera)).unwrap();
        assert_eq!(
            before,
            PinText {
                note: "Second".into(),
                category: PinCategory::Visual
            }
        );
        assert_eq!(edited.comment.category, PinCategory::Camera);
        assert_eq!(
            comment_digest(&pin.comment_dir).unwrap(),
            sha256_hex(&comment_json_bytes(&edited.comment).unwrap())
        );

        // Past the cap, the digest is refused before the file is read.
        let big = r.project.join("big");
        fs::create_dir_all(&big).unwrap();
        let over = usize::try_from(MAX_COMMENT_JSON_BYTES + 1).unwrap();
        fs::write(big.join("comment.json"), vec![b' '; over]).unwrap();
        assert!(comment_digest(&big).unwrap_err().contains("cap"));
    }
}
