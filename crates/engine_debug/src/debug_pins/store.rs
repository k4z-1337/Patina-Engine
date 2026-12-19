//! Shared project-scoped local world-comment pin store (`DBG-YYYYMMDD-<base32>`).
//!
//! Used identically by Studio's Comments dock and `patina-mcp` so human and agent edits,
//! lookups by copied bug ID, and allow-listed `.zip` bundle exports operate on one local store.

use std::fs::{self, File};
use std::path::{Path, PathBuf};

use super::bundle::{
    CommentJsonV1, PinCategory, is_valid_comment_id, resolve_default_data_root, sha256_hex,
};
use super::zip_export::{ZipExportReceipt, export_bundle_zip};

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
        let Ok(children) = fs::read_dir(session_dir.join("comments")) else {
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

/// Updates `note` and/or `category` on an existing local pin atomically, preserving its ID,
/// coordinates, provenance, and verified artifact digests.
pub fn edit_project_pin(
    data_root: &Path,
    project_root: &Path,
    comment_id: &str,
    note: Option<&str>,
    category: Option<PinCategory>,
) -> Result<StoredPin, String> {
    let stored = preview_edit_project_pin(data_root, project_root, comment_id, note, category)?;
    let bytes = serde_json::to_vec_pretty(&stored.comment)
        .map_err(|e| format!("failed serializing comment.json: {e}"))?;
    let target = stored.comment_dir.join("comment.json");
    let tmp = stored
        .comment_dir
        .join(format!(".comment.json.tmp-{}", std::process::id()));
    fs::write(&tmp, &bytes).map_err(|e| format!("failed writing temp comment.json: {e}"))?;
    fs::rename(&tmp, &target).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("failed replacing comment.json: {e}")
    })?;
    Ok(stored)
}

/// The pin [`edit_project_pin`] would leave, checked the same way, with nothing written.
pub fn preview_edit_project_pin(
    data_root: &Path,
    project_root: &Path,
    comment_id: &str,
    note: Option<&str>,
    category: Option<PinCategory>,
) -> Result<StoredPin, String> {
    let mut stored = find_project_pin(data_root, project_root, comment_id)?;
    if note.is_none() && category.is_none() {
        return Err("provide a new note or category to edit a pin".into());
    }
    if let Some(text) = note {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err("pin note cannot be empty".into());
        }
        if trimmed.len() > MAX_NOTE_BYTES {
            return Err(format!("pin note exceeds {MAX_NOTE_BYTES} bytes"));
        }
        stored.comment.note = trimmed.to_owned();
    }
    if let Some(cat) = category {
        stored.comment.category = cat;
    }
    Ok(stored)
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
