//! Create a saved scene and its missing companion scripts as one Files action.
//! The active document, tabs and pre-existing companion scripts stay with their owners.
use super::{
    FileUndoRecord, MAX_REFERENCE_MAP_BYTES, ProjectFileHost, SceneDocument, SceneSdkError,
};
use crate::document::{autosave_path_for, check_tile_chunks, read_regular_text};
use crate::project_path::{confined_join, validate_rel};
use crate::starter::maps::ensure_new_map_target_free;
use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

const MAX_SCRIPT_BYTES: u64 = 256 << 10;
const MAX_COMPANIONS: u32 = 16;

fn bad_path(reason: String) -> SceneSdkError {
    SceneSdkError::ValidationFailed {
        component: "project".into(),
        field: "rel_path".into(),
        reason,
    }
}

fn project(host: &(impl ProjectFileHost + ?Sized)) -> Result<&Path, SceneSdkError> {
    host.files()
        .project_root
        .as_deref()
        .ok_or_else(|| SceneSdkError::Io("Open a project folder first.".into()))
}

// Refuse links even within the project. Two names for one folder must not bypass
// the open-document checks or redirect an undo to a different folder.
fn path(root: &Path, rel: &str, suffix: &str, new_map: bool) -> Result<PathBuf, SceneSdkError> {
    validate_rel(rel).map_err(bad_path)?;
    if !rel.ends_with(suffix) {
        return Err(bad_path(format!(
            "Expected a `{suffix}` file, got `{rel}`."
        )));
    }
    let mut dir = root.to_owned();
    if let Some(parent) = Path::new(rel).parent() {
        for segment in parent {
            dir.push(segment);
            match fs::symlink_metadata(&dir) {
                Ok(meta) if meta.is_dir() => {}
                Err(err) if err.kind() == ErrorKind::NotFound => break,
                _ => return Err(bad_path(format!("Use real project folders for `{rel}`."))),
            }
        }
    }
    if new_map {
        ensure_new_map_target_free(&root.join(rel), rel)?;
    }
    confined_join(root, rel).map_err(bad_path)
}

fn read(path: &Path, rel: &str, limit: u64) -> Result<Option<String>, SceneSdkError> {
    read_regular_text(path, limit)
        .map_err(|e| SceneSdkError::Io(format!("Cannot read `{rel}`. {e}")))
}

/// Read only the supplied project-local LDtk source, within the map byte budget.
pub fn read_ldtk(root: &Path, rel: &str) -> Result<String, SceneSdkError> {
    read(
        &path(root, rel, ".ldtk", false)?,
        rel,
        MAX_REFERENCE_MAP_BYTES,
    )?
    .ok_or_else(|| SceneSdkError::Io(format!("No LDtk file at `{rel}`.")))
}

fn no_recovery(target: &Path, rel: &str) -> Result<(), SceneSdkError> {
    match fs::symlink_metadata(autosave_path_for(target)) {
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        _ => Err(SceneSdkError::Io(format!(
            "Resolve the recovery copy for `{rel}` first."
        ))),
    }
}

fn check_held(
    host: &(impl ProjectFileHost + ?Sized),
    root: &Path,
    rel: &str,
) -> Result<(), SceneSdkError> {
    let target = root.join(rel);
    let canonical = target.canonicalize().unwrap_or_else(|_| {
        root.canonicalize()
            .unwrap_or_else(|_| root.to_owned())
            .join(rel)
    });
    let same = |held: &str| {
        let other = root.join(held);
        if target == other || other.canonicalize().is_ok_and(|p| p == canonical) {
            return true;
        }
        // A tab can still point through an alias after the file was deleted.
        let Some(parent) = other.parent() else {
            return false;
        };
        let resolved = other
            .read_link()
            .map(|link| parent.join(link))
            .unwrap_or(other);
        if let (Some(dir), Some(name)) = (resolved.parent(), resolved.file_name())
            && dir.canonicalize().is_ok_and(|p| p.join(name) == canonical)
        {
            return true;
        }
        #[cfg(unix)]
        if let (Ok(a), Ok(b)) = (target.metadata(), resolved.metadata()) {
            return crate::document::same_file(&a, &b);
        }
        false
    };
    if same(&host.active_map())
        || host.retained_map().as_deref().is_some_and(same)
        || host.held_maps("").iter().any(|m| same(&m.map))
        || host
            .files()
            .open_tabs
            .iter()
            .any(|t| same(t.canonical_path()))
        || host.trash_would_lose_edits(rel)
    {
        return Err(SceneSdkError::Io(format!(
            "Close `{rel}` and resolve its edits first."
        )));
    }
    Ok(())
}

fn check_size(rel: &str, text: &str, limit: u64) -> Result<(), SceneSdkError> {
    if u64::try_from(text.len()).is_ok_and(|len| len <= limit) {
        Ok(())
    } else {
        Err(SceneSdkError::Io(format!(
            "`{rel}` exceeds the {limit} byte limit."
        )))
    }
}

/// Preflight the entire action before creating anything. Existing matching scripts
/// are shared and never become part of this command's inverse.
pub fn create(
    host: &mut (impl ProjectFileHost + ?Sized),
    rel: &str,
    doc: &SceneDocument,
    companions: &[(&str, &str)],
    dry_run: bool,
) -> Result<(), SceneSdkError> {
    let root = project(host)?;
    let target = path(root, rel, ".scene.json", true)?;
    no_recovery(&target, rel)?;
    check_held(host, root, rel)?;
    check_tile_chunks(doc)?;
    let text = doc.to_json_pretty()?;
    check_size(rel, &text, MAX_REFERENCE_MAP_BYTES)?;
    if !u32::try_from(companions.len()).is_ok_and(|n| n <= MAX_COMPANIONS) {
        return Err(SceneSdkError::Io(format!(
            "Use at most {MAX_COMPANIONS} companion scripts."
        )));
    }
    let mut files = vec![(rel.to_owned(), text)];
    for (index, &(script, source)) in companions.iter().enumerate() {
        let full = path(root, script, ".pscript", false)?;
        no_recovery(&full, script)?;
        check_size(script, source, MAX_SCRIPT_BYTES)?;
        if companions[..index]
            .iter()
            .any(|(s, _)| s.eq_ignore_ascii_case(script))
        {
            return Err(bad_path(format!("Duplicate companion `{script}`.")));
        }
        let draft = host.script_source(script);
        match read(&full, script, MAX_SCRIPT_BYTES)? {
            Some(saved) if saved == source && draft.as_deref().is_none_or(|d| d == source) => {}
            None if draft.is_none() => {
                check_held(host, root, script)?;
                files.push((script.to_owned(), source.to_owned()));
            }
            _ => {
                return Err(SceneSdkError::Io(format!(
                    "Resolve the conflicting script or draft at `{script}` first."
                )));
            }
        }
    }
    if dry_run {
        return Ok(());
    }
    // Publish the map last. Undo removes it first and restores it last on failure.
    for (i, (name, text)) in files.iter().enumerate().rev() {
        if let Err(err) = write_new(root, name, text) {
            return Err(rollback(err, &files[i + 1..], |name, text| {
                remove(root, name, text)
            }));
        }
    }
    let state = host.files_mut();
    state.register_map_entry(rel);
    for &(script, _) in companions {
        state.register_script_entry(script, false);
    }
    state.file_undo_stack.push(FileUndoRecord::CreatedMap {
        rel_path: rel.to_owned(),
        files,
    });
    Ok(())
}

fn owned_path(root: &Path, rel: &str) -> Result<PathBuf, SceneSdkError> {
    let suffix = if rel.ends_with(".pscript") {
        ".pscript"
    } else {
        ".scene.json"
    };
    let full = path(root, rel, suffix, false)?;
    no_recovery(&full, rel)?;
    Ok(full)
}

fn write_new(root: &Path, rel: &str, text: &str) -> Result<(), SceneSdkError> {
    let full = owned_path(root, rel)?;
    let failed = |err| SceneSdkError::Io(format!("Cannot create `{rel}`. {err}"));
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).map_err(failed)?;
    }
    let mut file = fs::File::create_new(&full).map_err(failed)?;
    if let Err(err) = file
        .write_all(text.as_bytes())
        .and_then(|()| file.sync_all())
    {
        drop(file);
        fs::remove_file(&full)
            .map_err(|e| SceneSdkError::Io(format!("Could not remove incomplete `{rel}`. {e}")))?;
        return Err(failed(err));
    }
    Ok(())
}

fn unchanged(root: &Path, rel: &str, text: &str) -> Result<PathBuf, SceneSdkError> {
    let full = owned_path(root, rel)?;
    let limit = if rel.ends_with(".pscript") {
        MAX_SCRIPT_BYTES
    } else {
        MAX_REFERENCE_MAP_BYTES
    };
    if read(&full, rel, limit)?.as_deref() != Some(text) {
        return Err(SceneSdkError::Io(format!(
            "`{rel}` changed on disk. Restore its original contents before undo."
        )));
    }
    Ok(full)
}

fn remove(root: &Path, rel: &str, text: &str) -> Result<(), SceneSdkError> {
    fs::remove_file(unchanged(root, rel, text)?)
        .map_err(|e| SceneSdkError::Io(format!("Cannot remove `{rel}`. {e}")))
}

fn rollback(
    error: SceneSdkError,
    files: &[(String, String)],
    restore: impl Fn(&str, &str) -> Result<(), SceneSdkError>,
) -> SceneSdkError {
    let mut failures = Vec::new();
    for (name, text) in files.iter().rev() {
        if let Err(err) = restore(name, text) {
            failures.push(err.to_string());
        }
    }
    if failures.is_empty() {
        error
    } else {
        SceneSdkError::Io(format!(
            "{error} Rollback incomplete. {}",
            failures.join(" ")
        ))
    }
}

fn verify(
    host: &(impl ProjectFileHost + ?Sized),
    files: &[(String, String)],
) -> Result<(), SceneSdkError> {
    let root = project(host)?;
    for (rel, text) in files {
        check_held(host, root, rel)?;
        if host.script_source(rel).is_some_and(|draft| draft != *text) {
            return Err(SceneSdkError::Io(format!(
                "Resolve the edited draft at `{rel}` before undo."
            )));
        }
        unchanged(root, rel, text)?;
    }
    Ok(())
}

/// Check a pending map creation without consuming the action or changing disk.
pub fn check_undo(host: &mut (impl ProjectFileHost + ?Sized)) -> Result<(), SceneSdkError> {
    let Some(FileUndoRecord::CreatedMap { rel_path, files }) = host.files().file_undo_stack.last()
    else {
        return Ok(());
    };
    verify(host, files)?;
    // A companion may have acquired new users since creation. Reuse the
    // Files reference scan with the same path on both sides, without writing.
    let map = rel_path.clone();
    let scripts: Vec<_> = files.iter().skip(1).map(|(name, _)| name.clone()).collect();
    for script in scripts {
        let uses = super::preview_references(host, &script, &script)?;
        if host.has_dependents(&script)
            || uses.maps.iter().any(|m| m.map != map)
            || !uses.prefabs.is_empty()
            || !uses.recovery.is_empty()
        {
            return Err(SceneSdkError::Io(format!(
                "Remove other references to `{script}` before undo."
            )));
        }
    }
    Ok(())
}

pub(super) fn undo(
    host: &mut (impl ProjectFileHost + ?Sized),
    files: &[(String, String)],
) -> Result<(), SceneSdkError> {
    let root = project(host)?;
    for (i, (name, text)) in files.iter().enumerate() {
        if let Err(err) = remove(root, name, text) {
            return Err(rollback(err, &files[..i], |name, text| {
                write_new(root, name, text)
            }));
        }
    }
    for (name, _) in files {
        host.files_mut().entries.remove(name);
        host.removed(name);
    }
    Ok(())
}
