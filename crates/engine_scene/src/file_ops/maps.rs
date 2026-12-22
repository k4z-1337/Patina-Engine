//! Create a saved scene and its missing companion scripts as one Files action.
//! The active document, tabs and pre-existing companion scripts stay with their owners.
use super::{
    FileUndoRecord, MAX_REFERENCE_MAP_BYTES, ProjectFileHost, SceneDocument, SceneSdkError,
};
use crate::document::{autosave_path_for, check_map_opens, read_regular_text};
use crate::project_path::{confined_join, validate_rel};
use crate::starter::maps::ensure_new_map_target_free;
use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

const MAX_SCRIPT_BYTES: u64 = 256 << 10;
const MAX_COMPANIONS: u32 = 16;

/// A Files action can fail on a companion or a recovery copy as well as the map.
/// Studio displays the same diagnosis and advice MCP returns as structured data.
#[derive(Debug, thiserror::Error)]
#[error("Cannot use `{path}`. Expected {expected}, found {actual}. {hint}")]
pub struct MapFileIssue {
    /// Stable MCP error code.
    pub code: &'static str,
    /// Project-relative path of the file that needs attention.
    pub path: String,
    /// Condition that would let the operation proceed.
    pub expected: String,
    /// Observed condition, without disclosing script contents.
    pub actual: String,
    /// A corrective step for the person or agent.
    pub hint: &'static str,
}

pub(super) fn issue(
    code: &'static str,
    path: &str,
    expected: impl Into<String>,
    actual: impl Into<String>,
    hint: &'static str,
) -> SceneSdkError {
    SceneSdkError::MapFile(Box::new(MapFileIssue {
        code,
        path: path.to_owned(),
        expected: expected.into(),
        actual: actual.into(),
        hint,
    }))
}

pub(super) fn blocked_undo(
    code: &'static str,
    map: &str,
    script: &str,
    why: String,
) -> SceneSdkError {
    issue(
        code,
        map,
        format!("a readable scene to check whether it uses companion `{script}`"),
        why,
        "Repair or restore the named map, then retry Undo. The created map and its scripts are still in place.",
    )
}

fn inaccessible(rel: &str, error: impl ToString) -> SceneSdkError {
    issue(
        "file_unreadable",
        rel,
        "a readable project file or folder",
        error.to_string(),
        "Check access to this path and its parent folders before retrying.",
    )
}

fn incomplete(rel: &str, cause: impl std::fmt::Display, failures: String) -> SceneSdkError {
    issue(
        "rollback_incomplete",
        rel,
        "all files restored after failure",
        format!("incomplete rollback after {cause}. {failures}"),
        "Inspect each listed file and reconcile it with your backup before retrying.",
    )
}

pub(super) fn project(host: &(impl ProjectFileHost + ?Sized)) -> Result<&Path, SceneSdkError> {
    host.files().project_root.as_deref().ok_or_else(|| {
        issue(
            "file_operation_refused",
            "project",
            "an open project",
            "no project folder",
            "Open a project folder first.",
        )
    })
}

// Refuse links even within the project. Two names for one folder must not bypass
// the open-document checks or redirect an undo to a different folder.
pub(super) fn path(
    root: &Path,
    rel: &str,
    suffix: &str,
    new_map: bool,
) -> Result<PathBuf, SceneSdkError> {
    let outside = |reason: String| {
        issue(
            "path_outside_project",
            rel,
            "a project-relative path",
            reason,
            "Use a project-relative path without `..`, an absolute root or a link out of the project.",
        )
    };
    validate_rel(rel).map_err(outside)?;
    if !rel
        .as_bytes()
        .get(rel.len().wrapping_sub(suffix.len())..)
        .is_some_and(|tail| tail.eq_ignore_ascii_case(suffix.as_bytes()))
    {
        return Err(issue(
            "invalid_arguments",
            rel,
            suffix,
            rel,
            "Use a project file with the required filename suffix.",
        ));
    }
    // validate_rel requires slash separators, so each prefix names a parent folder.
    for (end, _) in rel.match_indices('/') {
        let parent = &rel[..end];
        match fs::symlink_metadata(root.join(parent)) {
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => {
                return Err(issue(
                    "invalid_arguments",
                    rel,
                    "real project folders",
                    format!("a file or link at `{parent}`"),
                    "Use real directories for the parent folders of this file.",
                ));
            }
            Err(err) if err.kind() == ErrorKind::NotFound => break,
            Err(err) => return Err(inaccessible(parent, err)),
        }
    }
    if new_map {
        ensure_new_map_target_free(&root.join(rel), rel).map_err(|error| match error {
            SceneSdkError::Io(reason) => inaccessible(rel, reason),
            other => other,
        })?;
    }
    confined_join(root, rel).map_err(outside)
}

fn read(path: &Path, rel: &str, limit: u64) -> Result<Option<String>, SceneSdkError> {
    read_regular_text(path, limit).map_err(|e| inaccessible(rel, e))
}

/// Read only the supplied project-local LDtk source, within the map byte budget.
pub fn read_ldtk(root: &Path, rel: &str) -> Result<String, SceneSdkError> {
    read(
        &path(root, rel, ".ldtk", false)?,
        rel,
        MAX_REFERENCE_MAP_BYTES,
    )?
    .ok_or_else(|| {
        issue(
            "file_not_found",
            rel,
            "a project LDtk file",
            "no file",
            "Check the source path relative to the project folder.",
        )
    })
}

/// Refuses a new map in `space` at `target` (`rel` in the project) when a crash-recovery copy
/// left there could not be recovered into it, being of the other space or unreadable: the map's
/// own autosave would replace the only copy. One it can take is offered as usual.
///
/// # Errors
/// `recovery_present`, with why the copy cannot be taken.
pub fn ensure_recovery_fits(
    target: &Path,
    rel: &str,
    space: crate::document::Space,
) -> Result<(), SceneSdkError> {
    match crate::document::map_recovery_offer(target, space) {
        Some(Err(why)) => Err(issue(
            "recovery_present",
            &format!("{rel}{}", engine_upgrade::RECOVERY_COPY_SUFFIX),
            "no recovery copy, or one the new map can recover",
            why.to_string(),
            "Use another name. To keep the unsaved work, make the map with the copy's own space, 2D or 3D, and recover it.",
        )),
        _ => Ok(()),
    }
}

pub(super) fn no_recovery(target: &Path, rel: &str) -> Result<(), SceneSdkError> {
    let recovery = format!("{rel}{}", engine_upgrade::RECOVERY_COPY_SUFFIX);
    match fs::symlink_metadata(autosave_path_for(target)) {
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(err) => Err(inaccessible(&recovery, err)),
        Ok(_) => Err(issue(
            "recovery_present",
            &recovery,
            "no pending recovery copy",
            format!("a recovery entry for `{rel}`"),
            "Review and resolve the recovery copy in Studio before retrying.",
        )),
    }
}

pub(super) fn check_held(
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
        return Err(issue(
            "document_busy",
            rel,
            "a closed document with no pending edits",
            "an open or retained document or unsaved edits",
            "Save any edits and close the tab or release the retained map before retrying.",
        ));
    }
    Ok(())
}

fn check_size(rel: &str, text: &str, limit: u64) -> Result<(), SceneSdkError> {
    if u64::try_from(text.len()).is_ok_and(|len| len <= limit) {
        Ok(())
    } else {
        Err(issue(
            "file_too_large",
            rel,
            format!("at most {limit} bytes"),
            "oversized file",
            "Reduce the size of the file before retrying.",
        ))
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
    create_with_report(host, rel, doc, companions, dry_run).map(|_| ())
}

/// Companion paths in template order, classified during preflight.
#[derive(Debug, Default)]
pub struct MapCreationReport {
    /// New files owned by the action if applied.
    pub created_scripts: Vec<String>,
    /// Matching files that remain with their existing owners.
    pub reused_scripts: Vec<String>,
}

/// Preview or apply the same action as [`create`], reporting which scripts Undo owns.
pub fn create_with_report(
    host: &mut (impl ProjectFileHost + ?Sized),
    rel: &str,
    doc: &SceneDocument,
    companions: &[(&str, &str)],
    dry_run: bool,
) -> Result<MapCreationReport, SceneSdkError> {
    let mut report = MapCreationReport::default();
    let root = project(host)?;
    let target = path(root, rel, ".scene.json", true)?;
    no_recovery(&target, rel)?;
    check_held(host, root, rel)?;
    check_map_opens(doc)?;
    let text = doc.to_json_pretty()?;
    check_size(rel, &text, MAX_REFERENCE_MAP_BYTES)?;
    if !u32::try_from(companions.len()).is_ok_and(|n| n <= MAX_COMPANIONS) {
        return Err(issue(
            "invalid_arguments",
            rel,
            format!("at most {MAX_COMPANIONS} companion scripts"),
            "too many companions",
            "Reduce the number of companion scripts.",
        ));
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
            return Err(issue(
                "invalid_arguments",
                script,
                "a unique companion path",
                "a duplicate companion",
                "List each companion once, ignoring letter case.",
            ));
        }
        let draft = host.script_source(script);
        match read(&full, script, MAX_SCRIPT_BYTES)? {
            Some(saved) if saved == source && draft.as_deref().is_none_or(|d| d == source) => {
                report.reused_scripts.push(script.to_owned());
            }
            None if draft.is_none() => {
                check_held(host, root, script)?;
                report.created_scripts.push(script.to_owned());
                files.push((script.to_owned(), source.to_owned()));
            }
            saved => {
                let actual = match saved {
                    Some(text) if text != source => "different contents on disk",
                    Some(_) => "a different draft",
                    None => "a draft without a saved file",
                };
                return Err(issue(
                    "companion_script_conflict",
                    script,
                    "an unused path or an identical saved template and matching drafts",
                    actual,
                    "Review the script and its draft. Preserve your work by moving it before creating the sample.",
                ));
            }
        }
    }
    if dry_run {
        return Ok(report);
    }
    let mut folders = Vec::new();
    // Publish the map last. Undo removes it first and restores it last on failure.
    for (i, (name, text)) in files.iter().enumerate().rev() {
        if let Err(err) = write_new(root, name, text, &mut folders) {
            let error = rollback(err, &files[i + 1..], |name, text| remove(root, name, text));
            prune_folders(root, &mut folders);
            return Err(error);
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
        folders,
    });
    Ok(report)
}

fn owned_path(root: &Path, rel: &str) -> Result<PathBuf, SceneSdkError> {
    let suffix = [".pscript", super::prefabs::SUFFIX]
        .into_iter()
        .find(|suffix| rel.ends_with(suffix))
        .unwrap_or(".scene.json");
    let full = path(root, rel, suffix, false)?;
    no_recovery(&full, rel)?;
    Ok(full)
}

/// A live identity prevents a replacement directory from inheriting the action's ownership.
#[derive(Clone, Debug)]
pub struct CreatedFolder {
    rel: String,
    handle: std::sync::Arc<same_file::Handle>,
}

// Cleanup is best effort after file removal. Never follow a changed path or
// recursively remove contents. A failed rmdir leaves the folder in place.
fn prune_folders(root: &Path, folders: &mut Vec<CreatedFolder>) {
    while let Some(CreatedFolder { rel, handle }) = folders.pop() {
        let Ok(full) = confined_join(root, &rel) else {
            continue;
        };
        if fs::symlink_metadata(&full).is_ok_and(|m| m.is_dir())
            && same_file::Handle::from_path(&full).is_ok_and(|now| now == *handle)
        {
            drop(handle);
            let _ = fs::remove_dir(full);
        }
    }
}

pub(super) fn write_new(
    root: &Path,
    rel: &str,
    text: &str,
    folders: &mut Vec<CreatedFolder>,
) -> Result<(), SceneSdkError> {
    let full = owned_path(root, rel)?;
    let failed = |err: std::io::Error| {
        issue(
            "file_create_failed",
            rel,
            "a new writable file",
            err.to_string(),
            "Check for an existing entry, folder permissions and available space.",
        )
    };
    // Only a successful mkdir establishes ownership. Existing parents, including
    // ones created by somebody else after preflight, are never claimed.
    for (end, _) in rel.match_indices('/') {
        let parent = &rel[..end];
        let dir = root.join(parent);
        match fs::create_dir(&dir) {
            Ok(()) => {
                if let Ok(handle) = same_file::Handle::from_path(&dir) {
                    folders.push(CreatedFolder {
                        rel: parent.to_owned(),
                        handle: handle.into(),
                    });
                }
            }
            Err(e)
                if e.kind() == ErrorKind::AlreadyExists
                    && fs::symlink_metadata(&dir).is_ok_and(|m| m.is_dir()) => {}
            Err(e) => return Err(failed(e)),
        }
    }
    let mut file = fs::File::create_new(&full).map_err(failed)?;
    if let Err(err) = file
        .write_all(text.as_bytes())
        .and_then(|()| file.sync_all())
    {
        drop(file);
        let cause = failed(err);
        fs::remove_file(&full)
            .map_err(|e| incomplete(rel, &cause, format!("Could not remove partial file ({e})")))?;
        return Err(cause);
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
    let saved = read(&full, rel, limit)?;
    if saved.as_deref() != Some(text) {
        return Err(issue(
            "file_changed",
            rel,
            "the original file created by this action",
            if saved.is_some() {
                "different contents on disk"
            } else {
                "no file on disk"
            },
            "Preserve any changes and restore the original file before undoing creation.",
        ));
    }
    Ok(full)
}

fn remove(root: &Path, rel: &str, text: &str) -> Result<(), SceneSdkError> {
    fs::remove_file(unchanged(root, rel, text)?).map_err(|e| {
        issue(
            "file_remove_failed",
            rel,
            "a removable file",
            e.to_string(),
            "Check permissions and close any applications using this file before retrying.",
        )
    })
}

fn rollback(
    error: SceneSdkError,
    files: &[(String, String)],
    mut restore: impl FnMut(&str, &str) -> Result<(), SceneSdkError>,
) -> SceneSdkError {
    let mut first_failure = None;
    let mut failures = Vec::new();
    for (name, text) in files.iter().rev() {
        if let Err(err) = restore(name, text) {
            first_failure.get_or_insert(name.as_str());
            failures.push(format!("`{name}` ({err})"));
        }
    }
    match first_failure {
        None => error,
        Some(first) => incomplete(first, error, failures.join(" ")),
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
            return Err(issue(
                "file_changed",
                rel,
                "an unchanged companion script",
                "an edited draft",
                "Save a copy of the draft and resolve its edits before undoing creation.",
            ));
        }
        unchanged(root, rel, text)?;
    }
    Ok(())
}

/// Check that undoing the last action, when it made a file, would lose nothing, without
/// consuming the action or changing disk.
pub fn check_undo(host: &mut (impl ProjectFileHost + ?Sized)) -> Result<(), SceneSdkError> {
    let (rel_path, files) = match host.files().file_undo_stack.last() {
        Some(FileUndoRecord::CreatedMap {
            rel_path, files, ..
        }) => (rel_path, files),
        Some(FileUndoRecord::Created {
            rel_path,
            wrote_disk,
            source,
        }) => {
            let (rel, wrote_disk, source) = (rel_path.clone(), *wrote_disk, source.clone());
            return super::check_created(host, &rel, wrote_disk, &source);
        }
        _ => return Ok(()),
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
            return Err(issue(
                "file_in_use",
                &script,
                "a companion used only by the created map",
                "other references",
                "Update the other references to this script before undoing creation.",
            ));
        }
    }
    Ok(())
}

pub(super) fn undo(
    host: &mut (impl ProjectFileHost + ?Sized),
    files: &[(String, String)],
    folders: &mut Vec<CreatedFolder>,
) -> Result<(), SceneSdkError> {
    let root = project(host)?;
    for (i, (name, text)) in files.iter().enumerate() {
        if let Err(err) = remove(root, name, text) {
            return Err(rollback(err, &files[..i], |name, text| {
                write_new(root, name, text, folders)
            }));
        }
    }
    prune_folders(root, folders);
    for (name, _) in files {
        host.files_mut().entries.remove(name);
        host.removed(name);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rollback_reports_every_unrestored_path_and_preserves_the_original_cause() {
        let files = ["map.scene.json", "a.pscript", "b.pscript"]
            .map(|name| (name.to_owned(), String::new()));
        let original = || SceneSdkError::Io("first write failed".into());
        let restored = rollback(original(), &files, |_, _| Ok(()));
        assert_eq!(restored.to_string(), original().to_string());
        let attempts = std::cell::RefCell::new(Vec::new());
        let error = rollback(original(), &files, |path, _| {
            attempts.borrow_mut().push(path.to_owned());
            if path == "a.pscript" {
                Ok(())
            } else {
                Err(SceneSdkError::Io("locked".into()))
            }
        });
        assert_eq!(
            attempts.into_inner(),
            ["b.pscript", "a.pscript", "map.scene.json"]
        );
        let SceneSdkError::MapFile(issue) = error else {
            panic!("{error}")
        };
        assert_eq!(issue.code, "rollback_incomplete");
        assert_eq!(issue.path, "b.pscript");
        assert!(issue.hint.contains("Inspect"));
        let message = issue.to_string();
        assert!(message.contains("first write failed"));
        assert!(
            message.contains("b.pscript") && message.contains("map.scene.json"),
            "{message}"
        );
        assert!(!message.contains("a.pscript"));
    }
}
