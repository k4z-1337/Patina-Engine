//! Studio's Files-panel operations (create a script, rename, move, Trash, Undo File Action),
//! shared by Studio and MCP so both change a project the same way.
//!
//! The operations work on a [`ProjectExplorerState`] (the project's file list, its tabs and its
//! file undo records) and on disk. What else the caller holds open (script drafts, the maps it
//! holds and their undo stacks) is reached through [`ProjectFileHost`].
//!
//! A renamed or moved script is re-pointed in every project map that uses it. A map the host
//! holds (Studio's open map and maps in other tabs, MCP's open map) gets scene edits on its own
//! undo stack ([`point_script_references`]): one step per map, left unsaved. Every other map in
//! the project's file list is rewritten on disk: read (a regular file of at most
//! [`MAX_REFERENCE_MAP_BYTES`]), parsed as a scene, and changed only in the references' text, the
//! rest of the file byte for byte. A map that cannot be read, or cannot be parsed and mentions the
//! script, refuses the whole operation before anything changes ([`MAP_UNREADABLE`],
//! [`MAP_UNPARSEABLE`]), as does a map that changed on disk between reading and writing
//! ([`MAP_CHANGED`]). Undo File Action writes the text back while the file still holds what the
//! rename wrote, and otherwise re-points the same entities back in the file as it is now.
//!
//! Prefabs are re-pointed the same way: a prefab whose own `patina.behavior.asset` is the script.
//! One the host holds as a draft (Studio's prefab tabs; MCP holds none) gets an edit on the
//! draft, left unsaved ([`point_prefab_reference`]); every other prefab file in the file list is
//! rewritten on disk under the same rules, with `PREFAB_*` codes, and the host reloads its prefab
//! registry from disk.
//!
//! The crash-recovery copies of maps and prefabs (`<file>.autosave.json`) are re-pointed too,
//! on disk by every host, and only while they would be offered back: a map's whenever it exists,
//! a prefab's while [`crate::document::draft_recovery_is_current`] holds. A prefab copy that is
//! offered stays offered: after its prefab file is rewritten it is kept no older than the file.
//! One that is not offered is never touched and never blocks the rename (`RECOVERY_*` codes).
use crate::command_bus::SceneEdit;
use crate::project_files::{
    BehaviorPlace, DiskRewrite, FileUndoRecord, MapReferences, PrefabReferences,
    ProjectExplorerState, ProjectFileEntry, ProjectItemKind, RecoveryReferences, ScriptReferences,
};
use crate::{
    ComponentRegistry, PrefabDocument, PrefabRegistry, SceneDocument, SceneEntityId, SceneSdkError,
    UndoStack,
};
use serde_json::Value;

#[cfg(not(target_family = "wasm"))]
pub mod maps;
#[cfg(not(target_family = "wasm"))]
pub mod prefabs;

/// Largest map or prefab file a script rename reads to re-point its references, in bytes: the
/// size MCP opens a scene at, and the size prefabs are loaded at. A policy limit; a larger file
/// refuses the rename ([`MAP_UNREADABLE`], [`PREFAB_UNREADABLE`]).
pub const MAX_REFERENCE_MAP_BYTES: u64 = 32 << 20;
// A map's recovery copy is read at the size the rename reads maps at.
const _: () = assert!(MAX_REFERENCE_MAP_BYTES == crate::document::MAX_MAP_RECOVERY_BYTES);

/// A project map could not be read (missing permission, not a regular file, a link, too large,
/// not UTF-8), so whether it uses the script is unknown.
pub const MAP_UNREADABLE: &str = "project.references.map_unreadable";
/// A project map that mentions the script is not a scene this build can read.
pub const MAP_UNPARSEABLE: &str = "project.references.map_unparseable";
/// A reference could not be found in the map's text (written with JSON escapes) to change it
/// alone.
pub const MAP_REFERENCE_NOT_LOCATED: &str = "project.references.not_located";
/// A map changed on disk after it was read for the operation.
pub const MAP_CHANGED: &str = "project.references.map_changed";
/// Writing a map or prefab failed; the files already written were put back.
pub const MAP_WRITE_FAILED: &str = "project.references.write_failed";
/// A project prefab could not be read, so whether it uses the script is unknown.
pub const PREFAB_UNREADABLE: &str = "project.references.prefab_unreadable";
/// A project prefab that mentions the script is not a prefab this build can read (it does not
/// parse, or comes from a newer schema).
pub const PREFAB_UNPARSEABLE: &str = "project.references.prefab_unparseable";
/// A prefab changed on disk after it was read for the operation.
pub const PREFAB_CHANGED: &str = "project.references.prefab_changed";
/// A map's recovery copy that would be offered back could not be read.
pub const RECOVERY_UNREADABLE: &str = "project.references.recovery_unreadable";
/// A recovery copy that would be offered back mentions the script but is not a map or prefab
/// this build can read (it does not parse, or comes from a newer schema).
pub const RECOVERY_UNPARSEABLE: &str = "project.references.recovery_unparseable";
/// A recovery copy changed on disk after it was read for the operation.
pub const RECOVERY_CHANGED: &str = "project.references.recovery_changed";

/// The JSON pointer of a prefab's own script reference.
#[cfg(not(target_family = "wasm"))]
const PREFAB_REFERENCE: &str = "/components/patina.behavior/asset";

/// Above this many occurrences of a script's path in one map's text, a reference the first try
/// cannot change is not searched for one by one ([`MAP_REFERENCE_NOT_LOCATED`]).
#[cfg(not(target_family = "wasm"))]
const MAX_LOCATE_CANDIDATES: usize = 256;

/// What a project file operation needs from the program holding the project open.
pub trait ProjectFileHost {
    /// The project's file list.
    fn files(&self) -> &ProjectExplorerState;
    /// The project's file list, to change.
    fn files_mut(&mut self) -> &mut ProjectExplorerState;
    /// Project-relative path of the open map, which cannot be trashed.
    fn active_map(&self) -> String;
    /// A map whose history the host retains outside its open tabs.
    fn retained_map(&self) -> Option<String> {
        None
    }
    /// Unsaved edits that Undo File Action cannot restore, even without a tab.
    fn trash_would_lose_edits(&self, _rel: &str) -> bool {
        false
    }
    /// The text of `rel` as the host holds it open, unsaved edits included.
    fn script_source(&self, rel: &str) -> Option<String>;
    /// Whether an entity in the open map still uses `rel` as its script.
    fn has_dependents(&self, rel: &str) -> bool;
    /// Every map the host holds in memory (the open map first, then maps in other tabs), each
    /// with the entities whose own `patina.behavior.asset` is `script` (see
    /// [`script_reference_targets`]). These are re-pointed by [`Self::relocated`]; every other
    /// map is rewritten on disk.
    fn held_maps(&self, script: &str) -> Vec<MapReferences>;
    /// The host's script editor. Text-only hosts use `script_source` and `restored`.
    fn script_drafts(&mut self) -> Option<&mut dyn crate::drafts::ScriptTrash> {
        None
    }
    /// The host's open prefab drafts. Hosts without a prefab editor have none.
    fn prefab_drafts(&mut self) -> Option<&mut crate::drafts::PrefabDrafts> {
        None
    }
    /// Every prefab the host holds as a draft, with
    /// whether its own `patina.behavior.asset` is `script` ([`prefab_uses_script`]). These are
    /// re-pointed by [`Self::relocated_prefabs`]; every other prefab file is rewritten on disk.
    fn held_prefabs(&self, script: &str) -> Vec<(String, bool)>;
    /// Script `old` is now `new`: point the prefab drafts the host holds at `new`
    /// ([`point_prefab_reference`]), one edit on each draft, left unsaved. With `restrict`,
    /// only its prefabs. Returns the drafts re-pointed.
    fn relocated_prefabs(
        &mut self,
        old: &str,
        new: &str,
        restrict: Option<&[PrefabReferences]>,
    ) -> Vec<String>;
    /// The prefabs the host's maps are made from.
    fn prefab_registry(&mut self) -> Option<&mut PrefabRegistry>;
    /// Every map the host holds in memory with an entity made from prefab `id`.
    fn held_prefab_users(&self, id: &str) -> Vec<String>;
    /// Prefab files were rewritten on disk: load the project's prefabs again, so instances
    /// resolve what the files now say.
    fn reload_prefabs(&mut self);
    /// An operation was refused; `banner` is the message Studio shows.
    fn refused(&mut self, banner: String);
    /// A script was created at `rel` with `source` (on disk when `wrote_disk`): open it.
    fn created_script(&mut self, rel: &str, source: &str, wrote_disk: bool);
    /// `old` is now `new`: move what the host holds open for it and point the references in
    /// every map it holds at `new` ([`point_script_references`], one undo step per map). With
    /// `restrict`, only its maps and entities (see [`restriction`]). Returns the maps re-pointed,
    /// with their entities.
    fn relocated(
        &mut self,
        old: &str,
        new: &str,
        kind: ProjectItemKind,
        restrict: Option<&[MapReferences]>,
    ) -> Vec<MapReferences>;
    /// `rel` left the project (Trash, or Undo of its creation): close what the host has open.
    fn removed(&mut self, rel: &str);
    /// A trashed `rel` is back, with the text it had open when trashed.
    fn restored(&mut self, rel: &str, script_source: Option<String>);
}

fn refuse<H: ProjectFileHost + ?Sized>(host: &mut H, message: String) -> SceneSdkError {
    host.refused(message.clone());
    SceneSdkError::Io(message)
}

fn path_error<H: ProjectFileHost + ?Sized>(host: &mut H, reason: String) -> SceneSdkError {
    host.refused(format!("Project files stay inside the project: {reason}."));
    SceneSdkError::ValidationFailed {
        component: "project".to_owned(),
        field: "rel_path".to_owned(),
        reason,
    }
}

fn check_rel<H: ProjectFileHost + ?Sized>(host: &mut H, rel: &str) -> Result<(), SceneSdkError> {
    crate::project_path::validate_rel(rel).map_err(|reason| path_error(host, reason))
}

/// Refuses a script path export cannot read (`project_path::portable_asset_path`: no `?`, `#`, `%`, `:`
/// or control character), so Studio and MCP never create or rename a script to a name their
/// open, validation and export then refuse.
fn check_script_name<H: ProjectFileHost + ?Sized>(
    host: &mut H,
    rel: &str,
) -> Result<(), SceneSdkError> {
    if rel.to_ascii_lowercase().ends_with(".pscript")
        && !crate::project_path::portable_asset_path(rel)
    {
        return Err(refuse(
            host,
            format!(
                "Script paths may not contain `?`, `#`, `%`, `:` or control characters, which \
                 export cannot read: `{rel}`."
            ),
        ));
    }
    Ok(())
}

/// The path a new script asked for as `rel_path` gets: `.pscript` is added, and a bare name
/// goes in `behaviors/`.
pub fn new_script_path(rel_path: &str) -> Result<String, SceneSdkError> {
    let mut norm = rel_path.trim().replace('\\', "/");
    if norm.is_empty() {
        return Err(SceneSdkError::Io("File name cannot be empty.".to_owned()));
    }
    if !norm.ends_with(".pscript") {
        norm.push_str(".pscript");
    }
    if !norm.contains('/') {
        norm = format!("behaviors/{norm}");
    }
    Ok(norm)
}

/// Why a built-in library refuses Rename, Move and Trash.
const BUILT_IN_READ_ONLY: &str = "Built-in behaviors come with Patina and cannot be changed. \
     Copy one into the project to change it.";

/// A file or folder name for the name a person typed: lower case, with `_` between words.
fn file_stem_for(name: &str, what: &str) -> Result<String, SceneSdkError> {
    let name = name.trim();
    let name = name.strip_suffix(".pscript").unwrap_or(name);
    let words: Vec<String> = name
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect();
    if words.is_empty() {
        return Err(SceneSdkError::Io(format!(
            "Give the {what} a name with at least one letter or number."
        )));
    }
    Ok(words.join("_"))
}

/// The path a new behavior called `name` gets in `place`.
pub fn new_behavior_path(
    files: &ProjectExplorerState,
    name: &str,
    place: &BehaviorPlace,
) -> Result<String, SceneSdkError> {
    let stem = file_stem_for(name, "behavior")?;
    Ok(match place {
        BehaviorPlace::Scripts => format!("behaviors/{stem}.pscript"),
        BehaviorPlace::Library(folder) | BehaviorPlace::Folder(folder) => {
            format!("{folder}/{stem}.pscript")
        }
        BehaviorPlace::NewLibrary(library) => {
            let library = file_stem_for(library, "library")?;
            let reserved = crate::project_files::BUILT_IN_LIBRARY
                .rsplit('/')
                .next()
                .unwrap_or_default();
            if library == reserved {
                return Err(SceneSdkError::Io(format!(
                    "`{reserved}` is where Patina's built-in behaviors are listed. Give the \
                     library another name."
                )));
            }
            if let Some(existing) = files.libraries().into_iter().find(|l| {
                l.rsplit('/')
                    .next()
                    .is_some_and(|name| name.eq_ignore_ascii_case(&library))
            }) {
                return Err(SceneSdkError::Io(format!(
                    "The library `{existing}` already exists. Choose it under In:, or give \
                     the new library another name."
                )));
            }
            // Beside the libraries the project has, however it spells the folder.
            let known = files.libraries();
            let top = known
                .first()
                .and_then(|l| l.split_once('/'))
                .map_or("libraries", |(top, _)| top);
            format!("{top}/{library}/{stem}.pscript")
        }
    })
}

/// Where renaming `old_rel` to `new_basename` puts it: the same folder, keeping a known
/// extension (`.scene.json`, `.pscript`, ...) the new name leaves off.
pub fn rename_target(old_rel: &str, new_basename: &str) -> Result<String, SceneSdkError> {
    let old_norm = old_rel.trim().replace('\\', "/");
    let mut base = new_basename.trim().replace(['\\', '/'], "");
    if base.is_empty() {
        return Err(SceneSdkError::Io("New name cannot be empty.".to_owned()));
    }
    let old_lower = old_norm.to_ascii_lowercase();
    if let Some(suffix) = [
        ".scene.json",
        ".prefab.json",
        ".pscript",
        ".png",
        ".wav",
        ".ogg",
        ".glb",
    ]
    .into_iter()
    .find(|suffix| old_lower.ends_with(suffix))
        && !base.to_ascii_lowercase().ends_with(suffix)
    {
        base.push_str(&old_norm[old_norm.len() - suffix.len()..]);
    }
    Ok(if let Some((dir, _)) = old_norm.rsplit_once('/') {
        format!("{dir}/{base}")
    } else {
        base
    })
}

/// Where moving `old_rel` into `target_dir` puts it, keeping its name.
pub fn move_target(old_rel: &str, target_dir: &str) -> Result<String, SceneSdkError> {
    let old_norm = old_rel.trim().replace('\\', "/");
    let dir = target_dir
        .trim()
        .trim_matches(['\\', '/'])
        .replace('\\', "/");
    if dir.is_empty() {
        return Err(SceneSdkError::Io(
            "Destination folder cannot be empty.".to_owned(),
        ));
    }
    let base = old_norm.rsplit('/').next().unwrap_or(&old_norm);
    Ok(format!("{dir}/{base}"))
}

/// Check that a script can be created at `norm` (from [`new_script_path`]) without creating
/// it.
pub fn check_create_script<H: ProjectFileHost + ?Sized>(
    host: &mut H,
    norm: &str,
) -> Result<(), SceneSdkError> {
    check_rel(host, norm)?;
    check_script_name(host, norm)?;
    let built_in = format!("{}/", crate::project_files::BUILT_IN_LIBRARY);
    if norm
        .get(..built_in.len())
        .is_some_and(|top| top.eq_ignore_ascii_case(&built_in))
    {
        return Err(refuse(host, BUILT_IN_READ_ONLY.to_owned()));
    }
    if host.files().entries.contains_key(norm) {
        return Err(refuse(
            host,
            format!("A project file already exists at `{norm}`."),
        ));
    }
    #[cfg(not(target_family = "wasm"))]
    if let Some(root) = host.files().project_root.clone() {
        let full = crate::project_path::confined_join(&root, norm)
            .map_err(|reason| path_error(host, reason))?;
        if full.exists() {
            return Err(refuse(
                host,
                format!("File `{}` already exists on disk.", full.display()),
            ));
        }
    }
    Ok(())
}

/// Create a script at `rel_path` (see [`new_script_path`]) holding `source`, on disk when the
/// project is on disk, and record it for Undo File Action. Returns its path.
pub fn create_script<H: ProjectFileHost + ?Sized>(
    host: &mut H,
    rel_path: &str,
    source: &str,
) -> Result<String, SceneSdkError> {
    let norm = new_script_path(rel_path)?;
    check_create_script(host, &norm)?;
    #[cfg(target_family = "wasm")]
    let wrote_disk = false;
    #[cfg(not(target_family = "wasm"))]
    let wrote_disk = if let Some(root) = host.files().project_root.clone() {
        let full = crate::project_path::confined_join(&root, &norm)
            .map_err(|reason| path_error(host, reason))?;
        if let Some(parent) = full.parent() {
            std::fs::create_dir_all(parent).map_err(|e| SceneSdkError::Io(e.to_string()))?;
        }
        // Published whole, and never over a file another program or agent made since the
        // check above: a plain write would truncate it.
        match engine_upgrade::fs::publish_new_file(&full, source.as_bytes()) {
            Ok(()) => {}
            Err(failure) if failure.error.kind() == std::io::ErrorKind::AlreadyExists => {
                return Err(refuse(
                    host,
                    format!("File `{}` already exists on disk.", full.display()),
                ));
            }
            // Written, but its folder could not be confirmed durable: the script is there, so
            // it is registered and Undo File Action can remove it.
            Err(failure)
                if failure.incomplete
                    && std::fs::read(&full).is_ok_and(|on_disk| on_disk == source.as_bytes()) => {}
            Err(failure) if failure.incomplete => {
                return Err(SceneSdkError::Io(format!(
                    "{}. `{}` may have been written; check it before creating the script \
                     again.",
                    failure.error,
                    full.display()
                )));
            }
            Err(failure) => return Err(SceneSdkError::Io(failure.error.to_string())),
        }
        true
    } else {
        false
    };
    host.files_mut().register_script_entry(&norm, false);
    host.created_script(&norm, source, wrote_disk);
    let files = host.files_mut();
    files.selected_row_key = Some(format!("file:{norm}"));
    files.file_undo_stack.push(FileUndoRecord::Created {
        rel_path: norm.clone(),
        wrote_disk,
        source: source.to_owned(),
    });
    Ok(norm)
}

/// Check that `old_rel` can become `new_rel` without changing anything. Returns its entry.
pub fn check_relocate<H: ProjectFileHost + ?Sized>(
    host: &mut H,
    old_norm: &str,
    new_norm: &str,
) -> Result<ProjectFileEntry, SceneSdkError> {
    check_rel(host, old_norm)?;
    check_rel(host, new_norm)?;
    check_script_name(host, new_norm)?;
    let Some(old_entry) = host.files().entries.get(old_norm).cloned() else {
        return Err(refuse(
            host,
            format!("Project file `{old_norm}` not found."),
        ));
    };
    if old_entry.kind == ProjectItemKind::InstalledLibrary {
        return Err(refuse(host, BUILT_IN_READ_ONLY.to_owned()));
    }
    let case_only = old_norm.eq_ignore_ascii_case(new_norm);
    if !case_only && host.files().entries.contains_key(new_norm) {
        return Err(refuse(
            host,
            format!("Cannot move/rename to `{new_norm}`: destination already exists."),
        ));
    }
    Ok(old_entry)
}

/// Rename or move `old_rel` to `new_rel` with its companions, point the open map's scripts at
/// it, and record it for Undo File Action. Returns the new path.
pub fn rename_or_move<H: ProjectFileHost + ?Sized>(
    host: &mut H,
    old_rel: &str,
    new_rel: &str,
) -> Result<String, SceneSdkError> {
    let old_norm = old_rel.trim().replace('\\', "/");
    let new_norm = new_rel.trim().replace('\\', "/");
    if old_norm == new_norm {
        return Ok(new_norm);
    }
    let old_entry = check_relocate(host, &old_norm, &new_norm)?;
    let (disk, keep) = if old_entry.kind == ProjectItemKind::Script {
        plan_disk(host, &old_norm, &new_norm, None)?
    } else {
        (Vec::new(), Vec::new())
    };
    write_rewrites(host, &disk, &keep)?;
    let (moved_disk, held) =
        match relocate_entry(host, &old_norm, &new_norm, &old_entry, None, None) {
            Ok(done) => done,
            Err(error) => {
                put_back(&disk, &keep);
                return Err(error);
            }
        };
    let found = recorded(held, disk, host);
    host.files_mut()
        .file_undo_stack
        .push(FileUndoRecord::RenamedOrMoved {
            old_rel: old_norm,
            new_rel: new_norm.clone(),
            references: found.maps,
            prefabs: found.prefabs,
            recovery: found.recovery,
            moved_disk,
        });
    rescan_prefabs(host, old_entry.kind);
    Ok(new_norm)
}

/// After a file action that moved, removed or restored prefab files, the host's prefab
/// defaults are rediscovered from disk, so a long-running host resolves a duplicate prefab ID
/// to the same file as a host started now (`PrefabRegistry::load_project_prefabs`).
fn rescan_prefabs<H: ProjectFileHost + ?Sized>(host: &mut H, kind: ProjectItemKind) {
    if matches!(kind, ProjectItemKind::Prefab | ProjectItemKind::Folder) {
        host.reload_prefabs();
    }
}

/// Every file renaming script `from` to `to` rewrites on disk, read and checked before any is
/// written: the maps and prefabs the host does not hold, then the recovery copies; and the
/// prefab recovery copies to keep current. With `undo`, the files the rename recorded.
fn plan_disk<H: ProjectFileHost + ?Sized>(
    host: &mut H,
    from: &str,
    to: &str,
    undo: Option<(&[MapReferences], &[PrefabReferences], &[RecoveryReferences])>,
) -> Result<(Vec<FileRewrite>, Vec<Keep>), SceneSdkError> {
    let mut disk = plan_rewrites(host, from, to, undo.map(|u| u.0))?;
    disk.extend(plan_prefab_rewrites(host, from, to, undo.map(|u| u.1))?);
    let rewritten: Vec<String> = disk
        .iter()
        .filter(|r| r.prefab)
        .map(|r| r.path.clone())
        .collect();
    let (copies, keep) = plan_recovery_rewrites(host, from, to, undo.map(|u| u.2), &rewritten)?;
    disk.extend(copies);
    Ok((disk, keep))
}

/// What a rename or its undo re-pointed: the files `held` in memory and those rewritten on
/// `disk`, each in path order. Reloads the host's prefabs when a prefab file was rewritten.
fn recorded<H: ProjectFileHost + ?Sized>(
    mut held: ScriptReferences,
    disk: Vec<FileRewrite>,
    host: &mut H,
) -> ScriptReferences {
    let mut reload = false;
    for rewrite in disk {
        if rewrite.of.is_some() {
            held.recovery.push(rewrite.into_recovery_references());
        } else if rewrite.prefab {
            reload = true;
            held.prefabs.push(rewrite.into_prefab_references());
        } else {
            held.maps.push(rewrite.into_references());
        }
    }
    if reload {
        host.reload_prefabs();
    }
    held.maps.sort_by(|a, b| a.map.cmp(&b.map));
    held.prefabs.sort_by(|a, b| a.prefab.cmp(&b.prefab));
    held.recovery.sort_by(|a, b| a.recovery.cmp(&b.recovery));
    held
}

/// The maps and prefabs renaming or moving script `old` to `new` re-points, without changing
/// anything: those the host holds (an unsaved edit each) and the other project maps and prefabs
/// (rewritten on disk, with `disk` set), each in path order. Refused as the operation would be.
pub fn preview_references<H: ProjectFileHost + ?Sized>(
    host: &mut H,
    old: &str,
    new: &str,
) -> Result<ScriptReferences, SceneSdkError> {
    let mut found = ScriptReferences {
        maps: host
            .held_maps(old)
            .into_iter()
            .filter(|m| !m.entities.is_empty())
            .collect(),
        prefabs: host
            .held_prefabs(old)
            .into_iter()
            .filter(|(_, uses)| *uses)
            .map(|(prefab, _)| PrefabReferences { prefab, disk: None })
            .collect(),
        recovery: Vec::new(),
    };
    if host
        .files()
        .entries
        .get(old)
        .is_some_and(|e| e.kind == ProjectItemKind::Script)
    {
        for rewrite in plan_disk(host, old, new, None)?.0 {
            if rewrite.of.is_some() {
                found.recovery.push(rewrite.into_recovery_references());
            } else if rewrite.prefab {
                found.prefabs.push(rewrite.into_prefab_references());
            } else {
                found.maps.push(rewrite.into_references());
            }
        }
    }
    found.maps.sort_by(|a, b| a.map.cmp(&b.map));
    found.prefabs.sort_by(|a, b| a.prefab.cmp(&b.prefab));
    found.recovery.sort_by(|a, b| a.recovery.cmp(&b.recovery));
    Ok(found)
}

/// Which of a map's entities a host re-points: `None` to leave the map alone (`restrict` names
/// other maps), `Some(None)` for all, `Some(Some(ids))` for those.
pub fn restriction<'a>(
    restrict: Option<&'a [MapReferences]>,
    map: &str,
) -> Option<Option<&'a [u64]>> {
    match restrict {
        None => Some(None),
        Some(maps) => maps
            .iter()
            .find(|m| m.map == map)
            .map(|m| Some(m.entities.as_slice())),
    }
}

/// One map or prefab file to rewrite: its text when read, the text to write and, for a map, the
/// entities it re-points.
#[derive(Debug)]
#[cfg_attr(
    target_family = "wasm",
    allow(dead_code, reason = "the browser has no project files to rewrite")
)]
struct FileRewrite {
    path: String,
    full: std::path::PathBuf,
    read: String,
    write: String,
    entities: Vec<u64>,
    /// The document is a prefab (a prefab file, or a prefab's recovery copy).
    prefab: bool,
    /// For a recovery copy, the map or prefab it recovers.
    of: Option<String>,
}

/// A prefab's recovery copy that is offered back and must stay so: after its prefab file is
/// rewritten, it is kept no older than the file ([`keep_current`]).
#[derive(Debug)]
#[cfg_attr(
    target_family = "wasm",
    allow(dead_code, reason = "the browser has no project files to rewrite")
)]
struct Keep {
    copy: String,
    copy_full: std::path::PathBuf,
    file_full: std::path::PathBuf,
}

/// What kind of file a reference error names.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(
    target_family = "wasm",
    allow(dead_code, reason = "the browser has no project files to rewrite")
)]
enum Doc {
    Map,
    Prefab,
    Recovery,
}

impl FileRewrite {
    fn into_references(self) -> MapReferences {
        MapReferences {
            map: self.path,
            entities: self.entities,
            disk: Some(DiskRewrite {
                before: self.read,
                after: self.write,
            }),
        }
    }

    fn into_prefab_references(self) -> PrefabReferences {
        PrefabReferences {
            prefab: self.path,
            disk: Some(DiskRewrite {
                before: self.read,
                after: self.write,
            }),
        }
    }

    fn into_recovery_references(self) -> RecoveryReferences {
        RecoveryReferences {
            recovery: self.path,
            file: self.of.unwrap_or_default(),
            entities: self.entities,
            disk: DiskRewrite {
                before: self.read,
                after: self.write,
            },
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn doc(&self) -> Doc {
        if self.of.is_some() {
            Doc::Recovery
        } else if self.prefab {
            Doc::Prefab
        } else {
            Doc::Map
        }
    }
}

/// The structured error for the map, prefab or recovery copy at `path`.
#[cfg(not(target_family = "wasm"))]
fn file_error(doc: Doc, code: &'static str, path: &str, reason: String) -> SceneSdkError {
    let path = path.to_owned();
    match doc {
        Doc::Map => SceneSdkError::MapReference {
            code,
            map: path,
            reason,
        },
        Doc::Prefab => SceneSdkError::PrefabReference {
            code,
            prefab: path,
            reason,
        },
        Doc::Recovery => SceneSdkError::RecoveryReference {
            code,
            recovery: path,
            reason,
        },
    }
}

#[cfg(not(target_family = "wasm"))]
fn map_error(code: &'static str, map: &str, reason: String) -> SceneSdkError {
    file_error(Doc::Map, code, map, reason)
}

/// Whether `prefab`'s own `patina.behavior.asset` is `script`: what a rename re-points.
pub fn prefab_uses_script(prefab: &PrefabDocument, script: &str) -> bool {
    prefab
        .components
        .get("patina.behavior")
        .and_then(|v| v.get("asset"))
        .and_then(Value::as_str)
        .is_some_and(|s| s.replace('\\', "/") == script)
}

/// `prefab` with its own `patina.behavior.asset` pointed from `old` at `new`, or `None` when it
/// does not use `old`. Hosts apply it to the prefab drafts they hold as an edit on the draft. No
/// component is validated: a rename changes only the reference.
pub fn point_prefab_reference(
    prefab: &PrefabDocument,
    old: &str,
    new: &str,
) -> Option<PrefabDocument> {
    if !prefab_uses_script(prefab, old) {
        return None;
    }
    let mut out = prefab.clone();
    if let Some(slot) = out
        .components
        .get_mut("patina.behavior")
        .and_then(|v| v.get_mut("asset"))
    {
        *slot = Value::String(new.to_owned());
    }
    Some(out)
}

/// The text of map (or prefab, or recovery copy) `rel`, or `None` when it is no longer there:
/// a regular file of at most [`MAX_REFERENCE_MAP_BYTES`], read whole as the file that was
/// checked. Refused when it is not, including a file grown past the limit or swapped after its
/// check, which is never read as its first bytes or as another file.
#[cfg(not(target_family = "wasm"))]
fn read_map(root: &std::path::Path, rel: &str) -> Result<Option<String>, String> {
    let full = crate::project_path::confined_join(root, rel)?;
    crate::document::read_regular_text(&full, MAX_REFERENCE_MAP_BYTES)
}

#[cfg(not(target_family = "wasm"))]
/// Whether unparseable `text` could hold a reference to `script`.
fn mentions(text: &str, script: &str) -> bool {
    text.contains(script) || text.contains(&script.replace('/', "\\/"))
}

#[cfg(not(target_family = "wasm"))]
/// The JSON pointer of entity `id`'s own script reference.
fn reference_pointer(id: u64) -> String {
    format!("/entities/{id}/components/patina.behavior/asset")
}

#[cfg(not(target_family = "wasm"))]
/// `text` with the script references at `pointers` changed from `from` to `to` and nothing else:
/// each change is a JSON string occurrence of `from`, and the result is checked to differ from
/// `text` in exactly those references.
fn rewrite_text(text: &str, from: &str, to: &str, pointers: &[String]) -> Result<String, String> {
    let original: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let mut expected = original.clone();
    for pointer in pointers {
        let slot = expected
            .pointer_mut(pointer)
            .ok_or_else(|| format!("{pointer} is not a script reference"))?;
        *slot = Value::String(to.to_owned());
    }
    let quoted_from = serde_json::to_string(from).map_err(|e| e.to_string())?;
    let quoted_to = serde_json::to_string(to).map_err(|e| e.to_string())?;
    let candidates: Vec<usize> = text.match_indices(&quoted_from).map(|(i, _)| i).collect();
    let splice = |picks: &[usize]| {
        let mut out = String::with_capacity(text.len());
        let mut at = 0;
        for &i in picks {
            out.push_str(&text[at..i]);
            out.push_str(&quoted_to);
            at = i + quoted_from.len();
        }
        out.push_str(&text[at..]);
        out
    };
    let parsed = |t: &str| serde_json::from_str::<Value>(t).ok();
    let all = splice(&candidates);
    if parsed(&all).as_ref() == Some(&expected) {
        return Ok(all);
    }
    // The path also appears elsewhere (a name, a note): keep each occurrence that alone changes
    // exactly one of the references.
    if candidates.len() > MAX_LOCATE_CANDIDATES {
        return Err(format!(
            "the path appears more than {MAX_LOCATE_CANDIDATES} times in the file"
        ));
    }
    let picks: Vec<usize> = candidates
        .iter()
        .copied()
        .filter(|&i| {
            parsed(&splice(&[i])).is_some_and(|mut changed| {
                pointers.iter().any(|pointer| {
                    if changed.pointer(pointer) != Some(&Value::String(to.to_owned())) {
                        return false;
                    }
                    if let Some(slot) = changed.pointer_mut(pointer) {
                        *slot = Value::String(from.to_owned());
                    }
                    changed == original
                })
            })
        })
        .collect();
    let picked = splice(&picks);
    if parsed(&picked).as_ref() == Some(&expected) {
        Ok(picked)
    } else {
        Err("a reference is written with JSON escapes, so it cannot be changed alone".to_owned())
    }
}

/// The project maps the host does not hold whose references to `from` must be re-pointed at
/// `to`: every map in the file list, or with `undo`, the maps a rename recorded. Reads and
/// checks every one before anything is written.
#[cfg(not(target_family = "wasm"))]
fn plan_rewrites<H: ProjectFileHost + ?Sized>(
    host: &mut H,
    from: &str,
    to: &str,
    undo: Option<&[MapReferences]>,
) -> Result<Vec<FileRewrite>, SceneSdkError> {
    let Some(root) = host.files().project_root.clone() else {
        return Ok(Vec::new());
    };
    let held: Vec<String> = host.held_maps(from).into_iter().map(|m| m.map).collect();
    let maps: Vec<(String, Option<&MapReferences>)> = match undo {
        Some(recorded) => recorded.iter().map(|m| (m.map.clone(), Some(m))).collect(),
        None => host
            .files()
            .entries
            .values()
            .filter(|e| e.kind == ProjectItemKind::MapScene && !e.is_missing)
            .map(|e| (e.rel_path.clone(), None))
            .collect(),
    };
    let doing = if undo.is_some() {
        format!("Not undoing the move of `{to}`")
    } else {
        format!("Not moving `{from}`")
    };
    let mut plans = Vec::new();
    for (map, recorded) in maps {
        if held.contains(&map) {
            continue;
        }
        // Map creation checks ownership with a same-path preview. Even a scene
        // that fails to parse without a literal path could contain an escaped reference.
        let checking_companion = undo.is_none() && from == to;
        let text = match read_map(&root, &map) {
            Err(why) if checking_companion => {
                return Err(maps::blocked_undo(MAP_UNREADABLE, &map, from, why));
            }
            Ok(Some(text)) => text,
            Ok(None) => continue,
            Err(why) => {
                return Err(refuse_map(
                    host,
                    MAP_UNREADABLE,
                    &map,
                    format!(
                        "{doing}: map `{map}` cannot be read ({why}), so its references to `{from}` cannot be re-pointed. Fix or move the map, then try again."
                    ),
                ));
            }
        };
        // Nothing changed in the file since the rename wrote it: put its text back.
        if let Some(rewrite) = recorded.and_then(|m| m.disk.as_ref())
            && rewrite.after == text
        {
            plans.push(FileRewrite {
                full: crate::project_path::confined_join(&root, &map)
                    .map_err(|reason| map_error(MAP_UNREADABLE, &map, reason))?,
                path: map,
                read: text,
                write: rewrite.before.clone(),
                entities: recorded.map(|m| m.entities.clone()).unwrap_or_default(),
                prefab: false,
                of: None,
            });
            continue;
        }
        let doc = match SceneDocument::from_json(&text) {
            Ok(doc) => doc,
            Err(error) if checking_companion => {
                return Err(maps::blocked_undo(
                    MAP_UNPARSEABLE,
                    &map,
                    from,
                    error.to_string(),
                ));
            }
            Err(_) if !mentions(&text, from) => continue,
            Err(error) => {
                return Err(refuse_map(
                    host,
                    MAP_UNPARSEABLE,
                    &map,
                    format!(
                        "{doing}: map `{map}` mentions `{from}` but is not a scene this Patina can read ({error}), so it is not rewritten. Fix the map, then try again."
                    ),
                ));
            }
        };
        let entities: Vec<u64> = script_reference_targets(&doc, from)
            .into_iter()
            .filter(|id| recorded.is_none_or(|m| m.entities.contains(id)))
            .collect();
        if entities.is_empty() {
            continue;
        }
        // A 3D map is left alone, and moving the script anyway would break its reference.
        if let Some(code) = unsupported_space(doc.require_2d()) {
            return Err(refuse_map(
                host,
                code,
                &map,
                format!(
                    "{doing}: map `{map}` uses `{from}` and is a 3D map, which this Patina cannot edit yet, so it is not rewritten. Leave the script where it is, or move that map out of the project first."
                ),
            ));
        }
        let pointers: Vec<String> = entities.iter().map(|&id| reference_pointer(id)).collect();
        let write = rewrite_text(&text, from, to, &pointers).map_err(|why| {
            refuse_map(
                host,
                MAP_REFERENCE_NOT_LOCATED,
                &map,
                format!(
                    "{doing}: in map `{map}`, {why}. Set those entities' script by hand, then try again."
                ),
            )
        })?;
        plans.push(FileRewrite {
            full: crate::project_path::confined_join(&root, &map)
                .map_err(|reason| map_error(MAP_UNREADABLE, &map, reason))?,
            path: map,
            read: text,
            write,
            entities,
            prefab: false,
            of: None,
        });
    }
    Ok(plans)
}

/// The project prefabs the host does not hold as drafts whose own reference to `from` must be
/// re-pointed at `to`: every prefab in the file list, or with `undo`, the prefabs a rename
/// recorded. Reads and checks every one before anything is written. A prefab is only parsed,
/// never validated, so a component the save would refuse does not block a rename.
#[cfg(not(target_family = "wasm"))]
fn plan_prefab_rewrites<H: ProjectFileHost + ?Sized>(
    host: &mut H,
    from: &str,
    to: &str,
    undo: Option<&[PrefabReferences]>,
) -> Result<Vec<FileRewrite>, SceneSdkError> {
    let Some(root) = host.files().project_root.clone() else {
        return Ok(Vec::new());
    };
    let held: Vec<String> = host.held_prefabs(from).into_iter().map(|p| p.0).collect();
    let prefabs: Vec<(String, Option<&PrefabReferences>)> = match undo {
        Some(recorded) => recorded
            .iter()
            .map(|p| (p.prefab.clone(), Some(p)))
            .collect(),
        None => host
            .files()
            .entries
            .values()
            .filter(|e| e.kind == ProjectItemKind::Prefab && !e.is_missing)
            .map(|e| (e.rel_path.clone(), None))
            .collect(),
    };
    let doing = if undo.is_some() {
        format!("Not undoing the move of `{to}`")
    } else {
        format!("Not moving `{from}`")
    };
    let mut plans = Vec::new();
    for (prefab, recorded) in prefabs {
        if held.contains(&prefab) {
            continue;
        }
        let full = || {
            crate::project_path::confined_join(&root, &prefab)
                .map_err(|reason| file_error(Doc::Prefab, PREFAB_UNREADABLE, &prefab, reason))
        };
        let text = match read_map(&root, &prefab) {
            Ok(Some(text)) => text,
            Ok(None) => continue,
            Err(why) => {
                return Err(refuse_file(
                    host,
                    Doc::Prefab,
                    PREFAB_UNREADABLE,
                    &prefab,
                    format!(
                        "{doing}: prefab `{prefab}` cannot be read ({why}), so its reference to `{from}` cannot be re-pointed. Fix or move the prefab, then try again."
                    ),
                ));
            }
        };
        // Nothing changed in the file since the rename wrote it: put its text back.
        if let Some(rewrite) = recorded.and_then(|p| p.disk.as_ref())
            && rewrite.after == text
        {
            plans.push(FileRewrite {
                full: full()?,
                path: prefab,
                read: text,
                write: rewrite.before.clone(),
                entities: Vec::new(),
                prefab: true,
                of: None,
            });
            continue;
        }
        let doc = match PrefabDocument::from_json(&text) {
            Ok(doc) => doc,
            Err(_) if !mentions(&text, from) => continue,
            Err(error) => {
                return Err(refuse_file(
                    host,
                    Doc::Prefab,
                    PREFAB_UNPARSEABLE,
                    &prefab,
                    format!(
                        "{doing}: prefab `{prefab}` mentions `{from}` but is not a prefab this Patina can read ({error}), so it is not rewritten. Fix the prefab, then try again."
                    ),
                ));
            }
        };
        if !prefab_uses_script(&doc, from) {
            continue;
        }
        if let Some(code) = unsupported_space(doc.require_2d()) {
            return Err(refuse_file(
                host,
                Doc::Prefab,
                code,
                &prefab,
                format!(
                    "{doing}: prefab `{prefab}` uses `{from}` and is a 3D prefab, which this Patina cannot edit yet, so it is not rewritten. Leave the script where it is, or move that prefab out of the project first."
                ),
            ));
        }
        let write = rewrite_text(&text, from, to, &[PREFAB_REFERENCE.to_owned()]).map_err(|why| {
            refuse_file(
                host,
                Doc::Prefab,
                MAP_REFERENCE_NOT_LOCATED,
                &prefab,
                format!(
                    "{doing}: in prefab `{prefab}`, {why}. Set its script by hand, then try again."
                ),
            )
        })?;
        plans.push(FileRewrite {
            full: full()?,
            path: prefab,
            read: text,
            write,
            entities: Vec::new(),
            prefab: true,
            of: None,
        });
    }
    Ok(plans)
}

/// The recovery copies of maps and prefabs whose references to `from` must be re-pointed at
/// `to`, and the prefab copies to keep current because their prefab file (in
/// `rewritten_prefabs`) is rewritten. Only copies that would be offered back are read: a map's
/// whenever it exists, a prefab's while [`crate::document::draft_recovery_is_current`] holds. A
/// prefab copy that is not offered is ignored, as Studio ignores it. Every host rewrites them,
/// held or not: a recovery copy is a file, never a document held in memory.
#[cfg(not(target_family = "wasm"))]
fn plan_recovery_rewrites<H: ProjectFileHost + ?Sized>(
    host: &mut H,
    from: &str,
    to: &str,
    undo: Option<&[RecoveryReferences]>,
    rewritten_prefabs: &[String],
) -> Result<(Vec<FileRewrite>, Vec<Keep>), SceneSdkError> {
    let Some(root) = host.files().project_root.clone() else {
        return Ok((Vec::new(), Vec::new()));
    };
    let is_prefab = |rel: &str| rel.to_ascii_lowercase().ends_with(".prefab.json");
    let mut files: Vec<(String, Option<&RecoveryReferences>)> = match undo {
        Some(recorded) => recorded.iter().map(|r| (r.file.clone(), Some(r))).collect(),
        None => host
            .files()
            .entries
            .values()
            .filter(|e| {
                matches!(e.kind, ProjectItemKind::MapScene | ProjectItemKind::Prefab)
                    && !e.is_missing
            })
            .map(|e| (e.rel_path.clone(), None))
            .collect(),
    };
    // A rewritten prefab whose copy was not recorded is still kept current.
    for prefab in rewritten_prefabs {
        if !files.iter().any(|(f, _)| f == prefab) {
            files.push((prefab.clone(), None));
        }
    }
    let doing = if undo.is_some() {
        format!("Not undoing the move of `{to}`")
    } else {
        format!("Not moving `{from}`")
    };
    let mut plans = Vec::new();
    let mut keep = Vec::new();
    for (file, recorded) in files {
        let prefab = is_prefab(&file);
        let copy = format!("{file}.autosave.json");
        let join = |rel: &str| {
            crate::project_path::confined_join(&root, rel)
                .map_err(|reason| file_error(Doc::Recovery, RECOVERY_UNREADABLE, &copy, reason))
        };
        let (copy_full, file_full) = (join(&copy)?, join(&file)?);
        let text = if prefab {
            // Read as Studio reads it back, so a copy Studio would not offer is left alone.
            match crate::document::read_draft_recovery(&file_full, &file_full) {
                Some(text) => text,
                None => continue,
            }
        } else {
            if !copy_full.exists() {
                continue; // What Studio checks before offering a map's copy.
            }
            // Read as Studio's map recovery reads it back.
            match crate::document::read_map_recovery(&file_full) {
                Ok(Some(text)) => text,
                Ok(None) => continue,
                Err(why) => {
                    return Err(refuse_file(
                        host,
                        Doc::Recovery,
                        RECOVERY_UNREADABLE,
                        &copy,
                        format!(
                            "{doing}: the recovery copy `{copy}` of `{file}` cannot be read ({why}), so its references to `{from}` cannot be re-pointed. Recover or remove it, then try again."
                        ),
                    ));
                }
            }
        };
        if prefab && rewritten_prefabs.contains(&file) {
            keep.push(Keep {
                copy: copy.clone(),
                copy_full: copy_full.clone(),
                file_full: file_full.clone(),
            });
        }
        if undo.is_some() && recorded.is_none() {
            continue; // Only kept current.
        }
        // Nothing changed in the copy since the rename wrote it: put its text back.
        if let Some(rewrite) = recorded
            && rewrite.disk.after == text
        {
            plans.push(FileRewrite {
                path: copy,
                full: copy_full,
                read: text,
                write: rewrite.disk.before.clone(),
                entities: rewrite.entities.clone(),
                prefab,
                of: Some(file),
            });
            continue;
        }
        let unparseable = |host: &mut H, error: SceneSdkError| {
            refuse_file(
                host,
                Doc::Recovery,
                RECOVERY_UNPARSEABLE,
                &copy,
                format!(
                    "{doing}: the recovery copy `{copy}` of `{file}` mentions `{from}` but cannot be read by this Patina ({error}), so it is not rewritten. Recover or remove it, then try again."
                ),
            )
        };
        let (entities, pointers): (Vec<u64>, Vec<String>) = if prefab {
            match PrefabDocument::from_json(&text) {
                // Not offered back, so left alone.
                Ok(doc) if doc.require_2d().is_err() => continue,
                Ok(doc) if prefab_uses_script(&doc, from) => {
                    (Vec::new(), vec![PREFAB_REFERENCE.to_owned()])
                }
                Ok(_) => continue,
                Err(_) if !mentions(&text, from) => continue,
                Err(error) => return Err(unparseable(host, error)),
            }
        } else {
            match SceneDocument::from_json(&text) {
                Ok(doc) => {
                    let ids: Vec<u64> = script_reference_targets(&doc, from)
                        .into_iter()
                        .filter(|id| recorded.is_none_or(|r| r.entities.contains(id)))
                        .collect();
                    if !ids.is_empty()
                        && let Some(code) = unsupported_space(doc.require_2d())
                    {
                        return Err(refuse_file(
                            host,
                            Doc::Recovery,
                            code,
                            &copy,
                            format!(
                                "{doing}: the recovery copy `{copy}` of `{file}` uses `{from}` and is a 3D map, which this Patina cannot edit yet, so it is not rewritten. Remove the copy, or leave the script where it is."
                            ),
                        ));
                    }
                    let pointers = ids.iter().map(|&id| reference_pointer(id)).collect();
                    (ids, pointers)
                }
                Err(_) if !mentions(&text, from) => continue,
                Err(error) => return Err(unparseable(host, error)),
            }
        };
        if pointers.is_empty() {
            continue;
        }
        let write = rewrite_text(&text, from, to, &pointers).map_err(|why| {
            refuse_file(
                host,
                Doc::Recovery,
                MAP_REFERENCE_NOT_LOCATED,
                &copy,
                format!(
                    "{doing}: in the recovery copy `{copy}`, {why}. Recover it and set the script by hand, or remove it, then try again."
                ),
            )
        })?;
        plans.push(FileRewrite {
            path: copy,
            full: copy_full,
            read: text,
            write,
            entities,
            prefab,
            of: Some(file),
        });
    }
    Ok((plans, keep))
}

/// Keep each prefab recovery copy in `keep` no older than its prefab file, so one that was
/// offered back before the files were written still is. Changes no bytes.
#[cfg(not(target_family = "wasm"))]
fn keep_current(keep: &[Keep]) -> Result<(), (String, String)> {
    for k in keep {
        let Ok(file_time) = std::fs::metadata(&k.file_full).and_then(|m| m.modified()) else {
            continue;
        };
        let Ok(copy_time) = std::fs::symlink_metadata(&k.copy_full).and_then(|m| m.modified())
        else {
            continue; // Gone meanwhile: nothing left to offer.
        };
        if copy_time < file_time {
            std::fs::File::options()
                .write(true)
                .open(&k.copy_full)
                .and_then(|f| f.set_modified(file_time))
                .map_err(|e| (k.copy.clone(), e.to_string()))?;
        }
    }
    Ok(())
}

#[cfg(target_family = "wasm")]
fn plan_recovery_rewrites<H: ProjectFileHost + ?Sized>(
    _host: &mut H,
    _from: &str,
    _to: &str,
    _undo: Option<&[RecoveryReferences]>,
    _rewritten_prefabs: &[String],
) -> Result<(Vec<FileRewrite>, Vec<Keep>), SceneSdkError> {
    Ok((Vec::new(), Vec::new()))
}

#[cfg(target_family = "wasm")]
fn plan_prefab_rewrites<H: ProjectFileHost + ?Sized>(
    _host: &mut H,
    _from: &str,
    _to: &str,
    _undo: Option<&[PrefabReferences]>,
) -> Result<Vec<FileRewrite>, SceneSdkError> {
    Ok(Vec::new())
}

#[cfg(target_family = "wasm")]
fn plan_rewrites<H: ProjectFileHost + ?Sized>(
    _host: &mut H,
    _from: &str,
    _to: &str,
    _undo: Option<&[MapReferences]>,
) -> Result<Vec<FileRewrite>, SceneSdkError> {
    Ok(Vec::new())
}

/// The refusal's code when `space` says the document is a 3D one, which no host edits yet.
#[cfg(not(target_family = "wasm"))]
fn unsupported_space(space: Result<(), SceneSdkError>) -> Option<&'static str> {
    match space {
        Err(SceneSdkError::Space(refused)) => Some(refused.code),
        _ => None,
    }
}

#[cfg(not(target_family = "wasm"))]
fn refuse_map<H: ProjectFileHost + ?Sized>(
    host: &mut H,
    code: &'static str,
    map: &str,
    reason: String,
) -> SceneSdkError {
    refuse_file(host, Doc::Map, code, map, reason)
}

#[cfg(not(target_family = "wasm"))]
fn refuse_file<H: ProjectFileHost + ?Sized>(
    host: &mut H,
    doc: Doc,
    code: &'static str,
    path: &str,
    reason: String,
) -> SceneSdkError {
    host.refused(reason.clone());
    file_error(doc, code, path, reason)
}

/// Write `plans`, each only while its file still holds the text it was planned from. On a
/// failure the maps already written are put back and nothing is left half done.
#[cfg(not(target_family = "wasm"))]
fn write_rewrites<H: ProjectFileHost + ?Sized>(
    host: &mut H,
    plans: &[FileRewrite],
    keep: &[Keep],
) -> Result<(), SceneSdkError> {
    use std::io::Write;
    for (done, plan) in plans.iter().enumerate() {
        let root = host.files().project_root.clone().unwrap_or_default();
        let (noun, changed) = match plan.doc() {
            Doc::Map => ("map", MAP_CHANGED),
            Doc::Prefab => ("prefab", PREFAB_CHANGED),
            Doc::Recovery => ("recovery copy", RECOVERY_CHANGED),
        };
        let failure = match read_map(&root, &plan.path) {
            Ok(Some(now)) if now == plan.read => {
                crate::document::write_replacement(&plan.full, |file| {
                    file.write_all(plan.write.as_bytes())
                })
                .err()
                .map(|e| {
                    (
                        MAP_WRITE_FAILED,
                        format!("{noun} `{}` could not be written ({e})", plan.path),
                    )
                })
            }
            Ok(_) => Some((
                changed,
                format!(
                    "{noun} `{}` changed on disk while it was being re-pointed, and is left as it is now",
                    plan.path
                ),
            )),
            Err(why) => Some((
                changed,
                format!("{noun} `{}` can no longer be read ({why})", plan.path),
            )),
        };
        if let Some((code, what)) = failure {
            let restored = put_back(&plans[..done], keep);
            return Err(refuse_file(
                host,
                plan.doc(),
                code,
                &plan.path,
                format!("Nothing was moved: {what}. {restored}Try again."),
            ));
        }
    }
    if let Err((copy, why)) = keep_current(keep) {
        let restored = put_back(plans, keep);
        return Err(refuse_file(
            host,
            Doc::Recovery,
            MAP_WRITE_FAILED,
            &copy,
            format!(
                "Nothing was moved: the recovery copy `{copy}` could not be kept as recent as its prefab ({why}). {restored}Try again."
            ),
        ));
    }
    Ok(())
}

#[cfg(target_family = "wasm")]
fn write_rewrites<H: ProjectFileHost + ?Sized>(
    _host: &mut H,
    _plans: &[FileRewrite],
    _keep: &[Keep],
) -> Result<(), SceneSdkError> {
    Ok(())
}

/// Put back the files `written` changed, last first, each only while it still holds what was
/// written, then keep the prefab recovery copies in `keep` current again. Says which could not
/// be put back.
#[cfg(not(target_family = "wasm"))]
fn put_back(written: &[FileRewrite], keep: &[Keep]) -> String {
    let mut left = Vec::new();
    for plan in written.iter().rev() {
        use std::io::Write;
        let unchanged = std::fs::read_to_string(&plan.full).is_ok_and(|now| now == plan.write);
        let ok = unchanged
            && crate::document::write_replacement(&plan.full, |file| {
                file.write_all(plan.read.as_bytes())
            })
            .is_ok();
        if !ok {
            left.push(format!("`{}`", plan.path));
        }
    }
    if let Err((copy, _)) = keep_current(keep) {
        left.push(format!("`{copy}` (now older than its prefab)"));
    }
    if left.is_empty() {
        String::new()
    } else {
        format!(
            "These files could not be put back and still point at the new path: {}. ",
            left.join(", ")
        )
    }
}

#[cfg(target_family = "wasm")]
fn put_back(_written: &[FileRewrite], _keep: &[Keep]) -> String {
    String::new()
}

fn relocate_entry<H: ProjectFileHost + ?Sized>(
    host: &mut H,
    old_norm: &str,
    new_norm: &str,
    old_entry: &ProjectFileEntry,
    restrict: Option<&[MapReferences]>,
    restrict_prefabs: Option<&[PrefabReferences]>,
) -> Result<(bool, ScriptReferences), SceneSdkError> {
    #[cfg(target_family = "wasm")]
    let moved_disk = false;
    #[cfg(not(target_family = "wasm"))]
    let moved_disk = if let Some(root) = host.files().project_root.clone() {
        crate::file_relocation::relocate(&root, old_norm, new_norm, old_entry.kind)
            .inspect_err(|error| host.refused(error.to_string()))?
    } else {
        false
    };
    let files = host.files_mut();
    files.entries.remove(old_norm);
    if old_entry.kind == ProjectItemKind::Script {
        files.register_script_entry(new_norm, old_entry.is_missing);
    } else if old_entry.kind == ProjectItemKind::MapScene {
        files.register_map_entry(new_norm);
    } else if old_entry.kind == ProjectItemKind::Model3d {
        files.register_model3d_entry(new_norm);
        if old_entry.is_missing
            && let Some(entry) = files.entries.get_mut(new_norm)
        {
            entry.is_missing = true;
        }
    } else {
        let base = new_norm.rsplit('/').next().unwrap_or(new_norm).to_owned();
        let mut updated = old_entry.clone();
        new_norm.clone_into(&mut updated.rel_path);
        updated.display_name = base;
        files.entries.insert(new_norm.to_owned(), updated);
    }
    files.rename_open_tabs(old_norm, new_norm);
    if files.selected_row_key.as_deref() == Some(&format!("file:{old_norm}")) {
        files.selected_row_key = Some(format!("file:{new_norm}"));
    }
    let maps = host
        .relocated(old_norm, new_norm, old_entry.kind, restrict)
        .into_iter()
        .filter(|m| !m.entities.is_empty())
        .collect();
    let prefabs = if old_entry.kind == ProjectItemKind::Script {
        host.relocated_prefabs(old_norm, new_norm, restrict_prefabs)
            .into_iter()
            .map(|prefab| PrefabReferences { prefab, disk: None })
            .collect()
    } else {
        Vec::new()
    };
    Ok((
        moved_disk,
        ScriptReferences {
            maps,
            prefabs,
            recovery: Vec::new(),
        },
    ))
}

/// Check that `rel` can go to Trash without changing anything. Returns its entry.
pub fn check_trash<H: ProjectFileHost + ?Sized>(
    host: &mut H,
    norm: &str,
) -> Result<ProjectFileEntry, SceneSdkError> {
    check_rel(host, norm)?;
    let Some(entry) = host.files().entries.get(norm).cloned() else {
        return Err(refuse(host, format!("Project file `{norm}` not found.")));
    };
    if entry.kind == ProjectItemKind::InstalledLibrary {
        return Err(refuse(host, BUILT_IN_READ_ONLY.to_owned()));
    }
    if entry.kind == ProjectItemKind::MapScene && norm == host.active_map() {
        return Err(refuse(
            host,
            "Cannot delete the currently active map scene.".to_owned(),
        ));
    }
    if host.trash_would_lose_edits(norm) {
        let error = SceneSdkError::FileHasUnsavedEdits {
            path: norm.to_owned(),
            kind: entry.kind,
        };
        host.refused(error.to_string());
        return Err(error);
    }
    #[cfg(not(target_family = "wasm"))]
    if let Some(root) = host.files().project_root.clone() {
        crate::project_path::confined_join(&root, norm)
            .map_err(|reason| path_error(host, reason))?;
    }
    Ok(entry)
}

/// Move `rel` and its companions to the project's Trash folder (nothing is deleted), and
/// record it for Undo File Action. A file the open map still uses stays listed as missing.
pub fn trash<H: ProjectFileHost + ?Sized>(host: &mut H, rel: &str) -> Result<(), SceneSdkError> {
    let norm = rel.trim().replace('\\', "/");
    let entry = check_trash(host, &norm)?;
    #[cfg(target_family = "wasm")]
    let trashed: Vec<(String, std::path::PathBuf)> = Vec::new();
    #[cfg(not(target_family = "wasm"))]
    let trashed = if let Some(root) = host.files().project_root.clone() {
        crate::file_relocation::move_to_trash(&root, &norm, entry.kind)
            .inspect_err(|error| host.refused(error.to_string()))?
    } else {
        Vec::new()
    };
    let (script, script_source) = match host.script_drafts() {
        Some(drafts) => (drafts.take_for_trash(&norm), None),
        None => (None, host.script_source(&norm)),
    };
    let prefab = host
        .prefab_drafts()
        .and_then(|drafts| drafts.take_for_trash(&norm));
    host.removed(&norm);
    let kept_as_missing = host.has_dependents(&norm);
    let files = host.files_mut();
    if kept_as_missing {
        if let Some(ent) = files.entries.get_mut(&norm) {
            ent.is_missing = true;
        }
    } else {
        files.entries.remove(&norm);
    }
    if files.selected_row_key.as_deref() == Some(&format!("file:{norm}")) && !kept_as_missing {
        files.selected_row_key = files.entries.keys().next().map(|k| format!("file:{k}"));
    }
    let kind = entry.kind;
    files.file_undo_stack.push(FileUndoRecord::Trashed {
        entry,
        script_source,
        script,
        prefab,
        trashed,
        kept_as_missing,
    });
    rescan_prefabs(host, kind);
    Ok(())
}

/// What Undo File Action would undo next, for a dry run.
pub fn describe_undo(files: &ProjectExplorerState) -> Option<String> {
    files.file_undo_stack.last().map(|record| match record {
        #[cfg(not(target_family = "wasm"))]
        FileUndoRecord::CreatedMap { rel_path, .. } => format!("Undo create `{rel_path}`"),
        FileUndoRecord::Created { rel_path, .. } => format!("Undo create `{rel_path}`"),
        FileUndoRecord::RenamedOrMoved {
            old_rel, new_rel, ..
        } => format!("Undo move/rename `{new_rel}` -> `{old_rel}`"),
        FileUndoRecord::Trashed { entry, .. } => {
            format!("Restored `{}` from Trash", entry.rel_path)
        }
    })
}

/// Undo the most recent file operation. A refused undo keeps its record, so it can be tried
/// again once the conflict is resolved. Returns a summary, or `None` with nothing to undo.
pub fn undo<H: ProjectFileHost + ?Sized>(host: &mut H) -> Result<Option<String>, SceneSdkError> {
    #[cfg(not(target_family = "wasm"))]
    maps::check_undo(host).inspect_err(|e| host.refused(e.to_string()))?;
    let kind = match host.files().file_undo_stack.last() {
        Some(FileUndoRecord::Trashed { entry, .. }) => entry.kind,
        Some(FileUndoRecord::RenamedOrMoved { new_rel, .. }) => host
            .files()
            .entries
            .get(new_rel)
            .map_or(ProjectItemKind::Folder, |e| e.kind),
        Some(FileUndoRecord::Created { rel_path, .. }) => host
            .files()
            .entries
            .get(rel_path)
            .map_or(ProjectItemKind::Script, |e| e.kind),
        _ => ProjectItemKind::Script,
    };
    let undone = undo_record(host);
    if matches!(undone, Ok(Some(_))) {
        rescan_prefabs(host, kind);
    }
    undone
}

/// Whether undoing the creation of `rel_path`, written as `source`, would lose anything. Undo
/// removes only what was created: a script or prefab edited since (in the host or on disk) is
/// the user's work, and stays.
fn check_created<H: ProjectFileHost + ?Sized>(
    host: &mut H,
    rel_path: &str,
    wrote_disk: bool,
    source: &str,
) -> Result<(), SceneSdkError> {
    #[cfg(not(target_family = "wasm"))]
    if rel_path.ends_with(prefabs::SUFFIX) {
        return prefabs::check_undo(host, rel_path, source);
    }
    let kept = |why: &str| {
        Err(SceneSdkError::Io(format!(
            "Not undoing the creation of `{rel_path}`: {why}. Move it to Trash instead."
        )))
    };
    if host
        .script_source(rel_path)
        .is_some_and(|open| open != source)
    {
        return kept("it has been edited");
    }
    #[cfg(not(target_family = "wasm"))]
    if wrote_disk && let Some(root) = host.files().project_root.as_ref() {
        let full = crate::project_path::confined_join(root, rel_path).map_err(SceneSdkError::Io)?;
        match std::fs::read(&full) {
            Ok(bytes) if bytes != source.as_bytes() => return kept("the file changed on disk"),
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                return Err(SceneSdkError::Io(e.to_string()));
            }
            _ => {}
        }
    }
    #[cfg(target_family = "wasm")]
    let _ = wrote_disk;
    Ok(())
}

fn undo_record<H: ProjectFileHost + ?Sized>(host: &mut H) -> Result<Option<String>, SceneSdkError> {
    let Some(record) = host.files_mut().file_undo_stack.pop() else {
        return Ok(None);
    };
    match record {
        #[cfg(not(target_family = "wasm"))]
        FileUndoRecord::CreatedMap {
            rel_path,
            files,
            mut folders,
        } => {
            if let Err(error) = maps::undo(host, &files, &mut folders) {
                host.refused(error.to_string());
                host.files_mut()
                    .file_undo_stack
                    .push(FileUndoRecord::CreatedMap {
                        rel_path,
                        files,
                        folders,
                    });
                return Err(error);
            }
            Ok(Some(format!("Undo create `{rel_path}`")))
        }
        FileUndoRecord::Created {
            rel_path,
            wrote_disk,
            source,
        } => {
            let removed = check_created(host, &rel_path, wrote_disk, &source);
            #[cfg(not(target_family = "wasm"))]
            let removed = removed.and_then(|()| match host.files().project_root.clone() {
                Some(root) if wrote_disk => crate::project_path::confined_join(&root, &rel_path)
                    .map_err(SceneSdkError::Io)
                    .and_then(|full| match std::fs::remove_file(&full) {
                        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                            Err(SceneSdkError::Io(e.to_string()))
                        }
                        _ => Ok(()),
                    }),
                _ => Ok(()),
            });
            if let Err(error) = removed {
                host.refused(error.to_string());
                host.files_mut()
                    .file_undo_stack
                    .push(FileUndoRecord::Created {
                        rel_path,
                        wrote_disk,
                        source,
                    });
                return Err(error);
            }
            host.removed(&rel_path);
            host.files_mut().entries.remove(&rel_path);
            #[cfg(not(target_family = "wasm"))]
            if rel_path.ends_with(prefabs::SUFFIX) {
                if let Some(drafts) = host.prefab_drafts() {
                    drafts.close(&rel_path);
                }
                // A scan only adds prefabs, and one with no file must not be placed.
                if let Some(prefabs) = host.prefab_registry() {
                    prefabs.forget_project_prefab(&rel_path);
                }
            }
            Ok(Some(format!("Undo create `{rel_path}`")))
        }
        FileUndoRecord::RenamedOrMoved {
            old_rel,
            new_rel,
            references,
            prefabs,
            recovery,
            moved_disk,
        } => {
            // The maps and prefabs not held now are planned and written first, then the file
            // moves back and the held ones are re-pointed; a failure puts the files back and
            // keeps the record.
            let result = host
                .files()
                .entries
                .get(&new_rel)
                .cloned()
                .ok_or_else(|| {
                    SceneSdkError::Io(format!(
                        "Cannot undo rename: `{new_rel}` is no longer in project."
                    ))
                })
                .and_then(|entry| {
                    let (disk, keep) = plan_disk(
                        host,
                        &new_rel,
                        &old_rel,
                        Some((&references, &prefabs, &recovery)),
                    )?;
                    write_rewrites(host, &disk, &keep)?;
                    match relocate_entry(
                        host,
                        &new_rel,
                        &old_rel,
                        &entry,
                        Some(&references),
                        Some(&prefabs),
                    ) {
                        Ok((_, held)) => {
                            recorded(held, disk, host);
                            Ok(())
                        }
                        Err(error) => {
                            put_back(&disk, &keep);
                            Err(error)
                        }
                    }
                });
            if let Err(error) = result {
                host.files_mut()
                    .file_undo_stack
                    .push(FileUndoRecord::RenamedOrMoved {
                        old_rel,
                        new_rel,
                        references,
                        prefabs,
                        recovery,
                        moved_disk,
                    });
                return Err(error);
            }
            Ok(Some(format!("Undo move/rename `{new_rel}` -> `{old_rel}`")))
        }
        FileUndoRecord::Trashed {
            mut entry,
            script_source,
            script,
            prefab,
            trashed,
            kept_as_missing,
        } => {
            let rel = entry.rel_path.clone();
            // Something new at the path is never overwritten: the record stays for later.
            let occupied = (script.is_some()
                && (host.script_drafts().is_none() || host.script_source(&rel).is_some()))
                || (prefab.is_some() && host.prefab_drafts().is_none_or(|d| d.contains(&rel)))
                || host
                    .files()
                    .entries
                    .get(&rel)
                    .is_some_and(|e| !e.is_missing);
            #[cfg(not(target_family = "wasm"))]
            let restored = if occupied {
                Err(SceneSdkError::Io(format!(
                    "Cannot restore `{rel}` from Trash: the project has a file there again. Rename or move it, then Undo again."
                )))
            } else if let Some(root) = host.files().project_root.clone() {
                crate::file_relocation::restore_from_trash(&root, &trashed)
            } else {
                Ok(())
            };
            #[cfg(target_family = "wasm")]
            let restored: Result<(), SceneSdkError> = if occupied {
                Err(SceneSdkError::Io(format!(
                    "Cannot restore `{rel}`: the project has a file there again."
                )))
            } else {
                Ok(())
            };
            if let Err(error) = restored {
                host.refused(error.to_string());
                host.files_mut()
                    .file_undo_stack
                    .push(FileUndoRecord::Trashed {
                        entry,
                        script_source,
                        script,
                        prefab,
                        trashed,
                        kept_as_missing,
                    });
                return Err(error);
            }
            entry.is_missing = false;
            let files = host.files_mut();
            files.entries.insert(rel.clone(), entry);
            files.selected_row_key = Some(format!("file:{rel}"));
            if let (Some(draft), Some(drafts)) = (prefab, host.prefab_drafts()) {
                drafts.restore_trashed(&rel, *draft);
            }
            if let (Some(draft), Some(drafts)) = (script, host.script_drafts()) {
                drafts.restore_trashed(&rel, *draft);
            }
            host.restored(&rel, script_source);
            Ok(Some(format!("Restored `{rel}` from Trash")))
        }
    }
}

/// Entities in `doc` whose resolved `patina.behavior` script is `rel`, as
/// `"Name (#id in Scene)"`.
pub fn script_dependents(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    rel: &str,
) -> Vec<String> {
    let norm = rel.replace('\\', "/");
    let mut deps = Vec::new();
    for (&eid, rec) in &doc.entities {
        if let Ok(resolved) = rec.resolve_components(registry, prefabs)
            && resolved
                .get("patina.behavior")
                .and_then(|v| v.get("asset"))
                .and_then(Value::as_str)
                .is_some_and(|s| s.replace('\\', "/") == norm)
        {
            let label = resolved
                .get("engine.name")
                .and_then(|v| v.get("value"))
                .and_then(Value::as_str)
                .unwrap_or("Entity");
            deps.push(format!("{} (#{} in {})", label, eid.0, doc.name));
        }
    }
    deps
}

pub use crate::drafts::script_reference_targets;

/// Point every `patina.behavior.asset` in `doc` that is `old` (only `restrict`'s entities, when
/// given) at `new`, as scene edits on `undo` sharing `gesture`, so they undo as one step and
/// leave the map unsaved. Hosts call it for each map they hold. Returns the entities re-pointed and those whose edit was refused.
#[allow(
    clippy::too_many_arguments,
    reason = "the scene, its undo stack and the rename"
)]
pub fn point_script_references(
    doc: &mut SceneDocument,
    undo: &mut UndoStack,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    old: &str,
    new: &str,
    restrict: Option<&[u64]>,
    gesture: u64,
) -> (Vec<u64>, Vec<(u64, SceneSdkError)>) {
    let targets: Vec<u64> = script_reference_targets(doc, old)
        .into_iter()
        .filter(|id| restrict.is_none_or(|allowed| allowed.contains(id)))
        .collect();
    let mut updated = Vec::new();
    let mut failed = Vec::new();
    for id in targets {
        let eid = SceneEntityId(id);
        let edit = SceneEdit::Set {
            entity: eid,
            component: "patina.behavior".to_owned(),
            field: "asset".to_owned(),
            value: Value::String(new.to_owned()),
        };
        match edit.execute(undo, doc, registry, prefabs, Some(gesture)) {
            Ok(()) => updated.push(eid.0),
            Err(error) => failed.push((eid.0, error)),
        }
    }
    (updated, failed)
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use crate::{EntityRecord, SceneEntityId};
    use serde_json::json;

    const OLD: &str = "behaviors/a.pscript";
    const NEW: &str = "behaviors/quests/b.pscript";

    /// The script reference pointers of entities `ids`.
    fn at(ids: &[u64]) -> Vec<String> {
        ids.iter().map(|&id| reference_pointer(id)).collect()
    }

    /// A map where entities 1 and 3 use `OLD` and entity 2 is named after it.
    fn map_text() -> String {
        let mut doc = SceneDocument::new_template("Test", 32);
        for (id, components) in [
            (1, json!({"patina.behavior": {"asset": OLD}})),
            (2, json!({"engine.name": {"value": OLD}})),
            (3, json!({"patina.behavior": {"asset": OLD}})),
        ] {
            doc.entities.insert(
                SceneEntityId(id),
                EntityRecord {
                    extra: Default::default(),
                    id: SceneEntityId(id),
                    prefab: None,
                    components: serde_json::from_value(components).unwrap(),
                },
            );
        }
        doc.to_json_pretty().unwrap()
    }

    #[test]
    fn a_rewrite_changes_the_references_text_and_nothing_else() {
        let text = map_text();
        let out = rewrite_text(&text, OLD, NEW, &at(&[1, 3])).unwrap();
        let doc = SceneDocument::from_json(&out).unwrap();
        assert_eq!(script_reference_targets(&doc, NEW), [1, 3]);
        assert_eq!(
            doc.entities[&SceneEntityId(2)].components["engine.name"]["value"],
            OLD,
            "a name that happens to be the path stays"
        );
        // Byte for byte the same file but for the two references.
        let expected: String = {
            let quoted = format!("\"{OLD}\"");
            let mut parts = text.split(&quoted);
            let mut out = parts.next().unwrap().to_owned();
            for (i, part) in parts.enumerate() {
                out.push_str(&if i == 1 {
                    quoted.clone()
                } else {
                    format!("\"{NEW}\"")
                });
                out.push_str(part);
            }
            out
        };
        assert_eq!(out, expected);
        // Only entity 3, when only it is asked for.
        let one = rewrite_text(&text, OLD, NEW, &at(&[3])).unwrap();
        let doc = SceneDocument::from_json(&one).unwrap();
        assert_eq!(script_reference_targets(&doc, OLD), [1]);
    }

    #[test]
    fn a_reference_written_with_escapes_is_not_rewritten() {
        let text = map_text().replace(&format!("\"{OLD}\""), "\"behaviors\\/a.pscript\"");
        assert!(SceneDocument::from_json(&text).is_ok());
        assert!(rewrite_text(&text, OLD, NEW, &at(&[1, 3])).is_err());
    }

    /// A schema version past `u32` is unsupported, not wrapped to a version this build reads,
    /// so no rename rewrites such a map.
    #[test]
    fn a_map_version_past_u32_is_unsupported_not_wrapped() {
        let text = map_text().replacen(
            &format!("\"schema_version\": {}", crate::SCENE_SCHEMA_VERSION),
            "\"schema_version\": 4294967297",
            1,
        );
        assert!(text.contains("4294967297"));
        assert!(matches!(
            SceneDocument::from_json(&text),
            Err(SceneSdkError::UnsupportedSchemaVersion {
                found: u32::MAX,
                ..
            })
        ));
    }

    struct Host {
        files: ProjectExplorerState,
        banners: Vec<String>,
        /// Another writer: on the given call to `files`, it writes these bytes at this path.
        racer: Option<(
            std::cell::Cell<usize>,
            usize,
            std::path::PathBuf,
            &'static [u8],
        )>,
    }

    impl ProjectFileHost for Host {
        fn files(&self) -> &ProjectExplorerState {
            if let Some((calls, at, path, bytes)) = &self.racer {
                calls.set(calls.get() + 1);
                if calls.get() == *at {
                    std::fs::write(path, bytes).unwrap();
                }
            }
            &self.files
        }
        fn files_mut(&mut self) -> &mut ProjectExplorerState {
            &mut self.files
        }
        fn active_map(&self) -> String {
            "scenes/open.scene.json".to_owned()
        }
        fn script_source(&self, _rel: &str) -> Option<String> {
            None
        }
        fn has_dependents(&self, _rel: &str) -> bool {
            false
        }
        fn held_maps(&self, _script: &str) -> Vec<MapReferences> {
            Vec::new()
        }
        fn held_prefabs(&self, _script: &str) -> Vec<(String, bool)> {
            Vec::new()
        }
        fn relocated_prefabs(
            &mut self,
            _old: &str,
            _new: &str,
            _restrict: Option<&[PrefabReferences]>,
        ) -> Vec<String> {
            Vec::new()
        }
        fn prefab_registry(&mut self) -> Option<&mut PrefabRegistry> {
            None
        }
        fn held_prefab_users(&self, _id: &str) -> Vec<String> {
            Vec::new()
        }
        fn reload_prefabs(&mut self) {}
        fn refused(&mut self, banner: String) {
            self.banners.push(banner);
        }
        fn created_script(&mut self, _rel: &str, _source: &str, _wrote_disk: bool) {}
        fn relocated(
            &mut self,
            _old: &str,
            _new: &str,
            _kind: ProjectItemKind,
            _restrict: Option<&[MapReferences]>,
        ) -> Vec<MapReferences> {
            Vec::new()
        }
        fn removed(&mut self, _rel: &str) {}
        fn restored(&mut self, _rel: &str, _script_source: Option<String>) {}
    }

    /// A script another program or agent writes after the existence check but before Studio
    /// or MCP writes the new one is refused and left exactly as it is, never truncated.
    #[test]
    fn a_new_script_never_overwrites_a_file_made_after_the_check() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let mut files = ProjectExplorerState::new_with_sample();
        files.entries.clear();
        files.project_root = Some(root.clone());
        let target = root.join("behaviors/lamp.pscript");
        // How many times the check reads the file list: the next read is the write's own.
        let mut probe = Host {
            files: files.clone(),
            banners: Vec::new(),
            racer: Some((Default::default(), usize::MAX, target.clone(), b"")),
        };
        check_create_script(&mut probe, "behaviors/lamp.pscript").unwrap();
        let checked = probe.racer.as_ref().unwrap().0.get();
        let mut host = Host {
            files,
            banners: Vec::new(),
            racer: Some((Default::default(), checked + 1, target.clone(), b"theirs")),
        };
        std::fs::create_dir_all(target.parent().unwrap()).unwrap();
        let refused = create_script(&mut host, "behaviors/lamp", "object Lamp\nend\n");
        assert!(refused.is_err(), "{refused:?}");
        assert_eq!(std::fs::read(&target).unwrap(), b"theirs");
        assert!(!host.files.entries.contains_key("behaviors/lamp.pscript"));
        assert!(host.files.file_undo_stack.is_empty());
        assert_eq!(host.banners.len(), 1, "{:?}", host.banners);
        let left: Vec<_> = std::fs::read_dir(target.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(left, ["lamp.pscript"], "no staging file is left");

        // Without a competitor the script is written whole.
        std::fs::remove_file(&target).unwrap();
        host.racer = None;
        host.banners.clear();
        assert_eq!(
            create_script(&mut host, "behaviors/lamp", "object Lamp\nend\n").unwrap(),
            "behaviors/lamp.pscript"
        );
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            "object Lamp\nend\n"
        );
    }

    /// A map that changes on disk after it was read is not written over, and the maps already
    /// written are put back.
    #[test]
    fn a_map_changed_on_disk_meanwhile_refuses_and_the_written_maps_are_put_back() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join("scenes")).unwrap();
        let text = map_text();
        let mut files = ProjectExplorerState::new_with_sample();
        files.entries.clear();
        files.project_root = Some(root.clone());
        for map in ["scenes/a.scene.json", "scenes/b.scene.json"] {
            std::fs::write(root.join(map), &text).unwrap();
            files.register_map_entry(map);
        }
        let mut host = Host {
            files,
            banners: Vec::new(),
            racer: None,
        };
        let plans = plan_rewrites(&mut host, OLD, NEW, None).unwrap();
        assert_eq!(plans.len(), 2);
        let edited = text.replace("\"Test\"", "\"Edited meanwhile\"");
        std::fs::write(root.join("scenes/b.scene.json"), &edited).unwrap();
        match write_rewrites(&mut host, &plans, &[]) {
            Err(SceneSdkError::MapReference { code, map, .. }) => {
                assert_eq!((code, map.as_str()), (MAP_CHANGED, "scenes/b.scene.json"));
            }
            other => panic!("not refused: {other:?}"),
        }
        let read = |map: &str| std::fs::read_to_string(root.join(map)).unwrap();
        assert_eq!(read("scenes/a.scene.json"), text, "put back");
        assert_eq!(read("scenes/b.scene.json"), edited, "left as it is now");
        assert_eq!(host.banners.len(), 1);
    }

    /// A prefab that changes on disk after it was read is not written over, and the map
    /// already written is put back: maps and prefabs are written as one operation.
    #[test]
    fn a_prefab_changed_on_disk_meanwhile_refuses_and_the_written_map_is_put_back() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join("scenes")).unwrap();
        std::fs::create_dir_all(root.join("prefabs")).unwrap();
        let map = map_text();
        let mut prefab = crate::PrefabDocument::new("kit", "Kit", "Props");
        prefab
            .components
            .insert("patina.behavior".into(), json!({"asset": OLD}));
        prefab.extra.insert("x_tool".into(), json!(1));
        let prefab_text = prefab.to_json_pretty().unwrap();
        let mut files = ProjectExplorerState::new_with_sample();
        files.entries.clear();
        files.project_root = Some(root.clone());
        std::fs::write(root.join("scenes/a.scene.json"), &map).unwrap();
        files.register_map_entry("scenes/a.scene.json");
        std::fs::write(root.join("prefabs/kit.prefab.json"), &prefab_text).unwrap();
        files.register_prefab_entry("prefabs/kit.prefab.json", Some("kit".into()));
        let mut host = Host {
            files,
            banners: Vec::new(),
            racer: None,
        };
        let mut plans = plan_rewrites(&mut host, OLD, NEW, None).unwrap();
        plans.extend(plan_prefab_rewrites(&mut host, OLD, NEW, None).unwrap());
        assert_eq!(plans.len(), 2);
        // Only the reference changes, the unknown key included.
        assert_eq!(
            plans[1].write,
            prefab_text.replace(&format!("\"{OLD}\""), &format!("\"{NEW}\""))
        );
        let edited = prefab_text.replace("\"Kit\"", "\"Edited meanwhile\"");
        std::fs::write(root.join("prefabs/kit.prefab.json"), &edited).unwrap();
        match write_rewrites(&mut host, &plans, &[]) {
            Err(SceneSdkError::PrefabReference { code, prefab, .. }) => {
                assert_eq!(
                    (code, prefab.as_str()),
                    (PREFAB_CHANGED, "prefabs/kit.prefab.json")
                );
            }
            other => panic!("not refused: {other:?}"),
        }
        let read = |rel: &str| std::fs::read_to_string(root.join(rel)).unwrap();
        assert_eq!(read("scenes/a.scene.json"), map, "put back");
        assert_eq!(read("prefabs/kit.prefab.json"), edited, "left as it is now");
    }

    /// A recovery copy that changes on disk after it was read refuses with its own code, and
    /// everything already written is put back: maps, prefabs and recovery copies are written as
    /// one operation. A prefab's copy that was offered back still is, after the rename's writes
    /// and after they are put back.
    #[test]
    fn a_recovery_copy_changed_meanwhile_refuses_puts_everything_back_and_stays_offered() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join("scenes")).unwrap();
        std::fs::create_dir_all(root.join("prefabs")).unwrap();
        let (map_rel, kit_rel) = ("scenes/a.scene.json", "prefabs/kit.prefab.json");
        let (map_copy, kit_copy) = (
            "scenes/a.scene.json.autosave.json",
            "prefabs/kit.prefab.json.autosave.json",
        );
        let map = map_text();
        let mut prefab = crate::PrefabDocument::new("kit", "Kit", "Props");
        prefab
            .components
            .insert("patina.behavior".into(), json!({"asset": OLD}));
        let prefab_text = prefab.to_json_pretty().unwrap();
        let draft_text = prefab_text.replace("\"Kit\"", "\"Kit draft\"");
        let mut files = ProjectExplorerState::new_with_sample();
        files.entries.clear();
        files.project_root = Some(root.clone());
        let write = |rel: &str, text: &str| std::fs::write(root.join(rel), text).unwrap();
        write(map_rel, &map);
        write(kit_rel, &prefab_text);
        write(map_copy, &map);
        write(kit_copy, &draft_text);
        files.register_map_entry(map_rel);
        files.register_prefab_entry(kit_rel, Some("kit".into()));
        let mut host = Host {
            files,
            banners: Vec::new(),
            racer: None,
        };
        let offered = || {
            let kit = root.join(kit_rel);
            crate::document::draft_recovery_is_current(&kit, &kit)
        };
        assert!(offered());
        let (plans, keep) = plan_disk(&mut host, OLD, NEW, None).unwrap();
        let paths: Vec<&str> = plans.iter().map(|p| p.path.as_str()).collect();
        assert_eq!(paths, [map_rel, kit_rel, kit_copy, map_copy]);
        assert_eq!(keep.len(), 1);
        // Only the reference changes in each copy.
        let pointed = |t: &str| t.replace(&format!("\"{OLD}\""), &format!("\"{NEW}\""));
        assert_eq!(plans[2].write, pointed(&draft_text));
        // A map's copy changes exactly as its map does: references only, not the name using
        // the same text.
        assert_eq!(plans[3].write, plans[0].write);
        let map_written = plans[0].write.clone();
        let meanwhile = format!("{map} ");
        write(map_copy, &meanwhile);
        match write_rewrites(&mut host, &plans, &keep) {
            Err(SceneSdkError::RecoveryReference { code, recovery, .. }) => {
                assert_eq!((code, recovery.as_str()), (RECOVERY_CHANGED, map_copy));
            }
            other => panic!("not refused: {other:?}"),
        }
        let read = |rel: &str| std::fs::read_to_string(root.join(rel)).unwrap();
        assert_eq!(read(map_rel), map, "put back");
        assert_eq!(read(kit_rel), prefab_text, "put back");
        assert_eq!(read(kit_copy), draft_text, "put back");
        assert_eq!(read(map_copy), meanwhile, "left as it is now");
        assert!(offered(), "the prefab's copy is still offered");
        // With nothing changed meanwhile, the rename writes them all and the copy stays offered.
        write(map_copy, &map);
        let (plans, keep) = plan_disk(&mut host, OLD, NEW, None).unwrap();
        write_rewrites(&mut host, &plans, &keep).unwrap();
        assert_eq!(read(kit_copy), pointed(&draft_text));
        assert_eq!(read(map_copy), map_written);
        assert!(offered());
    }

    /// A project with map `scenes/a.scene.json` holding `text`, and a host for it.
    fn project_with_map(text: &str) -> (tempfile::TempDir, std::path::PathBuf, Host) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join("scenes")).unwrap();
        std::fs::write(root.join("scenes/a.scene.json"), text).unwrap();
        let mut files = ProjectExplorerState::new_with_sample();
        files.entries.clear();
        files.project_root = Some(root.clone());
        files.register_map_entry("scenes/a.scene.json");
        let host = Host {
            files,
            banners: Vec::new(),
            racer: None,
        };
        (dir, root, host)
    }

    #[test]
    fn created_map_undo_prunes_only_its_own_empty_folders() {
        let doc = SceneDocument::new_template("Cabin", 32);
        let (_dir, root, mut host) = project_with_map(&doc.to_json_pretty().unwrap());
        let map = "scenes/new/levels/cabin.scene.json";
        let scripts = [("custom/deep/helper.pscript", "starter")];
        maps::create(&mut host, map, &doc, &scripts, true).unwrap();
        assert!(!root.join("scenes/new").exists());
        assert!(!root.join("custom").exists());
        maps::create(&mut host, map, &doc, &scripts, false).unwrap();
        std::fs::write(root.join("custom/note"), "keep").unwrap();
        undo(&mut host).unwrap();
        assert!(!root.join("scenes/new").exists());
        assert!(!root.join("custom/deep").exists());
        assert_eq!(
            std::fs::read_to_string(root.join("custom/note")).unwrap(),
            "keep"
        );
        std::fs::create_dir(root.join("scenes/new")).unwrap();
        maps::create(&mut host, map, &doc, &[], false).unwrap();
        undo(&mut host).unwrap();
        assert!(!root.join("scenes/new/levels").exists());
        assert!(root.join("scenes/new").is_dir());
    }

    #[test]
    fn created_map_undo_leaves_a_replacement_folder_in_place() {
        let doc = SceneDocument::new_template("Cabin", 32);
        let (_dir, root, mut host) = project_with_map(&doc.to_json_pretty().unwrap());
        let map = "new/cabin.scene.json";
        maps::create(&mut host, map, &doc, &[], false).unwrap();
        std::fs::rename(root.join("new"), root.join("original")).unwrap();
        std::fs::create_dir(root.join("new")).unwrap();
        std::fs::rename(root.join("original/cabin.scene.json"), root.join(map)).unwrap();
        undo(&mut host).unwrap();
        assert!(!root.join(map).exists());
        assert!(root.join("new").is_dir());
        assert!(root.join("original").is_dir());
    }

    #[test]
    fn created_map_publish_failure_prunes_the_companions_new_folders() {
        let doc = SceneDocument::new_template("Cabin", 32);
        let (_dir, root, mut host) = project_with_map(&doc.to_json_pretty().unwrap());
        // Publishing the companion first occupies the map destination with a folder.
        let map = "new/gate.scene.json";
        let scripts = [("new/gate.scene.json/nested/x.pscript", "starter")];
        maps::create(&mut host, map, &doc, &scripts, false).unwrap_err();
        assert!(describe_undo(host.files()).is_none());
        assert!(!root.join("new").exists());
    }

    #[test]
    fn created_map_duplicate_companion_is_a_bad_argument_inside_the_project() {
        let (_dir, root, mut host) = project_with_map(&map_text());
        let map = "scenes/cabin.scene.json";
        let doc = SceneDocument::new_template("Cabin", 32);
        let scripts = [(OLD, "starter"), ("behaviors/A.pscript", "starter")];
        for dry in [true, false] {
            let error = maps::create(&mut host, map, &doc, &scripts, dry).unwrap_err();
            let SceneSdkError::MapFile(issue) = error else {
                panic!("{error}")
            };
            assert_eq!(issue.code, "invalid_arguments");
            assert_eq!(issue.path, scripts[1].0);
            assert_eq!(issue.expected, "a unique companion path");
            assert!(!root.join(map).exists());
            assert!(!root.join(OLD).exists());
            assert!(describe_undo(host.files()).is_none());
        }
    }

    #[test]
    fn created_map_undo_refuses_to_break_a_second_maps_script_references() {
        let doc = SceneDocument::new_template("Cabin", 32);
        let (_dir, root, mut host) = project_with_map(&doc.to_json_pretty().unwrap());
        let map = "scenes/cabin.scene.json";
        maps::create(&mut host, map, &doc, &[(OLD, "starter")], false).unwrap();
        std::fs::write(root.join("scenes/a.scene.json"), map_text()).unwrap();
        assert!(maps::check_undo(&mut host).is_err());
        assert!(undo(&mut host).is_err());
        assert!(root.join(map).is_file());
        assert_eq!(std::fs::read_to_string(root.join(OLD)).unwrap(), "starter");
        assert!(describe_undo(host.files()).is_some());
    }

    #[test]
    fn created_map_undo_keeps_shared_scripts_and_protects_recovery() {
        let (_dir, root, mut host) = project_with_map(&map_text());
        let map = "scenes/cabin.scene.json";
        let doc = SceneDocument::new_template("Cabin", 32);
        let scripts = [("shared.pscript", "shared"), ("new.pscript", "new")];
        std::fs::write(root.join("shared.pscript"), "shared").unwrap();
        maps::create(&mut host, map, &doc, &scripts, true).unwrap();
        assert!(!root.join(map).exists());
        assert!(!root.join("new.pscript").exists());
        assert!(describe_undo(host.files()).is_none());
        maps::create(&mut host, map, &doc, &scripts, false).unwrap();
        let recovery = crate::document::autosave_path_for(&root.join("new.pscript"));
        std::fs::write(&recovery, "my edits").unwrap();
        assert!(maps::check_undo(&mut host).is_err());
        assert!(undo(&mut host).is_err());
        assert!(root.join(map).is_file());
        assert!(root.join("new.pscript").is_file());
        assert_eq!(std::fs::read_to_string(&recovery).unwrap(), "my edits");
        std::fs::remove_file(recovery).unwrap();
        maps::check_undo(&mut host).unwrap();
        assert!(undo(&mut host).unwrap().is_some());
        assert!(!root.join(map).exists());
        assert!(!root.join("new.pscript").exists());
        assert_eq!(
            std::fs::read_to_string(root.join("shared.pscript")).unwrap(),
            "shared"
        );
        assert!(describe_undo(host.files()).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn created_map_respects_a_tab_open_through_a_link_even_after_disk_deletion() {
        let (_dir, root, mut host) = project_with_map(&map_text());
        let map = "scenes/cabin.scene.json";
        let doc = SceneDocument::new_template("Cabin", 32);
        maps::create(&mut host, map, &doc, &[], false).unwrap();
        std::os::unix::fs::symlink("cabin.scene.json", root.join("scenes/open.scene.json"))
            .unwrap();
        assert!(maps::check_undo(&mut host).is_err());
        assert!(undo(&mut host).is_err());
        assert!(root.join(map).is_file());
        std::fs::remove_file(root.join(map)).unwrap();
        assert!(maps::create(&mut host, map, &doc, &[], false).is_err());
        assert!(!root.join(map).exists());
    }

    /// Runs `read` until `change` has had `tries` chances to act between a map's check and its
    /// read, and returns every text read.
    fn read_while(
        change: impl FnMut() + Send + 'static,
        mut read: impl FnMut() -> Option<String>,
        tries: u32,
    ) -> Vec<String> {
        use std::sync::atomic::{AtomicBool, Ordering};
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let mut change = change;
        let changer = std::thread::spawn(move || {
            while !flag.load(Ordering::Relaxed) {
                change();
            }
        });
        // At least `tries` reads, and on until one is read, so the caller's check of what was
        // read has run however the threads are scheduled (bounded at a minute).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let (mut texts, mut n) = (Vec::new(), 0u32);
        while n < tries || (texts.is_empty() && std::time::Instant::now() < deadline) {
            texts.extend(read());
            n = n.saturating_add(1);
        }
        stop.store(true, Ordering::Relaxed);
        changer.join().unwrap();
        texts
    }

    /// A map grown past the limit after its check is refused, never read as its first 32 MiB:
    /// every map the rename reads is the whole file. Each file is grown in place and then
    /// replaced by a fresh small one, so a file being read never shrinks under its reader.
    #[test]
    fn a_map_grown_after_its_check_is_never_read_truncated() {
        let text = map_text();
        let (_dir, root, _host) = project_with_map(&text);
        let map = root.join("scenes/a.scene.json");
        let small = root.join("small.tmp");
        let body = text.clone();
        let grow = move || {
            std::fs::write(&small, &body).unwrap();
            std::fs::rename(&small, &map).unwrap();
            let file = std::fs::OpenOptions::new().write(true).open(&map).unwrap();
            file.set_len(MAX_REFERENCE_MAP_BYTES + 4096).unwrap();
        };
        let reads = read_while(
            grow,
            || read_map(&root, "scenes/a.scene.json").ok().flatten(),
            400,
        );
        assert!(!reads.is_empty(), "the map as checked is still read");
        for read in reads {
            assert!(read == text, "read {} bytes, not the whole map", read.len());
        }
    }

    /// A map swapped for a link to another map after its check is refused, never read as that
    /// other map: every map the rename reads is the file it checked. Unix only: the file opened
    /// is told from the one checked by device and inode only there (`document::same_file`).
    #[cfg(unix)]
    #[test]
    fn a_map_swapped_after_its_check_is_never_read_as_another_file() {
        let text = map_text();
        let (_dir, root, _host) = project_with_map(&text);
        let other = root.join("elsewhere.json");
        std::fs::write(&other, text.replace("\"Test\"", "\"Elsewhere\"")).unwrap();
        let map = root.join("scenes/a.scene.json");
        let (small, link) = (root.join("small.tmp"), root.join("link.tmp"));
        let (body, target) = (text.clone(), other.clone());
        let swap = move || {
            std::fs::write(&small, &body).unwrap();
            std::fs::rename(&small, &map).unwrap();
            let _ = std::fs::remove_file(&link);
            std::os::unix::fs::symlink(&target, &link).unwrap();
            std::fs::rename(&link, &map).unwrap();
        };
        let reads = read_while(
            swap,
            || read_map(&root, "scenes/a.scene.json").ok().flatten(),
            20_000,
        );
        assert!(!reads.is_empty(), "the map as checked is still read");
        for read in reads {
            assert!(
                read == text,
                "read another file: {}",
                &read[..read.len().min(80)]
            );
        }
    }

    /// A map the rename cannot read whole as a regular file refuses it before anything changes,
    /// as before, and is left byte-identical: over the limit, a folder, a symlink, a FIFO and
    /// not UTF-8. The symlink and FIFO are Unix only: a link elsewhere needs a privilege a test
    /// cannot count on, and a FIFO is made with Unix's `mkfifo`.
    #[test]
    fn a_map_that_cannot_be_read_whole_refuses_the_rename_and_is_left_alone() {
        #[cfg(unix)]
        use std::os::unix::fs::symlink;
        let text = map_text();
        let cases = [
            ("over the limit", "it is larger than 33554432 bytes"),
            ("a folder", "it is not a regular file"),
            #[cfg(unix)]
            ("a symlink", "it is not a regular file"),
            #[cfg(unix)]
            ("a FIFO", "it is not a regular file"),
            ("not UTF-8", "stream did not contain valid UTF-8"),
        ];
        for (what, why) in cases {
            let (_dir, root, mut host) = project_with_map(&text);
            let map = root.join("scenes/a.scene.json");
            std::fs::remove_file(&map).unwrap();
            match what {
                "over the limit" => {
                    let mut padded = text.clone();
                    let len = usize::try_from(MAX_REFERENCE_MAP_BYTES).unwrap() + 1;
                    padded.extend(std::iter::repeat_n(' ', len - text.len()));
                    std::fs::write(&map, padded).unwrap();
                }
                "a folder" => std::fs::create_dir(&map).unwrap(),
                #[cfg(unix)]
                "a symlink" => {
                    std::fs::write(root.join("real.json"), &text).unwrap();
                    symlink(root.join("real.json"), &map).unwrap();
                }
                #[cfg(unix)]
                "a FIFO" => {
                    let made = std::process::Command::new("mkfifo").arg(&map).status();
                    assert!(made.unwrap().success());
                }
                "not UTF-8" => {
                    let mut bytes = text.clone().into_bytes();
                    bytes.push(0xff);
                    std::fs::write(&map, bytes).unwrap();
                }
                _ => unreachable!("{what}"),
            }
            let state = |p: &std::path::Path| {
                let m = std::fs::symlink_metadata(p).unwrap();
                (m.len(), m.modified().unwrap(), m.file_type())
            };
            let before = state(&map);
            // Never opened when it is a FIFO: opening one waits for a writer.
            let bytes = (what != "a FIFO")
                .then(|| std::fs::read(&map).ok())
                .flatten();
            match plan_rewrites(&mut host, OLD, NEW, None) {
                Err(SceneSdkError::MapReference { code, map: rel, .. }) => {
                    assert_eq!(
                        (code, rel.as_str()),
                        (MAP_UNREADABLE, "scenes/a.scene.json")
                    );
                }
                other => panic!("{what}: not refused: {other:?}"),
            }
            let banner = &host.banners[0];
            assert!(
                banner.contains(&format!("cannot be read ({why})")),
                "{what}: {banner}"
            );
            assert_eq!(state(&map), before, "{what}: the map is left alone");
            if let Some(bytes) = bytes {
                assert_eq!(std::fs::read(&map).ok(), Some(bytes), "{what}");
            }
        }
    }

    /// A good map is re-pointed in full, as before.
    #[test]
    fn a_good_map_is_still_read_whole_and_re_pointed() {
        let text = map_text();
        let (_dir, root, mut host) = project_with_map(&text);
        assert_eq!(
            read_map(&root, "scenes/a.scene.json"),
            Ok(Some(text.clone()))
        );
        let plans = plan_rewrites(&mut host, OLD, NEW, None).unwrap();
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].read, text);
        assert_eq!(
            plans[0].write,
            rewrite_text(&text, OLD, NEW, &at(&[1, 3])).unwrap()
        );
        write_rewrites(&mut host, &plans, &[]).unwrap();
        let written = std::fs::read_to_string(root.join("scenes/a.scene.json")).unwrap();
        assert_eq!(written, plans[0].write);
    }
}
