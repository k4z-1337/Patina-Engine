//! Applying an [`UpgradePlan`] to a project folder on a desktop file system.
//!
//! - [`inspect`] scans the project and plans in memory. It writes nothing.
//! - [`with_project_read`] pins a complete generation while the host loads it.
//! - [`apply`] re-plans, requires the reviewed `plan_id`, backs up the originals and verifies
//!   all staged outputs before publishing them in dependency order.
//! - [`restore`] checks all backups and later edits before reversing that order. Either
//!   operation can stop mid-publication. The journal then gates ordinary readers until a
//!   restore completes, including when a later edit prevents automatic rollback.
//!
//! Each upgrade keeps a record (`.patina-upgrade/<id>/record.json`) with its actor, files,
//! hashes, status and full report, plus a plain-text `report.txt`. Applying and restoring hold
//! `.patina-upgrade/lock`, so two hosts never upgrade one project at once.
//!
//! The file system offers no way to stop another program saving a file between the last check
//! and the rename, so the window is kept to one file's check and rename. Hosts that hold
//! documents in memory (Studio, the MCP server) require them saved before applying.

mod record;
pub use crate::MAX_UPGRADE_FILE_BYTES;
use crate::{Edit, PlanStatus, Registry, UpgradePlan};
use engine_core::digest::sha256_hex;
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs, io,
    io::{Read, Write},
    path::{Path, PathBuf},
};

/// The folder, at the project root, that keeps upgrade backups and records. Project scans skip
/// folders whose names start with a dot.
pub const UPGRADE_DIR: &str = ".patina-upgrade";
/// Most files a project scan lists. A policy limit.
pub const MAX_SCAN_FILES: u64 = 200_000;
/// Deepest folder a project scan enters below the root. A policy limit.
pub const MAX_SCAN_DEPTH: u32 = 32;
/// Most upgrade records [`history`] lists, the newest. A policy limit.
pub const MAX_HISTORY: usize = 256;
/// Most skipped entries an inspection lists. A policy limit; the count is always exact.
pub const MAX_SKIPPED_NOTES: usize = 64;
const TMP_SUFFIX: &str = ".patina-upgrade-tmp";
const LOCK_FILE: &str = "lock";
const ACCESS_FILE: &str = "access";
/// The legacy lock expiry. Current writers also hold an OS lock, released on process exit.
pub const LOCK_STALE_AFTER_S: u64 = 600;

/// A structured upgrade failure.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct UpgradeError {
    /// Stable code, such as `upgrade.stale_plan`.
    pub code: &'static str,
    pub message: String,
    /// The project-relative file it concerns, if one.
    pub path: Option<String>,
    pub hint: String,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub comparison: Option<Box<crate::Comparison>>,
}

impl UpgradeError {
    /// Previously loaded documents belong to a different set of applied upgrades.
    pub fn generation_changed() -> Self {
        Self::new(
            "upgrade.generation_changed",
            "This project was upgraded or restored.",
            "Reopen the project before continuing.",
        )
        .at(".")
    }

    /// A required project root is disconnected or has moved. An absent file
    /// within an existing project is handled by the file's own operation.
    pub fn missing_project() -> Self {
        Self::new(
            "upgrade.project_missing",
            "The project folder is no longer available.",
            "Reconnect the drive or restore the folder at its original path, then try again.",
        )
        .at(".")
    }

    fn new(code: &'static str, message: impl Into<String>, hint: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            path: None,
            hint: hint.into(),
            comparison: None,
        }
    }
    fn compare(mut self, expected: impl Into<String>, got: impl Into<String>) -> Self {
        self.comparison = Some(Box::new(crate::Comparison {
            expected: expected.into(),
            got: got.into(),
        }));
        self
    }
    fn at(mut self, path: &str) -> Self {
        self.path = Some(path.to_owned());
        self
    }
    fn io(code: &'static str, path: &str, e: &io::Error) -> Self {
        use io::ErrorKind;
        let hint = match e.kind() {
            ErrorKind::InvalidInput | ErrorKind::Unsupported => {
                "Check the file name and filesystem support for this operation. If necessary, copy the whole project and its journal to a local volume."
            }
            ErrorKind::PermissionDenied => {
                "Check access to this path and whether the volume permits this operation. Keep the project and journal together if you move them."
            }
            ErrorKind::StorageFull => "Free space on the project volume and retry.",
            ErrorKind::ReadOnlyFilesystem => {
                "The volume is read-only. Copy the complete project and journal to a writable volume before retrying."
            }
            ErrorKind::QuotaExceeded => "Free space within your storage quota, then retry.",
            _ => "Check the reported path and volume for the filesystem error, then retry.",
        };
        Self::new(code, format!("{path}: {e}"), hint).at(path)
    }
    fn stale(rel: &str) -> Self {
        Self::new(
            "upgrade.stale_plan",
            format!("{rel} changed while the upgrade was running."),
            "Run the dry run again, review it, and apply its new plan_id.",
        )
        .at(rel)
    }
}

impl std::fmt::Display for UpgradeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({}). {}", self.message, self.code, self.hint)
    }
}

impl std::error::Error for UpgradeError {}

/// An entry the scan did not look into, and why.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ScanNote {
    pub path: String,
    pub reason: String,
}

/// What a scan found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Scan {
    /// Every regular file, project-relative, `/`-separated and sorted.
    pub files: Vec<String>,
    /// Entries skipped for a reason a person may want to know (at most [`MAX_SKIPPED_NOTES`]).
    pub skipped: Vec<ScanNote>,
    /// How many entries were skipped that way, listed or not.
    pub skipped_count: u64,
}

/// Every regular file in the project, project-relative, `/`-separated and sorted.
pub fn scan(root: &Path) -> Result<Vec<String>, UpgradeError> {
    scan_with_notes(root).map(|s| s.files)
}

/// Scans the project. Skips links, folders whose names start with a dot (such as
/// [`UPGRADE_DIR`]), and the top-level `exports` and `target` folders. Source-art folders that
/// Studio's Files panel hides are scanned, since sprite files the engine loads live there. Names
/// that are not UTF-8, folders deeper than [`MAX_SCAN_DEPTH`] and entries that
/// cannot be read are skipped with a note.
pub fn scan_with_notes(root: &Path) -> Result<Scan, UpgradeError> {
    let mut scan = Scan::default();
    let note = |scan: &mut Scan, path: String, reason: &str| {
        scan.skipped_count = scan.skipped_count.saturating_add(1);
        if scan.skipped.len() < MAX_SKIPPED_NOTES {
            scan.skipped.push(ScanNote {
                path,
                reason: reason.to_owned(),
            });
        }
    };
    let mut stack: Vec<(PathBuf, String, u32)> = vec![(root.to_owned(), String::new(), 0)];
    while let Some((dir, rel, depth)) = stack.pop() {
        let entries = match fs::read_dir(&dir) {
            Ok(e) => e,
            Err(e) if rel.is_empty() => {
                return Err(UpgradeError::io("upgrade.scan_failed", ".", &e));
            }
            Err(e) => {
                note(&mut scan, rel.clone(), &format!("Could not be read: {e}"));
                continue;
            }
        };
        for entry in entries {
            let entry = match entry {
                Ok(e) => e,
                Err(e) => {
                    note(
                        &mut scan,
                        rel.clone(),
                        &format!("An entry could not be read: {e}"),
                    );
                    continue;
                }
            };
            let raw = entry.file_name();
            let Some(name) = raw.to_str().map(str::to_owned) else {
                let shown = raw.to_string_lossy();
                let path = if rel.is_empty() {
                    shown.into_owned()
                } else {
                    format!("{rel}/{shown}")
                };
                note(
                    &mut scan,
                    path,
                    "The name is not UTF-8, so no format can own it.",
                );
                continue;
            };
            let child = if rel.is_empty() {
                name.clone()
            } else {
                format!("{rel}/{name}")
            };
            let Ok(kind) = entry.file_type() else {
                note(&mut scan, child, "Its type could not be read.");
                continue;
            };
            if kind.is_dir() {
                let lower = name.to_ascii_lowercase();
                let skipped = name.starts_with('.')
                    || (rel.is_empty() && matches!(lower.as_str(), "exports" | "target"));
                if skipped {
                    continue;
                }
                if depth >= MAX_SCAN_DEPTH {
                    note(&mut scan, child, "Deeper than the scan depth limit.");
                    continue;
                }
                stack.push((entry.path(), child, depth + 1));
            } else if kind.is_file() {
                scan.files.push(child);
                if u64::try_from(scan.files.len()).unwrap_or(u64::MAX) > MAX_SCAN_FILES {
                    return Err(UpgradeError::new(
                        "upgrade.too_many_files",
                        format!("The project has more than {MAX_SCAN_FILES} files."),
                        "Move build outputs or archives out of the project folder.",
                    ));
                }
            }
        }
    }
    scan.files.sort();
    scan.skipped.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(scan)
}

// Every component below the approved root must be a real directory. A missing ancestor
// denotes an absent target, never permission to follow a link when the file is created.
fn check_parents(root: &Path, rel: &str) -> Result<(), UpgradeError> {
    walk_parents(root, rel, None)
}

// Never recurse above the starting directory. A lost drive, moved project
// or interrupted backup must not be reconstructed at its former location.
fn walk_parents(root: &Path, rel: &str, create: Option<&'static str>) -> Result<(), UpgradeError> {
    let mut dir = root.to_path_buf();
    let mut components = rel.split('/').peekable();
    while let Some(component) = components.next() {
        if components.peek().is_none() {
            break;
        }
        dir.push(component);
        let mut meta = fs::symlink_metadata(&dir);
        if matches!(&meta, Err(e) if e.kind() == io::ErrorKind::NotFound) {
            let Some(code) = create else { break };
            if let Err(e) = fs::create_dir(&dir)
                && e.kind() != io::ErrorKind::AlreadyExists
            {
                if e.kind() == io::ErrorKind::NotFound
                    && matches!(fs::metadata(root), Err(e) if e.kind() == io::ErrorKind::NotFound)
                {
                    return Err(UpgradeError::missing_project());
                }
                let parent = dir.strip_prefix(root).map_or_else(
                    |_| rel.to_owned(),
                    |p| p.to_string_lossy().replace(std::path::MAIN_SEPARATOR, "/"),
                );
                return Err(UpgradeError::io(code, &parent, &e));
            }
            meta = fs::symlink_metadata(&dir);
        }
        // On Windows, std excludes name surrogates (including junctions)
        // from both is_dir and is_file. Other reparse points such as
        // ordinary cloud or compressed files retain their regular type.
        match meta {
            Ok(meta) if meta.is_dir() => {}
            Err(e) => return Err(UpgradeError::io("upgrade.read_failed", rel, &e)),
            Ok(_) => {
                return Err(UpgradeError::new(
                    "upgrade.unsafe_path",
                    format!("An ancestor of {rel} is a link or not a directory."),
                    "Use a regular directory inside the project, then inspect again.",
                )
                .at(rel));
            }
        }
    }
    Ok(())
}

/// Reads a regular file of at most [`MAX_UPGRADE_FILE_BYTES`].
fn read_capped(root: &Path, rel: &str) -> Result<Vec<u8>, String> {
    check_parents(root, rel).map_err(|e| e.message)?;
    let path = root.join(rel);
    let meta = fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
    if !meta.is_file() {
        return Err("Not a regular file (a link, folder or device).".into());
    }
    if meta.len() > MAX_UPGRADE_FILE_BYTES {
        return Err(format!(
            "Larger than the {MAX_UPGRADE_FILE_BYTES}-byte upgrade limit."
        ));
    }
    let mut data = Vec::new();
    fs::File::open(&path)
        .and_then(|f| f.take(MAX_UPGRADE_FILE_BYTES + 1).read_to_end(&mut data))
        .map_err(|e| e.to_string())?;
    if u64::try_from(data.len()).unwrap_or(u64::MAX) > MAX_UPGRADE_FILE_BYTES {
        return Err(format!(
            "Larger than the {MAX_UPGRADE_FILE_BYTES}-byte upgrade limit."
        ));
    }
    Ok(data)
}

/// A file's current bytes, or `None` when it does not exist.
fn read_optional(root: &Path, rel: &str) -> Result<Option<Vec<u8>>, UpgradeError> {
    check_parents(root, rel)?;
    match fs::symlink_metadata(root.join(rel)) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(UpgradeError::io("upgrade.read_failed", rel, &e)),
        Ok(_) => read_capped(root, rel).map(Some).map_err(|e| {
            UpgradeError::new(
                "upgrade.read_failed",
                format!("{rel}: {e}"),
                "Fix or move the file, then try again.",
            )
            .at(rel)
        }),
    }
}

/// A project's upgrade status: the plan, any upgrade that stopped part-way, and what the scan
/// skipped.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Inspection {
    pub plan: UpgradePlan,
    /// Upgrades whose apply or restore never finished. Restore them first.
    pub interrupted: Vec<RecordSummary>,
    /// Entries the scan could not look into (at most [`MAX_SKIPPED_NOTES`]).
    pub skipped: Vec<ScanNote>,
    pub skipped_count: u64,
}

impl Inspection {
    /// The inspection as JSON.
    pub fn to_json(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// Scans and plans the project in memory. Writes nothing.
pub fn inspect(root: &Path, registry: &Registry) -> Result<Inspection, UpgradeError> {
    let _guard = ReadGuard::take(root)?;
    inspect_locked(root, registry).map(|(inspection, _)| inspection)
}

fn source_scan(root: &Path) -> Result<Scan, UpgradeError> {
    let mut scan = scan_with_notes(root)?;
    // Taking host leases after review cannot invalidate a plan. Keep the
    // public scan faithful to disk, including lock files, outside planning.
    scan.files.retain(|path| {
        !(!path.contains('/') && path.starts_with(".patina-") && path.ends_with(".lock"))
            && !path.ends_with(TMP_SUFFIX)
    });
    Ok(scan)
}

fn inspect_locked(
    root: &Path,
    registry: &Registry,
) -> Result<(Inspection, Vec<String>), UpgradeError> {
    let scan = source_scan(root)?;
    let mut files = scan.files.clone();
    // A required file that exists as something else (a link or folder) is planned, so reading
    // it reports it, instead of the upgrade planning to create it over that entry.
    for path in registry.required_paths() {
        if !files.iter().any(|f| f == path) && fs::symlink_metadata(root.join(path)).is_ok() {
            files.push(path.to_owned());
        }
    }
    let plan = registry.plan(&files, &mut |rel| read_capped(root, rel));
    let interrupted = summaries(root, true)?;
    Ok((
        Inspection {
            plan,
            interrupted,
            skipped: scan.skipped,
            skipped_count: scan.skipped_count,
        },
        scan.files,
    ))
}

fn interrupted(id: u64) -> UpgradeError {
    UpgradeError::new(
        "upgrade.interrupted",
        format!("Upgrade {id} stopped during apply or restore."),
        format!("Restore upgrade {id} before opening the project or starting another upgrade."),
    )
    .at(&format!("{UPGRADE_DIR}/{id}/record.json"))
}

// A persistent device error can fail both a journal write and its recovery.
// Show the cause once, while retaining distinct errors from the two attempts.
fn failure_details(first: &UpgradeError, second: &UpgradeError) -> String {
    if first.message == second.message {
        first.message.clone()
    } else {
        format!(
            "{} Recovery also reported {}",
            first.message, second.message
        )
    }
}

fn busy(path: &str) -> UpgradeError {
    UpgradeError::new(
        "upgrade.busy",
        "Another open handle or project operation prevents exclusive access.",
        "Wait for the operation to finish, then retry.",
    )
    .at(path)
}

struct Held(fs::File);

fn root_error(error: &io::Error) -> UpgradeError {
    #[cfg(windows)]
    {
        const ERROR_SHARING_VIOLATION: i32 = 32;
        if error.raw_os_error() == Some(ERROR_SHARING_VIOLATION) {
            return busy(".");
        }
    }
    if error.kind() == io::ErrorKind::NotFound {
        UpgradeError::missing_project()
    } else {
        UpgradeError::io("upgrade.lock_failed", ".", error)
    }
}

impl Held {
    fn take(file: fs::File, write: bool, path: &str) -> Result<Self, UpgradeError> {
        let lock = if write {
            file.try_lock()
        } else {
            file.try_lock_shared()
        };
        lock.map_err(|e| Self::failure(path, &e))?;
        Ok(Self(file))
    }

    fn failure(path: &str, error: &fs::TryLockError) -> UpgradeError {
        match error {
            fs::TryLockError::WouldBlock => busy(path),
            fs::TryLockError::Error(e) => UpgradeError::new(
                "upgrade.lock_failed",
                format!("Could not lock {path} for project access. {e}"),
                "Check filesystem locking support. If the volume cannot take locks, copy the complete project and journal to a local filesystem with locking before retrying.",
            ).at(path).compare("a working filesystem lock", e.to_string()),
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        // A child process may still briefly hold a duplicated file descriptor.
        let _ = self.0.unlock();
    }
}

// Readers of a pristine, possibly read-only project must not create a lock file.
// Coordinate with those readers on the root directory, including across the first
// creation of the persistent access file.
#[cfg(not(windows))]
fn directory_guard(root: &Path, write: bool) -> Result<Held, UpgradeError> {
    let dir = fs::File::open(root).map_err(|e| root_error(&e))?;
    Held::take(dir, write, ".")
}

#[cfg(windows)]
fn directory_guard(root: &Path, write: bool) -> Result<Held, UpgradeError> {
    use std::os::windows::fs::OpenOptionsExt;
    // A pristine reader on a writable project must permit a save (even a
    // rename into the root) during the pin. Request add-file access without
    // using it and share everything. Only the first writer briefly denies
    // write sharing, so it conflicts with this handle in either order.
    const FILE_LIST_DIRECTORY: u32 = 1;
    const FILE_ADD_FILE: u32 = 2;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_SHARE_READ: u32 = 1;
    const FILE_SHARE_WRITE: u32 = 2;
    const FILE_SHARE_DELETE: u32 = 4;
    let open = |access, share| {
        fs::OpenOptions::new()
            .access_mode(access)
            .share_mode(share)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(root)
    };
    let share = FILE_SHARE_READ | FILE_SHARE_DELETE;
    let handle = if write {
        // Share reads for directory watchers and the process working directory.
        open(FILE_ADD_FILE, share)
    } else {
        match open(FILE_ADD_FILE, share | FILE_SHARE_WRITE) {
            // A read-only volume or account can still inspect a pristine project.
            // The writer's ADD_FILE request conflicts with this fallback too.
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::PermissionDenied | io::ErrorKind::ReadOnlyFilesystem
                ) =>
            {
                open(FILE_LIST_DIRECTORY, share)
            }
            result => result,
        }
    };
    handle.map(Held).map_err(|e| root_error(&e))
}

fn regular_or_missing(root: &Path, rel: &str) -> Result<bool, UpgradeError> {
    check_parents(root, rel)?;
    match fs::symlink_metadata(root.join(rel)) {
        Ok(m) if m.is_file() => Ok(true),
        Ok(_) => Err(UpgradeError::new(
            "upgrade.unsafe_path",
            format!("{rel} is not a regular project file."),
            "Check the project folder and restore its original files.",
        )
        .at(rel)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(UpgradeError::io("upgrade.read_failed", rel, &e)),
    }
}

/// Return the bytes of a stale marker, if one was observed. Hold the access
/// lock or the first-reader directory guard while checking the marker.
fn stale_marker(root: &Path) -> Result<Option<Vec<u8>>, UpgradeError> {
    let rel = format!("{UPGRADE_DIR}/{LOCK_FILE}");
    let Some(bytes) = read_optional(root, &rel)? else {
        return Ok(None);
    };
    let parsed = std::str::from_utf8(&bytes).ok().and_then(|text| {
        // Legacy actors are one whitespace-free token. A separate tag
        // distinguishes us even when a legacy actor is "patina-v2:live".
        // Keep the timestamp last so legacy readers can still parse it.
        let (holder, seconds) = text.strip_suffix('\n')?.rsplit_once(' ')?;
        let (actor, current) = holder
            .strip_prefix("patina-v2: ")
            .map_or((holder, false), |name| (name, true));
        if actor.chars().any(char::is_whitespace) || !seconds.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        Some((current, seconds.parse::<u64>().ok()?))
    });
    let now = unix_seconds();
    let expired = match parsed {
        // A current marker left behind while we hold the OS lock belongs to
        // a stopped writer. A legacy marker relies on its recorded time.
        Some((true, _)) => true,
        Some((false, taken)) if taken <= now => now - taken > LOCK_STALE_AFTER_S,
        _ => {
            // An older writer can stop before writing its timestamp or use
            // a clock ahead of this host. Give it the normal grace from mtime.
            let modified = match fs::symlink_metadata(root.join(&rel)).and_then(|m| m.modified()) {
                Ok(time) => time,
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
                Err(e) => return Err(UpgradeError::io("upgrade.lock_failed", &rel, &e)),
            };
            modified
                .elapsed()
                .is_ok_and(|age| age.as_secs() > LOCK_STALE_AFTER_S)
        }
    };
    if expired {
        return Ok(Some(bytes));
    }
    let message = if parsed.is_none() {
        "The upgrade lock marker is incomplete or malformed. A writer may still be starting."
    } else {
        "An earlier Patina may still be upgrading or restoring this project."
    };
    Err(UpgradeError::new(
        "upgrade.busy",
        message,
        format!("Wait for the writer to finish. If it stopped, retry after the {LOCK_STALE_AFTER_S}-second lock timeout. If the clock is wrong, verify all writers have stopped before removing the named lock marker."),
    ).at(&rel))
}

fn remove_stale_marker(root: &Path, expected: &[u8]) -> Result<(), UpgradeError> {
    // A legacy writer can have replaced an empty marker with another
    // empty marker. Recheck expiry as well as bytes before taking over.
    let rel = format!("{UPGRADE_DIR}/{LOCK_FILE}");
    let Some(stale) = stale_marker(root)? else {
        return Ok(());
    };
    if stale != expected {
        return Err(busy(&rel));
    }
    match fs::remove_file(root.join(&rel)) {
        Ok(()) => Ok(()),
        // Publication still uses no-clobber create if another writer arrives.
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(UpgradeError::io("upgrade.lock_failed", &rel, &e)),
    }
}

struct ReadGuard {
    _pin: Held,
}

impl ReadGuard {
    fn take(root: &Path) -> Result<Self, UpgradeError> {
        let rel = format!("{UPGRADE_DIR}/{ACCESS_FILE}");
        let access = || -> Result<Option<Held>, UpgradeError> {
            if !regular_or_missing(root, &rel)? {
                return Ok(None);
            }
            let file = fs::File::open(root.join(&rel))
                .map_err(|e| UpgradeError::io("upgrade.lock_failed", &rel, &e))?;
            Held::take(file, false, &rel).map(Some)
        };
        let pin = if let Some(file) = access()? {
            file
        } else {
            let directory = directory_guard(root, false)?;
            // A first writer may have created and locked the access file
            // between the lookup and our directory open. Recheck while pinned.
            access()?.unwrap_or(directory)
        };
        let _ = stale_marker(root)?;
        Ok(Self { _pin: pin })
    }
}

/// Load a complete project generation. No lock file is created by a read.
/// Readers may nest. While an upgrade or restore is incomplete, only the
/// recovery operations ([`inspect`], [`history`], [`read_record`] and [`restore`])
/// are available. Do not call [`apply`] or [`restore`] inside the closure.
pub fn with_project_read<T>(root: &Path, read: impl FnOnce() -> T) -> Result<T, UpgradeError> {
    let _reader = project_read_if_present(root)?;
    Ok(read())
}

/// A new destination or a dangling directory link has no project to pin.
/// Resolve the root as the file reader does. An inaccessible existing
/// project must still fail closed.
pub fn project_read_if_present(root: &Path) -> Result<Option<ProjectRead>, UpgradeError> {
    if matches!(fs::metadata(root), Err(e) if e.kind() == io::ErrorKind::NotFound) {
        return Ok(None);
    }
    project_read(root).map(Some)
}

/// Keeps a project generation readable until the guard is dropped.
#[must_use]
pub struct ProjectRead {
    _reader: ReadGuard,
    generation: String,
}

impl ProjectRead {
    /// Identity of the upgrades currently applied to this project. A client
    /// retaining loaded documents can compare this before reusing its state.
    pub fn generation(&self) -> &str {
        &self.generation
    }
}

/// Pin a complete generation of an existing project for a grouped load.
pub fn project_read(root: &Path) -> Result<ProjectRead, UpgradeError> {
    let reader = ReadGuard::take(root)?;
    let mut applied = Vec::new();
    if let Some(r) = collect_summaries(root, true, &mut applied)?.first() {
        return Err(interrupted(r.id));
    }
    Ok(ProjectRead {
        _reader: reader,
        generation: sha256_hex(&applied),
    })
}

/// A permanent access file provides process-lifetime exclusion even after the
/// legacy marker's timeout. The marker still coordinates with older hosts.
struct Lock {
    marker: PathBuf,
    contents: String,
    _access: Held,
}

impl Lock {
    fn take(root: &Path, actor: &str) -> Result<Self, UpgradeError> {
        let rel = format!("{UPGRADE_DIR}/{ACCESS_FILE}");
        fs::metadata(root).map_err(|e| root_error(&e))?;
        walk_parents(root, &rel, Some("upgrade.lock_failed"))?;
        let existing = regular_or_missing(root, &rel)?;
        let base = root.join(UPGRADE_DIR);
        // Publish the access file only after excluding every pristine reader.
        // A failed first probe must leave it absent: once the name is visible,
        // all new readers and writers can coordinate on that file alone.
        let first = (!existing)
            .then(|| directory_guard(root, true))
            .transpose()?;
        let access = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(!existing)
            .truncate(false)
            .open(base.join(ACCESS_FILE))
            .map_err(|e| match e.kind() {
                io::ErrorKind::AlreadyExists => busy(&rel),
                _ => UpgradeError::io("upgrade.lock_failed", &rel, &e),
            })?;
        let access = Held::take(access, true, &rel)?;
        drop(first);
        let marker = base.join(LOCK_FILE);
        let marker_rel = format!("{UPGRADE_DIR}/{LOCK_FILE}");
        let lock_error = |e: io::Error| UpgradeError::io("upgrade.lock_failed", &marker_rel, &e);
        let prior = stale_marker(root)?;
        let actor: String = actor
            .chars()
            .filter(|c| !c.is_whitespace())
            .take(100)
            .collect();
        let contents = format!("patina-v2: {actor} {}\n", unix_seconds());
        let mut staged = tempfile::Builder::new()
            .prefix("lock-")
            .suffix(TMP_SUFFIX)
            .tempfile_in(&base)
            .map_err(lock_error)?;
        staged
            .as_file_mut()
            .write_all(contents.as_bytes())
            .map_err(lock_error)?;
        staged.as_file().sync_all().map_err(lock_error)?;

        // Leave any writer that appeared while preparing our marker alone.
        // A competing create after this check wins the name atomically.
        if let Some(old) = prior {
            remove_stale_marker(root, &old)?;
        }
        publish_new(
            staged.into_temp_path(),
            &marker,
            contents.as_bytes(),
            Fault::None,
        )
        .map_err(|e| {
            if e.error.kind() == io::ErrorKind::AlreadyExists {
                busy(&marker_rel)
            } else {
                lock_error(e.error)
            }
        })?;
        let held = Self {
            marker,
            contents,
            _access: access,
        };
        sync_parent(&held.marker).map_err(lock_error)?;
        Ok(held)
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        // A legacy host can replace an expired marker. Never unlink its lock.
        if let Some(base) = self.marker.parent()
            && read_capped(base, LOCK_FILE).as_deref() == Ok(self.contents.as_bytes())
        {
            let _ = fs::remove_file(&self.marker);
        }
    }
}

/// What [`apply`] did.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ApplyReceipt {
    /// The upgrade's record ID, for [`restore`] and [`read_record`].
    pub record: u64,
    /// The backup folder, project-relative.
    pub backup: String,
    /// The files written, project-relative.
    pub files: Vec<String>,
    pub plan: UpgradePlan,
}

/// A fault to inject while applying, for tests of failure and interruption.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    None,
    /// The rename of the file at this index fails; apply rolls back.
    FailRenameAt(usize),
    /// Just before the rename of the file at this index, `edit` is written to that file, as
    /// another program saving it would; apply notices and rolls back.
    EditBeforeRenameAt(usize, &'static str),
    /// The process "stops" after this many renames: apply returns without rolling back or
    /// finishing its record, as a crash would leave it.
    StopAfterRenames(usize),
    /// A save to a dependency or to a path that was already published.
    EditPathBeforeRenameAt(usize, &'static str, &'static [u8]),
    /// A dependency or another file disappears during publication.
    RemovePathBeforeRenameAt(usize, &'static str),
    /// Damage a staged output before its read-back verification.
    CorruptStageAt(usize),
    /// The active record has been renamed, but the directory sync fails.
    FailStartSync,
    /// Roll back a published file, then fail to replace the active journal.
    FailUndoJournal,
    /// Roll back a published file, then fail to sync the restored directory entry.
    FailUndoSync,
    /// The committed record is visible but its directory cannot be synced.
    FailCommitSync,
    /// The committed record cannot be synced or replaced with an active record.
    FailCommitRecovery,
    /// A directory still cannot be synced on a retry after a stopped rollback.
    FailResumeSync,
    /// Inject the native errno from an unavailable no-replace operation.
    #[cfg(all(test, unix))]
    FailNoReplace(i32),
}

/// Applies the reviewed plan. Refuses unless a fresh plan has the same `plan_id`, nothing
/// blocks it, no earlier upgrade was interrupted and no other upgrade is running.
pub fn apply(
    root: &Path,
    registry: &Registry,
    plan_id: &str,
    actor: &str,
) -> Result<ApplyReceipt, UpgradeError> {
    apply_with_fault(root, registry, plan_id, actor, Fault::None)
}

#[doc(hidden)]
pub fn apply_with_fault(
    root: &Path,
    registry: &Registry,
    plan_id: &str,
    actor: &str,
    fault: Fault,
) -> Result<ApplyReceipt, UpgradeError> {
    let _lock = Lock::take(root, actor)?;
    let (inspection, sources) = inspect_locked(root, registry)?;
    if let Some(r) = inspection.interrupted.first() {
        return Err(interrupted(r.id));
    }
    let plan = inspection.plan;
    if plan.plan_id != plan_id {
        return Err(UpgradeError::new(
            "upgrade.stale_plan",
            "The project changed since this plan was made, or the plan ID is wrong.",
            "Run the dry run again, review it, and apply its new plan_id.",
        )
        .at("plan_id"));
    }
    match plan.status {
        PlanStatus::Current => {
            return Err(UpgradeError::new(
                "upgrade.nothing_to_do",
                "Every known file is already current.",
                "Nothing to apply.",
            ));
        }
        PlanStatus::Blocked => {
            return Err(UpgradeError::new(
                "upgrade.blocked",
                format!(
                    "{} file(s) block the upgrade. Nothing was written.",
                    plan.counts.blocked
                ),
                "Read the report, fix what each blocked file names, and run the dry run again.",
            ));
        }
        PlanStatus::Ready => {}
    }

    let edits = plan.edits();
    let dirs = missing_parents(root, &edits)?;
    let (id, dir) = new_record_dir(root)?;
    let backup = format!("{UPGRADE_DIR}/{id}");
    let mut journal = record::new(id, actor, &plan, &edits, &dirs)?;
    // An interrupted preparation cannot leave a mixed generation. Only the
    // durable transition to applying, after all backups and staging, can.
    journal["status"] = json!("abandoned");
    write_record(&dir, &journal)?;
    backup_originals(&dir, &edits, &plan.to_text())?;
    let tx = Publication {
        root,
        dir: &dir,
        id,
        restoring: false,
        fault,
    };
    let done = tx.run(&mut journal, &edits, actor, |published| {
        check_review(root, &sources, &plan, &edits, published)
    })?;
    let files = if done {
        edits.iter().map(|e| e.path.to_owned()).collect()
    } else {
        Vec::new()
    };
    Ok(ApplyReceipt {
        record: id,
        backup,
        files,
        plan,
    })
}

fn missing_parents(root: &Path, edits: &[Edit<'_>]) -> Result<Vec<String>, UpgradeError> {
    let mut dirs = BTreeSet::new();
    for edit in edits {
        check_parents(root, edit.path)?;
        if edit.after.is_some() {
            let mut path = edit.path;
            while let Some((dir, _)) = path.rsplit_once('/') {
                if root
                    .join(dir)
                    .try_exists()
                    .map_err(|e| UpgradeError::io("upgrade.read_failed", dir, &e))?
                {
                    break;
                }
                dirs.insert(dir.to_owned());
                path = dir;
            }
        }
    }
    Ok(dirs.into_iter().collect())
}

fn remove_empty_dirs(root: &Path, journal: &Value) {
    if let Some(dirs) = journal["created_dirs"].as_array() {
        for dir in dirs.iter().rev().filter_map(Value::as_str) {
            // Never remove a later save, or a directory which already existed.
            if check_parents(root, dir).is_ok() {
                let _ = fs::remove_dir(root.join(dir));
            }
        }
    }
}

fn backup_originals(dir: &Path, edits: &[Edit<'_>], report: &str) -> Result<(), UpgradeError> {
    for edit in edits {
        if let Some(before) = edit.before {
            let rel = format!("before/{}", edit.path);
            let dest = dir.join(&rel);
            walk_parents(dir, &rel, Some("upgrade.backup_failed"))?;
            write_new(&dest, before)
                .and_then(|()| sync_parent(&dest))
                .map_err(|e| UpgradeError::io("upgrade.backup_failed", edit.path, &e))?;
            if read_capped(dir, &rel).as_deref() != Ok(before) {
                return Err(record::damaged(format!(
                    "Could not verify the backup of {}.",
                    edit.path
                ))
                .at(edit.path));
            }
        }
    }
    write_new(&dir.join("report.txt"), report.as_bytes())
        .map_err(|e| UpgradeError::io("upgrade.backup_failed", "report.txt", &e))
}

// The plan also binds unmodified inputs and the names seen by migration
// steps. Check both after staging and before certifying the new generation.
fn check_review(
    root: &Path,
    sources: &[String],
    plan: &UpgradePlan,
    edits: &[Edit<'_>],
    published: bool,
) -> Result<(), UpgradeError> {
    let paths: BTreeSet<_> = edits.iter().map(|e| e.path).collect();
    for input in &plan.inputs {
        if paths.contains(input.path.as_str()) {
            continue;
        }
        let current = read_optional(root, &input.path)?;
        let identity = current.as_deref().map(sha256_hex);
        if identity.as_ref() != input.before.as_ref().map(|b| &b.sha256) {
            return Err(UpgradeError::stale(&input.path).compare(
                input
                    .before
                    .as_ref()
                    .map_or("absent", |b| b.sha256.as_str()),
                identity.as_deref().unwrap_or("absent"),
            ));
        }
    }
    let mut expected: BTreeSet<_> = sources.iter().map(String::as_str).collect();
    if published {
        for edit in edits {
            if edit.after.is_some() {
                expected.insert(edit.path);
            } else {
                expected.remove(edit.path);
            }
        }
    }
    let scan = source_scan(root)?;
    let current: BTreeSet<_> = scan.files.iter().map(String::as_str).collect();
    if let Some(changed) = expected.symmetric_difference(&current).next() {
        let (before, after) = if expected.contains(changed) {
            ("present", "absent")
        } else {
            ("absent", "present")
        };
        return Err(UpgradeError::stale(changed).compare(before, after));
    }
    Ok(())
}

#[derive(Default)]
struct Rollback {
    failed: Option<UpgradeError>,
    unsynced: Option<UpgradeError>,
}

/// Both directions use the same prepare, publish, verify and rollback protocol.
/// `before` and `after` below always refer to the direction being executed.
struct Publication<'a> {
    root: &'a Path,
    dir: &'a Path,
    id: u64,
    restoring: bool,
    fault: Fault,
}

/// A failed no-clobber publication. The caller owns recovery of its other files.
#[doc(hidden)]
#[derive(Debug)]
pub struct CreateFailure {
    /// The original filesystem error.
    pub error: io::Error,
    /// Publication started, but the final file could not be safely removed
    /// or its directory entry could not be confirmed durable.
    pub incomplete: bool,
}

impl From<io::Error> for CreateFailure {
    fn from(error: io::Error) -> Self {
        Self {
            error,
            incomplete: false,
        }
    }
}

/// For a command publishing a new project file (a manifest, a new script). The
/// caller has already validated the destination and owns the project directory.
/// Never replace a competing creation, even on filesystems without hard links.
/// The file gets the mode any new file would (`0666` less the umask), not a
/// staging file's owner-only `0600`.
#[doc(hidden)]
pub fn publish_new_file(destination: &Path, reviewed: &[u8]) -> Result<(), CreateFailure> {
    let parent = destination
        .parent()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing project directory."))?;
    let mut builder = tempfile::Builder::new();
    builder.prefix(".patina-new-").suffix(TMP_SUFFIX);
    // The kernel masks this with the umask when it creates the file, as for `File::create`.
    #[cfg(unix)]
    builder.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o666));
    let mut staged = builder.tempfile_in(parent)?;
    staged.write_all(reviewed)?;
    staged.as_file().sync_all()?;
    publish_new(staged.into_temp_path(), destination, reviewed, Fault::None)?;
    sync_parent(destination).map_err(|error| CreateFailure {
        error,
        incomplete: true,
    })
}

impl Fault {
    fn persist_new(
        self,
        stage: tempfile::TempPath,
        dest: &Path,
    ) -> Result<(), (io::Error, tempfile::TempPath)> {
        #[cfg(all(test, unix))]
        if let Self::FailNoReplace(code) = self {
            return Err((io::Error::from_raw_os_error(code), stage));
        }
        stage.persist_noclobber(dest).map_err(|e| (e.error, e.path))
    }
}

// Prefer atomic publication. Some Unix filesystems support neither
// no-replace renames nor hard links. Never fall back for an existing target.
fn publish_new(
    stage: tempfile::TempPath,
    dest: &Path,
    reviewed: &[u8],
    fault: Fault,
) -> Result<(), CreateFailure> {
    #[cfg(not(unix))]
    let _ = reviewed;
    // Keep the stage alive until the fallback finishes, including on error.
    let Err((error, _stage)) = fault.persist_new(stage, dest) else {
        return Ok(());
    };
    #[cfg(unix)]
    if unsupported_operation(&error) || error.raw_os_error() == Some(libc::EPERM) {
        // Hard links may be forbidden even where exclusive creation works.
        return create_reviewed(dest, reviewed, |file| {
            file.write_all(reviewed)?;
            file.sync_all()
        });
    }
    Err(error.into())
}

#[cfg(unix)]
fn unsupported_operation(error: &io::Error) -> bool {
    // ENOTSUP and EOPNOTSUPP are distinct on Darwin and aliases on Linux.
    matches!(
        error.kind(),
        io::ErrorKind::Unsupported | io::ErrorKind::InvalidInput
    ) || error
        .raw_os_error()
        .is_some_and(|code| [libc::ENOTSUP, libc::EOPNOTSUPP].contains(&code))
}

#[cfg(unix)]
fn create_reviewed(
    dest: &Path,
    reviewed: &[u8],
    write: impl FnOnce(&mut fs::File) -> io::Result<()>,
) -> Result<(), CreateFailure> {
    let mut file = fs::OpenOptions::new()
        .read(true)
        .append(true)
        .create_new(true)
        .open(dest)?;
    if let Err(error) = write(&mut file) {
        let incomplete = remove_our_prefix(&mut file, dest, reviewed).is_err();
        return Err(CreateFailure { error, incomplete });
    }
    Ok(())
}

// Keep the handle open so its inode cannot be reused. Refuse to unlink
// a replacement, an in-place edit, or even a shorter matching prefix.
#[cfg(unix)]
fn remove_our_prefix(file: &mut fs::File, dest: &Path, reviewed: &[u8]) -> io::Result<()> {
    use std::{io::Seek, os::unix::fs::MetadataExt};
    let changed = || io::Error::other("The partial output changed.");
    let written = file.stream_position()?;
    let expected = usize::try_from(written)
        .ok()
        .and_then(|len| reviewed.get(..len))
        .ok_or_else(changed)?;
    file.rewind()?;
    let mut bytes = Vec::new();
    (&*file).take(written).read_to_end(&mut bytes)?;
    if bytes != expected {
        return Err(changed());
    }
    let held = file.metadata()?;
    let path = fs::symlink_metadata(dest)?;
    if held.dev() != path.dev() || held.ino() != path.ino() || path.len() != written {
        return Err(changed());
    }
    fs::remove_file(dest)?;
    sync_parent(dest)
}

impl Publication<'_> {
    fn error(&self, path: &str, err: &io::Error) -> UpgradeError {
        UpgradeError::io(self.failure_code(), path, err)
    }

    fn failure_code(&self) -> &'static str {
        if self.restoring {
            "upgrade.restore_failed"
        } else {
            "upgrade.write_failed"
        }
    }

    fn check(&self, path: &str, expected: Option<&[u8]>) -> Result<(), UpgradeError> {
        let current = read_optional(self.root, path)?;
        if current.as_deref() == expected {
            return Ok(());
        }
        let error = if self.restoring {
            changed(self.id, path)
        } else {
            UpgradeError::stale(path)
        };
        Err(error.compare(
            expected.map(sha256_hex).as_deref().unwrap_or("absent"),
            current
                .as_deref()
                .map(sha256_hex)
                .as_deref()
                .unwrap_or("absent"),
        ))
    }

    fn staged(&self, path: &str) -> String {
        format!("stage-{}", sha256_hex(path.as_bytes()))
    }

    fn stage(&self, edits: &[Edit<'_>]) -> Result<(), UpgradeError> {
        for (i, edit) in edits.iter().enumerate() {
            let Some(bytes) = edit.after else { continue };
            let temp = self.dir.join(self.staged(edit.path));
            write_new(&temp, bytes).map_err(|e| self.error(edit.path, &e))?;
            if self.fault == Fault::CorruptStageAt(i) {
                fs::write(
                    &temp,
                    if bytes.is_empty() {
                        b"x".as_slice()
                    } else {
                        b""
                    },
                )
                .map_err(|e| self.error(edit.path, &e))?;
            }
        }
        for edit in edits {
            self.verify_stage(*edit)?;
            self.check(edit.path, edit.before)?;
        }
        Ok(())
    }

    fn verify_stage(&self, edit: Edit<'_>) -> Result<(), UpgradeError> {
        if let Some(bytes) = edit.after {
            let staged = read_capped(self.dir, &self.staged(edit.path));
            if staged.as_deref() != Ok(bytes) {
                let actual = staged.map_or_else(|reason| reason, |data| sha256_hex(&data));
                return Err(self
                    .error(
                        edit.path,
                        &io::Error::other("Staged data did not match its reviewed bytes."),
                    )
                    .compare(sha256_hex(bytes), actual));
            }
        }
        Ok(())
    }

    fn clear_stages(&self, edits: &[Edit<'_>]) {
        for edit in edits {
            let _ = fs::remove_file(self.dir.join(self.staged(edit.path)));
        }
    }

    fn place(&self, edit: Edit<'_>) -> Result<(), UpgradeError> {
        let dest = self.root.join(edit.path);
        let stage = self.dir.join(self.staged(edit.path));
        if edit.before.is_none() {
            walk_parents(self.root, edit.path, Some(self.failure_code()))?;
        }
        self.verify_stage(edit)?;
        self.check(edit.path, edit.before)?;
        let result = match (edit.before, edit.after) {
            // A save can win the name after the last absence check.
            (None, Some(bytes)) => {
                let stage = tempfile::TempPath::try_from_path(stage)
                    .map_err(|e| self.error(edit.path, &e))?;
                match publish_new(stage, &dest, bytes, self.fault) {
                    Ok(()) => Ok(()),
                    Err(e) if e.incomplete => {
                        let mut error = self.error(edit.path, &e.error);
                        error.code = "upgrade.rollback_incomplete";
                        return Err(error);
                    }
                    Err(e) => Err(e.error),
                }
            }
            (Some(_), Some(_)) => fs::rename(stage, dest),
            (Some(_), None) => fs::remove_file(dest),
            (None, None) => Ok(()),
        };
        result.map_err(|e| {
            if e.kind() == io::ErrorKind::AlreadyExists && edit.before.is_none() {
                if self.restoring {
                    changed(self.id, edit.path)
                } else {
                    UpgradeError::stale(edit.path)
                }
            } else {
                self.error(edit.path, &e)
            }
        })
    }

    fn undo(&self, edits: &[Edit<'_>]) -> Rollback {
        let mut rollback = Rollback::default();
        for edit in edits.iter().rev() {
            let result = (|| {
                if read_optional(self.root, edit.path)?.as_deref() == edit.before {
                    return Ok(());
                }
                if let Some(bytes) = edit.before {
                    let temp = self.dir.join(self.staged(edit.path));
                    write_new(&temp, bytes).map_err(|e| self.error(edit.path, &e))?;
                }
                // Roll back only while the path still contains our output.
                self.place(Edit {
                    path: edit.path,
                    before: edit.after,
                    after: edit.before,
                })
            })();
            if let Err(mut error) = result {
                error.path = Some(edit.path.to_owned());
                rollback.failed.get_or_insert(error);
            } else {
                let sync = if self.fault == Fault::FailUndoSync {
                    Err(io::Error::other(
                        "Injected rollback directory sync failure.",
                    ))
                } else {
                    sync_parent(&self.root.join(edit.path))
                };
                if let Err(e) = sync {
                    rollback
                        .unsynced
                        .get_or_insert_with(|| self.error(edit.path, &e));
                }
            }
        }
        rollback
    }

    fn inject(&self, index: usize, path: &str) -> Result<(), UpgradeError> {
        let write = match self.fault {
            Fault::EditBeforeRenameAt(i, text) if i == index => Some((path, text.as_bytes())),
            Fault::EditPathBeforeRenameAt(i, target, bytes) if i == index => Some((target, bytes)),
            Fault::RemovePathBeforeRenameAt(i, target) if i == index => {
                if !crate::valid_output_path(target) || !regular_or_missing(self.root, target)? {
                    return Err(UpgradeError::stale(target));
                }
                return fs::remove_file(self.root.join(target)).map_err(|e| self.error(target, &e));
            }
            Fault::FailRenameAt(i) if i == index => {
                return Err(self.error(path, &io::Error::other("Injected publication failure.")));
            }
            _ => None,
        };
        if let Some((target, bytes)) = write {
            let source = target
                .strip_suffix(crate::RECOVERY_COPY_SUFFIX)
                .unwrap_or(target);
            if !crate::valid_output_path(source) {
                return Err(UpgradeError::stale(target));
            }
            regular_or_missing(self.root, target)?;
            fs::write(self.root.join(target), bytes).map_err(|e| self.error(target, &e))?;
        }
        Ok(())
    }

    fn recovery_required(
        &self,
        original: &UpgradeError,
        failure: &UpgradeError,
        placed: usize,
    ) -> UpgradeError {
        let state = if placed == 0 {
            "No project files were published."
        } else {
            "The files were rolled back."
        };
        UpgradeError::new(
            "upgrade.recovery_required",
            format!(
                "{state} The journal could not be updated safely. {}",
                failure_details(original, failure)
            ),
            format!(
                "Check the volume, then run status. Restore upgrade {} if it is interrupted.",
                self.id
            ),
        )
        .at(&format!("{UPGRADE_DIR}/{}/record.json", self.id))
        .compare("confirmed rollback and journal update", &failure.message)
    }

    fn run(
        &self,
        journal: &mut Value,
        edits: &[Edit<'_>],
        actor: &str,
        review: impl Fn(bool) -> Result<(), UpgradeError>,
    ) -> Result<bool, UpgradeError> {
        let prior = journal["status"].clone();
        let active = if self.restoring {
            "restoring"
        } else {
            "applying"
        };
        let mut placed = 0;
        // Rename makes a journal visible before its directory sync can confirm
        // durability. Only undo files under a visible, active journal.
        let mut active_visible = false;
        let outcome: Result<bool, UpgradeError> = (|| {
            self.stage(edits)?;
            review(false)?;
            journal["status"] = json!(active);
            publish_record(self.dir, journal)?;
            active_visible = true;
            sync_record(self.dir, self.fault == Fault::FailStartSync)?;
            for (i, &edit) in edits.iter().enumerate() {
                if self.fault == Fault::StopAfterRenames(i) {
                    return Ok(false);
                }
                self.inject(i, edit.path)?;
                self.place(edit)?;
                placed = i + 1;
                if matches!(self.fault, Fault::FailUndoSync | Fault::FailUndoJournal) {
                    return Err(self.error(
                        edit.path,
                        &io::Error::other("Injected publication failure."),
                    ));
                }
                sync_parent(&self.root.join(edit.path)).map_err(|e| self.error(edit.path, &e))?;
            }
            if self.fault == Fault::StopAfterRenames(placed) {
                return Ok(false);
            }
            for edit in edits {
                self.check(edit.path, edit.after)?;
            }
            review(true)?;
            journal["status"] = json!(if self.restoring {
                "restored"
            } else {
                "applied"
            });
            if self.restoring {
                journal["restored_by"] = json!(actor);
                journal["restored_unix_s"] = json!(unix_seconds());
            }
            publish_record(self.dir, journal)?;
            active_visible = false;
            let fail = matches!(
                self.fault,
                Fault::FailCommitSync | Fault::FailCommitRecovery
            );
            if let Err(error) = sync_record(self.dir, fail) {
                // The complete generation is already visible. If we can't first
                // restore the recovery barrier, leave all the files together.
                journal["status"] = json!(active);
                if self.restoring
                    && let Some(fields) = journal.as_object_mut()
                {
                    fields.remove("restored_by");
                    fields.remove("restored_unix_s");
                }
                let reset = if self.fault == Fault::FailCommitRecovery {
                    Err(record_failure(
                        self.dir,
                        &io::Error::other("Injected journal update failure."),
                    ))
                } else {
                    write_record(self.dir, journal)
                };
                if let Err(reset) = reset {
                    return Err(UpgradeError::new(
                        "upgrade.record_unconfirmed",
                        format!("All files were published. The journal update could not be confirmed. {}", failure_details(&error, &reset)),
                        format!("Check the volume and run status before editing. Restore upgrade {} if it is interrupted.", self.id),
                    )
                    .at(&format!("{UPGRADE_DIR}/{}/record.json", self.id))
                    .compare("a synced final journal", &error.message));
                }
                active_visible = true;
                return Err(error);
            }
            Ok(true)
        })();
        if matches!(outcome, Ok(false)) {
            // Preserve the same working files a stopped process would leave.
            return outcome;
        }
        self.clear_stages(edits);
        let Err(mut error) = outcome else {
            return outcome;
        };
        if !active_visible {
            return Err(error);
        }
        let rollback = self.undo(&edits[..placed]);
        self.clear_stages(edits);
        if self.restoring
            && let Some(fields) = journal.as_object_mut()
        {
            fields.remove("restored_by");
            fields.remove("restored_unix_s");
        }
        journal["error"] = json!(error.message);
        if let Some(failure) = rollback
            .failed
            .as_ref()
            .or_else(|| (error.code == "upgrade.rollback_incomplete").then_some(&error))
        {
            let path = failure.path.as_deref().unwrap_or("record.json");
            journal["status"] = json!(active);
            let _ = write_record(self.dir, journal);
            return Err(UpgradeError::new(
                "upgrade.rollback_incomplete",
                format!("Could not roll back a published file. {}", failure.message),
                format!("Keep a copy of {path}. Compare it with upgrade {} and restore that upgrade to finish recovery.", self.id),
            ).at(path));
        }
        if let Some(failure) = rollback.unsynced {
            // Leave the existing active record in place for a safe retry.
            return Err(self.recovery_required(&error, &failure, placed));
        }
        journal["status"] = if self.restoring || placed == 0 {
            prior
        } else {
            json!("rolled_back")
        };
        if !self.restoring {
            remove_empty_dirs(self.root, journal);
        }
        let close = if self.fault == Fault::FailUndoJournal {
            Err(record_failure(
                self.dir,
                &io::Error::other("Injected rollback journal update failure."),
            ))
        } else {
            write_record(self.dir, journal)
        };
        if let Err(failure) = close {
            return Err(self.recovery_required(&error, &failure, placed));
        }
        if placed > 0 {
            error.hint = format!("Every original was put back. {}", error.hint);
        }
        Err(error)
    }
}

#[cfg(unix)]
fn sync_parent(path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        let dir = fs::File::open(parent)?;
        if !dir.metadata()?.is_dir() {
            return Err(io::ErrorKind::NotADirectory.into());
        }
        dir.sync_all().or_else(directory_sync_failure)?;
    }
    Ok(())
}

// Some network and removable volumes don't implement directory sync.
// Never apply this exception to file contents or to an actual I/O failure.
#[cfg(unix)]
fn directory_sync_failure(error: io::Error) -> io::Result<()> {
    if unsupported_operation(&error) {
        Ok(())
    } else {
        Err(error)
    }
}

#[cfg(not(unix))]
fn sync_parent(_path: &Path) -> io::Result<()> {
    // Rust provides no portable directory fsync. File contents are synced on all hosts.
    Ok(())
}

fn write_new(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    f.write_all(bytes)?;
    f.sync_all()
}

fn write_record(dir: &Path, record: &Value) -> Result<(), UpgradeError> {
    publish_record(dir, record)?;
    sync_record(dir, false)
}

// Journal directories are named by a decimal record ID on every host.
fn journal_path(dir: &Path, file: &str) -> String {
    let id = dir.file_name().unwrap_or_default().to_string_lossy();
    format!("{UPGRADE_DIR}/{id}/{file}")
}

fn record_failure(dir: &Path, e: &io::Error) -> UpgradeError {
    UpgradeError::io(
        "upgrade.record_failed",
        &journal_path(dir, "record.json"),
        e,
    )
}

fn sync_record(dir: &Path, fail: bool) -> Result<(), UpgradeError> {
    if fail {
        return Err(record_failure(
            dir,
            &io::Error::other("Injected journal directory sync failure."),
        ));
    }
    sync_parent(&dir.join("record.json")).map_err(|e| record_failure(dir, &e))
}

fn publish_record(dir: &Path, record: &Value) -> Result<(), UpgradeError> {
    let text = crate::pretty_json(record).map_err(|e| {
        UpgradeError::new(
            "upgrade.record_failed",
            e,
            "Report this with the project folder.",
        )
        .at(&journal_path(dir, "record.json"))
    })?;
    if !matches!(u64::try_from(text.len()), Ok(n) if n <= MAX_UPGRADE_FILE_BYTES) {
        return Err(UpgradeError::new(
            "upgrade.record_failed",
            format!("The recovery journal exceeds the {MAX_UPGRADE_FILE_BYTES}-byte read limit."),
            "Split the upgrade or use a build with a larger journal limit.",
        )
        .at(&journal_path(dir, "record.json")));
    }
    let tmp = dir.join(format!("record.json{TMP_SUFFIX}"));
    let _ = fs::remove_file(&tmp);
    write_new(&tmp, text.as_bytes())
        .and_then(|()| fs::rename(&tmp, dir.join("record.json")))
        .map_err(|e| record_failure(dir, &e))
}

fn new_record_dir(root: &Path) -> Result<(u64, PathBuf), UpgradeError> {
    let base = root.join(UPGRADE_DIR);
    // Lock::take already created and pinned the journal directory.
    let mut next = record_ids(root)?
        .last()
        .copied()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or_else(|| {
            UpgradeError::new(
                "upgrade.backup_failed",
                "No upgrade record ID is left.",
                "Move old records out of .patina-upgrade.",
            )
        })?;
    for _ in 0..16 {
        let dir = base.join(next.to_string());
        match fs::create_dir(&dir) {
            Ok(()) => {
                sync_parent(&dir)
                    .map_err(|e| UpgradeError::io("upgrade.backup_failed", UPGRADE_DIR, &e))?;
                return Ok((next, dir));
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                let Some(n) = next.checked_add(1) else { break };
                next = n;
            }
            Err(e) => return Err(UpgradeError::io("upgrade.backup_failed", UPGRADE_DIR, &e)),
        }
    }
    Err(UpgradeError::new(
        "upgrade.backup_failed",
        "Could not create an upgrade record folder.",
        "Check .patina-upgrade is writable, then try again.",
    ))
}

fn record_ids(root: &Path) -> Result<Vec<u64>, UpgradeError> {
    let base = root.join(UPGRADE_DIR);
    let entries = match fs::read_dir(&base) {
        Ok(e) => e,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(UpgradeError::io("upgrade.read_failed", UPGRADE_DIR, &e)),
    };
    let mut ids = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| UpgradeError::io("upgrade.read_failed", UPGRADE_DIR, &e))?;
        let Some(id) = entry
            .file_name()
            .to_str()
            .and_then(|s| s.parse::<u64>().ok())
        else {
            continue;
        };
        if id == 0 {
            continue;
        }
        if !entry
            .file_type()
            .map_err(|e| UpgradeError::io("upgrade.read_failed", UPGRADE_DIR, &e))?
            .is_dir()
        {
            return Err(record::damaged(format!(
                "Upgrade {id} is not a record directory."
            )));
        }
        ids.push(id);
    }
    ids.sort_unstable();
    Ok(ids)
}

fn unix_seconds() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// One upgrade record, as [`history`] lists it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RecordSummary {
    pub id: u64,
    /// `applying` or `restoring` (stopped part-way), `applied`, `rolled_back`, `abandoned` or `restored`.
    pub status: String,
    pub actor: String,
    pub created_unix_s: u64,
    pub files: u64,
    pub plan_id: String,
}

/// The project's upgrade records, oldest first (at most [`MAX_HISTORY`], the newest).
pub fn history(root: &Path) -> Result<Vec<RecordSummary>, UpgradeError> {
    let _guard = ReadGuard::take(root)?;
    summaries(root, false)
}

// Never truncate the search for an interrupted transaction to the history
// display limit. Never silently skip an unreadable or future journal.
fn summaries(root: &Path, interrupted_only: bool) -> Result<Vec<RecordSummary>, UpgradeError> {
    collect_summaries(root, interrupted_only, &mut Vec::new())
}

fn collect_summaries(
    root: &Path,
    interrupted_only: bool,
    applied: &mut Vec<u8>,
) -> Result<Vec<RecordSummary>, UpgradeError> {
    let ids = record_ids(root)?;
    let skip = if interrupted_only {
        0
    } else {
        ids.len().saturating_sub(MAX_HISTORY)
    };
    let mut out = Vec::new();
    for id in ids.into_iter().skip(skip) {
        let dir = root.join(UPGRADE_DIR).join(id.to_string());
        if !dir.join("record.json").try_exists().unwrap_or(true)
            && fs::read_dir(&dir).is_ok_and(|mut d| {
                d.all(|e| {
                    e.is_ok_and(|entry| {
                        entry.file_name() == format!("record.json{TMP_SUFFIX}").as_str()
                            && entry.file_type().is_ok_and(|k| k.is_file())
                    })
                })
            })
        {
            // Reserved the ID, possibly staged the first record, but never
            // published it. Any other entry could belong to a real backup.
            continue;
        }
        let r = record::read(root, id).map_err(|mut error| {
            if error.code == "upgrade.no_record" {
                error.hint = "Keep the whole backup folder. Check access to the named record and recover it from a trusted copy before reopening the project.".into();
            }
            error
        })?;
        let text = |k: &str| r.get(k).and_then(Value::as_str).unwrap_or("").to_owned();
        let status = text("status");
        if status == "applied" {
            // Each frame is exactly u64 LE followed by 64 lowercase hex bytes.
            applied.extend_from_slice(&id.to_le_bytes());
            applied.extend_from_slice(sha256_hex(text("plan_id").as_bytes()).as_bytes());
        }
        if interrupted_only && !matches!(status.as_str(), "applying" | "restoring") {
            continue;
        }
        let files = r["files"].as_array().map_or(0, Vec::len);
        out.push(RecordSummary {
            id,
            status,
            actor: text("actor"),
            created_unix_s: r["created_unix_s"].as_u64().unwrap_or(0),
            files: u64::try_from(files)
                .map_err(|_| record::damaged("Too many files in the upgrade record."))?,
            plan_id: text("plan_id"),
        });
    }
    Ok(out)
}

/// An upgrade's original record, including the report that was reviewed.
pub fn read_record(root: &Path, id: u64) -> Result<Value, UpgradeError> {
    let _guard = ReadGuard::take(root)?;
    record::read(root, id)
}

/// What [`restore`] did.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RestoreReceipt {
    pub record: u64,
    /// `restored`, or `abandoned` for a stopped upgrade that never placed a file.
    /// A simulated stop during restore returns `restoring`.
    pub status: &'static str,
    /// Files put back to their originals.
    pub restored: Vec<String>,
    /// Files the upgrade had created, now removed.
    pub removed: Vec<String>,
    /// Files left as they are: already the originals, or (for an upgrade that never placed a
    /// file) edited since by someone else.
    pub unchanged: Vec<String>,
}

fn changed(id: u64, path: &str) -> UpgradeError {
    UpgradeError::new(
        "upgrade.changed_since_upgrade",
        format!("{path} changed after upgrade {id}. The later edit was kept."),
        format!("Keep a copy of {path}. Compare with {UPGRADE_DIR}/{id}/before, then restore the expected version and retry."),
    ).at(path)
}

fn charge(bytes: &[u8], remaining: &mut u64) -> Result<(), UpgradeError> {
    *remaining = u64::try_from(bytes.len()).ok()
        .and_then(|len| remaining.checked_sub(len))
        .ok_or_else(|| UpgradeError::new(
            "upgrade.transaction_too_large",
            "The restore exceeds the transaction byte limit.",
            "Use a build supporting a larger transaction, or recover files from the backup by hand.",
        ))?;
    Ok(())
}

// An interruption during the very first v1 restore can leave an exact
// prefix, even an empty file. Replace only that confirmed prefix with a
// complete, synced copy. Appending to it could also modify a hard link.
fn preserve_v1(dir: &Path, original: &Value) -> Result<(), UpgradeError> {
    const COPY: &str = "record-v1.json";
    let path = dir.join(COPY);
    let rel = journal_path(dir, COPY);
    let source = journal_path(dir, "record.json");
    let failed = |e: io::Error| UpgradeError::io("upgrade.backup_failed", &rel, &e);
    let mismatch =
        || record::damaged("The version 1 journal backup differs from the original.").at(&rel);
    let old = read_capped(dir, "record.json").map_err(|e| record::damaged(e).at(&source))?;
    if serde_json::from_slice::<Value>(&old).ok().as_ref() != Some(original) {
        return Err(
            record::damaged("The original version 1 journal changed during restore.").at(&source),
        );
    }
    if regular_or_missing(dir, COPY).map_err(|e| e.at(&rel))? {
        let prefix = read_capped(dir, COPY).map_err(|e| record::damaged(e).at(&rel))?;
        if !old.starts_with(&prefix) {
            return Err(mismatch());
        }
        if prefix.len() < old.len() {
            let mut staged = tempfile::Builder::new()
                .prefix("record-v1-")
                .suffix(TMP_SUFFIX)
                .tempfile_in(dir)
                .map_err(failed)?;
            staged
                .write_all(&old)
                .and_then(|()| staged.as_file().sync_all())
                .map_err(failed)?;
            if read_capped(dir, "record.json").as_deref() != Ok(old.as_slice())
                || read_capped(dir, COPY).as_deref() != Ok(prefix.as_slice())
            {
                return Err(mismatch());
            }
            staged.persist(&path).map_err(|e| failed(e.error))?;
        }
    } else {
        write_new(&path, &old).map_err(failed)?;
    }
    sync_parent(&path).map_err(failed)?;
    if read_capped(dir, COPY).as_deref() != Ok(old.as_slice())
        || read_capped(dir, "record.json").as_deref() != Ok(old.as_slice())
    {
        return Err(mismatch());
    }
    Ok(())
}

/// Undoes an applied or interrupted upgrade. A stopped restore is resumable
/// with the same record ID. Already restored files are kept unchanged.
pub fn restore(root: &Path, id: u64, actor: &str) -> Result<RestoreReceipt, UpgradeError> {
    restore_with_fault(root, id, actor, Fault::None)
}

#[doc(hidden)]
pub fn restore_with_fault(
    root: &Path,
    id: u64,
    actor: &str,
    fault: Fault,
) -> Result<RestoreReceipt, UpgradeError> {
    let _lock = Lock::take(root, actor)?;
    let doc = record::read(root, id)?;
    if let Some(r) = summaries(root, true)?.iter().find(|r| r.id != id) {
        return Err(interrupted(r.id));
    }
    if !matches!(
        doc["status"].as_str(),
        Some("applied" | "applying" | "restoring")
    ) {
        return Err(UpgradeError::new(
            "upgrade.nothing_to_restore",
            format!(
                "Upgrade {id} is {}. Its files are already the originals.",
                doc["status"]
            ),
            "Nothing to restore.",
        ));
    }
    record::check_original_restore_paths(&doc)?;
    let legacy = doc["format_version"] == 1;
    let original = legacy.then(|| doc.clone());
    let (mut journal, entries) = record::for_restore(doc).map_err(record::damaged)?;
    record::check_restore_paths(&entries)?;
    let dir = root.join(UPGRADE_DIR).join(id.to_string());
    let mut receipt = RestoreReceipt {
        record: id,
        status: "restored",
        restored: Vec::new(),
        removed: Vec::new(),
        unchanged: Vec::new(),
    };
    // Keep the actual pre-restore bytes for a conditional rollback in the
    // opposite direction. Validate every backup, even for an already restored file.
    let mut actions = Vec::new();
    let mut unchanged = Vec::new();
    let mut conflict = None;
    let mut unexpected_creation = false;
    let mut incomplete_backup = None;
    let mut remaining = crate::MAX_TRANSACTION_BYTES;
    for entry in &entries {
        let now = read_optional(root, &entry.path)?;
        let hash = now.as_deref().map(sha256_hex);
        let before = match &entry.before {
            None => None,
            Some(expected) => {
                let rel = format!("before/{}", entry.path);
                let data = read_capped(&dir, &rel)
                    .map_err(|reason| (reason, "unreadable".to_owned()))
                    .and_then(|bytes| {
                        let got = sha256_hex(&bytes);
                        if got == *expected {
                            Ok(bytes)
                        } else {
                            Err(("The backup does not match its recorded hash.".into(), got))
                        }
                    });
                match data {
                    Ok(bytes) => Some(bytes),
                    Err((reason, got)) => {
                        let error = record::damaged(format!(
                            "Cannot verify the backup of {}. {reason}",
                            entry.path
                        ))
                        .at(&entry.path)
                        .compare(expected, got);
                        // V1 marked the journal applying before writing its backups.
                        // A stop there can be abandoned only if nothing was placed.
                        if legacy && journal["status"] == "applying" && hash != entry.after {
                            incomplete_backup = Some(error);
                            None
                        } else {
                            return Err(error);
                        }
                    }
                }
            }
        };
        if hash == entry.before {
            receipt.unchanged.push(entry.path.clone());
            unchanged.push(entry);
        } else if hash == entry.after {
            for bytes in before.iter().chain(now.iter()) {
                charge(bytes, &mut remaining)?;
            }
            if before.is_some() {
                receipt.restored.push(entry.path.clone());
            } else {
                receipt.removed.push(entry.path.clone());
            }
            actions.push((entry, now, before));
        } else {
            // A stopped exclusive copy can leave an incomplete new file
            // even before the first full publication. Preserve that file
            // and keep recovery open until it has been reconciled.
            unexpected_creation |= !legacy && entry.before.is_none();
            conflict.get_or_insert_with(|| {
                changed(id, &entry.path).compare(
                    entry.after.as_deref().unwrap_or("absent"),
                    hash.as_deref().unwrap_or("absent"),
                )
            });
            receipt.unchanged.push(entry.path.clone());
        }
    }
    let abandoned = journal["status"] == "applying"
        && actions.is_empty()
        && !unexpected_creation
        && journal["error"].is_null();
    if !abandoned && let Some(error) = incomplete_backup.or(conflict) {
        return Err(error);
    }
    if journal["status"] != "applied" {
        // An earlier undo may have reached the original bytes but failed to
        // sync their directory entries. Retry that barrier even when there
        // are no renames left to do, before clearing an interrupted record.
        let mut synced = BTreeSet::new();
        for entry in &unchanged {
            check_parents(root, &entry.path)?;
            let dest = root.join(&entry.path);
            let Some(parent) = dest.parent() else {
                continue;
            };
            if !synced.insert(parent.to_owned()) {
                continue;
            }
            let sync = if fault == Fault::FailResumeSync {
                Err(io::Error::other(
                    "Injected recovery directory sync failure.",
                ))
            } else {
                sync_parent(&dest)
            };
            if let Err(error) = sync {
                if error.kind() == io::ErrorKind::NotFound && entry.before.is_none() {
                    // No directory was ever needed for this absent creation.
                    continue;
                }
                return Err(UpgradeError::new(
                    "upgrade.recovery_required",
                    format!(
                        "Could not confirm the directory entry for {}. {error}",
                        entry.path
                    ),
                    format!("Check the volume and restore upgrade {id} again."),
                )
                .at(&entry.path)
                .compare("a synced project directory", error.to_string()));
            }
        }
    }
    let tx = Publication {
        root,
        dir: &dir,
        id,
        restoring: true,
        fault,
    };
    if let Some(original) = original {
        preserve_v1(&dir, &original)?;
    }
    for entry in &entries {
        // A real crash can leave staged files. The v1 writer placed them
        // beside the originals. Never unlink a different, later file there.
        if legacy {
            let tmp = format!("{}{TMP_SUFFIX}", entry.path);
            if let Ok(Some(bytes)) = read_optional(root, &tmp)
                && Some(sha256_hex(&bytes)) == entry.after
            {
                let _ = fs::remove_file(root.join(tmp));
            }
        } else {
            let _ = fs::remove_file(dir.join(tx.staged(&entry.path)));
        }
    }
    if abandoned {
        journal["status"] = json!("abandoned");
        journal["closed_by"] = json!(actor);
        journal["closed_unix_s"] = json!(unix_seconds());
        write_record(&dir, &journal)?;
        remove_empty_dirs(root, &journal);
        receipt.status = "abandoned";
        return Ok(receipt);
    }
    let edits: Vec<_> = actions
        .iter()
        .rev()
        .map(|(entry, now, before)| Edit {
            path: &entry.path,
            before: now.as_deref(),
            after: before.as_deref(),
        })
        .collect();
    let done = tx.run(&mut journal, &edits, actor, |_| {
        for entry in &unchanged {
            let got = read_optional(root, &entry.path)?.as_deref().map(sha256_hex);
            if got != entry.before {
                return Err(changed(id, &entry.path).compare(
                    entry.before.as_deref().unwrap_or("absent"),
                    got.as_deref().unwrap_or("absent"),
                ));
            }
        }
        Ok(())
    })?;
    if done {
        remove_empty_dirs(root, &journal);
    } else {
        receipt.status = "restoring";
        receipt.restored.clear();
        receipt.removed.clear();
    }
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_lock_support_is_not_a_busy_writer() {
        for path in [".", ".patina-upgrade/access"] {
            let busy = Held::failure(path, &fs::TryLockError::WouldBlock);
            assert_eq!(busy.code, "upgrade.busy");
            assert_eq!(busy.path.as_deref(), Some(path));
            let cause = io::Error::other("No locks available");
            let failure = Held::failure(path, &fs::TryLockError::Error(cause));
            assert_eq!(failure.code, "upgrade.lock_failed");
            assert_eq!(failure.path.as_deref(), Some(path));
            assert!(failure.hint.contains("complete project and journal"));
            assert!(failure.hint.contains("local filesystem with locking"));
            assert_eq!(failure.comparison.unwrap().got, "No locks available");
        }
    }

    #[test]
    fn a_pristine_reader_allows_saves_and_repeatedly_excludes_a_first_writer() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let dest = root.join("map");
        let reader = project_read(root).unwrap();
        fs::write(&dest, b"draft").unwrap();
        let mut stage = tempfile::NamedTempFile::new_in(root).unwrap();
        stage.write_all(b"saved").unwrap();
        stage.as_file().sync_all().unwrap();
        stage.persist(&dest).unwrap();
        assert_eq!(fs::read(&dest).unwrap(), b"saved");
        assert!(!root.join(UPGRADE_DIR).exists());
        let access = root.join(UPGRADE_DIR).join(ACCESS_FILE);
        for _ in 0..2 {
            let Err(error) = Lock::take(root, "writer") else {
                panic!("Reader lost its pin")
            };
            assert_eq!(error.code, "upgrade.busy");
            assert_eq!(error.path.as_deref(), Some("."));
            assert!(!access.exists());
        }
        drop(reader);
        let writer = Lock::take(root, "writer").unwrap();
        assert!(access.is_file());
        let busy = with_project_read(root, || ()).unwrap_err();
        assert_eq!(busy.code, "upgrade.busy");
        assert_eq!(busy.path.as_deref(), Some(".patina-upgrade/access"));
        drop(writer);
        with_project_read(root, || ()).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn non_lock_errors_preserve_the_cause_without_advising_about_lock_support() {
        for code in [libc::EIO, libc::EROFS, libc::EDQUOT] {
            let cause = io::Error::from_raw_os_error(code);
            let e = UpgradeError::io("upgrade.lock_failed", ".patina-upgrade", &cause);
            assert!(e.message.contains(&cause.to_string()));
            assert!(!e.hint.contains("locking"), "{e}");
        }
        let cause = io::Error::from_raw_os_error(libc::ENOLCK);
        let got = cause.to_string();
        let error = Held::failure(".", &fs::TryLockError::Error(cause));
        assert_eq!(error.code, "upgrade.lock_failed");
        assert_eq!(error.comparison.unwrap().got, got);
        assert!(error.hint.contains("locking support"));
    }

    #[test]
    fn repeated_journal_errors_name_the_cause_once() {
        let dir = Path::new("1");
        let first = record_failure(dir, &io::Error::other("Device error"));
        let second = record_failure(dir, &io::Error::other("Volume full"));
        assert_eq!(failure_details(&first, &first), first.message);
        let details = failure_details(&first, &second);
        assert!(details.contains(&first.message) && details.contains(&second.message));
    }

    #[cfg(unix)]
    #[test]
    fn unix_publication_falls_back_only_for_unavailable_or_forbidden_links() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("published");
        let staged = dir.path().join("staged");
        let reviewed = b"\xff\0reviewed";
        let publish = |code, competing| {
            write_new(&staged, b"stage contents").unwrap();
            let path = tempfile::TempPath::try_from_path(&staged).unwrap();
            if competing {
                write_new(&dest, b"winner").unwrap();
            }
            let result = publish_new(path, &dest, reviewed, Fault::FailNoReplace(code));
            assert!(!staged.exists());
            result
        };
        for code in [libc::ENOTSUP, libc::EOPNOTSUPP, libc::EINVAL, libc::EPERM] {
            publish(code, false).unwrap();
            assert_eq!(fs::read(&dest).unwrap(), reviewed);
            fs::remove_file(&dest).unwrap();
        }
        for code in [libc::EACCES, libc::EIO] {
            let failure = publish(code, false).unwrap_err();
            assert_eq!(failure.error.raw_os_error(), Some(code));
            assert!(!failure.incomplete);
            assert!(!dest.exists());
        }
        let failure = publish(libc::EOPNOTSUPP, true).unwrap_err();
        assert_eq!(failure.error.kind(), io::ErrorKind::AlreadyExists);
        assert!(!failure.incomplete);
        assert_eq!(fs::read(dest).unwrap(), b"winner");
    }

    #[cfg(unix)]
    #[test]
    fn unix_directory_sync_keeps_permission_and_io_failures() {
        for code in [libc::ENOTSUP, libc::EOPNOTSUPP, libc::EINVAL] {
            directory_sync_failure(io::Error::from_raw_os_error(code)).unwrap();
        }
        for code in [libc::EPERM, libc::EACCES, libc::EIO] {
            let error = directory_sync_failure(io::Error::from_raw_os_error(code)).unwrap_err();
            assert_eq!(error.raw_os_error(), Some(code));
        }
    }

    #[cfg(unix)]
    #[test]
    fn unsupported_directory_sync_is_distinct_from_a_failed_sync() {
        use io::ErrorKind;
        for kind in [ErrorKind::Unsupported, ErrorKind::InvalidInput] {
            directory_sync_failure(kind.into()).unwrap();
        }
        for kind in [
            ErrorKind::PermissionDenied,
            ErrorKind::StorageFull,
            ErrorKind::Other,
        ] {
            assert_eq!(
                directory_sync_failure(kind.into()).unwrap_err().kind(),
                kind
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_project_working_directory_and_watcher() {
        use std::os::windows::fs::OpenOptionsExt;
        const PROJECT: &str = "PATINA_UPGRADE_TEST_CWD";
        const ROLE: &str = "PATINA_UPGRADE_TEST_ROLE";
        const MAP: &str = "windows-cwd.map";
        const ORIGINAL: &[u8] = b"{ }\r\n";

        // Keep cwd changes out of the test runner. The process holding the
        // handle waits for the other one, so no timing or polling is needed.
        fn run(root: &Path, role: &str) {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "fs::tests::windows_project_working_directory_and_watcher",
                ])
                .env(PROJECT, root)
                .env(ROLE, role)
                .current_dir(if role == "cwd" {
                    root
                } else {
                    root.parent().unwrap()
                })
                .output()
                .unwrap();
            assert!(result.status.success(), "{role} child failed: {result:?}");
        }

        let Some(project) = std::env::var_os(PROJECT) else {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            fs::write(root.join(MAP), ORIGINAL).unwrap();
            run(root, "cwd");
            let records = history(root).unwrap();
            assert_eq!(records.len(), 3);
            assert!(records.iter().all(|r| r.status == "restored"));
            assert_eq!(fs::read(root.join(MAP)).unwrap(), ORIGINAL);
            return;
        };
        let root = Path::new(&project);
        let registry = test_map_registry();
        let round_trip = |path: &Path| {
            let plan = inspect(path, &registry).unwrap().plan;
            assert_eq!(plan.status, PlanStatus::Ready);
            let receipt = apply(path, &registry, &plan.plan_id, "writer").unwrap();
            assert_eq!(
                fs::read(path.join(MAP)).unwrap(),
                plan.edits()[0].after.unwrap()
            );
            assert_eq!(
                inspect(path, &registry).unwrap().plan.status,
                PlanStatus::Current
            );
            restore(path, receipt.record, "writer").unwrap();
            assert_eq!(fs::read(path.join(MAP)).unwrap(), ORIGINAL);
        };
        match std::env::var(ROLE).unwrap().as_str() {
            "blocked-writer" => {
                assert!(!root.join(UPGRADE_DIR).join(ACCESS_FILE).exists());
                let plan = inspect(root, &registry).unwrap().plan;
                let err = apply(root, &registry, &plan.plan_id, "writer").unwrap_err();
                assert_eq!(err.code, "upgrade.busy");
                assert_eq!(err.path.as_deref(), Some("."));
                assert!(!root.join(UPGRADE_DIR).join(ACCESS_FILE).exists());
                return;
            }
            "save" => {
                let _pin = project_read(root).unwrap();
                // Exercise both a new name and a replacement while a second
                // process also pins the pristine root.
                let staged = root.join("saving.tmp");
                let mut file = fs::File::create_new(&staged).unwrap();
                file.write_all(b"{}").unwrap();
                file.sync_all().unwrap();
                drop(file);
                fs::rename(&staged, root.join(MAP)).unwrap();
                assert_eq!(fs::read(root.join(MAP)).unwrap(), b"{}");
                return;
            }
            "blocked-reader" => {
                assert_eq!(
                    with_project_read(root, || ()).unwrap_err().code,
                    "upgrade.busy"
                );
                assert_eq!(history(root).unwrap_err().code, "upgrade.busy");
                return;
            }
            "external-writer" => return round_trip(root),
            "cwd" => assert_eq!(fs::canonicalize(".").unwrap(), root.canonicalize().unwrap()),
            role => panic!("Unexpected child role {role}"),
        }

        const GENERIC_READ: u32 = 0x8000_0000;
        const FILE_LIST_DIRECTORY: u32 = 1;
        const FILE_ADD_FILE: u32 = 2;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
        let shared_handle = |access, flags| {
            fs::OpenOptions::new()
                .access_mode(access)
                .share_mode(1 | 2 | 4) // read, write and delete
                .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | flags)
                .open(root)
                .unwrap()
        };
        let _generic = shared_handle(GENERIC_READ, 0);
        let _watcher = shared_handle(FILE_LIST_DIRECTORY, FILE_FLAG_OVERLAPPED);
        let cwd = Path::new(".");
        let reader = project_read(cwd).unwrap();
        let nested = project_read(root).unwrap();
        let other = shared_handle(FILE_ADD_FILE, 0);
        run(root, "save");
        assert_eq!(fs::read(root.join(MAP)).unwrap(), b"{}");
        let mut stage = tempfile::NamedTempFile::new_in(cwd).unwrap();
        stage.write_all(ORIGINAL).unwrap();
        stage.as_file().sync_all().unwrap();
        stage.persist(root.join(MAP)).unwrap();
        drop(other);
        drop(nested);
        assert!(!root.join(UPGRADE_DIR).exists());
        run(root, "blocked-writer");
        // Failure left no access file for a second writer to bypass the pin.
        assert!(!root.join(UPGRADE_DIR).join(ACCESS_FILE).exists());
        run(root, "blocked-writer");
        assert_eq!(fs::read(root.join(MAP)).unwrap(), ORIGINAL);
        drop(reader);
        {
            let _writer = Lock::take(cwd, "writer").unwrap();
            assert!(root.join(UPGRADE_DIR).join(ACCESS_FILE).is_file());
            run(root, "blocked-reader");
        }
        // A different process can still upgrade while this one holds its
        // ordinary directory handles and uses the project as its cwd.
        run(root, "external-writer");
        // Once the access file exists, readers need no directory share veto.
        let _other = shared_handle(FILE_ADD_FILE, 0);
        let reader = project_read(root).unwrap();
        assert_eq!(restore(cwd, 1, "writer").unwrap_err().code, "upgrade.busy");
        drop(reader);
        round_trip(root);
        round_trip(cwd);
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn existing_linked_ancestor_is_never_scanned_read_or_written_through() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("project");
        let outside = temp.path().join("outside");
        fs::create_dir(&root).unwrap();
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join("data.bin"), b"sentinel").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, root.join("alias")).unwrap();
        #[cfg(windows)]
        {
            // Directory junctions work without symlink creation privileges.
            let result = std::process::Command::new("cmd.exe")
                .args(["/D", "/C", "mklink", "/J", r"project\alias", "outside"])
                .current_dir(temp.path())
                .output()
                .unwrap();
            assert!(result.status.success(), "{result:?}");
        }
        assert_eq!(fs::read(root.join("alias/data.bin")).unwrap(), b"sentinel");
        assert!(
            fs::symlink_metadata(root.join("alias"))
                .unwrap()
                .is_symlink()
        );
        assert!(scan(&root).unwrap().is_empty());
        assert_eq!(
            read_optional(&root, "alias/data.bin").unwrap_err().code,
            "upgrade.unsafe_path"
        );
        let error =
            walk_parents(&root, "alias/new/part.bin", Some("upgrade.write_failed")).unwrap_err();
        assert_eq!(error.code, "upgrade.unsafe_path");
        assert!(!outside.join("new").exists());
        #[cfg(windows)]
        fs::remove_dir(root.join("alias")).unwrap();
    }

    #[test]
    fn disconnected_project_is_never_created_by_inspect_apply_or_restore() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("project");
        let moved = dir.path().join("moved");
        fs::create_dir(&root).unwrap();
        let registry = Registry::new();
        let plan = inspect(&root, &registry).unwrap().plan;
        fs::rename(&root, &moved).unwrap();
        assert!(project_read_if_present(&root).unwrap().is_none());
        let inspect_error = inspect(&root, &registry).unwrap_err();
        let apply_error = apply(&root, &registry, &plan.plan_id, "test").unwrap_err();
        assert!(!root.exists(), "apply recreated a disconnected folder");
        let restore_error = restore(&root, 1, "test").unwrap_err();
        assert!(!root.exists(), "restore recreated a disconnected folder");
        for error in [inspect_error, apply_error, restore_error] {
            assert_eq!(error.code, "upgrade.project_missing");
            assert_eq!(error.path.as_deref(), Some("."));
            assert!(error.hint.contains("Reconnect"));
        }
        fs::rename(&moved, &root).unwrap();
        assert_eq!(inspect(&root, &registry).unwrap().plan, plan);
    }

    #[test]
    fn interrupted_prepare_cannot_recreate_the_root_or_its_journal() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("missing");
        let journal = root.join(UPGRADE_DIR).join("1");
        assert!(new_record_dir(&root).is_err());
        assert!(!root.exists());
        let edit = Edit {
            path: "a/b/data.bin",
            before: Some(b"old"),
            after: None,
        };
        assert!(backup_originals(&journal, &[edit], "test").is_err());
        assert!(!root.exists());
        let tx = Publication {
            root: &root,
            dir: &journal,
            id: 1,
            restoring: true,
            fault: Fault::None,
        };
        assert!(
            tx.place(Edit {
                path: edit.path,
                before: None,
                after: edit.before
            })
            .is_err()
        );
        assert!(!root.exists());
    }

    fn expire(path: &Path) {
        use std::time::{Duration, SystemTime};
        let old = SystemTime::now()
            .checked_sub(Duration::from_secs(LOCK_STALE_AFTER_S + 60))
            .unwrap();
        fs::File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(old)
            .unwrap();
    }

    #[test]
    fn incomplete_lock_markers_block_while_fresh_then_expire_without_reader_writes() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let base = root.join(UPGRADE_DIR);
        fs::create_dir(&base).unwrap();
        let marker = base.join(LOCK_FILE);
        for malformed in [
            b"".as_slice(),
            &[0; 32],
            b"\xffbroken",
            b"legacy 18446744073709551615\n",
            b"patina-v2:",
            b"patina-v2:live 1",
            b"legacy 1",
        ] {
            fs::write(&marker, malformed).unwrap();
            let error = history(root).unwrap_err();
            assert_eq!(error.code, "upgrade.busy");
            assert_eq!(error.path.as_deref(), Some(".patina-upgrade/lock"));
            assert!(error.hint.contains(&LOCK_STALE_AFTER_S.to_string()));
            assert!(Lock::take(root, "new").is_err());
            assert_eq!(fs::read(&marker).unwrap(), malformed);
            expire(&marker);
            history(root).unwrap();
            assert_eq!(fs::read(&marker).unwrap(), malformed);
            drop(Lock::take(root, "new").unwrap());
            assert!(!marker.exists());
        }
    }

    #[test]
    fn a_legacy_marker_is_respected_before_the_first_access_file() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let base = root.join(UPGRADE_DIR);
        fs::create_dir(&base).unwrap();
        let marker = base.join(LOCK_FILE);
        fs::write(&marker, format!("legacy {}\n", unix_seconds())).unwrap();
        assert_eq!(history(root).unwrap_err().code, "upgrade.busy");
        assert!(!base.join(ACCESS_FILE).exists());
        let stale = "legacy 1\n";
        fs::write(&marker, stale).unwrap();
        let reader = project_read(root).unwrap();
        assert!(!base.join(ACCESS_FILE).exists());
        assert_eq!(restore(root, 1, "writer").unwrap_err().code, "upgrade.busy");
        assert_eq!(fs::read_to_string(&marker).unwrap(), stale);
        drop(reader);
        drop(Lock::take(root, "writer").unwrap());
        assert!(!marker.exists());
    }

    #[test]
    fn a_legacy_actor_matching_the_current_prefix_remains_exclusive() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let base = root.join(UPGRADE_DIR);
        fs::create_dir(&base).unwrap();
        let marker = base.join(LOCK_FILE);
        for actor in ["patina-v2:", "patina-v2:live"] {
            let live = format!("{actor} {}\n", unix_seconds());
            fs::write(&marker, &live).unwrap();
            assert_eq!(history(root).unwrap_err().code, "upgrade.busy");
            assert_eq!(restore(root, 1, "writer").unwrap_err().code, "upgrade.busy");
            assert_eq!(fs::read_to_string(&marker).unwrap(), live);
        }
    }

    #[test]
    fn a_new_empty_marker_cannot_be_mistaken_for_the_expired_empty_marker() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let base = root.join(UPGRADE_DIR);
        fs::create_dir(&base).unwrap();
        let _access = Held::take(
            fs::File::create_new(base.join(ACCESS_FILE)).unwrap(),
            true,
            ACCESS_FILE,
        )
        .unwrap();
        let marker = base.join(LOCK_FILE);
        fs::write(&marker, b"").unwrap();
        expire(&marker);
        let observed = stale_marker(root).unwrap().unwrap();
        fs::remove_file(&marker).unwrap();
        remove_stale_marker(root, &observed).unwrap();
        fs::write(&marker, b"").unwrap();
        assert_eq!(
            remove_stale_marker(root, &observed).unwrap_err().code,
            "upgrade.busy"
        );
        assert!(marker.is_file());
    }

    #[test]
    fn process_exit_leaves_the_marker_for_the_next_writer() {
        const CHILD: &str = "PATINA_TEST_STOPPED_UPGRADE_WRITER";
        const STOPPED: i32 = 73;
        if let Some(root) = std::env::var_os(CHILD) {
            let _writer = Lock::take(Path::new(&root), "stopped").unwrap();
            // Skip Drop. Only the OS can release the writer's access lock.
            std::process::exit(STOPPED);
        }
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let registry = Registry::new();
        let before = inspect(root, &registry).unwrap().plan;
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "fs::tests::process_exit_leaves_the_marker_for_the_next_writer",
            ])
            .env(CHILD, root)
            .output()
            .unwrap();
        assert_eq!(child.status.code(), Some(STOPPED), "{child:?}");
        let marker = root.join(UPGRADE_DIR).join(LOCK_FILE);
        let stopped = fs::read_to_string(&marker).unwrap();
        assert!(stopped.starts_with("patina-v2: stopped "));
        let modified = marker.metadata().unwrap().modified().unwrap();
        with_project_read(root, || ()).unwrap();
        assert!(history(root).unwrap().is_empty());
        assert_eq!(inspect(root, &registry).unwrap().plan, before);
        assert_eq!(fs::read_to_string(&marker).unwrap(), stopped);
        assert_eq!(marker.metadata().unwrap().modified().unwrap(), modified);
        {
            let _next = Lock::take(root, "next").unwrap();
            assert!(
                fs::read_to_string(&marker)
                    .unwrap()
                    .starts_with("patina-v2: next ")
            );
        }
        assert!(!marker.exists());
    }

    #[test]
    fn restore_charge_accepts_the_last_byte_and_refuses_overflow_without_debit() {
        // Simulate a large transaction with just eight bytes left. Both
        // the backup and the current file count towards conditional rollback.
        let mut remaining = 8_u64;
        charge(b"old", &mut remaining).unwrap();
        assert_eq!(remaining, 5);
        let error = charge(b"longer", &mut remaining).unwrap_err();
        assert_eq!(error.code, "upgrade.transaction_too_large");
        assert_eq!(remaining, 5);
        charge(b"after", &mut remaining).unwrap();
        charge(b"", &mut remaining).unwrap();
        assert_eq!(remaining, 0);
        assert_eq!(charge(b"x", &mut remaining).unwrap_err().code, error.code);
        assert_eq!(remaining, 0);
        for budget in [
            crate::MAX_TRANSACTION_BYTES,
            u64::from(u32::MAX) + 1,
            u64::MAX,
        ] {
            let mut remaining = budget;
            charge(b"x", &mut remaining).unwrap();
            assert_eq!(remaining, budget - 1);
        }
    }

    fn test_map_registry() -> Registry {
        struct Map;
        impl crate::Format for Map {
            fn info(&self) -> crate::FormatInfo {
                crate::FormatInfo {
                    id: "test.map",
                    name: "Map",
                    current: 1,
                }
            }
            fn owns(&self, path: &str) -> bool {
                path.ends_with(".map")
            }
            fn version_of(&self, doc: &Value) -> Result<u32, String> {
                crate::version_field(doc, "version", 0)
            }
            fn set_version(&self, doc: &mut Value, version: u32) {
                doc["version"] = json!(version);
            }
            fn steps(&self) -> Vec<crate::Step> {
                vec![crate::Step {
                    from: 0,
                    summary: "Set the map version.",
                    apply: |_, _| Ok(crate::StepNotes::default()),
                }]
            }
        }
        let mut registry = Registry::new();
        registry.register(Box::new(Map)).unwrap();
        registry
    }

    #[test]
    fn recovery_before_backup_mid_rollback_and_after_commit() {
        // Exercise real journal transitions between the ordinary publication
        // fault points, with two independently reversible files.
        let registry = test_map_registry();
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        fs::write(root.join("a.map"), b"{}").unwrap();
        fs::write(root.join("b.map"), b"{}\n").unwrap();
        let before = inspect(root, &registry).unwrap().plan;
        let edits = before.edits();
        assert_eq!(edits.len(), 2);
        let generation = || project_read(root).unwrap().generation().to_owned();
        let initial = generation();
        {
            let _writer = Lock::take(root, "prepare").unwrap();
            let (id, dir) = new_record_dir(root).unwrap();
            let mut journal = record::new(id, "prepare", &before, &edits, &[]).unwrap();
            journal["status"] = json!("abandoned");
            write_record(&dir, &journal).unwrap();
            // Stop before even the first original was backed up.
        }
        assert_eq!(history(root).unwrap()[0].status, "abandoned");
        assert_eq!(generation(), initial);
        assert_eq!(inspect(root, &registry).unwrap().plan, before);

        for rollback in [true, false] {
            let receipt = apply_with_fault(
                root,
                &registry,
                &before.plan_id,
                "writer",
                Fault::StopAfterRenames(2),
            )
            .unwrap();
            let id = receipt.record;
            let dir = root.join(receipt.backup);
            let writer = Lock::take(root, "writer").unwrap();
            if rollback {
                // Reverse only the last placement, leaving the journal active.
                let tx = Publication {
                    root,
                    dir: &dir,
                    id,
                    restoring: false,
                    fault: Fault::None,
                };
                let rollback = tx.undo(&edits[1..]);
                assert!(rollback.failed.is_none() && rollback.unsynced.is_none());
            } else {
                // Durable commit, before the final private stage cleanup.
                let mut journal = record::read(root, id).unwrap();
                journal["status"] = json!("applied");
                write_record(&dir, &journal).unwrap();
            }
            drop(writer);
            if rollback {
                assert_eq!(
                    with_project_read(root, || ()).unwrap_err().code,
                    "upgrade.interrupted"
                );
            } else {
                assert_ne!(generation(), initial);
                assert_eq!(
                    inspect(root, &registry).unwrap().plan.status,
                    PlanStatus::Current
                );
            }
            let receipt = restore(root, id, "recover").unwrap();
            assert_eq!(receipt.status, "restored");
            if rollback {
                assert_eq!(receipt.unchanged, ["b.map"]);
                assert_eq!(receipt.restored, ["a.map"]);
            } else {
                assert!(receipt.unchanged.is_empty());
                assert_eq!(receipt.restored, ["a.map", "b.map"]);
            }
            assert_eq!(generation(), initial);
            assert_eq!(inspect(root, &registry).unwrap().plan, before);
        }
    }

    #[test]
    fn stopped_current_lock_recovers_immediately_but_live_writer_is_never_displaced() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let base = root.join(UPGRADE_DIR);
        fs::create_dir(&base).unwrap();
        let marker = base.join(LOCK_FILE);
        fs::write(base.join(format!("{LOCK_FILE}{TMP_SUFFIX}")), b"partial").unwrap();
        fs::write(&marker, format!("patina-v2: stopped {}\n", unix_seconds())).unwrap();
        let active = Lock::take(root, "live").unwrap();
        let content = fs::read_to_string(&marker).unwrap();
        assert!(content.starts_with("patina-v2: live ") && content.ends_with('\n'));
        expire(&marker);
        assert!(Lock::take(root, "other").is_err());
        assert_eq!(fs::read_to_string(&marker).unwrap(), content);
        let newer = format!("another-writer {}\n", unix_seconds());
        fs::write(&marker, &newer).unwrap();
        drop(active);
        assert_eq!(fs::read_to_string(&marker).unwrap(), newer);
        assert!(Lock::take(root, "other").is_err());
    }

    #[test]
    fn publication_moves_a_verified_new_stage_and_keeps_a_competing_creation() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let journal = root.join(UPGRADE_DIR).join("1");
        fs::create_dir_all(&journal).unwrap();
        let tx = Publication {
            root,
            dir: &journal,
            id: 1,
            restoring: false,
            fault: Fault::None,
        };
        let edit = Edit {
            path: "assets/new/payload.bin",
            before: None,
            after: Some(b"\xff\0bytes"),
        };
        tx.stage(&[edit]).unwrap();
        let temp = journal.join(tx.staged(edit.path));
        tx.place(edit).unwrap();
        let dest = root.join(edit.path);
        assert_eq!(fs::read(&dest).unwrap(), edit.after.unwrap());
        assert!(!temp.exists(), "create should consume the stage");
        fs::remove_file(&dest).unwrap();
        tx.stage(&[edit]).unwrap();
        fs::write(&dest, "later").unwrap();
        assert_eq!(tx.place(edit).unwrap_err().code, "upgrade.stale_plan");
        // If the save landed between the check and publication, the final
        // filesystem operation itself must still fail without replacing it.
        assert_eq!(
            publish_new(
                tempfile::TempPath::try_from_path(temp).unwrap(),
                &dest,
                edit.after.unwrap(),
                Fault::None
            )
            .unwrap_err()
            .error
            .kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read(&dest).unwrap(), b"later");
    }

    #[cfg(unix)]
    #[test]
    fn exclusive_copy_fallback_never_clobbers_a_competing_creation() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("new.bin");
        let reviewed = b"\xff\0reviewed";
        let write = |file: &mut fs::File| {
            file.write_all(reviewed)?;
            file.sync_all()
        };
        create_reviewed(&dest, reviewed, write).unwrap();
        assert_eq!(fs::read(&dest).unwrap(), reviewed);
        fs::write(&dest, b"rival").unwrap();
        let error = create_reviewed(&dest, reviewed, write).unwrap_err();
        assert_eq!(error.error.kind(), io::ErrorKind::AlreadyExists);
        assert!(!error.incomplete);
        assert_eq!(fs::read(dest).unwrap(), b"rival");
    }

    #[cfg(unix)]
    #[test]
    fn exclusive_copy_failure_removes_only_its_own_acknowledged_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let reviewed = b"reviewed";
        for prefix in [b"".as_slice(), b"rev", reviewed] {
            let dest = dir.path().join("output");
            let error = create_reviewed(&dest, reviewed, |file| {
                file.write_all(prefix)?;
                Err(io::Error::other("write or sync failed"))
            })
            .unwrap_err();
            assert!(!error.incomplete);
            assert!(!dest.exists());
        }
        // A replacement can have exactly the bytes we acknowledged. An
        // in-place edit can retain the inode and even the length.
        for (name, bytes) in [
            ("replacement", b"rev".as_slice()),
            ("edit", b"new"),
            ("short", b"re"),
        ] {
            let dest = dir.path().join(name);
            let error = create_reviewed(&dest, reviewed, |file| {
                file.write_all(b"rev")?;
                if name == "replacement" {
                    fs::remove_file(&dest)?;
                }
                fs::write(&dest, bytes)?;
                Err(io::Error::other("write or sync failed"))
            })
            .unwrap_err();
            assert!(error.incomplete);
            assert_eq!(fs::read(dest).unwrap(), bytes);
        }
    }

    #[test]
    fn active_readers_and_publication_exclude_each_other_even_before_the_first_journal() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let reader = project_read(root).unwrap();
        with_project_read(root, || ()).unwrap();
        assert!(!root.join(UPGRADE_DIR).exists());
        assert_eq!(restore(root, 1, "test").unwrap_err().code, "upgrade.busy");
        drop(reader);
        {
            let _writer = Lock::take(root, "test").unwrap();
            assert_eq!(
                with_project_read(root, || ()).unwrap_err().code,
                "upgrade.busy"
            );
            assert_eq!(history(root).unwrap_err().code, "upgrade.busy");
            assert_eq!(
                inspect(root, &Registry::new()).unwrap_err().code,
                "upgrade.busy"
            );
        }
        let reader = project_read(root).unwrap();
        assert_eq!(restore(root, 1, "test").unwrap_err().code, "upgrade.busy");
        drop(reader);
        with_project_read(root, || ()).unwrap();
    }

    #[test]
    fn an_interrupted_reservation_is_harmless_but_a_missing_record_with_backups_blocks() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let journal = root.join(UPGRADE_DIR).join("1");
        fs::create_dir_all(&journal).unwrap();
        assert!(history(root).unwrap().is_empty());
        let temp = journal.join(format!("record.json{TMP_SUFFIX}"));
        fs::write(&temp, b"{").unwrap();
        with_project_read(root, || ()).unwrap();
        assert!(history(root).unwrap().is_empty());
        fs::create_dir(journal.join("before")).unwrap();
        let error = with_project_read(root, || ()).unwrap_err();
        assert_eq!(error.code, "upgrade.no_record");
        assert_eq!(error.path.as_deref(), Some(".patina-upgrade/1/record.json"));
        assert!(error.hint.contains("trusted copy"));
        assert!(read_record(root, 2).unwrap_err().hint.contains("IDs"));
        assert_eq!(fs::read(&temp).unwrap(), b"{");
    }

    #[test]
    fn project_writer_leases_are_visible_to_scan_but_do_not_stale_the_review() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let reg = Registry::new();
        let original = inspect(root, &reg).unwrap().plan;
        for name in ["studio", "mcp", "sprite", "material"] {
            fs::write(root.join(format!(".patina-{name}.lock")), "").unwrap();
        }
        assert_eq!(scan(root).unwrap().len(), 4);
        assert_eq!(inspect(root, &reg).unwrap().plan, original);
        fs::write(root.join("project.lock"), "").unwrap();
        assert_ne!(inspect(root, &reg).unwrap().plan.plan_id, original.plan_id);
    }

    /// A published file has the mode a plain new file in the same folder gets, not the
    /// staging file's owner-only `0600`, so a project shared with a group stays readable.
    #[cfg(unix)]
    #[test]
    fn a_published_file_gets_a_new_files_ordinary_mode() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let published = dir.path().join("new.pscript");
        publish_new_file(&published, b"object A\nend\n").unwrap();
        let plain = dir.path().join("plain.txt");
        fs::write(&plain, b"x").unwrap();
        let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&published), mode(&plain));
        assert_eq!(fs::read(&published).unwrap(), b"object A\nend\n");
    }
}
