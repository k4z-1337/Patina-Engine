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
}

impl UpgradeError {
    fn new(code: &'static str, message: impl Into<String>, hint: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            path: None,
            hint: hint.into(),
        }
    }
    fn at(mut self, path: &str) -> Self {
        self.path = Some(path.to_owned());
        self
    }
    fn io(code: &'static str, path: &str, e: &io::Error) -> Self {
        Self::new(
            code,
            format!("{path}: {e}"),
            "Check the folder is writable and has space, then try again.",
        )
        .at(path)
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
    let mut dir = root.to_path_buf();
    let mut components = rel.split('/').peekable();
    while let Some(component) = components.next() {
        if components.peek().is_none() {
            break;
        }
        dir.push(component);
        match fs::symlink_metadata(&dir) {
            Ok(meta) if meta.is_dir() && !is_link(&meta) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => break,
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

fn is_link(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
    }
    #[cfg(not(windows))]
    {
        meta.is_symlink()
    }
}

/// Reads a regular file of at most [`MAX_UPGRADE_FILE_BYTES`].
fn read_capped(root: &Path, rel: &str) -> Result<Vec<u8>, String> {
    check_parents(root, rel).map_err(|e| e.message)?;
    let path = root.join(rel);
    let meta = fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
    if !meta.is_file() || is_link(&meta) {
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

fn busy() -> UpgradeError {
    UpgradeError::new(
        "upgrade.busy",
        "A project reader, upgrade or restore holds the project generation.",
        "Wait for the operation to finish, then retry.",
    )
}

struct Held(fs::File);

impl Held {
    fn take(file: fs::File, write: bool) -> Result<Self, UpgradeError> {
        let lock = if write {
            file.try_lock()
        } else {
            file.try_lock_shared()
        };
        match lock {
            Ok(()) => Ok(Self(file)),
            Err(fs::TryLockError::WouldBlock) => Err(busy()),
            Err(fs::TryLockError::Error(e)) => {
                Err(UpgradeError::io("upgrade.lock_failed", UPGRADE_DIR, &e))
            }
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
    let dir = fs::File::open(root).map_err(|e| UpgradeError::io("upgrade.lock_failed", ".", &e))?;
    Held::take(dir, write)
}

#[cfg(windows)]
fn directory_guard(root: &Path, write: bool) -> Result<Held, UpgradeError> {
    use std::os::windows::fs::OpenOptionsExt;
    // Windows byte-range locks do not work on directory handles. A reader opens
    // the directory for listing. Excluding FILE_SHARE_READ conflicts in either order.
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_SHARE_WRITE: u32 = 2;
    const FILE_SHARE_DELETE: u32 = 4;
    const ERROR_SHARING_VIOLATION: i32 = 32;
    let mut options = fs::OpenOptions::new();
    options.read(true).custom_flags(FILE_FLAG_BACKUP_SEMANTICS);
    if write {
        options.share_mode(FILE_SHARE_WRITE | FILE_SHARE_DELETE);
    }
    options.open(root).map(Held).map_err(|e| {
        if e.raw_os_error() == Some(ERROR_SHARING_VIOLATION) {
            busy()
        } else {
            UpgradeError::io("upgrade.lock_failed", ".", &e)
        }
    })
}

fn regular_or_missing(root: &Path, rel: &str) -> Result<bool, UpgradeError> {
    check_parents(root, rel)?;
    match fs::symlink_metadata(root.join(rel)) {
        Ok(m) if m.is_file() && !is_link(&m) => Ok(true),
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

/// Return whether a leftover marker was actually observed. If no marker
/// existed, a concurrent legacy writer can still win the exclusive create.
fn stale_marker(root: &Path) -> Result<bool, UpgradeError> {
    let rel = format!("{UPGRADE_DIR}/{LOCK_FILE}");
    let Some(bytes) = read_optional(root, &rel)? else {
        return Ok(false);
    };
    // Every current marker was created while holding the OS access lock. Once
    // that lock is ours, a remaining current marker belongs to a stopped writer.
    if bytes.starts_with(b"patina-v2:") {
        return Ok(true);
    }
    let taken = std::str::from_utf8(&bytes)
        .ok()
        .and_then(|s| s.split_whitespace().next_back()?.parse::<u64>().ok());
    if taken.is_some_and(|t| unix_seconds().saturating_sub(t) > LOCK_STALE_AFTER_S) {
        Ok(true)
    } else {
        Err(busy())
    }
}

struct ReadGuard {
    _directory: Held,
    _access: Option<Held>,
}

impl ReadGuard {
    fn take(root: &Path) -> Result<Self, UpgradeError> {
        let directory = directory_guard(root, false)?;
        let rel = format!("{UPGRADE_DIR}/{ACCESS_FILE}");
        let access = if regular_or_missing(root, &rel)? {
            let file = fs::File::open(root.join(&rel))
                .map_err(|e| UpgradeError::io("upgrade.lock_failed", &rel, &e))?;
            Some(Held::take(file, false)?)
        } else {
            None
        };
        stale_marker(root)?;
        Ok(Self {
            _directory: directory,
            _access: access,
        })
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
    _access: Held,
}

impl Lock {
    fn take(root: &Path, actor: &str) -> Result<Self, UpgradeError> {
        let rel = format!("{UPGRADE_DIR}/{ACCESS_FILE}");
        regular_or_missing(root, &rel)?;
        let base = root.join(UPGRADE_DIR);
        fs::create_dir_all(&base)
            .map_err(|e| UpgradeError::io("upgrade.backup_failed", UPGRADE_DIR, &e))?;
        let access = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(base.join(ACCESS_FILE))
            .map_err(|e| UpgradeError::io("upgrade.lock_failed", &rel, &e))?;
        let access = Held::take(access, true)?;
        // Any reader that saw no access file still holds the directory. All
        // later readers see the exclusively locked file, so let go of the
        // directory before listing it (important for Windows share modes).
        drop(directory_guard(root, true)?);
        let marker = base.join(LOCK_FILE);
        if stale_marker(root)?
            && let Err(e) = fs::remove_file(&marker)
            && e.kind() != io::ErrorKind::NotFound
        {
            return Err(UpgradeError::io("upgrade.lock_failed", LOCK_FILE, &e));
        }
        let mut file = fs::File::create_new(&marker).map_err(|e| {
            if e.kind() == io::ErrorKind::AlreadyExists {
                busy()
            } else {
                UpgradeError::io("upgrade.lock_failed", LOCK_FILE, &e)
            }
        })?;
        let held = Self {
            marker,
            _access: access,
        };
        let actor: String = actor
            .chars()
            .filter(|c| !c.is_whitespace())
            .take(100)
            .collect();
        writeln!(file, "patina-v2:{actor} {}", unix_seconds())
            .map_err(|e| UpgradeError::io("upgrade.lock_failed", LOCK_FILE, &e))?;
        Ok(held)
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.marker);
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
    /// Damage a staged output before its read-back verification.
    CorruptStageAt(usize),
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
        ));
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
            check_parents(dir, &rel)?;
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| UpgradeError::io("upgrade.backup_failed", edit.path, &e))?;
            }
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
            return Err(UpgradeError::stale(&input.path));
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
        return Err(UpgradeError::stale(changed));
    }
    Ok(())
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

impl Publication<'_> {
    fn error(&self, path: &str, err: &io::Error) -> UpgradeError {
        let code = if self.restoring {
            "upgrade.restore_failed"
        } else {
            "upgrade.write_failed"
        };
        UpgradeError::io(code, path, err)
    }

    fn check(&self, path: &str, expected: Option<&[u8]>) -> Result<(), UpgradeError> {
        if read_optional(self.root, path)?.as_deref() == expected {
            Ok(())
        } else if self.restoring {
            Err(changed(self.id, path))
        } else {
            Err(UpgradeError::stale(path))
        }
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
        if let Some(bytes) = edit.after
            && read_capped(self.dir, &self.staged(edit.path)).as_deref() != Ok(bytes)
        {
            return Err(self.error(
                edit.path,
                &io::Error::other("Staged data did not match its reviewed bytes."),
            ));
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
        if edit.before.is_none()
            && let Some(parent) = dest.parent()
        {
            check_parents(self.root, edit.path)?;
            fs::create_dir_all(parent).map_err(|e| self.error(edit.path, &e))?;
        }
        self.verify_stage(edit)?;
        self.check(edit.path, edit.before)?;
        let result = match (edit.before, edit.after) {
            // An exclusive create cannot replace a new save that lands after
            // the absence check. Both names point at the verified staged file.
            (None, Some(_)) => fs::hard_link(stage, dest),
            (Some(_), Some(_)) => fs::rename(stage, dest),
            (Some(_), None) => fs::remove_file(dest),
            (None, None) => Ok(()),
        };
        result.map_err(|e| self.error(edit.path, &e))
    }

    fn undo(&self, edits: &[Edit<'_>]) -> Option<String> {
        let mut failed = None;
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
                })?;
                sync_parent(&self.root.join(edit.path)).map_err(|e| self.error(edit.path, &e))
            })();
            if result.is_err() && failed.is_none() {
                failed = Some(edit.path.to_owned());
            }
        }
        failed
    }

    fn inject(&self, index: usize, path: &str) -> Result<(), UpgradeError> {
        let write = match self.fault {
            Fault::EditBeforeRenameAt(i, text) if i == index => Some((path, text.as_bytes())),
            Fault::EditPathBeforeRenameAt(i, target, bytes) if i == index => Some((target, bytes)),
            Fault::FailRenameAt(i) if i == index => {
                return Err(self.error(path, &io::Error::other("Injected publication failure.")));
            }
            _ => None,
        };
        if let Some((target, bytes)) = write {
            if !crate::valid_output_path(target) {
                return Err(UpgradeError::stale(target));
            }
            regular_or_missing(self.root, target)?;
            fs::write(self.root.join(target), bytes).map_err(|e| self.error(target, &e))?;
        }
        Ok(())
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
        let mut started = false;
        let outcome: Result<bool, UpgradeError> = (|| {
            self.stage(edits)?;
            review(false)?;
            journal["status"] = json!(active);
            write_record(self.dir, journal)?;
            started = true;
            for (i, &edit) in edits.iter().enumerate() {
                if self.fault == Fault::StopAfterRenames(i) {
                    return Ok(false);
                }
                self.inject(i, edit.path)?;
                self.place(edit)?;
                placed = i + 1;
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
            write_record(self.dir, journal)?;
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
        if !started {
            return Err(error);
        }
        let failed = self.undo(&edits[..placed]);
        self.clear_stages(edits);
        journal["error"] = json!(error.message);
        if let Some(path) = failed {
            journal["status"] = json!(active);
            let _ = write_record(self.dir, journal);
            return Err(UpgradeError::new(
                "upgrade.rollback_incomplete",
                format!("{} Could not roll back {path} without risking a later edit.", error.message),
                format!("Keep a copy of {path}. Compare it with upgrade {} and restore that upgrade to finish recovery.", self.id),
            ).at(&path));
        }
        journal["status"] = if self.restoring || placed == 0 {
            prior
        } else {
            json!("rolled_back")
        };
        if !self.restoring {
            remove_empty_dirs(self.root, journal);
        }
        if write_record(self.dir, journal).is_err() {
            error.hint = format!(
                "The files were rolled back. Restore upgrade {} to close the interrupted journal.",
                self.id
            );
        } else if placed > 0 {
            error.hint = format!("Every original was put back. {}", error.hint);
        }
        Err(error)
    }
}

#[cfg(unix)]
fn sync_parent(path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::File::open(parent)?.sync_all()?;
    }
    Ok(())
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
    let text = crate::pretty_json(record).map_err(|e| {
        UpgradeError::new(
            "upgrade.record_failed",
            e,
            "Report this with the project folder.",
        )
    })?;
    if !matches!(u64::try_from(text.len()), Ok(n) if n <= MAX_UPGRADE_FILE_BYTES) {
        return Err(UpgradeError::new(
            "upgrade.record_failed",
            format!("The recovery journal exceeds the {MAX_UPGRADE_FILE_BYTES}-byte read limit."),
            "Split the upgrade or use a build with a larger journal limit.",
        )
        .at("record.json"));
    }
    let tmp = dir.join(format!("record.json{TMP_SUFFIX}"));
    let _ = fs::remove_file(&tmp);
    write_new(&tmp, text.as_bytes())
        .and_then(|()| fs::rename(&tmp, dir.join("record.json")))
        .and_then(|()| sync_parent(&tmp))
        .map_err(|e| UpgradeError::io("upgrade.record_failed", "record.json", &e))
}

fn new_record_dir(root: &Path) -> Result<(u64, PathBuf), UpgradeError> {
    let base = root.join(UPGRADE_DIR);
    fs::create_dir_all(&base)
        .map_err(|e| UpgradeError::io("upgrade.backup_failed", UPGRADE_DIR, &e))?;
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
        let r = record::read(root, id)?;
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
    let legacy = doc["format_version"] == 1;
    let (mut journal, entries) = record::for_restore(doc).map_err(record::damaged)?;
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
    let mut incomplete_backup = None;
    let mut remaining = crate::MAX_TRANSACTION_BYTES;
    for entry in &entries {
        let now = read_optional(root, &entry.path)?;
        let hash = now.as_deref().map(sha256_hex);
        let before = match &entry.before {
            None => None,
            Some(expected) => {
                let rel = format!("before/{}", entry.path);
                let data = read_capped(&dir, &rel).and_then(|bytes| {
                    if sha256_hex(&bytes) == *expected {
                        Ok(bytes)
                    } else {
                        Err("The backup does not match its recorded hash.".into())
                    }
                });
                match data {
                    Ok(bytes) => Some(bytes),
                    Err(reason) => {
                        let error = record::damaged(format!(
                            "Cannot verify the backup of {}. {reason}",
                            entry.path
                        ))
                        .at(&entry.path);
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
            conflict.get_or_insert_with(|| changed(id, &entry.path));
            receipt.unchanged.push(entry.path.clone());
        }
    }
    let abandoned =
        journal["status"] == "applying" && actions.is_empty() && journal["error"].is_null();
    if !abandoned && let Some(error) = incomplete_backup.or(conflict) {
        return Err(error);
    }
    let tx = Publication {
        root,
        dir: &dir,
        id,
        restoring: true,
        fault,
    };
    if legacy {
        // The first explicit restore that updates a v1 journal keeps its
        // exact old bytes in the same backup directory.
        let old = read_capped(&dir, "record.json").map_err(record::damaged)?;
        let backup = "record-v1.json";
        if !regular_or_missing(&dir, backup)? {
            write_new(&dir.join(backup), &old)
                .map_err(|e| UpgradeError::io("upgrade.backup_failed", backup, &e))?;
        }
        if read_capped(&dir, backup).as_deref() != Ok(old.as_slice()) {
            return Err(record::damaged(
                "The version 1 journal backup differs from the original.",
            ));
        }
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
            if read_optional(root, &entry.path)?.as_deref().map(sha256_hex) != entry.before {
                return Err(changed(id, &entry.path));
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
        assert_eq!(
            with_project_read(root, || ()).unwrap_err().code,
            "upgrade.no_record"
        );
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
}
