//! Applying an [`UpgradePlan`] to a project folder on a desktop file system.
//!
//! - [`inspect`] scans the project and plans in memory. It writes nothing.
//! - [`apply`] re-plans, requires the reviewed `plan_id`, copies every original into
//!   `.patina-upgrade/<id>/before/`, writes each new file beside its target, then renames them
//!   into place, checking each target's bytes again just before its rename. If any write,
//!   check or rename fails, every file already replaced is put back and the created ones
//!   removed, so the project is as it was.
//! - [`restore`] undoes an applied (or interrupted) upgrade from its backup, refusing any file
//!   edited since the upgrade.
//!
//! Each upgrade keeps a record (`.patina-upgrade/<id>/record.json`) with its actor, files,
//! hashes, status and full report, plus a plain-text `report.txt`. Applying and restoring hold
//! `.patina-upgrade/lock`, so two hosts never upgrade one project at once.
//!
//! The file system offers no way to stop another program saving a file between the last check
//! and the rename, so the window is kept to one file's check and rename. Hosts that hold
//! documents in memory (Studio, the MCP server) require them saved before applying.

use crate::{PlanStatus, Registry, UpgradePlan};
use engine_core::digest::sha256_hex;
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    fs, io,
    io::{Read, Write},
    path::{Path, PathBuf},
};

/// The folder, at the project root, that keeps upgrade backups and records. Project scans skip
/// folders whose names start with a dot.
pub const UPGRADE_DIR: &str = ".patina-upgrade";
/// Largest file an upgrade reads, in bytes. A policy limit.
pub const MAX_UPGRADE_FILE_BYTES: u64 = 64 * 1024 * 1024;
/// Most files a project scan lists. A policy limit.
pub const MAX_SCAN_FILES: u64 = 200_000;
/// Deepest folder a project scan enters below the root. A policy limit.
pub const MAX_SCAN_DEPTH: u32 = 32;
/// Most upgrade records [`history`] lists, the newest. A policy limit.
pub const MAX_HISTORY: usize = 256;
/// Most skipped entries an inspection lists. A policy limit; the count is always exact.
pub const MAX_SKIPPED_NOTES: usize = 64;
/// Folders Studio's project scan never treats as project content, at any depth: source art and
/// art review folders. The upgrade leaves them alone too.
pub const SKIPPED_FOLDERS: [&str; 8] = [
    "art",
    "art-tests",
    "source",
    "mannequin",
    "masks",
    "candidates",
    "rejected",
    "hd",
];

const RECORD_FORMAT: &str = "patina.upgrade_record";
const RECORD_VERSION: u32 = 1;
const TMP_SUFFIX: &str = ".patina-upgrade-tmp";
const LOCK_FILE: &str = "lock";
/// A lock older than this, in seconds, is left by a Patina that stopped, and is taken over.
/// A policy limit far beyond any real upgrade or restore.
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
/// [`UPGRADE_DIR`]), the top-level `exports` and `target` folders, and [`SKIPPED_FOLDERS`] at any
/// depth. Names that are not UTF-8, folders deeper than [`MAX_SCAN_DEPTH`] and entries that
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
                    || SKIPPED_FOLDERS.contains(&lower.as_str())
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

/// Reads a regular file of at most [`MAX_UPGRADE_FILE_BYTES`].
fn read_capped(root: &Path, rel: &str) -> Result<Vec<u8>, String> {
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
    /// Upgrades whose apply never finished (the process stopped mid-way). Restore them first.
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
    let scan = scan_with_notes(root)?;
    let mut files = scan.files;
    // A required file that exists as something else (a link or folder) is planned, so reading
    // it reports it, instead of the upgrade planning to create it over that entry.
    for path in registry.required_paths() {
        if !files.iter().any(|f| f == path) && fs::symlink_metadata(root.join(path)).is_ok() {
            files.push(path.to_owned());
        }
    }
    let plan = registry.plan(&files, &mut |rel| read_capped(root, rel));
    let interrupted = history(root)?
        .into_iter()
        .filter(|r| r.status == "applying")
        .collect();
    Ok(Inspection {
        plan,
        interrupted,
        skipped: scan.skipped,
        skipped_count: scan.skipped_count,
    })
}

/// Holds `.patina-upgrade/lock` until dropped.
struct Lock(PathBuf);

impl Lock {
    fn take(root: &Path, actor: &str) -> Result<Self, UpgradeError> {
        let base = root.join(UPGRADE_DIR);
        fs::create_dir_all(&base)
            .map_err(|e| UpgradeError::io("upgrade.backup_failed", UPGRADE_DIR, &e))?;
        let path = base.join(LOCK_FILE);
        let stale = fs::read_to_string(&path).ok().and_then(|text| {
            let taken: u64 = text.split_whitespace().last()?.parse().ok()?;
            Some(unix_seconds().saturating_sub(taken) > LOCK_STALE_AFTER_S)
        });
        if stale == Some(true) {
            let _ = fs::remove_file(&path);
        }
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(mut f) => {
                let actor: String = actor
                    .chars()
                    .filter(|c| !c.is_whitespace())
                    .take(100)
                    .collect();
                let _ = writeln!(f, "{actor} {}", unix_seconds());
                Ok(Self(path))
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Err(UpgradeError::new(
                "upgrade.busy",
                "Another upgrade or restore of this project is running.",
                format!(
                    "Wait for it to finish. A lock left by a Patina that stopped is taken over after {LOCK_STALE_AFTER_S} seconds, or delete {UPGRADE_DIR}/{LOCK_FILE} if no Patina is upgrading this project."
                ),
            )),
            Err(e) => Err(UpgradeError::io(
                "upgrade.backup_failed",
                &format!("{UPGRADE_DIR}/{LOCK_FILE}"),
                &e,
            )),
        }
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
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
    let lock = Lock::take(root, actor)?;
    let inspection = inspect(root, registry)?;
    if let Some(r) = inspection.interrupted.first() {
        return Err(UpgradeError::new(
            "upgrade.interrupted",
            format!("Upgrade {} stopped part-way and was never finished.", r.id),
            format!("Restore upgrade {} first, then inspect again.", r.id),
        ));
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
                    "{} file(s) block the upgrade; nothing was written.",
                    plan.counts.blocked
                ),
                "Read the report, fix what each blocked file names, and run the dry run again.",
            ));
        }
        PlanStatus::Ready => {}
    }

    let (id, dir) = new_record_dir(root)?;
    let backup = format!("{UPGRADE_DIR}/{id}");
    let mut record = json!({
        "format": RECORD_FORMAT,
        "format_version": RECORD_VERSION,
        "id": id,
        "plan_id": plan.plan_id,
        "actor": actor,
        "created_unix_s": unix_seconds(),
        "status": "applying",
        "error": null,
        "files": plan.writes().iter().map(|(rel, w)| json!({
            "path": rel,
            "existed": w.original.is_some(),
            "before_sha256": w.original.as_deref().map(sha256_hex),
            "after_sha256": sha256_hex(w.text.as_bytes()),
        })).collect::<Vec<_>>(),
        "report": plan.to_json(),
    });
    // Until a rename happens, any failure leaves the project untouched: the record says so.
    let abandon = |record: &mut Value, error: UpgradeError| -> UpgradeError {
        record["status"] = json!("abandoned");
        record["error"] = json!(error.message);
        let _ = write_record(&dir, record);
        error
    };
    if let Err(e) = write_record(&dir, &record) {
        return Err(abandon(&mut record, e));
    }
    if let Err(e) = backup_originals(&dir, &plan, &backup) {
        return Err(abandon(&mut record, e));
    }

    match place_files(root, &plan, fault) {
        Ok(()) => {}
        Err(Placed::Untouched(error)) => return Err(abandon(&mut record, error)),
        Err(Placed::Stopped) => {
            return Ok(ApplyReceipt {
                record: id,
                backup,
                files: Vec::new(),
                plan,
            });
        }
        Err(Placed::Failed { error, rolled_back }) => {
            record["status"] = json!(if rolled_back {
                "rolled_back"
            } else {
                "applying"
            });
            record["error"] = json!(error.message);
            let saved = write_record(&dir, &record).is_ok();
            let mut e = error;
            e.hint = if rolled_back {
                "Every original was put back. Fix the cause, then apply again.".into()
            } else if saved {
                format!(
                    "Some originals could not be put back. Restore upgrade {id} to finish undoing it."
                )
            } else {
                format!(
                    "Some originals could not be put back and the record could not be updated. Copy them back from {backup}/before."
                )
            };
            return Err(e);
        }
    }
    record["status"] = json!("applied");
    if let Err(e) = write_record(&dir, &record) {
        return Err(UpgradeError::new(
            "upgrade.record_failed",
            format!(
                "Every file was upgraded, but upgrade {id}'s record could not be marked applied: {}",
                e.message
            ),
            format!(
                "The project is upgraded. Restore upgrade {id} to undo it, or keep it; until one of those, new upgrades are refused."
            ),
        ));
    }
    drop(lock);
    Ok(ApplyReceipt {
        record: id,
        backup,
        files: plan.writes().keys().cloned().collect(),
        plan,
    })
}

fn backup_originals(dir: &Path, plan: &UpgradePlan, backup: &str) -> Result<(), UpgradeError> {
    for (rel, w) in plan.writes() {
        if let Some(before) = &w.original {
            let dest = dir.join("before").join(rel);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| UpgradeError::io("upgrade.backup_failed", rel, &e))?;
            }
            write_synced(&dest, before)
                .map_err(|e| UpgradeError::io("upgrade.backup_failed", rel, &e))?;
        }
    }
    write_synced(&dir.join("report.txt"), plan.to_text().as_bytes())
        .map_err(|e| UpgradeError::io("upgrade.backup_failed", backup, &e))
}

enum Placed {
    /// Nothing in the project was replaced.
    Untouched(UpgradeError),
    Stopped,
    Failed {
        error: UpgradeError,
        rolled_back: bool,
    },
}

fn place_files(root: &Path, plan: &UpgradePlan, fault: Fault) -> Result<(), Placed> {
    let writes: Vec<(&String, &crate::PendingWrite)> = plan.writes().iter().collect();
    let tmp_of = |rel: &str| root.join(format!("{rel}{TMP_SUFFIX}"));
    let remove_tmps = || {
        for (rel, _) in &writes {
            let _ = fs::remove_file(tmp_of(rel));
        }
    };
    for (rel, w) in &writes {
        let target = root.join(rel);
        let written = target
            .parent()
            .map_or(Ok(()), fs::create_dir_all)
            .and_then(|()| {
                // A leftover from a stopped upgrade carries our suffix; it is ours to replace.
                let _ = fs::remove_file(tmp_of(rel));
                write_new(&tmp_of(rel), w.text.as_bytes())
            });
        if let Err(e) = written {
            remove_tmps();
            return Err(Placed::Untouched(UpgradeError::io(
                "upgrade.write_failed",
                rel,
                &e,
            )));
        }
    }
    for (i, (rel, w)) in writes.iter().enumerate() {
        if fault == Fault::StopAfterRenames(i) {
            return Err(Placed::Stopped);
        }
        if let Fault::EditBeforeRenameAt(at, edit) = fault
            && at == i
        {
            let _ = fs::write(root.join(rel), edit);
        }
        // The target must still be exactly what was planned: never replace a later save.
        let outcome = match read_optional(root, rel) {
            Ok(now) if now == w.original => {
                if fault == Fault::FailRenameAt(i) {
                    Err(UpgradeError::io(
                        "upgrade.write_failed",
                        rel,
                        &io::Error::other("injected rename failure"),
                    ))
                } else {
                    fs::rename(tmp_of(rel), root.join(rel))
                        .map_err(|e| UpgradeError::io("upgrade.write_failed", rel, &e))
                }
            }
            Ok(_) => Err(UpgradeError::stale(rel)),
            Err(e) => Err(e),
        };
        if let Err(error) = outcome {
            let rolled_back = roll_back(root, &writes[..i]);
            remove_tmps();
            return Err(if i == 0 {
                Placed::Untouched(error)
            } else {
                Placed::Failed { error, rolled_back }
            });
        }
    }
    Ok(())
}

/// Puts back the originals of files already replaced. Returns whether every one went back.
fn roll_back(root: &Path, placed: &[(&String, &crate::PendingWrite)]) -> bool {
    let mut ok = true;
    for (rel, w) in placed.iter().rev() {
        let target = root.join(rel);
        let restored = match &w.original {
            Some(before) => {
                let tmp = root.join(format!("{rel}{TMP_SUFFIX}"));
                let _ = fs::remove_file(&tmp);
                write_new(&tmp, before).and_then(|()| fs::rename(&tmp, &target))
            }
            None => fs::remove_file(&target),
        };
        ok &= restored.is_ok();
    }
    ok
}

fn write_new(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    f.write_all(bytes)?;
    f.sync_all()
}

fn write_synced(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut f = fs::File::create(path)?;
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
    let tmp = dir.join(format!("record.json{TMP_SUFFIX}"));
    let _ = fs::remove_file(&tmp);
    write_new(&tmp, text.as_bytes())
        .and_then(|()| fs::rename(&tmp, dir.join("record.json")))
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
            Ok(()) => return Ok((next, dir)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                next = next.saturating_add(1);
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
    let mut ids: Vec<u64> = entries
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .filter_map(|e| e.file_name().to_str()?.parse::<u64>().ok())
        .filter(|n| *n > 0)
        .collect();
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
    /// `applying` (stopped part-way), `applied`, `rolled_back`, `abandoned` or `restored`.
    pub status: String,
    pub actor: String,
    pub created_unix_s: u64,
    pub files: u64,
    pub plan_id: String,
}

/// The project's upgrade records, oldest first (at most [`MAX_HISTORY`], the newest).
pub fn history(root: &Path) -> Result<Vec<RecordSummary>, UpgradeError> {
    let ids = record_ids(root)?;
    let skip = ids.len().saturating_sub(MAX_HISTORY);
    let mut out = Vec::new();
    for id in ids.into_iter().skip(skip) {
        let Ok(r) = read_record(root, id) else {
            continue;
        };
        let text = |k: &str| r.get(k).and_then(Value::as_str).unwrap_or("").to_owned();
        out.push(RecordSummary {
            id,
            status: text("status"),
            actor: text("actor"),
            created_unix_s: r.get("created_unix_s").and_then(Value::as_u64).unwrap_or(0),
            files: r
                .get("files")
                .and_then(Value::as_array)
                .map_or(0, |a| u64::try_from(a.len()).unwrap_or(u64::MAX)),
            plan_id: text("plan_id"),
        });
    }
    Ok(out)
}

/// An upgrade's full record: actor, files and hashes, status and the report.
pub fn read_record(root: &Path, id: u64) -> Result<Value, UpgradeError> {
    let rel = format!("{UPGRADE_DIR}/{id}/record.json");
    let bytes = read_capped(root, &rel).map_err(|e| {
        UpgradeError::new(
            "upgrade.no_record",
            format!("Upgrade {id} has no readable record: {e}"),
            "List the project's upgrades and use one of their IDs.",
        )
    })?;
    let record: Value = serde_json::from_slice(&bytes).map_err(|e| {
        UpgradeError::new(
            "upgrade.no_record",
            format!("Upgrade {id}'s record is not valid JSON: {e}"),
            "The record is damaged; restore files from the backup folder by hand.",
        )
    })?;
    if record.get("format").and_then(Value::as_str) != Some(RECORD_FORMAT) {
        return Err(UpgradeError::new(
            "upgrade.no_record",
            format!("Upgrade {id}'s record is not an upgrade record."),
            "List the project's upgrades and use one of their IDs.",
        ));
    }
    let version = crate::version_field(&record, "format_version", 0).unwrap_or(u32::MAX);
    if version != RECORD_VERSION {
        return Err(UpgradeError::new(
            "upgrade.future_record",
            format!(
                "Upgrade {id}'s record is version {version}; this build reads version {RECORD_VERSION}."
            ),
            "Restore it with the Patina that applied it.",
        ));
    }
    Ok(record)
}

/// What [`restore`] did.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RestoreReceipt {
    pub record: u64,
    /// `restored`, or `abandoned` for a stopped upgrade that never placed a file.
    pub status: &'static str,
    /// Files put back to their originals.
    pub restored: Vec<String>,
    /// Files the upgrade had created, now removed.
    pub removed: Vec<String>,
    /// Files left as they are: already the originals, or (for an upgrade that never placed a
    /// file) edited since by someone else.
    pub unchanged: Vec<String>,
}

/// Whether a project-relative path from a record is plain: `/`-separated names, no root,
/// drive, backslash, `.` or `..`.
fn plain_rel(rel: &str) -> bool {
    !rel.is_empty()
        && !rel.contains('\\')
        && !rel.contains(':')
        && rel
            .split('/')
            .all(|s| !s.is_empty() && s != "." && s != "..")
}

/// Undoes an applied or interrupted upgrade from its backup. Refuses if any file it touched
/// was edited since, so later work is never overwritten. An interrupted upgrade that never
/// placed a file is closed as `abandoned` without touching anything.
pub fn restore(root: &Path, id: u64, actor: &str) -> Result<RestoreReceipt, UpgradeError> {
    let _lock = Lock::take(root, actor)?;
    let mut record = read_record(root, id)?;
    let status = record
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    if !matches!(status.as_str(), "applied" | "applying") {
        return Err(UpgradeError::new(
            "upgrade.nothing_to_restore",
            format!("Upgrade {id} is {status}; its files are already the originals."),
            "Nothing to restore.",
        ));
    }
    let dir = root.join(UPGRADE_DIR).join(id.to_string());
    let files = record
        .get("files")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    struct Entry {
        rel: String,
        existed: bool,
        before: Option<String>,
        after: String,
    }
    let mut entries = Vec::new();
    for f in &files {
        let rel = f
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        if !plain_rel(&rel) {
            return Err(UpgradeError::new(
                "upgrade.backup_damaged",
                format!("Upgrade {id}'s record names an unsafe path `{rel}`."),
                "The record is damaged; restore files from the backup folder by hand.",
            ));
        }
        entries.push(Entry {
            existed: f.get("existed").and_then(Value::as_bool).unwrap_or(true),
            before: f
                .get("before_sha256")
                .and_then(Value::as_str)
                .map(str::to_owned),
            after: f
                .get("after_sha256")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            rel,
        });
    }
    // Decide every file first; change nothing unless every file can be restored.
    enum Action {
        PutBack(Vec<u8>, String),
        Remove(String),
        Keep,
    }
    let mut actions = Vec::new();
    let mut edited = Vec::new();
    let mut placed_any = false;
    for e in &entries {
        let now = read_optional(root, &e.rel)?;
        let now_hash = now.as_deref().map(sha256_hex);
        let at_after = now_hash.as_deref() == Some(e.after.as_str());
        placed_any |= at_after;
        let action = if e.existed {
            if now_hash.is_some() && now_hash == e.before {
                Action::Keep
            } else if at_after {
                let backup_rel = format!("{UPGRADE_DIR}/{id}/before/{}", e.rel);
                let bytes = read_capped(root, &backup_rel).map_err(|err| {
                    UpgradeError::new(
                        "upgrade.backup_damaged",
                        format!("The backup of {} is missing or unreadable: {err}", e.rel),
                        "Restore the file from your own copy.",
                    )
                    .at(&e.rel)
                })?;
                if Some(sha256_hex(&bytes)) != e.before {
                    return Err(UpgradeError::new(
                        "upgrade.backup_damaged",
                        format!("The backup of {} does not match its recorded hash.", e.rel),
                        "Restore the file from your own copy.",
                    )
                    .at(&e.rel));
                }
                Action::PutBack(bytes, e.after.clone())
            } else {
                edited.push(e.rel.clone());
                Action::Keep
            }
        } else if now.is_none() {
            Action::Keep
        } else if at_after {
            Action::Remove(e.after.clone())
        } else {
            edited.push(e.rel.clone());
            Action::Keep
        };
        actions.push(action);
    }
    let remove_tmps = || {
        // A stopped apply can leave new files beside their targets; they carry our suffix.
        for e in &entries {
            let _ = fs::remove_file(root.join(format!("{}{TMP_SUFFIX}", e.rel)));
        }
    };
    if status == "applying" && !placed_any {
        // The upgrade stopped before placing anything: every file is the original or someone's
        // later edit, and neither is the upgrade's to touch.
        remove_tmps();
        record["status"] = json!("abandoned");
        record["closed_by"] = json!(actor);
        record["closed_unix_s"] = json!(unix_seconds());
        write_record(&dir, &record)?;
        return Ok(RestoreReceipt {
            record: id,
            status: "abandoned",
            restored: Vec::new(),
            removed: Vec::new(),
            unchanged: entries.iter().map(|e| e.rel.clone()).collect(),
        });
    }
    if !edited.is_empty() {
        return Err(UpgradeError::new(
            "upgrade.changed_since_upgrade",
            format!(
                "These files were edited after upgrade {id}: {}. Nothing was restored.",
                edited.join(", ")
            ),
            format!(
                "Keep copies of your edits, then restore the originals by hand from {UPGRADE_DIR}/{id}/before."
            ),
        ));
    }
    let mut receipt = RestoreReceipt {
        record: id,
        status: "restored",
        restored: Vec::new(),
        removed: Vec::new(),
        unchanged: Vec::new(),
    };
    for (e, action) in entries.iter().zip(actions) {
        let target = root.join(&e.rel);
        // Each file is checked again just before it changes: never replace a later save.
        let still = |after: &str| -> Result<(), UpgradeError> {
            let now = read_optional(root, &e.rel)?;
            if now.as_deref().map(sha256_hex).as_deref() == Some(after) {
                Ok(())
            } else {
                Err(UpgradeError::new(
                    "upgrade.changed_since_upgrade",
                    format!("{} changed while the restore was running.", e.rel),
                    format!(
                        "Restore upgrade {id} again; files already put back are kept as originals."
                    ),
                )
                .at(&e.rel))
            }
        };
        match action {
            Action::PutBack(bytes, after) => {
                let tmp = root.join(format!("{}{TMP_SUFFIX}", e.rel));
                let _ = fs::remove_file(&tmp);
                write_new(&tmp, &bytes)
                    .map_err(|err| UpgradeError::io("upgrade.restore_failed", &e.rel, &err))?;
                if let Err(err) = still(&after) {
                    let _ = fs::remove_file(&tmp);
                    return Err(err);
                }
                fs::rename(&tmp, &target)
                    .map_err(|err| UpgradeError::io("upgrade.restore_failed", &e.rel, &err))?;
                receipt.restored.push(e.rel.clone());
            }
            Action::Remove(after) => {
                still(&after)?;
                fs::remove_file(&target)
                    .map_err(|err| UpgradeError::io("upgrade.restore_failed", &e.rel, &err))?;
                receipt.removed.push(e.rel.clone());
            }
            Action::Keep => receipt.unchanged.push(e.rel.clone()),
        }
    }
    remove_tmps();
    record["status"] = json!("restored");
    record["restored_by"] = json!(actor);
    record["restored_unix_s"] = json!(unix_seconds());
    write_record(&dir, &record)?;
    Ok(receipt)
}
