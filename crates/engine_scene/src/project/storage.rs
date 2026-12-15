use super::{FIRST_SCENE, MANIFEST};
use std::{fs, io, io::Write, path::Path};

/// The project's single-writer lock file, held by every host that may write the project's files
/// (a writable MCP session, Studio while it upgrades), so two never write at once.
pub const WRITER_LOCK: &str = ".patina-mcp.lock";

/// A held project lock ([`WRITER_LOCK`] or [`UNSAVED_LOCK`]), released when dropped.
///
/// It unlocks explicitly rather than only closing the file: a process spawned meanwhile by
/// another thread briefly shares the open file until it starts its program, and closing this
/// copy alone would leave the lock held until then.
#[derive(Debug)]
pub struct LockGuard(fs::File);

impl Drop for LockGuard {
    fn drop(&mut self) {
        // Closing the file releases it anyway; unlocking first makes that immediate.
        let _ = self.0.unlock();
    }
}

/// Takes the project's single-writer lock ([`WRITER_LOCK`]) without waiting; it is held until
/// the returned guard is dropped.
///
/// # Errors
/// The lock path is not a regular file, cannot be opened, or another host holds the lock.
pub fn take_writer_lock(root: &Path) -> Result<LockGuard, String> {
    if fs::symlink_metadata(root.join(WRITER_LOCK)).is_ok_and(|m| !m.file_type().is_file()) {
        return Err("project lock must be a regular file".into());
    }
    let lock = open_lock(root, WRITER_LOCK)?;
    lock.try_lock()
        .map_err(|e| format!("could not acquire project writer lock: {e}"))?;
    Ok(LockGuard(lock))
}

/// The lock file Studio holds, shared, while it has unsaved work in the project. A project
/// upgrade takes it exclusively for its run, so it never rewrites files under edits Studio has
/// not saved; the operating system releases it if Studio stops.
pub const UNSAVED_LOCK: &str = ".patina-studio.lock";

fn open_lock(root: &Path, name: &str) -> Result<fs::File, String> {
    let lock_path = root.join(name);
    if fs::symlink_metadata(&lock_path).is_ok_and(|m| !m.file_type().is_file()) {
        return Err(format!("{name} must be a regular file"));
    }
    fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(lock_path)
        .map_err(|e| e.to_string())
}

/// Says this host has unsaved work in the project ([`UNSAVED_LOCK`], shared, so several Studio
/// windows can), until the returned guard is dropped.
///
/// # Errors
/// The lock cannot be opened, or an upgrade holds it now.
pub fn hold_unsaved_lock(root: &Path) -> Result<LockGuard, String> {
    let lock = open_lock(root, UNSAVED_LOCK)?;
    lock.try_lock_shared().map_err(|e| e.to_string())?;
    Ok(LockGuard(lock))
}

/// Keeps every host from holding unsaved work in the project ([`UNSAVED_LOCK`], exclusive),
/// for an upgrade, until the returned guard is dropped.
///
/// # Errors
/// `Ok(Err(..))` is a refusal: another host has unsaved work now. `Err` is the lock that could
/// not be opened or taken for another reason.
pub fn exclude_unsaved_work(root: &Path) -> Result<Result<LockGuard, String>, String> {
    let lock = open_lock(root, UNSAVED_LOCK)?;
    match lock.try_lock() {
        Ok(()) => Ok(Ok(LockGuard(lock))),
        Err(fs::TryLockError::WouldBlock) => Ok(Err(
            "Patina Studio has unsaved work in this project".to_owned(),
        )),
        Err(fs::TryLockError::Error(e)) => Err(e.to_string()),
    }
}

/// Check a destination without creating files. Its parent must already exist.
pub fn check_destination(root: &Path) -> io::Result<()> {
    if root.file_name().is_none()
        || root
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(io::Error::other("Choose a named project directory."));
    }
    match fs::symlink_metadata(root) {
        Ok(meta) if meta.file_type().is_dir() && fs::read_dir(root)?.next().is_none() => Ok(()),
        Ok(_) => Err(io::Error::other("Choose a new or empty project directory.")),
        Err(e)
            if e.kind() == io::ErrorKind::NotFound
                && root
                    .parent()
                    .is_some_and(|p| p.as_os_str().is_empty() || p.is_dir()) =>
        {
            Ok(())
        }
        Err(e) => Err(e),
    }
}

fn write_new(path: &Path, data: &str, created: &mut bool) -> io::Result<()> {
    let mut f = fs::File::create_new(path)?;
    *created = true;
    f.write_all(data.as_bytes())?;
    f.sync_all()
}

pub(super) fn publish(root: &Path, manifest: &str, scene: &str) -> io::Result<()> {
    check_destination(root)?;
    let created_root = match fs::create_dir(root) {
        Ok(()) => true,
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            check_destination(root)?;
            false
        }
        Err(e) => return Err(e),
    };
    let scenes = root.join("scenes");
    // Exclusive ownership of this directory serializes two creators racing for an empty root.
    if let Err(e) = fs::create_dir(&scenes) {
        if created_root {
            let _ = fs::remove_dir(root);
        }
        return Err(e);
    }
    let published_scene = root.join(FIRST_SCENE);
    let manifest_tmp = scenes.join(".patina-new-manifest");
    let mut created_scene = false;
    let mut created_temp = false;
    let result = (|| {
        write_new(&published_scene, scene, &mut created_scene)?;
        write_new(&manifest_tmp, manifest, &mut created_temp)?;
        fs::hard_link(&manifest_tmp, root.join(MANIFEST))
    })();
    if created_temp {
        let _ = fs::remove_file(&manifest_tmp);
    }
    if result.is_err() {
        if created_scene {
            let _ = fs::remove_file(&published_scene);
        }
        let _ = fs::remove_dir(&scenes);
        if created_root {
            let _ = fs::remove_dir(root);
        }
    }
    result
}
