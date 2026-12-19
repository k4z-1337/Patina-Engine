use super::{FIRST_SCENE, MANIFEST};
use engine_upgrade::fs::CreateFailure;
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
        .map_err(|e| format!("could not acquire project writer lock: {}", lock_reason(e)))?;
    Ok(LockGuard(lock))
}

fn lock_reason(failure: fs::TryLockError) -> String {
    // TryLockError's Display drops the underlying OS cause for I/O failures.
    match failure {
        fs::TryLockError::WouldBlock => failure.to_string(),
        fs::TryLockError::Error(cause) => cause.to_string(),
    }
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
    lock.try_lock_shared().map_err(lock_reason)?;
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

fn write_new(path: &Path, data: &[u8], created: &mut bool) -> io::Result<()> {
    let mut f = fs::File::create_new(path)?;
    *created = true;
    f.write_all(data)?;
    f.sync_all()
}

pub(super) fn publish(root: &Path, manifest: &str, scene: &str) -> Result<(), CreateFailure> {
    publish_with(root, &[(FIRST_SCENE, scene.as_bytes())], |path| {
        engine_upgrade::fs::publish_new_file(path, manifest.as_bytes())
    })
}

/// Publishes `files` (`/`-separated paths inside the project) and then `manifest`, in a new or
/// empty `root`, never over an existing file: a template's copy.
pub(super) fn publish_files(
    root: &Path,
    files: &[(&str, &[u8])],
    manifest: &[u8],
) -> Result<(), CreateFailure> {
    publish_with(root, files, |path| {
        engine_upgrade::fs::publish_new_file(path, manifest)
    })
}

/// What a failed publication created, removed newest first.
#[derive(Default)]
struct Created {
    root: bool,
    dirs: Vec<std::path::PathBuf>,
    files: Vec<std::path::PathBuf>,
}

impl Created {
    /// Makes each missing folder on `rel`'s way inside `root`, one level at a time, so a folder
    /// another creator made first is refused (exclusive ownership serializes two creators
    /// racing for an empty root).
    fn folders(&mut self, root: &Path, rel: &str) -> io::Result<()> {
        let mut dir = root.to_path_buf();
        let parts: Vec<_> = rel.split('/').collect();
        for (n, part) in parts[..parts.len().saturating_sub(1)].iter().enumerate() {
            dir.push(part);
            if self.dirs.contains(&dir) {
                continue;
            }
            fs::create_dir(&dir).map_err(|e| named(&parts[..=n].join("/"), e))?;
            self.dirs.push(dir.clone());
        }
        Ok(())
    }
}

/// `e`, naming the project path it happened at, so a failure says which file or folder.
fn named(rel: &str, e: io::Error) -> io::Error {
    let hint = if e.kind() == io::ErrorKind::AlreadyExists {
        " Another program created it first; nothing of this project was kept. Retry in a new folder."
    } else {
        ""
    };
    io::Error::new(e.kind(), format!("Could not create {rel} ({e}).{hint}"))
}

fn publish_with(
    root: &Path,
    files: &[(&str, &[u8])],
    publish_manifest: impl FnOnce(&Path) -> Result<(), CreateFailure>,
) -> Result<(), CreateFailure> {
    check_destination(root)?;
    let mut created = Created {
        root: match fs::create_dir(root) {
            Ok(()) => true,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                check_destination(root)?;
                false
            }
            Err(e) => return Err(e.into()),
        },
        ..Created::default()
    };
    let names = files.iter().map(|(p, _)| *p).collect::<Vec<_>>().join(", ");
    let mut written = || -> io::Result<()> {
        for (rel, data) in files {
            created.folders(root, rel)?;
            let path = root.join(rel);
            let mut made = false;
            let result = write_new(&path, data, &mut made);
            if made {
                created.files.push(path);
            }
            result.map_err(|e| named(rel, e))?;
        }
        Ok(())
    };
    let error = match written() {
        Err(e) => e,
        Ok(()) => {
            // Publish the manifest last. If it may already refer to our files,
            // keep them all for recovery even when publication reported an error.
            match publish_manifest(&root.join(MANIFEST)) {
                Ok(()) => return Ok(()),
                Err(mut e) if e.incomplete => {
                    e.error = io::Error::new(
                        e.error.kind(),
                        format!(
                            "Could not finish saving {MANIFEST} ({}). Kept {names}. \
                             Back up this folder and check the manifest for incomplete or \
                             existing data. Retry in a new folder.",
                            e.error
                        ),
                    );
                    return Err(e);
                }
                Err(e) => e.error,
            }
        }
    };
    // Remove everything this publication made, newest first, and name whatever stays.
    let mut kept = Vec::new();
    for path in created.files.iter().rev() {
        if let Err(cleanup) = fs::remove_file(path)
            && cleanup.kind() != io::ErrorKind::NotFound
        {
            let rel = path.strip_prefix(root).unwrap_or(path).display();
            kept.push(format!("{rel} ({cleanup})"));
        }
    }
    if !kept.is_empty() {
        return Err(CreateFailure {
            error: io::Error::new(
                error.kind(),
                format!(
                    "{error}. Could not remove {}. \
                     Back up this folder and inspect it. Retry in a new folder.",
                    kept.join(", ")
                ),
            ),
            incomplete: true,
        });
    }
    for dir in created.dirs.iter().rev() {
        let _ = fs::remove_dir(dir);
    }
    if created.root {
        let _ = fs::remove_dir(root);
    }
    Err(error.into())
}

#[test]
fn opening_a_writer_preserves_the_actual_lock_failure() {
    let cause = io::Error::other("No locks available");
    assert_eq!(
        lock_reason(fs::TryLockError::Error(cause)),
        "No locks available"
    );
}

#[test]
fn failed_manifest_publication_distinguishes_rollback_from_retained_files() {
    for incomplete in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("new");
        let scene = root.join(FIRST_SCENE);
        let failure = publish_with(&root, &[(FIRST_SCENE, b"scene")], |dest| {
            assert_eq!(fs::read(&scene).unwrap(), b"scene");
            if incomplete {
                fs::write(dest, b"partial")?;
            }
            Err(CreateFailure {
                error: io::Error::new(io::ErrorKind::StorageFull, "volume full"),
                incomplete,
            })
        })
        .unwrap_err();
        assert_eq!(failure.incomplete, incomplete);
        assert_eq!(failure.error.kind(), io::ErrorKind::StorageFull);
        if incomplete {
            assert!(failure.error.to_string().contains("Back up"));
            assert_eq!(fs::read(scene).unwrap(), b"scene");
            assert_eq!(fs::read(root.join(MANIFEST)).unwrap(), b"partial");
        } else {
            assert_eq!(failure.error.to_string(), "volume full");
            assert!(!root.exists());
        }
    }
}

#[test]
fn failed_scene_cleanup_reports_incomplete_creation() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let scene = root.join(FIRST_SCENE);
    let failure = publish_with(root, &[(FIRST_SCENE, b"scene")], |_| {
        fs::rename(&scene, root.join("kept"))?;
        fs::create_dir(&scene)?;
        Err(io::Error::other("manifest failed").into())
    })
    .unwrap_err();
    assert!(failure.incomplete);
    assert!(failure.error.to_string().contains("manifest failed"));
    assert!(failure.error.to_string().contains(FIRST_SCENE));
    assert!(scene.is_dir());
    assert_eq!(fs::read(root.join("kept")).unwrap(), b"scene");
}

#[test]
fn a_failed_template_copy_removes_every_file_and_folder_it_made() {
    let dir = tempfile::tempdir().unwrap();
    for existing in [false, true] {
        let root = dir.path().join(format!("copy-{existing}"));
        if existing {
            fs::create_dir(&root).unwrap();
        }
        let files: &[(&str, &[u8])] = &[
            ("behaviors/guide.pscript", b"guide"),
            ("scenes/deep/a.scene.json", b"a"),
            ("scenes/b.scene.json", b"b"),
        ];
        let failure = publish_with(&root, files, |_| {
            for (rel, data) in files {
                assert_eq!(fs::read(root.join(rel)).unwrap(), *data);
            }
            Err(io::Error::other("manifest failed").into())
        })
        .unwrap_err();
        assert!(!failure.incomplete);
        assert_eq!(root.exists(), existing, "a folder the person chose stays");
        if existing {
            assert!(fs::read_dir(&root).unwrap().next().is_none(), "left empty");
        }
    }
}

#[test]
fn a_template_copy_never_writes_into_a_folder_that_holds_anything() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("taken");
    fs::create_dir_all(root.join("scenes")).unwrap();
    fs::write(root.join("scenes/b.scene.json"), b"theirs").unwrap();
    let files: &[(&str, &[u8])] = &[("scenes/a.scene.json", b"a"), ("scenes/b.scene.json", b"b")];
    let failure = publish_with(&root, files, |_| unreachable!()).unwrap_err();
    assert!(!failure.incomplete);
    assert_eq!(
        fs::read(root.join("scenes/b.scene.json")).unwrap(),
        b"theirs"
    );
    assert!(!root.join("scenes/a.scene.json").exists());
}
