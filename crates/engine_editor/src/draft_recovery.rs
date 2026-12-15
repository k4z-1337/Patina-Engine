//! Recovery fixtures and regression tests for the native editor.
use engine_scene::document::{autosave_path_for as path_for, read_draft_recovery as read};
use std::path::Path;

/// Keeps swapping a recovery copy between a regular file and a symlink to an over-limit
/// copy until dropped, so a check and the read after it can see different files. Unix only:
/// it makes a link, which elsewhere needs a privilege a test cannot count on.
#[cfg(unix)]
pub(crate) struct Swapper {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// Starts swapping `copy` between a regular file holding `checked` and a symlink to `big`.
#[cfg(unix)]
pub(crate) fn swap_after_check(copy: &Path, checked: &str, big: &Path) -> Swapper {
    use std::sync::atomic::{AtomicBool, Ordering};
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let (flag, copy, big, checked) = (
        stop.clone(),
        copy.to_path_buf(),
        big.to_path_buf(),
        checked.to_owned(),
    );
    let (small, link) = (copy.with_extension("small"), copy.with_extension("link"));
    let thread = std::thread::spawn(move || {
        while !flag.load(Ordering::Relaxed) {
            std::fs::write(&small, &checked).unwrap();
            std::fs::rename(&small, &copy).unwrap();
            let _ = std::fs::remove_file(&link);
            std::os::unix::fs::symlink(&big, &link).unwrap();
            std::fs::rename(&link, &copy).unwrap();
        }
    });
    Swapper {
        stop,
        thread: Some(thread),
    }
}

#[cfg(unix)]
impl Drop for Swapper {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            t.join().unwrap();
        }
    }
}

/// Writes `text` padded with spaces to one byte over the recovery limit, at `path`: a copy that
/// would recover if it were read.
pub(crate) fn over_limit_copy(path: &Path, text: &str) {
    let len = usize::try_from(engine_scene::document::MAX_DRAFT_RECOVERY_BYTES).unwrap() + 1;
    let mut padded = text.to_owned();
    padded.extend(std::iter::repeat_n(' ', len - text.len()));
    std::fs::write(path, padded).unwrap();
}

mod tests {
    use super::*;
    use std::time::{Duration, SystemTime};

    #[test]
    fn a_recovery_file_older_than_its_reference_is_stale() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.prefab.json");
        std::fs::write(&file, "{}").unwrap();
        std::fs::write(path_for(&file), b"draft").unwrap();
        assert_eq!(read(&file, &file).as_deref(), Some("draft"));
        std::fs::File::options()
            .write(true)
            .open(&file)
            .unwrap()
            .set_modified(SystemTime::now() + Duration::from_secs(60))
            .unwrap();
        assert_eq!(read(&file, &file), None);
        // With the reference gone, the draft is all that is left.
        std::fs::remove_file(&file).unwrap();
        assert_eq!(read(&file, &file).as_deref(), Some("draft"));
        std::fs::remove_file(path_for(&file)).unwrap();
        assert_eq!(read(&file, &file), None);
    }

    /// A loop draft never recovers a copy swapped in after its check: only the checked one.
    /// Unix only, as the swap makes a link.
    #[cfg(unix)]
    #[test]
    fn a_loop_draft_never_recovers_a_copy_swapped_in_after_its_check() {
        let dir = tempfile::tempdir().unwrap();
        let sound = "sounds/bell.wav";
        std::fs::create_dir_all(dir.path().join("sounds")).unwrap();
        let sidecar = dir.path().join(sound).with_added_extension("meta.json");
        let big = dir.path().join("big.json");
        over_limit_copy(&big, r#"{"loop_start_samples":2,"loop_end_samples":3}"#);
        let checked = r#"{"loop_start_samples":1,"loop_end_samples":2}"#;
        let swap = swap_after_check(&path_for(&sidecar), checked, &big);
        let mut offered = 0u32;
        // At least 5_000 tries, and on until the checked copy is read once, so the check above
        // has run however the threads are scheduled (bounded at a minute).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let mut tries = 0u32;
        while tries < 5_000 || (offered == 0 && std::time::Instant::now() < deadline) {
            tries = tries.saturating_add(1);
            let mut draft = engine_sprite::project::sound_loop::LoopDraft::new(
                [0, 4],
                4,
                None,
                dir.path(),
                sound,
            );
            if draft.recover() {
                assert_eq!(draft.range(), [1, 2], "only the checked copy is recovered");
                offered += 1;
            }
        }
        drop(swap);
        assert!(offered > 0);
    }
}
