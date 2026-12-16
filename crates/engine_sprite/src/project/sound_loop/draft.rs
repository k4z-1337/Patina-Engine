//! Small per-tab loop edits. Decoded PCM lives only in the visible preview.
use engine_core::digest::sha256_bytes;
use engine_scene::document::{
    MAX_DRAFT_RECOVERY_BYTES, autosave_path_for, read_draft_recovery, write_replacement,
};
use std::borrow::Cow;
use std::collections::{BTreeMap, VecDeque};
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};

/// Open loop tabs and the last discarded range for each recently closed sound.
/// Reopening reads the track anew. Neither audio nor metadata stays in this history.
#[derive(Clone, Default)]
pub struct LoopDrafts {
    open: BTreeMap<String, LoopDraft>,
    discarded: VecDeque<Discarded>,
    /// The sounds of the latest committed discards, numbered from one, oldest first.
    closed: VecDeque<(u64, String)>,
    closed_count: u64,
}

/// How many discarded ranges wait for Undo, and how many discards a host can still list.
const DISCARD_HISTORY: usize = 128;

#[derive(Clone)]
struct Discarded {
    sound: String,
    range: [u64; 2],
    frames: u64,
    baseline: String,
}

impl std::ops::Deref for LoopDrafts {
    type Target = BTreeMap<String, LoopDraft>;
    fn deref(&self) -> &Self::Target {
        &self.open
    }
}

impl std::ops::DerefMut for LoopDrafts {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.open
    }
}

/// Shared Studio refusal and MCP diagnostic for a hosted loop draft.
#[derive(Debug)]
pub struct LoopDraftError {
    pub code: &'static str,
    pub path: String,
    pub message: &'static str,
    pub expected: String,
    pub actual: String,
    pub hint: &'static str,
}

impl std::fmt::Display for LoopDraftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (`{}`). {}", self.message, self.path, self.hint)
    }
}

impl std::error::Error for LoopDraftError {}

/// Original name for discard callers.
pub type DiscardError = LoopDraftError;

impl LoopDraftError {
    fn unavailable(path: &str, message: &'static str, actual: impl ToString) -> Self {
        Self {
            code: "sound_loop_recovery_unavailable",
            path: path.to_owned(),
            message,
            expected:
                "a readable, removable regular file or an absent file in an accessible directory"
                    .into(),
            actual: actual.to_string(),
            hint: "Check the recovery path and directory permissions. Preserve any other file before retrying.",
        }
    }
}

/// Move the public entry to a unique sibling before the final ownership check.
/// A later writer can publish at the original path without losing its file.
fn remove_claimed_recovery(
    root: &std::path::Path,
    relative: &str,
    verify: impl FnOnce(&str) -> Result<(), DiscardError>,
) -> Result<(), DiscardError> {
    use std::fs;
    let original = root.join(relative);
    let unavailable = |e| DiscardError::unavailable(relative, "Cannot claim the recovery file", e);
    let mut claim = tempfile::Builder::new()
        .prefix(".patina-loop-")
        .tempfile_in(original.parent().unwrap_or(root))
        .map_err(unavailable)?
        .into_temp_path();
    let claimed = claim
        .strip_prefix(root)
        .map_err(|e| DiscardError::unavailable(relative, "Cannot resolve the recovery file", e))?
        .to_string_lossy()
        .replace('\\', "/");
    fs::rename(&original, &claim).map_err(unavailable)?;
    // From here on the sibling may contain somebody else's work. Neither
    // unwinding nor a failed restore may remove it through TempPath::drop.
    claim.disable_cleanup(true);
    let removed = verify(&claimed).and_then(|()| {
        fs::remove_file(&claim)
            .map_err(|e| DiscardError::unavailable(relative, "Cannot remove the recovery file", e))
    });
    if let Err(mut error) = removed {
        if claim.persist_noclobber(&original).is_err() {
            // If another writer won the name, keep both copies. The reported
            // path must still identify the bytes we checked.
            error.path = claimed;
            error.hint = "Could not restore the recovery copy at its original path. Preserve the reported file and check the original path before retrying.";
        }
        return Err(error);
    }
    Ok(())
}

impl LoopDrafts {
    pub fn clear(&mut self) {
        self.open.clear();
        self.discarded.clear();
        self.closed.clear();
    }

    /// How many drafts a committed discard has closed. Pass it to [`Self::discarded_since`].
    pub fn discard_count(&self) -> u64 {
        self.closed_count
    }

    /// The sounds whose drafts a committed discard closed after `count`, oldest first. Only
    /// the latest 128 are kept, more than one Studio pump can answer.
    pub fn discarded_since(&self, count: u64) -> impl Iterator<Item = &str> {
        self.closed
            .iter()
            .filter(move |(n, _)| *n > count)
            .map(|(_, sound)| sound.as_str())
    }

    /// A pending Undo belongs to the moved track, never a replacement at its old path.
    pub fn relocate_discard(&mut self, old: &str, new: &str) {
        self.forget_discard(new);
        if let Some(step) = self.discarded.iter_mut().find(|step| step.sound == old) {
            new.clone_into(&mut step.sound);
        }
    }

    pub fn forget_discard(&mut self, sound: &str) {
        self.discarded.retain(|step| step.sound != sound);
    }

    /// Both the tab and the agent open drafts here. Offer Undo after a discard
    /// only on the same baseline and never over a newly recovered draft.
    pub fn open(
        &mut self,
        sound: &str,
        make: impl FnOnce() -> LoopDraft,
    ) -> (&mut LoopDraft, bool) {
        let mut recovered = false;
        let held = self.open.entry(sound.to_owned()).or_insert_with(|| {
            let mut draft = make();
            recovered = draft.recover();
            if let Some(i) = self.discarded.iter().position(|d| d.sound == draft.sound)
                && let Some(old) = self.discarded.remove(i)
                && !recovered
                && old.frames == draft.frames
                && old.baseline == super::revision(draft.original())
            {
                draft.undo.push_back(old.range);
            }
            draft
        });
        (held, recovered)
    }

    /// Return whether discard would close the draft, even for a preview.
    /// A clean draft with no owned recovery keeps its revision and history.
    pub fn discard(&mut self, sound: &str, dry_run: bool) -> Result<bool, DiscardError> {
        let draft = self.open.get_mut(sound).ok_or_else(|| DiscardError {
            code: "sound_loop_not_open",
            path: sound.to_owned(),
            message: "Loop draft is not open",
            expected: "open".into(),
            actual: "closed".into(),
            hint: "Open the sound or use sound_loop read first.",
        })?;
        let changed = draft.dirty() || draft.recovery_written.is_some();
        draft.clear_recovery(dry_run)?;
        if changed && !dry_run {
            if draft.dirty() {
                if self.discarded.len() == DISCARD_HISTORY {
                    self.discarded.pop_front();
                }
                self.discarded.push_back(Discarded {
                    sound: sound.to_owned(),
                    range: draft.range,
                    frames: draft.frames,
                    baseline: super::revision(draft.original()),
                });
            }
            draft.discard();
            self.open.remove(sound);
            if self.closed.len() == DISCARD_HISTORY {
                self.closed.pop_front();
            }
            self.closed_count = self.closed_count.saturating_add(1);
            self.closed.push_back((self.closed_count, sound.to_owned()));
        }
        Ok(changed)
    }
}

/// Unsaved loop tabs in stable project path order.
pub fn unsaved(
    drafts: &LoopDrafts,
) -> impl Iterator<Item = engine_scene::drafts::UnsavedDraft> + '_ {
    drafts.iter().filter(|(_, d)| d.dirty()).map(|(path, d)| {
        engine_scene::drafts::UnsavedDraft::SoundLoop {
            path: path.clone(),
            range: d.range,
            revision: d.revision,
        }
    })
}

/// As for prefab drafts, a closed and reopened tab must never accept an old revision.
fn next_revision() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .unwrap_or(u64::MAX)
}

/// The loop points, history, saved baseline and recovery ownership for a single track.
#[derive(Clone)]
pub struct LoopDraft {
    revision: u64,
    range: [u64; 2],
    saved: [u64; 2],
    undo: std::collections::VecDeque<[u64; 2]>,
    redo: Vec<[u64; 2]>,
    editing: Option<usize>,
    frames: u64,
    original: Option<String>,
    sidecar: std::path::PathBuf,
    /// The project and the track's path in it, from which the metadata is read as export reads it.
    root: std::path::PathBuf,
    sound: String,
    /// Only retire the exact recovery copy this draft wrote or took over.
    recovery_written: Option<[u8; 32]>,
}

/// Unsaved loop points in a crash-recovery file, in sample frames.
#[derive(serde::Serialize, serde::Deserialize)]
struct LoopRecovery {
    loop_start_samples: u64,
    loop_end_samples: u64,
}

impl LoopDraft {
    /// A preview owns no recovery file, even when undo reaches the saved range.
    pub fn preview(&self) -> Self {
        Self {
            recovery_written: None,
            ..self.clone()
        }
    }
    fn changed(&mut self) {
        self.revision = next_revision();
        if !self.dirty() {
            self.forget_recovery();
        }
    }
    pub fn revision(&self) -> u64 {
        self.revision
    }
    pub fn range(&self) -> [u64; 2] {
        self.range
    }
    pub fn original(&self) -> Option<&str> {
        self.original.as_deref()
    }
    pub fn saved_range(&self) -> [u64; 2] {
        self.saved
    }

    /// Hold the track's baseline without retaining decoded audio.
    pub fn from_track(track: &super::Track, root: &std::path::Path, sound: &str) -> Self {
        Self::new(
            track.range(),
            track.sound.frames(),
            track.metadata.clone(),
            root,
            sound,
        )
    }

    pub fn new(
        range: [u64; 2],
        frames: u64,
        original: Option<String>,
        root: &std::path::Path,
        sound: &str,
    ) -> Self {
        Self {
            revision: next_revision(),
            range,
            saved: range,
            undo: Default::default(),
            redo: Vec::new(),
            editing: None,
            frames,
            original,
            sidecar: root.join(sound).with_added_extension("meta.json"),
            root: root.to_path_buf(),
            sound: sound.to_owned(),
            recovery_written: None,
        }
    }

    /// Adopt the saved loop after the host confirms the sound has no open tab.
    /// This never opens, claims or removes a recovery copy.
    /// As with prefab reload, Undo edits the range against the *new* disk baseline.
    /// A preview returns the projected draft at the caller's current revision.
    pub fn reload(&mut self, dry_run: bool) -> Result<(Cow<'_, Self>, bool), LoopDraftError> {
        if self.dirty() {
            return Err(LoopDraftError {
                code: "sound_loop_dirty",
                path: self.sound.clone(),
                message: "The loop has unsaved edits",
                expected: "saved loop points".into(),
                actual: "unsaved loop points".into(),
                hint: "Review with sound_loop read. Save to keep edits or explicitly discard them before reopening.",
            });
        }
        if self.recovered() {
            return Err(LoopDraftError {
                code: "sound_loop_recovery_owned",
                path: self.recovery_path().to_string_lossy().into_owned(),
                message: "The loop draft owns a recovery copy",
                expected: "no owned recovery copy".into(),
                actual: "owned recovery copy".into(),
                hint: "Review the copy. Use sound_loop discard to check and remove it, then read again.",
            });
        }
        let track = super::read(&self.root, &self.sound).map_err(|reason| LoopDraftError {
            code: "sound_loop_refused",
            path: self.sound.clone(),
            message: "Cannot reload the saved loop",
            expected: "a readable track and valid loop metadata".into(),
            actual: reason,
            hint: "Check the track and its .meta.json file, then retry reload. The draft is unchanged.",
        })?;
        let range = track.range();
        let frames = track.sound.frames();
        // Seconds in an unchanged sidecar can resolve differently at a new sample rate.
        if self.range == range && self.frames == frames && self.original == track.metadata {
            return Ok((Cow::Borrowed(self), false));
        }
        // Only a preview needs a copy. No fallible work remains.
        let mut preview = dry_run.then(|| self.clone());
        let next = preview.as_mut().unwrap_or(self);
        if !dry_run {
            next.revision = next_revision();
        }
        if frames != next.frames {
            // Older steps may exceed a replacement recording's bounds.
            next.undo.clear();
            next.redo.clear();
        }
        if next.range != range {
            if super::check(next.range, frames).is_ok() {
                next.push_undo();
            }
            next.redo.clear();
        }
        next.editing = None;
        next.range = range;
        next.saved = range;
        next.frames = frames;
        next.original = track.metadata;
        Ok((preview.map_or(Cow::Borrowed(self), Cow::Owned), true))
    }

    /// Write the unsaved loop points as a crash-recovery file next to the audio metadata.
    pub fn write_recovery(&mut self) -> Result<(), String> {
        let body = LoopRecovery {
            loop_start_samples: self.range[0],
            loop_end_samples: self.range[1],
        };
        let text = serde_json::to_string(&body).map_err(|e| e.to_string())?;
        write_replacement(&autosave_path_for(&self.sidecar), |f| {
            f.write_all(text.as_bytes())
        })
        .map_err(|e| e.to_string())?;
        self.recovery_written = Some(sha256_bytes(text.as_bytes()));
        Ok(())
    }
    /// Best-effort cleanup after a save or close. A later draft may own the path.
    pub fn forget_recovery(&mut self) {
        let _ = self.clear_recovery(false);
        self.recovery_written = None;
    }
    fn recovery_path(&self) -> std::path::PathBuf {
        // Keep project separators even on Windows with a verbatim root.
        let sidecar = std::path::Path::new(&self.sound).with_added_extension("meta.json");
        autosave_path_for(&sidecar)
    }
    fn clear_recovery(&mut self, dry_run: bool) -> Result<(), DiscardError> {
        use super::super::files::{ReadError, ReadKind, read_checked, read_optional_checked};
        let Some(owned) = self.recovery_written else {
            return Ok(());
        };
        let path = self.recovery_path();
        let relative = path.to_string_lossy();
        let limit = usize::try_from(MAX_DRAFT_RECOVERY_BYTES).map_err(|_| {
            DiscardError::unavailable(
                &relative,
                "Cannot address the recovery read limit",
                MAX_DRAFT_RECOVERY_BYTES,
            )
        })?;
        let root = self.root.canonicalize().map_err(|e| {
            DiscardError::unavailable(&relative, "Cannot resolve the project directory", e)
        })?;
        let read_error = |e: ReadError| {
            let (message, reason) = match e.kind {
                ReadKind::Missing => ("Recovery directory is missing", "missing_parent"),
                ReadKind::BadPath => ("Invalid recovery path or file type", "invalid_path"),
                ReadKind::Changed => (
                    "Recovery file changed during the read",
                    "changed_during_read",
                ),
                ReadKind::TooLarge => ("Recovery file exceeds the read limit", "too_large"),
                ReadKind::Unreadable => ("Cannot read the recovery file", e.message.as_str()),
            };
            DiscardError::unavailable(&relative, message, reason)
        };
        let verify = |bytes: &[u8]| {
            let actual = sha256_bytes(bytes);
            if actual != owned {
                let hex = |digest: [u8; 32]| -> String {
                    digest.iter().map(|byte| format!("{byte:02x}")).collect()
                };
                return Err(DiscardError {
                    code: "sound_loop_recovery_conflict",
                    path: relative.to_string(),
                    message: "Loop recovery copy changed on disk",
                    expected: hex(owned),
                    actual: hex(actual),
                    hint: "Preserve the replacement by moving it aside, then retry discard.",
                });
            }
            Ok(())
        };
        if let Some(bytes) = read_optional_checked(&root, &relative, limit).map_err(read_error)? {
            verify(&bytes)?;
            drop(bytes);
            if !dry_run {
                #[cfg(test)]
                if let Some(mut writer) = tests::AFTER_RECOVERY_CHECK.take() {
                    writer.write_recovery().unwrap();
                }
                remove_claimed_recovery(&root, &relative, |claimed| {
                    verify(&read_checked(&root, claimed, limit).map_err(read_error)?)
                })?;
            }
        }
        if !dry_run {
            self.recovery_written = None;
        }
        Ok(())
    }
    /// Take back loop points that were unsaved when Studio stopped, if a recovery file newer
    /// than the metadata holds a valid loop for this track. Returns whether it did.
    pub fn recover(&mut self) -> bool {
        let Some(text) = read_draft_recovery(&self.sidecar, &self.sidecar) else {
            return false;
        };
        let Ok(r) = serde_json::from_str::<LoopRecovery>(&text) else {
            return false;
        };
        let range = [r.loop_start_samples, r.loop_end_samples];
        if range == self.range || range[0] >= range[1] || range[1] > self.frames {
            return false;
        }
        self.change(range, None, false);
        self.recovery_written = Some(sha256_bytes(text.as_bytes()));
        true
    }
    /// On a newly opened draft, whether it took over a recovery copy.
    /// Later autosaves also set this flag until the copy is retired.
    pub fn recovered(&self) -> bool {
        self.recovery_written.is_some()
    }
    pub fn dirty(&self) -> bool {
        self.range != self.saved
    }
    pub fn discard(&mut self) {
        self.forget_recovery();
        self.revision = next_revision();
        self.range = self.saved;
        self.undo.clear();
        self.redo.clear();
        self.editing = None;
    }
    /// One endpoint during a drag. The tab may hold an incomplete range until save.
    pub fn edit(&mut self, index: usize, value: u64, dragging: bool) {
        let mut range = self.range;
        if let Some(endpoint) = range.get_mut(index) {
            *endpoint = value;
            self.change(range, Some(index), dragging);
        }
    }
    /// Set both endpoints as one validated edit, ending any in-progress drag.
    pub fn set(&mut self, range: [u64; 2]) -> Result<(), String> {
        super::check(range, self.frames)?;
        self.change(range, None, false);
        Ok(())
    }
    fn change(&mut self, range: [u64; 2], endpoint: Option<usize>, dragging: bool) {
        if self.range == range {
            return;
        }
        if endpoint.is_none() || self.editing != endpoint {
            self.push_undo();
        }
        self.redo.clear();
        self.range = range;
        self.editing = endpoint.filter(|_| dragging);
        self.changed();
    }
    fn push_undo(&mut self) {
        if self.undo.len() == 128 {
            self.undo.pop_front();
        }
        self.undo.push_back(self.range);
    }
    pub fn finish_drag(&mut self) {
        self.editing = None;
    }
    pub fn history(&self) -> (usize, usize) {
        (self.undo.len(), self.redo.len())
    }
    pub fn undo(&mut self) -> Option<String> {
        let prev = self.undo.pop_back()?;
        self.editing = None;
        self.redo.push(std::mem::replace(&mut self.range, prev));
        self.changed();
        Some("Edit loop points".into())
    }
    pub fn redo(&mut self) -> Option<String> {
        let next = self.redo.pop()?;
        self.editing = None;
        self.undo
            .push_back(std::mem::replace(&mut self.range, next));
        self.changed();
        Some("Edit loop points".into())
    }
    pub fn relocate(&mut self, root: &std::path::Path, sound: &str) {
        self.forget_recovery();
        self.sidecar = root.join(sound).with_added_extension("meta.json");
        self.root = root.to_path_buf();
        self.sound = sound.to_owned();
    }
    pub fn validate(&self) -> Result<(), String> {
        super::check(self.range, self.frames)
    }
    /// Check the live track as well as the original bounds. A replacement may be shorter.
    pub fn check_save(&self) -> Result<(), String> {
        self.validate()?;
        let track = super::read(&self.root, &self.sound)?;
        if track.metadata != self.original {
            return Err("Audio metadata changed on disk. Reopen the tab to reload it.".into());
        }
        super::check(self.range, track.sound.frames())
    }
    /// Saves the loop through the shared save MCP's `sound_loop` uses
    /// ([`super::save`]), then clears this draft's recovery file.
    pub fn save(&mut self) -> Result<(), String> {
        self.check_save()?;
        let json = super::save(
            &self.root,
            &self.sound,
            self.original.as_deref(),
            self.range,
        )?;
        self.revision = next_revision();
        self.original = Some(json);
        self.forget_recovery();
        self.saved = self.range;
        self.editing = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{LoopDraft, LoopDrafts};
    use std::path::Path;

    std::thread_local! {
        pub(super) static AFTER_RECOVERY_CHECK: std::cell::Cell<Option<LoopDraft>> = const { std::cell::Cell::new(None) };
    }

    #[test]
    fn discard_preserves_a_replacement_published_after_the_digest_check() {
        use engine_core::digest::sha256_hex;
        use std::fs;

        let dir = tempfile::tempdir().unwrap();
        let sound = "bell.wav";
        let make = || LoopDraft::new([0, 8], 8, None, dir.path(), sound);
        let mut drafts = LoopDrafts::default();
        let (draft, _) = drafts.open(sound, make);
        draft.set([1, 6]).unwrap();
        draft.write_recovery().unwrap();
        let revision = draft.revision();
        let relative = "bell.wav.meta.json.autosave.json";
        let copy = dir.path().join(relative);
        let owned = fs::read(&copy).unwrap();

        // Publish through the real atomic writer after preflight, without racing a timer.
        let mut writer = make();
        writer.set([2, 7]).unwrap();
        AFTER_RECOVERY_CHECK.set(Some(writer));
        assert!(drafts.discard(sound, true).unwrap());
        assert_eq!(fs::read(&copy).unwrap(), owned);
        let result = drafts.discard(sound, false);
        assert!(
            copy.exists(),
            "discard removed the other writer's recovery: {result:?}"
        );
        let error = result.unwrap_err();
        let replacement = fs::read(&copy).unwrap();
        assert_eq!(
            replacement,
            br#"{"loop_start_samples":2,"loop_end_samples":7}"#
        );
        assert_eq!(error.code, "sound_loop_recovery_conflict");
        assert_eq!(error.path, relative);
        assert_eq!(error.expected, sha256_hex(&owned));
        assert_eq!(error.actual, sha256_hex(&replacement));
        assert_eq!(drafts.discard_count(), 0);
        assert_eq!(drafts[sound].revision(), revision);
        assert_eq!(drafts[sound].range(), [1, 6]);
        assert_eq!(drafts[sound].history(), (1, 0));
        assert!(drafts[sound].recovered());

        fs::rename(&copy, dir.path().join("preserved")).unwrap();
        fs::write(&copy, owned).unwrap();
        assert!(drafts.discard(sound, false).unwrap());
        assert!(!copy.exists());
        let (reopened, _) = drafts.open(sound, make);
        reopened.undo().unwrap();
        assert_eq!(reopened.range(), [1, 6]);
    }

    #[test]
    fn neither_removal_nor_restoration_overwrites_a_later_publication() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let sounds = root.join("sounds");
        fs::create_dir(&sounds).unwrap();
        let relative = "sounds/bell.wav.meta.json.autosave.json";
        let copy = root.join(relative);
        for owned in [true, false] {
            fs::write(&copy, b"claimed").unwrap();
            let result = super::remove_claimed_recovery(&root, relative, |claimed| {
                assert_eq!(fs::read(root.join(claimed)).unwrap(), b"claimed");
                fs::write(&copy, b"later").unwrap();
                if owned {
                    Ok(())
                } else {
                    Err(super::DiscardError::unavailable(
                        relative,
                        "Cannot verify copy",
                        "changed",
                    ))
                }
            });
            assert_eq!(fs::read(&copy).unwrap(), b"later");
            if owned {
                result.unwrap();
                assert_eq!(fs::read_dir(&sounds).unwrap().count(), 1);
            } else {
                let error = result.unwrap_err();
                assert_eq!(error.code, "sound_loop_recovery_unavailable");
                assert!(error.path.starts_with("sounds/.patina-loop-"));
                assert_eq!(fs::read(root.join(&error.path)).unwrap(), b"claimed");
                assert!(error.to_string().contains(&error.path));
            }
        }
    }

    fn discard_range(drafts: &mut LoopDrafts, root: &Path, sound: &str) {
        let (draft, _) = drafts.open(sound, || LoopDraft::new([0, 8], 8, None, root, sound));
        draft.set([1, 6]).unwrap();
        drafts.discard(sound, false).unwrap();
    }

    #[test]
    fn reload_tracks_frame_bounds_and_keeps_only_playable_undo() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let sound = "bell.wav";
        let path = root.join(sound);
        let mut draft = LoopDraft::new([0, 8], 8, None, &root, sound);
        draft.set([1, 7]).unwrap();
        draft.undo().unwrap();
        let revision = draft.revision();

        std::fs::write(&path, engine_audio::encode_wav(&[0.; 4], 1, 8000)).unwrap();
        let (preview, changed) = draft.reload(true).unwrap();
        assert!(changed);
        assert_eq!(preview.range(), [0, 4]);
        assert_eq!(preview.history(), (0, 0));
        assert_eq!(draft.revision(), revision);
        assert_eq!(draft.history(), (0, 1));
        assert!(draft.reload(false).unwrap().1);
        assert_ne!(draft.revision(), revision);
        assert_eq!(draft.range(), [0, 4]);
        assert!(draft.undo().is_none() && draft.redo().is_none());
        assert!(draft.set([1, 5]).is_err());

        std::fs::write(&path, engine_audio::encode_wav(&[0.; 10], 1, 8000)).unwrap();
        assert!(draft.reload(false).unwrap().1);
        draft.undo().unwrap();
        assert_eq!(draft.range(), [0, 4]);
        draft.redo().unwrap();
        assert_eq!(draft.saved_range(), [0, 10]);
        draft.set([1, 9]).unwrap();
    }

    #[test]
    fn a_shorter_recording_drops_older_steps_that_no_longer_fit() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let sound = "bell.wav";
        let path = root.join(sound);
        std::fs::write(&path, engine_audio::encode_wav(&[0.; 8], 1, 8000)).unwrap();
        let mut draft = LoopDraft::new([0, 8], 8, None, &root, sound);
        draft.set([1, 7]).unwrap();
        draft.set([2, 6]).unwrap();
        draft.save().unwrap();
        assert_eq!(draft.history(), (2, 0));

        std::fs::remove_file(root.join("bell.wav.meta.json")).unwrap();
        std::fs::write(&path, engine_audio::encode_wav(&[0.; 4], 1, 8000)).unwrap();
        assert!(draft.reload(false).unwrap().1);
        assert_eq!(draft.range(), [0, 4]);
        assert_eq!(draft.history(), (0, 0));
        let undone = draft.undo().map(|_| draft.range());
        assert_eq!(undone, None, "Undo restored {undone:?} on a 4-frame track");
    }

    #[test]
    fn reloading_a_changed_range_clears_a_still_playable_redo() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let sound = "bell.wav";
        std::fs::write(
            root.join(sound),
            engine_audio::encode_wav(&[0.; 8], 1, 8000),
        )
        .unwrap();
        let mut draft = LoopDraft::new([0, 8], 8, None, &root, sound);
        draft.set([1, 6]).unwrap();
        draft.undo().unwrap();
        assert_eq!(draft.history(), (0, 1));

        // Only the sidecar changes. The old Redo would still fit the recording.
        std::fs::write(
            root.join("bell.wav.meta.json"),
            r#"{"loop_start_samples":2,"loop_end_samples":7}"#,
        )
        .unwrap();
        assert!(draft.reload(false).unwrap().1);
        assert_eq!(draft.range(), [2, 7]);
        let redone = draft.redo().map(|_| draft.range());
        assert_eq!(redone, None, "Redo restored {redone:?} after reload");
        assert_eq!(draft.history(), (1, 0));

        draft.undo().unwrap();
        assert_eq!(draft.range(), [0, 8]);
        draft.redo().unwrap();
        assert_eq!(draft.range(), [2, 7]);
        assert!(!draft.dirty());
    }

    #[test]
    fn metadata_only_reload_keeps_history_and_updates_the_next_save() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let sound = "bell.wav";
        std::fs::write(
            root.join(sound),
            engine_audio::encode_wav(&[0.; 8], 1, 8000),
        )
        .unwrap();
        let mut draft = LoopDraft::new([0, 8], 8, None, &root, sound);
        draft.set([1, 6]).unwrap();
        draft.undo().unwrap();
        let old = draft.revision();
        let side = root.join("bell.wav.meta.json");
        std::fs::write(&side, r#"{"extra":42}"#).unwrap();
        assert!(draft.reload(false).unwrap().1);
        assert_ne!(draft.revision(), old);
        let fresh = draft.revision();
        assert!(!draft.reload(false).unwrap().1);
        assert_eq!(draft.revision(), fresh);
        assert_eq!(draft.history(), (0, 1));
        draft.redo().unwrap();
        draft.save().unwrap();
        let saved: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&side).unwrap()).unwrap();
        assert_eq!(saved["extra"], 42);
        assert_eq!(saved["loop_start_samples"], 1);
        assert_eq!(saved["loop_end_samples"], 6);
    }

    #[test]
    fn clean_discard_keeps_undo_and_leaves_unowned_recovery_alone() {
        let dir = tempfile::tempdir().unwrap();
        let mut drafts = LoopDrafts::default();
        discard_range(&mut drafts, dir.path(), "bell.wav");
        let (draft, _) = drafts.open("bell.wav", || {
            LoopDraft::new([0, 8], 8, None, dir.path(), "bell.wav")
        });
        let revision = draft.revision();
        let copy = dir.path().join("bell.wav.meta.json.autosave.json");
        std::fs::write(&copy, b"someone else's copy").unwrap();
        for dry_run in [true, false] {
            assert!(!drafts.discard("bell.wav", dry_run).unwrap());
            let held = drafts.get("bell.wav").expect("clean draft stays open");
            assert_eq!(held.revision(), revision);
            assert_eq!(held.history(), (1, 0));
            assert_eq!(std::fs::read(&copy).unwrap(), b"someone else's copy");
        }
        let held = drafts.get_mut("bell.wav").unwrap();
        assert!(held.undo().is_some());
        assert_eq!(held.range(), [1, 6]);
    }

    #[test]
    fn clean_discard_still_checks_owned_recovery() {
        let dir = tempfile::tempdir().unwrap();
        let mut drafts = LoopDrafts::default();
        let (draft, _) = drafts.open("bell.wav", || {
            LoopDraft::new([0, 8], 8, None, dir.path(), "bell.wav")
        });
        // Studio autosaves only dirty drafts, but the shared API can write a clean range.
        draft.write_recovery().unwrap();
        assert!(!draft.dirty());
        let revision = draft.revision();
        let copy = dir.path().join("bell.wav.meta.json.autosave.json");
        let owned = std::fs::read(&copy).unwrap();
        std::fs::write(&copy, b"replacement").unwrap();
        for dry_run in [true, false] {
            let error = drafts.discard("bell.wav", dry_run).unwrap_err();
            assert_eq!(error.code, "sound_loop_recovery_conflict");
            assert_eq!(drafts["bell.wav"].revision(), revision);
            assert_eq!(std::fs::read(&copy).unwrap(), b"replacement");
        }
        std::fs::write(&copy, &owned).unwrap();
        assert!(drafts.discard("bell.wav", true).unwrap());
        assert_eq!(std::fs::read(&copy).unwrap(), owned);
        assert!(drafts.discard("bell.wav", false).unwrap());
        assert!(!copy.exists());
        assert!(!drafts.contains_key("bell.wav"));
    }

    #[test]
    fn discard_refuses_an_unresolvable_project_without_forgetting_recovery() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("project");
        let moved = dir.path().join("moved");
        std::fs::create_dir(&root).unwrap();
        let mut drafts = LoopDrafts::default();
        let (draft, _) = drafts.open("bell.wav", || {
            LoopDraft::new([0, 8], 8, None, &root, "bell.wav")
        });
        draft.set([1, 6]).unwrap();
        draft.write_recovery().unwrap();
        let revision = draft.revision();
        let copy = root.join("bell.wav.meta.json.autosave.json");
        let bytes = std::fs::read(&copy).unwrap();
        std::fs::rename(&root, &moved).unwrap();
        for dry_run in [true, false] {
            let error = drafts.discard("bell.wav", dry_run).unwrap_err();
            assert_eq!(error.code, "sound_loop_recovery_unavailable");
            assert_eq!(error.path, "bell.wav.meta.json.autosave.json");
            assert_eq!(drafts["bell.wav"].revision(), revision);
        }
        std::fs::rename(&moved, &root).unwrap();
        assert_eq!(std::fs::read(&copy).unwrap(), bytes);
        drafts.discard("bell.wav", false).unwrap();
        assert!(!copy.exists());
    }

    #[cfg(unix)]
    #[test]
    fn discard_refuses_an_unreadable_recovery_without_losing_ownership() {
        use std::fs;
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let mut drafts = LoopDrafts::default();
        let (draft, _) = drafts.open("bell.wav", || {
            LoopDraft::new([0, 8], 8, None, dir.path(), "bell.wav")
        });
        draft.set([1, 6]).unwrap();
        draft.write_recovery().unwrap();
        let copy = dir.path().join("bell.wav.meta.json.autosave.json");
        let bytes = fs::read(&copy).unwrap();
        let permissions = fs::metadata(&copy).unwrap().permissions();
        fs::set_permissions(&copy, fs::Permissions::from_mode(0o000)).unwrap();
        // A privileged test runner can still read mode 000.
        if fs::File::open(&copy).is_err() {
            for dry_run in [true, false] {
                let error = drafts.discard("bell.wav", dry_run).unwrap_err();
                assert_eq!(error.code, "sound_loop_recovery_unavailable");
                assert_eq!(error.path, "bell.wav.meta.json.autosave.json");
                assert_eq!(drafts["bell.wav"].range(), [1, 6]);
            }
        }
        fs::set_permissions(&copy, permissions).unwrap();
        assert_eq!(fs::read(&copy).unwrap(), bytes);
        drafts.discard("bell.wav", false).unwrap();
        assert!(!copy.exists());
    }

    #[test]
    fn discard_undo_never_overrides_new_recovery() {
        let dir = tempfile::tempdir().unwrap();
        let mut drafts = LoopDrafts::default();
        let make = || LoopDraft::new([0, 8], 8, None, dir.path(), "bell.wav");
        discard_range(&mut drafts, dir.path(), "bell.wav");
        let mut newer = make();
        newer.set([2, 7]).unwrap();
        newer.write_recovery().unwrap();

        let (draft, recovered) = drafts.open("bell.wav", make);
        assert!(recovered);
        assert_eq!(draft.range(), [2, 7]);
        assert!(draft.undo().is_some());
        assert_eq!(draft.range(), [0, 8]);
        assert!(draft.undo().is_none());
    }

    #[test]
    fn discard_undo_requires_matching_frame_count_even_if_range_fits() {
        let dir = tempfile::tempdir().unwrap();
        let mut drafts = LoopDrafts::default();
        discard_range(&mut drafts, dir.path(), "bell.wav");
        let (draft, _) = drafts.open("bell.wav", || {
            LoopDraft::new([0, 9], 9, None, dir.path(), "bell.wav")
        });
        assert!(draft.undo().is_none());
        assert_eq!(draft.range(), [0, 9]);
    }

    #[test]
    fn discard_undo_keeps_only_the_latest_128_ranges() {
        let dir = tempfile::tempdir().unwrap();
        let mut drafts = LoopDrafts::default();
        for i in 0..=128_u32 {
            discard_range(&mut drafts, dir.path(), &format!("{i}.wav"));
        }
        for i in 0..=128_u32 {
            let sound = format!("{i}.wav");
            let (draft, _) = drafts.open(&sound, || {
                LoopDraft::new([0, 8], 8, None, dir.path(), &sound)
            });
            assert_eq!(draft.undo().is_some(), i != 0, "{sound}");
            assert_eq!(draft.range(), if i == 0 { [0, 8] } else { [1, 6] });
        }
    }
    #[test]
    fn a_host_lists_the_drafts_discarded_since_it_looked() {
        let dir = tempfile::tempdir().unwrap();
        let mut drafts = LoopDrafts::default();
        let since = |drafts: &LoopDrafts, count| -> Vec<String> {
            drafts.discarded_since(count).map(str::to_owned).collect()
        };
        discard_range(&mut drafts, dir.path(), "a.wav");
        let looked = drafts.discard_count();
        assert_eq!(looked, 1);
        // A preview and a clean draft's discard close nothing.
        let (draft, _) = drafts.open("b.wav", || {
            LoopDraft::new([0, 8], 8, None, dir.path(), "b.wav")
        });
        draft.set([1, 6]).unwrap();
        assert!(drafts.discard("b.wav", true).unwrap());
        drafts.open("c.wav", || {
            LoopDraft::new([0, 8], 8, None, dir.path(), "c.wav")
        });
        assert!(!drafts.discard("c.wav", false).unwrap());
        assert!(since(&drafts, looked).is_empty());
        drafts.discard("b.wav", false).unwrap();
        discard_range(&mut drafts, dir.path(), "a.wav");
        assert_eq!(since(&drafts, looked), ["b.wav", "a.wav"]);
        // Only the latest 128 are kept, and the count goes on after a project closes.
        for i in 0..=128_u32 {
            discard_range(&mut drafts, dir.path(), &format!("{i}.wav"));
        }
        let listed = since(&drafts, 0);
        assert_eq!(listed.len(), 128);
        assert_eq!(listed[0], "1.wav");
        assert_eq!(listed[127], "128.wav");
        drafts.clear();
        assert_eq!(drafts.discard_count(), 132);
        assert!(since(&drafts, 0).is_empty());
    }
}
