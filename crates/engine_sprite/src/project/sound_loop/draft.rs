//! Small per-tab loop edits. Decoded PCM lives only in the visible preview.
use engine_core::digest::sha256_bytes;
use engine_scene::document::{
    MAX_DRAFT_RECOVERY_BYTES, autosave_path_for, read_draft_recovery, write_replacement,
};
use std::collections::{BTreeMap, VecDeque};
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};

/// Open loop tabs and the last discarded range for each recently closed sound.
/// Reopening reads the track anew. Neither audio nor metadata stays in this history.
#[derive(Clone, Default)]
pub struct LoopDrafts {
    open: BTreeMap<String, LoopDraft>,
    discarded: VecDeque<Discarded>,
}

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

impl LoopDrafts {
    pub fn clear(&mut self) {
        self.open.clear();
        self.discarded.clear();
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

    /// Close a shared draft after checking its recovery copy. Keep one inverse
    /// for the next open, bounded like the loop tab's own undo stack.
    pub fn discard(&mut self, sound: &str, dry_run: bool) -> Result<(), String> {
        let draft = self.open.get_mut(sound).ok_or("Loop draft is not open")?;
        draft.clear_recovery(dry_run)?;
        if !dry_run {
            if draft.dirty() {
                if self.discarded.len() == 128 {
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
        }
        Ok(())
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
    fn clear_recovery(&mut self, dry_run: bool) -> Result<(), String> {
        use super::super::files::{ReadKind, read_checked};
        let Some(owned) = self.recovery_written else {
            return Ok(());
        };
        let path = autosave_path_for(&self.sidecar);
        let relative = path
            .strip_prefix(&self.root)
            .ok()
            .and_then(|p| p.to_str())
            .ok_or("Invalid loop recovery path")?;
        // A verbatim Windows root can turn joined project separators into backslashes.
        #[cfg(windows)]
        let portable = relative.replace('\\', "/");
        #[cfg(windows)]
        let relative = portable.as_str();
        let limit = usize::try_from(MAX_DRAFT_RECOVERY_BYTES)
            .map_err(|_| "Loop recovery limit exceeds addressable memory")?;
        let root = self.root.canonicalize().map_err(|e| e.to_string())?;
        match read_checked(&root, relative, limit) {
            Err(e) if e.kind == ReadKind::Missing => {}
            Err(e) => return Err(e.message),
            Ok(bytes) if sha256_bytes(&bytes) != owned => {
                return Err(format!("Loop recovery copy changed on disk: {relative}"));
            }
            Ok(_) if !dry_run => {
                std::fs::remove_file(root.join(relative)).map_err(|e| e.to_string())?
            }
            Ok(_) => {}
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
            if self.undo.len() == 128 {
                self.undo.pop_front();
            }
            self.undo.push_back(self.range);
        }
        self.redo.clear();
        self.range = range;
        self.editing = endpoint.filter(|_| dragging);
        self.changed();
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

    fn discard_range(drafts: &mut LoopDrafts, root: &Path, sound: &str) {
        let (draft, _) = drafts.open(sound, || LoopDraft::new([0, 8], 8, None, root, sound));
        draft.set([1, 6]).unwrap();
        drafts.discard(sound, false).unwrap();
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
}
