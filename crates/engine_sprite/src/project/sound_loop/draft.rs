//! Small per-tab loop edits. Decoded PCM lives only in the visible preview.
use engine_scene::document::{autosave_path_for, read_draft_recovery, write_replacement};
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};

/// The loop tabs held by an editor, keyed by project-relative sound path.
pub type LoopDrafts = std::collections::BTreeMap<String, LoopDraft>;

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
    /// Whether this draft owns a recovery copy it loaded or wrote.
    recovery_written: bool,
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
            recovery_written: false,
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
            recovery_written: false,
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
        self.recovery_written = true;
        Ok(())
    }
    /// Remove the crash-recovery file this draft wrote, if any.
    pub fn forget_recovery(&mut self) {
        if std::mem::take(&mut self.recovery_written) {
            let _ = std::fs::remove_file(autosave_path_for(&self.sidecar));
        }
    }
    /// Take back loop points that were unsaved when Studio stopped, if a recovery file newer
    /// than the metadata holds a valid loop for this track. Returns whether it did.
    pub fn recover(&mut self) -> bool {
        let Some(r) = read_draft_recovery(&self.sidecar, &self.sidecar)
            .and_then(|text| serde_json::from_str::<LoopRecovery>(&text).ok())
        else {
            return false;
        };
        let range = [r.loop_start_samples, r.loop_end_samples];
        if range == self.range || range[0] >= range[1] || range[1] > self.frames {
            return false;
        }
        self.change(range, None, false);
        self.recovery_written = true;
        true
    }
    /// On a newly opened draft, whether it took over a recovery copy.
    /// Later autosaves also set this flag until the copy is retired.
    pub fn recovered(&self) -> bool {
        self.recovery_written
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
