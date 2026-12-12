//! Small per-tab loop edits. Decoded PCM lives only in the visible preview.
pub(crate) struct LoopDraft {
    pub range: [u64; 2],
    saved: [u64; 2],
    undo: std::collections::VecDeque<[u64; 2]>,
    redo: Vec<[u64; 2]>,
    editing: Option<usize>,
    #[cfg(not(target_family = "wasm"))]
    frames: u64,
    #[cfg(not(target_family = "wasm"))]
    pub original: Option<String>,
    #[cfg(not(target_family = "wasm"))]
    sidecar: std::path::PathBuf,
    /// The project and the track's path in it, from which the metadata is read as export reads it.
    #[cfg(not(target_family = "wasm"))]
    root: std::path::PathBuf,
    #[cfg(not(target_family = "wasm"))]
    sound: String,
    /// Whether this draft wrote a crash-recovery file next to `sidecar`.
    #[cfg(not(target_family = "wasm"))]
    recovery_written: bool,
}

/// Unsaved loop points in a crash-recovery file, in sample frames.
#[cfg(not(target_family = "wasm"))]
#[derive(serde::Serialize, serde::Deserialize)]
struct LoopRecovery {
    loop_start_samples: u64,
    loop_end_samples: u64,
}

impl LoopDraft {
    #[cfg(not(target_family = "wasm"))]
    pub fn new(
        range: [u64; 2],
        frames: u64,
        original: Option<String>,
        root: &std::path::Path,
        sound: &str,
    ) -> Self {
        Self {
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
    #[cfg(not(target_family = "wasm"))]
    pub fn write_recovery(&mut self) -> Result<(), String> {
        let body = LoopRecovery {
            loop_start_samples: self.range[0],
            loop_end_samples: self.range[1],
        };
        let text = serde_json::to_string(&body).map_err(|e| e.to_string())?;
        crate::draft_recovery::write(&self.sidecar, text.as_bytes())?;
        self.recovery_written = true;
        Ok(())
    }
    /// Remove the crash-recovery file this draft wrote, if any.
    pub fn forget_recovery(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        if std::mem::take(&mut self.recovery_written) {
            crate::draft_recovery::remove(&self.sidecar);
        }
    }
    /// Take back loop points that were unsaved when Studio stopped, if a recovery file newer
    /// than the metadata holds a valid loop for this track. Returns whether it did.
    #[cfg(not(target_family = "wasm"))]
    pub fn recover(&mut self) -> bool {
        let Some(r) = crate::draft_recovery::read(&self.sidecar, &self.sidecar)
            .and_then(|text| serde_json::from_str::<LoopRecovery>(&text).ok())
        else {
            return false;
        };
        let range = [r.loop_start_samples, r.loop_end_samples];
        if range == self.range || range[0] >= range[1] || range[1] > self.frames {
            return false;
        }
        self.undo.push_back(self.range);
        self.range = range;
        self.recovery_written = true;
        true
    }
    pub fn dirty(&self) -> bool {
        self.range != self.saved
    }
    pub fn discard(&mut self) {
        self.forget_recovery();
        self.range = self.saved;
        self.undo.clear();
        self.redo.clear();
        self.editing = None;
    }
    #[cfg(not(target_family = "wasm"))]
    pub fn edit(&mut self, index: usize, value: u64, dragging: bool) {
        if self.range[index] != value {
            if self.editing != Some(index) {
                if self.undo.len() == 128 {
                    self.undo.pop_front();
                }
                self.undo.push_back(self.range);
            }
            self.redo.clear();
            self.range[index] = value;
            self.editing = dragging.then_some(index);
        }
    }
    #[cfg(not(target_family = "wasm"))]
    pub fn finish_drag(&mut self) {
        self.editing = None;
    }
    #[cfg(not(target_family = "wasm"))]
    pub fn history(&self) -> (usize, usize) {
        (self.undo.len(), self.redo.len())
    }
    pub fn undo(&mut self) -> Option<String> {
        let prev = self.undo.pop_back()?;
        self.editing = None;
        self.redo.push(std::mem::replace(&mut self.range, prev));
        Some("Edit loop points".into())
    }
    pub fn redo(&mut self) -> Option<String> {
        let next = self.redo.pop()?;
        self.editing = None;
        self.undo
            .push_back(std::mem::replace(&mut self.range, next));
        Some("Edit loop points".into())
    }
    #[cfg(not(target_family = "wasm"))]
    pub fn relocate(&mut self, root: &std::path::Path, sound: &str) {
        self.forget_recovery();
        self.sidecar = root.join(sound).with_added_extension("meta.json");
        self.root = root.to_path_buf();
        self.sound = sound.to_owned();
    }
    #[cfg(not(target_family = "wasm"))]
    pub fn validate(&self) -> Result<(), String> {
        engine_sprite::project::sound_loop::check(self.range, self.frames)
    }
    /// Saves the loop through the shared save MCP's `sound_loop` uses
    /// ([`engine_sprite::project::sound_loop::save`]), then clears this draft's recovery file.
    #[cfg(not(target_family = "wasm"))]
    pub fn save(&mut self) -> Result<(), String> {
        self.validate()?;
        let json = engine_sprite::project::sound_loop::save(
            &self.root,
            &self.sound,
            self.original.as_deref(),
            self.range,
        )?;
        self.original = Some(json);
        crate::draft_recovery::remove(&self.sidecar);
        self.recovery_written = false;
        self.saved = self.range;
        self.editing = None;
        Ok(())
    }
}
