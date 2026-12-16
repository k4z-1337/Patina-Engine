//! Shared one-shot playback for the caption cues of a shown menu page.
use super::{Audio, AudioStatus, PendingKind, SfxParams, SoundSlot, VoiceId};
use engine_assets::{AssetLoadState, AssetServer, AudioHandle};
use engine_core::Resources;
use std::collections::BTreeMap;

/// Both hosts keep this for the lifetime of the scene. Assets are loaded on first use,
/// once per recording, even when multiple captions name it.
pub struct MenuSounds {
    mapping: Result<BTreeMap<String, String>, String>,
    loaded: BTreeMap<String, AudioHandle>,
    pending: Vec<Caption>,
}

struct Caption {
    page: String,
    cue: String,
    voice: VoiceId,
}

impl MenuSounds {
    /// Keep a malformed hand-edited mapping's error for the page that needs it.
    pub fn new(mapping: Result<BTreeMap<String, String>, String>) -> Self {
        Self {
            mapping,
            loaded: BTreeMap::new(),
            pending: Vec::new(),
        }
    }

    /// Studio only needs to open an output device for mapped cues.
    pub fn is_mapped(&self, cue: &str) -> bool {
        self.mapping.as_ref().is_ok_and(|m| m.contains_key(cue))
    }

    /// Queue one effect for this caption. The host supplies its own project or bundle loader.
    /// Call [Self::check] after audio updates to report asynchronous failures.
    ///
    /// # Errors
    /// The mapping, recording or audio resources are unavailable.
    pub fn play(
        &mut self,
        res: &mut Resources,
        page: &str,
        cue: &str,
        load: impl FnOnce(&mut AssetServer, &str) -> Result<AudioHandle, String>,
    ) -> Result<VoiceId, String> {
        let path = self
            .mapping
            .as_ref()
            .map_err(Clone::clone)?
            .get(cue)
            .ok_or("no sound mapped in menu_cue_sounds")?;
        let handle = if let Some(handle) = self.loaded.get(path) {
            handle
        } else {
            let assets = res.get_mut::<AssetServer>().ok_or("no asset server")?;
            let sound = load(assets, path).map_err(|e| format!("`{path}`: {e}"))?;
            self.loaded.entry(path.clone()).or_insert(sound)
        };
        let audio = res.get_mut::<Audio>().ok_or("no audio system")?;
        let voice = audio.play_sfx(handle, SfxParams::default());
        self.pending.push(Caption {
            page: page.into(),
            cue: cue.into(),
            voice,
        });
        Ok(voice)
    }

    /// Report each failed one-shot once, on its original page even if the menu has closed.
    /// Newly queued effects can still be waiting for the asset server or the decoder.
    pub fn check(&mut self, res: &Resources, mut warn: impl FnMut(&str, &str, &str)) {
        let (Some(audio), Ok(paths)) = (res.get::<Audio>(), &self.mapping) else {
            return;
        };
        self.pending.retain(|caption| {
            let path = &paths[&caption.cue];
            let handle = &self.loaded[path];
            let reason = match audio.sounds.get(&handle.id().raw()) {
                Some(SoundSlot::Failed) => {
                    match res.get::<AssetServer>().map(|s| s.state(handle)) {
                        Some(AssetLoadState::Failed(error)) => error,
                        _ => "audio decoding failed".into(),
                    }
                }
                Some(SoundSlot::OverBudget) => "decoded audio budget exceeded".into(),
                Some(SoundSlot::Ready(_)) => match audio.status() {
                    AudioStatus::Starting => return true,
                    AudioStatus::Running { .. } => return false,
                    AudioStatus::Silent => "audio output is silent".into(),
                    AudioStatus::Locked => "browser audio is locked".into(),
                },
                _ if audio.pending.iter().any(
                    |p| matches!(p.kind, PendingKind::Sfx { id, .. } if id == caption.voice),
                ) =>
                {
                    return true;
                }
                _ => "sound did not load in time".into(),
            };
            warn(&caption.page, &caption.cue, &format!("`{path}`: {reason}"));
            false
        });
    }
}
