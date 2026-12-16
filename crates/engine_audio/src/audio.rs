//! The [`Audio`] resource: the game-facing API. It tracks decoded sounds, queues plays until
//! their sound is decoded, resolves music states, and forwards [`MixerCommand`]s to the
//! output backend.

mod menu;
pub use menu::MenuSounds;

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, Weak};

use engine_assets::{
    AssetEvent, AssetLoadState, AssetServer, AudioAsset, AudioFormat, AudioLoopMeta, Handle,
};
use engine_core::{EventReader, Resources, Time};

use crate::AudioSettings;
use crate::mixer::MixerCommand;
use crate::output::OutputLink;
use crate::sound::{AudioError, Sound, decode_bounded};
use crate::types::{
    AudioStatus, Bus, BusVolumes, Fade, MusicCue, SfxParams, StingerParams, VoiceId,
};

/// SFX requested before their sound was decoded are dropped after this long.
const SFX_QUEUE_SECS: f64 = 0.25;
/// Stingers requested before their sound was decoded are dropped after this long.
const STINGER_QUEUE_SECS: f64 = 1.0;

// A replacement may switch between resident PCM and a streamed track.
// Keep both alive until the newest request commits, including across retries.
#[derive(Default)]
struct LastGood {
    clip: Option<Arc<Sound>>,
    stream: Option<Arc<crate::VorbisMusic>>,
}

enum SoundSlot {
    Decoding(u64, LastGood),
    OverBudget,
    Ready(Arc<Sound>),
    Failed,
}

#[derive(Debug, Clone, Copy)]
enum PendingKind {
    #[cfg(feature = "adaptive")]
    BarStinger(crate::StingerParams),
    #[cfg(feature = "adaptive")]
    Acoustic {
        id: VoiceId,
        params: SfxParams,
        channels: [f32; 2],
        profile: crate::adaptive::VoiceAcoustics,
    },
    Sfx {
        id: VoiceId,
        gain: f32,
        pitch: f32,
        bus: Bus,
        max_polyphony: u32,
        channels: Option<[f32; 2]>,
    },
    Music {
        fade_secs: f32,
    },
    Stinger {
        gain: f32,
        duck_to: f32,
        bus: Bus,
    },
}

impl PendingKind {
    fn command(self, sound: Arc<Sound>, key: u64) -> MixerCommand {
        match self {
            #[cfg(feature = "adaptive")]
            Self::BarStinger(params) => MixerCommand::BarStinger(sound, params),
            #[cfg(feature = "adaptive")]
            Self::Acoustic {
                id,
                params,
                channels,
                profile,
            } => MixerCommand::PlayAcousticSfx {
                id,
                sound,
                key,
                params,
                channels,
                profile,
            },
            Self::Sfx {
                id,
                gain,
                pitch,
                bus,
                max_polyphony,
                channels: Some(channels),
            } => MixerCommand::PlaySpatialSfx {
                id,
                sound,
                key,
                channels,
                params: SfxParams {
                    volume: gain,
                    pitch,
                    bus,
                    max_polyphony,
                    ..Default::default()
                },
            },
            Self::Sfx {
                id,
                gain,
                pitch,
                bus,
                max_polyphony,
                channels: None,
            } => MixerCommand::PlaySfx {
                id,
                sound,
                key,
                gain,
                pitch,
                bus,
                max_polyphony,
            },
            Self::Music { fade_secs } => MixerCommand::PlayMusic {
                sound,
                fade_secs,
                gain: 1.0,
            },
            Self::Stinger { gain, duck_to, bus } => MixerCommand::PlayStinger {
                sound,
                gain,
                duck_to,
                bus,
            },
        }
    }

    fn expired(self, age_secs: f64) -> bool {
        match self {
            #[cfg(feature = "adaptive")]
            Self::Acoustic { .. } => age_secs > SFX_QUEUE_SECS,
            Self::Sfx { .. } => age_secs > SFX_QUEUE_SECS,
            #[cfg(feature = "adaptive")]
            Self::BarStinger(_) => age_secs > STINGER_QUEUE_SECS,
            Self::Stinger { .. } => age_secs > STINGER_QUEUE_SECS,
            Self::Music { .. } => false,
        }
    }
}

struct PendingPlay {
    handle: Handle<AudioAsset>,
    kind: PendingKind,
    requested_at: f64,
}

/// Weak references include samples still held by an output command or fading voice after eviction.
/// Decode jobs are serialized by the worker (or the web main thread).
#[derive(Default)]
struct PcmBudget {
    clips: Mutex<Vec<(Weak<Sound>, usize)>>,
}

impl PcmBudget {
    fn bytes(&self) -> usize {
        let mut clips = self.clips.lock().expect("PCM budget");
        clips.retain(|(clip, _)| clip.strong_count() > 0);
        clips.iter().map(|(_, bytes)| bytes).sum()
    }
}

struct DecodeJob {
    key: u64,
    request: u64,
    budget: Arc<PcmBudget>,
    max_bytes: usize,
    bytes: Vec<u8>,
    format: AudioFormat,
    meta: Option<AudioLoopMeta>,
}

struct DecodeDone {
    key: u64,
    request: u64,
    result: Result<Arc<Sound>, AudioError>,
}

impl DecodeJob {
    fn run(self) -> DecodeDone {
        let free = self.max_bytes.saturating_sub(self.budget.bytes());
        let result =
            decode_bounded(&self.bytes, self.format, self.meta.as_ref(), free).map(|sound| {
                let bytes = sound.samples.capacity() * size_of::<f32>();
                let sound = Arc::new(sound);
                self.budget
                    .clips
                    .lock()
                    .expect("PCM budget")
                    .push((Arc::downgrade(&sound), bytes));
                sound
            });
        DecodeDone {
            key: self.key,
            request: self.request,
            result,
        }
    }
}

/// Decodes off the audio thread: on a background worker natively, inline on the web
/// (resident clips only; web music is decoded in packets by the WebAudio pump).
#[derive(Default)]
struct Decoder {
    #[cfg(not(target_family = "wasm"))]
    worker: Option<(
        std::sync::mpsc::Sender<DecodeJob>,
        std::sync::Mutex<std::sync::mpsc::Receiver<DecodeDone>>,
    )>,
    done: Vec<DecodeDone>,
}

impl Decoder {
    #[cfg(not(target_family = "wasm"))]
    fn submit(&mut self, job: DecodeJob) {
        if self.worker.is_none() {
            let (job_tx, job_rx) = std::sync::mpsc::channel::<DecodeJob>();
            let (done_tx, done_rx) = std::sync::mpsc::channel::<DecodeDone>();
            let spawned = std::thread::Builder::new()
                .name("engine-audio-decode".to_owned())
                .spawn(move || {
                    for job in job_rx {
                        if done_tx.send(job.run()).is_err() {
                            break;
                        }
                    }
                });
            match spawned {
                Ok(_) => self.worker = Some((job_tx, std::sync::Mutex::new(done_rx))),
                Err(error) => {
                    log::warn!(
                        "engine_audio: decode thread unavailable ({error}); decoding inline"
                    );
                }
            }
        }
        let job = match &self.worker {
            Some((tx, _)) => match tx.send(job) {
                Ok(()) => return,
                Err(std::sync::mpsc::SendError(job)) => {
                    self.worker = None;
                    job
                }
            },
            None => job,
        };
        self.done.push(job.run());
    }

    #[cfg(target_family = "wasm")]
    fn submit(&mut self, job: DecodeJob) {
        self.done.push(job.run());
    }

    fn drain(&mut self) -> Vec<DecodeDone> {
        #[cfg_attr(target_family = "wasm", allow(unused_mut))]
        let mut out = std::mem::take(&mut self.done);
        #[cfg(not(target_family = "wasm"))]
        if let Some((_, rx)) = &self.worker
            && let Ok(rx) = rx.lock()
        {
            out.extend(rx.try_iter());
        }
        out
    }
}

/// The game-facing audio API, inserted as a resource by [`AudioPlugin`](crate::AudioPlugin).
///
/// Sounds use `Handle<AudioAsset>` from the `AssetServer`. Web Vorbis music decodes packets
/// during playback. A one-shot using a web Vorbis asset requests resident PCM on first play.
/// Calls made while loading are queued. SFX expire after about 250 ms and stingers after
/// about one second. Music starts once its clip or stream is ready.
///
/// ```ignore
/// audio.play_sfx(&blip, SfxParams { pitch_variation: 0.5, ..SfxParams::default() });
/// audio.define_music_state("calm", calm_track);
/// audio.set_music("calm", Fade::DEFAULT);
/// ```
pub struct Audio {
    #[cfg(feature = "adaptive")]
    score_clock: Arc<Mutex<Option<crate::adaptive::MusicClock>>>,
    settings: AudioSettings,
    volumes: BusVolumes,
    out: OutputLink,
    decoder: Decoder,
    decode_request: u64,
    budget: Arc<PcmBudget>,
    sounds: HashMap<u64, SoundSlot>,
    vorbis_music: HashMap<u64, Arc<crate::VorbisMusic>>,
    stream_vorbis: bool,
    pending: Vec<PendingPlay>,
    music_states: HashMap<String, Handle<AudioAsset>>,
    current_music: Option<MusicCue>,
    current_track: Option<u64>,
    next_voice: u64,
    rng: u32,
    clock: f64,
}

impl fmt::Debug for Audio {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Audio")
            .field("status", &self.status())
            .field("volumes", &self.volumes)
            .field("sounds", &self.sounds.len())
            .field("pending", &self.pending.len())
            .field("current_music", &self.current_music)
            .finish_non_exhaustive()
    }
}

impl Audio {
    /// Creates the front-end and opens the default output (unless `settings.enabled` is
    /// `false`). Never panics: without a device it runs silently ([`AudioStatus::Silent`]).
    pub fn new(settings: AudioSettings) -> Self {
        let out = if settings.enabled {
            OutputLink::open(settings.max_voices.max(1))
        } else {
            OutputLink::silent()
        };
        Self::with_output(settings, out)
    }

    pub(crate) fn with_output(settings: AudioSettings, out: OutputLink) -> Self {
        let volumes = settings.bus_volumes;
        let audio = Self {
            settings,
            volumes,
            out,
            decoder: Decoder::default(),
            decode_request: 0,
            budget: Arc::default(),
            sounds: HashMap::new(),
            vorbis_music: HashMap::new(),
            stream_vorbis: cfg!(target_family = "wasm"),
            pending: Vec::new(),
            music_states: HashMap::new(),
            #[cfg(feature = "adaptive")]
            score_clock: Default::default(),
            current_music: None,
            current_track: None,
            next_voice: 1,
            rng: 0x9E37_79B9,
            clock: 0.0,
        };
        for bus in Bus::ALL {
            audio
                .out
                .send(MixerCommand::SetBusGain(bus, sanitize(volumes.get(bus))));
        }
        audio
    }

    /// Start synchronized stems on the audio output's sample clock.
    #[cfg(feature = "adaptive")]
    pub fn start_score(
        &mut self,
        score: Arc<crate::adaptive::AdaptiveScore>,
        initial: &str,
    ) -> Result<(), String> {
        if !score.has_state(initial) {
            return Err(format!("unknown score state {initial}"));
        }
        self.pending
            .retain(|p| !matches!(p.kind, PendingKind::Music { .. }));
        self.current_music = None;
        self.current_track = None;
        self.out
            .send(MixerCommand::ObserveScoreClock(self.score_clock.clone()));
        self.out
            .send(MixerCommand::StartScore(score, initial.to_owned()));
        Ok(())
    }
    /// Position mixed by the device, including the short WebAudio scheduling lead.
    #[cfg(feature = "adaptive")]
    pub fn score_clock(&self) -> Option<crate::adaptive::MusicClock> {
        *self.score_clock.lock().ok()?
    }
    /// Quantize a named state change to the next downbeat, optionally smoothing its entrance.
    #[cfg(feature = "adaptive")]
    pub fn request_score_state(&self, state: &str, fade_ms: u16) {
        self.out.send(MixerCommand::ScoreState {
            state: state.to_owned(),
            fade_ms,
        });
    }

    /// Plays a one-shot sound effect and returns its voice id. Pitch variation draws a random
    /// offset in `±params.pitch_variation` semitones.
    pub fn play_sfx(&mut self, sound: &Handle<AudioAsset>, params: SfxParams) -> VoiceId {
        self.start_sfx(sound, params, None)
    }

    /// Play a positional effect in world pixels. Call update_emitter when either endpoint moves.
    pub fn play_sfx_at(
        &mut self,
        sound: &Handle<AudioAsset>,
        params: SfxParams,
        emitter: crate::AudioEmitter2d,
        listener: [f32; 3],
    ) -> VoiceId {
        self.start_sfx(sound, params, Some(emitter.gains(listener)))
    }

    /// Reposition a playing or still-loading voice.
    pub fn update_emitter(
        &mut self,
        id: VoiceId,
        emitter: crate::AudioEmitter2d,
        listener: [f32; 3],
    ) {
        let gains = emitter.gains(listener);
        for p in &mut self.pending {
            if let PendingKind::Sfx {
                id: queued,
                channels,
                ..
            } = &mut p.kind
                && *queued == id
            {
                *channels = Some(gains);
                return;
            }
        }
        self.out.send(MixerCommand::MoveSfx(id, gains));
    }

    fn start_sfx(
        &mut self,
        sound: &Handle<AudioAsset>,
        params: SfxParams,
        channels: Option<[f32; 2]>,
    ) -> VoiceId {
        let id = VoiceId(self.next_voice);
        self.next_voice += 1;
        let variation = params.pitch_variation.abs();
        let semitones = if variation > 0.0 && variation.is_finite() {
            (self.random_unit() * 2.0 - 1.0) * variation
        } else {
            0.0
        };
        let pitch = sanitize_or(params.pitch, 1.0) * 2f32.powf(semitones / 12.0);
        self.start_or_queue(
            sound,
            PendingKind::Sfx {
                id,
                gain: sanitize(params.volume),
                pitch,
                bus: params.bus,
                max_polyphony: params.max_polyphony.max(1),
                channels,
            },
        );
        id
    }

    #[cfg(feature = "adaptive")]
    pub fn play_acoustic(
        &mut self,
        sound: &Handle<AudioAsset>,
        mut params: SfxParams,
        emitter: crate::AudioEmitter2d,
        listener: [f32; 3],
        profile: crate::adaptive::VoiceAcoustics,
    ) -> VoiceId {
        let id = VoiceId(self.next_voice);
        self.next_voice += 1;
        let variation = params.pitch_variation.abs();
        if variation.is_finite() && variation > 0. {
            params.pitch *= 2f32.powf((self.random_unit() * 2. - 1.) * variation / 12.);
        }
        self.start_or_queue(
            sound,
            PendingKind::Acoustic {
                id,
                params,
                channels: emitter.gains(listener),
                profile,
            },
        );
        id
    }
    #[cfg(feature = "adaptive")]
    pub fn update_acoustics(
        &mut self,
        id: VoiceId,
        emitter: crate::AudioEmitter2d,
        listener: [f32; 3],
        profile: crate::adaptive::VoiceAcoustics,
    ) {
        let gains = emitter.gains(listener);
        for p in &mut self.pending {
            if let PendingKind::Acoustic {
                id: voice,
                channels,
                profile: old,
                ..
            } = &mut p.kind
                && *voice == id
            {
                *channels = gains;
                *old = profile;
                return;
            }
        }
        self.out
            .send(MixerCommand::UpdateAcoustics(id, gains, profile));
    }
    #[cfg(feature = "adaptive")]
    pub fn set_room(&self, wet: f32) {
        self.out.send(MixerCommand::SetRoom(wet))
    }
    #[cfg(feature = "adaptive")]
    pub fn set_weather_ambience(&self, weather: engine_core::WeatherState) {
        self.out.send(MixerCommand::SetWeather(weather.into()))
    }
    /// Stops a voice started with [`play_sfx`](Self::play_sfx) (or cancels it if still queued).
    pub fn stop_voice(&mut self, id: VoiceId) {
        #[cfg(feature = "adaptive")]
        self.pending
            .retain(|p| !matches!(p.kind,PendingKind::Acoustic{id:vid,..} if vid==id));
        self.pending
            .retain(|p| !matches!(p.kind, PendingKind::Sfx { id: pid, .. } if pid == id));
        self.out.send(MixerCommand::StopVoice(id));
    }

    /// Crossfades to a named state, track, or [`MusicCue::Silence`] over `fade` with an
    /// equal-power curve. Repeating the same cue keeps its playhead. After a track reload
    /// the active voice keeps its original loop and gain until the next cue, including an
    /// explicit replay of that track. Unknown state names are ignored with a warning.
    pub fn set_music(&mut self, cue: impl Into<MusicCue>, fade: Fade) {
        let cue = cue.into();
        let track = match &cue {
            MusicCue::Silence => None,
            MusicCue::Track(track) => Some(track.clone()),
            MusicCue::State(name) => match self.music_states.get(name) {
                Some(track) => Some(track.clone()),
                None => {
                    log::warn!("engine_audio: unknown music state {name:?}");
                    return;
                }
            },
        };
        let key = track.as_ref().map(|track| track.id().raw());
        if self.current_music.as_ref() == Some(&cue) && self.current_track == key {
            return;
        }
        self.current_track = key;
        let fade_secs = sanitize(fade.secs);
        self.pending
            .retain(|p| !matches!(p.kind, PendingKind::Music { .. }));
        match track {
            Some(track) => self.start_or_queue(&track, PendingKind::Music { fade_secs }),
            None => self.out.send(MixerCommand::StopMusic { fade_secs }),
        }
        self.current_music = Some(cue);
    }

    /// Registers (or replaces) a named music state for [`set_music`](Self::set_music).
    pub fn define_music_state(&mut self, name: impl Into<String>, track: Handle<AudioAsset>) {
        self.music_states.insert(name.into(), track);
    }

    /// Play a stinger on the upcoming score downbeat after the asset is ready.
    #[cfg(feature = "adaptive")]
    pub fn play_stinger_on_bar(&mut self, sound: &Handle<AudioAsset>, params: StingerParams) {
        self.start_or_queue(sound, PendingKind::BarStinger(params));
    }
    /// Plays a stinger: a one-shot that ducks the music to `params.duck_to` while it plays.
    pub fn play_stinger(&mut self, sound: &Handle<AudioAsset>, params: StingerParams) {
        self.start_or_queue(
            sound,
            PendingKind::Stinger {
                gain: sanitize(params.volume),
                duck_to: sanitize_or(params.duck_to, 1.0).min(1.0),
                bus: params.bus,
            },
        );
    }

    /// Sets a bus volume (linear gain, clamped to `>= 0`).
    pub fn set_bus_volume(&mut self, bus: Bus, volume: f32) {
        let volume = sanitize(volume);
        self.volumes.set(bus, volume);
        self.out.send(MixerCommand::SetBusGain(bus, volume));
    }

    /// Current volume of `bus`.
    pub fn bus_volume(&self, bus: Bus) -> f32 {
        self.volumes.get(bus)
    }

    /// Stops every voice and the music, and drops queued plays.
    pub fn stop_all(&mut self) {
        self.pending.clear();
        self.current_music = None;
        self.current_track = None;
        self.out.send(MixerCommand::StopAll);
    }

    /// State of the output device.
    pub fn status(&self) -> AudioStatus {
        self.out.status()
    }

    /// The last music cue passed to [`set_music`](Self::set_music), if any.
    pub fn current_music(&self) -> Option<&MusicCue> {
        self.current_music.as_ref()
    }

    /// Voices the mixer is playing (updated by the audio thread; `0` when silent).
    pub fn active_voices(&self) -> u32 {
        self.out.active_voices()
    }

    /// The settings this front-end was created with.
    pub fn settings(&self) -> &AudioSettings {
        &self.settings
    }

    /// The configured default music fade (`AudioSettings::default_fade`).
    pub fn default_fade(&self) -> Fade {
        self.settings.default_fade
    }

    /// Resident PCM bytes, including samples held by voices fading out after asset unload.
    pub fn resident_decoded_bytes(&self) -> usize {
        self.budget.bytes()
    }

    /// Whether `sound` is decoded and ready to play without queueing.
    pub fn is_ready(&self, sound: &Handle<AudioAsset>) -> bool {
        matches!(
            self.sounds.get(&sound.id().raw()),
            Some(SoundSlot::Ready(_))
        )
    }

    /// A music cue can start from resident PCM or an indexed Vorbis stream.
    pub fn is_music_ready(&self, sound: &Handle<AudioAsset>) -> bool {
        self.vorbis_music.contains_key(&sound.id().raw()) || self.is_ready(sound)
    }

    /// Per-frame work (run by `AudioPlugin` in `Stage::Update`): decodes newly loaded or
    /// modified sounds, collects finished decodes and starts queued plays.
    /// Failed replacements log a warning and restore the last playable revision.
    /// Both clips count toward the PCM cap during replacement. Unloading drops
    /// the cache and any pending replacement, leaving existing voices alone.
    pub fn update(&mut self, res: &Resources, reader: &mut EventReader<AssetEvent<AudioAsset>>) {
        if let Some(time) = res.get::<Time>() {
            self.clock += f64::from(time.delta_secs());
        }
        let assets = res.get::<AssetServer>();
        if let Some(events) = res.events::<AssetEvent<AudioAsset>>() {
            for event in reader.read(events) {
                match event {
                    AssetEvent::Loaded(handle) | AssetEvent::Modified(handle) => {
                        if matches!(event, AssetEvent::Modified(_))
                            && self.current_track == Some(handle.id().raw())
                            && !self.pending.iter().any(|p| {
                                p.handle == *handle && matches!(p.kind, PendingKind::Music { .. })
                            })
                        {
                            // A queued cue will already start the new revision when ready.
                            self.current_track = None;
                        }
                        if let Some(assets) = assets {
                            self.request_decode(handle, assets, true);
                        }
                    }
                    AssetEvent::Unloaded(id) => {
                        self.sounds.remove(&id.raw());
                        self.vorbis_music.remove(&id.raw());
                        self.pending.retain(|play| play.handle.id() != *id);
                    }
                    AssetEvent::Failed { handle, error } => {
                        self.reject_decode(handle.id().raw(), SoundSlot::Failed, error);
                    }
                }
            }
        }
        if let Some(assets) = assets {
            let unrequested: Vec<Handle<AudioAsset>> = self
                .pending
                .iter()
                .filter(|p| {
                    !self.sounds.contains_key(&p.handle.id().raw())
                        && !(matches!(p.kind, PendingKind::Music { .. })
                            && self.vorbis_music.contains_key(&p.handle.id().raw()))
                })
                .map(|p| p.handle.clone())
                .collect();
            for handle in unrequested {
                self.request_decode(&handle, assets, false);
            }
        }
        self.collect_decodes();
        self.flush_pending();
    }

    fn take_last_good(&mut self, key: u64) -> LastGood {
        match self.sounds.remove(&key) {
            Some(SoundSlot::Decoding(_, previous)) => previous,
            Some(SoundSlot::Ready(clip)) => LastGood {
                clip: Some(clip),
                stream: None,
            },
            _ => LastGood::default(),
        }
    }

    fn reject_decode(&mut self, key: u64, failure: SoundSlot, error: impl fmt::Display) {
        let previous = self.take_last_good(key);
        if let Some(stream) = previous.stream {
            self.vorbis_music.insert(key, stream);
        }
        let retained = if previous.clip.is_some() || self.vorbis_music.contains_key(&key) {
            " Keeping cached audio."
        } else {
            ""
        };
        log::warn!("engine_audio: rejected audio for asset {key} ({error}).{retained}");
        self.sounds
            .insert(key, previous.clip.map_or(failure, SoundSlot::Ready));
    }

    fn request_decode(&mut self, handle: &Handle<AudioAsset>, assets: &AssetServer, force: bool) {
        let key = handle.id().raw();
        if !force && self.sounds.contains_key(&key) {
            return;
        }
        match assets.get(handle) {
            Some(asset) => {
                let streaming = self.stream_vorbis && asset.format == AudioFormat::OggVorbis;
                if streaming {
                    if force || !self.vorbis_music.contains_key(&key) {
                        match crate::VorbisMusic::from_bytes(&asset.bytes, asset.loop_meta.as_ref())
                        {
                            Ok(track) => {
                                // The new index is valid. Discard one-shot PCM from the old revision.
                                self.sounds.remove(&key);
                                self.vorbis_music.insert(key, Arc::new(track));
                            }
                            Err(error) => {
                                self.reject_decode(key, SoundSlot::Failed, error);
                                return;
                            }
                        }
                    }
                    // Resident PCM is needed only by one-shots. Retain the compressed
                    // music representation even when the same file is used as an effect.
                    if !self.pending.iter().any(|p| {
                        p.handle.id().raw() == key && !matches!(p.kind, PendingKind::Music { .. })
                    }) {
                        return;
                    }
                }
                let mut previous = self.take_last_good(key);
                if !streaming && let Some(stream) = self.vorbis_music.remove(&key) {
                    // Queue cues behind a format change, but retain the old stream on failure.
                    previous.stream = Some(stream);
                }
                self.decode_request = self.decode_request.wrapping_add(1);
                self.sounds
                    .insert(key, SoundSlot::Decoding(self.decode_request, previous));
                self.decoder.submit(DecodeJob {
                    key,
                    request: self.decode_request,
                    budget: Arc::clone(&self.budget),
                    max_bytes: self.settings.max_decoded_bytes,
                    bytes: asset.bytes.clone(),
                    format: asset.format,
                    meta: asset.loop_meta.clone(),
                });
            }
            None => {
                if let AssetLoadState::Failed(error) = assets.state(handle) {
                    self.reject_decode(key, SoundSlot::Failed, error);
                }
            }
        }
    }

    fn collect_decodes(&mut self) {
        for done in self.decoder.drain() {
            if !matches!(self.sounds.get(&done.key), Some(SoundSlot::Decoding(request, _)) if *request == done.request)
            {
                continue;
            }
            match done.result {
                Ok(sound) => {
                    self.sounds.insert(done.key, SoundSlot::Ready(sound));
                }
                Err(error) => {
                    let failure = if error == AudioError::PcmBudget {
                        SoundSlot::OverBudget
                    } else {
                        SoundSlot::Failed
                    };
                    self.reject_decode(done.key, failure, error);
                }
            }
        }
    }

    fn start_stream(&self, key: u64, kind: PendingKind) -> bool {
        if let PendingKind::Music { fade_secs } = kind
            && let Some(track) = self.vorbis_music.get(&key)
        {
            self.out.send(MixerCommand::PlayVorbisMusic {
                track: Arc::clone(track),
                fade_secs,
            });
            true
        } else {
            false
        }
    }

    fn start_or_queue(&mut self, handle: &Handle<AudioAsset>, kind: PendingKind) {
        let key = handle.id().raw();
        if self.start_stream(key, kind) {
            return;
        }
        match self.sounds.get(&key) {
            Some(SoundSlot::Ready(sound)) => {
                let cmd = kind.command(Arc::clone(sound), key);
                self.out.send(cmd);
            }
            Some(SoundSlot::Failed) => {}
            Some(SoundSlot::Decoding(..)) | Some(SoundSlot::OverBudget) | None => {
                if matches!(self.sounds.get(&key), Some(SoundSlot::OverBudget)) {
                    self.sounds.remove(&key);
                }
                self.pending.push(PendingPlay {
                    handle: handle.clone(),
                    kind,
                    requested_at: self.clock,
                });
            }
        }
    }

    fn flush_pending(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.pending);
        for play in pending {
            let key = play.handle.id().raw();
            if self.start_stream(key, play.kind) {
                continue;
            }
            match self.sounds.get(&key) {
                Some(SoundSlot::Ready(sound)) => {
                    let cmd = play.kind.command(Arc::clone(sound), key);
                    self.out.send(cmd);
                }
                Some(SoundSlot::Failed | SoundSlot::OverBudget) => {}
                _ if play.kind.expired(self.clock - play.requested_at) => {}
                _ => self.pending.push(play),
            }
        }
    }

    /// xorshift32 in `[0, 1)`; deterministic per front-end.
    fn random_unit(&mut self) -> f32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        (x >> 8) as f32 / (1u32 << 24) as f32
    }

    #[cfg(test)]
    pub(crate) fn pending_len(&self) -> usize {
        self.pending.len()
    }

    #[cfg(test)]
    pub(crate) fn advance_clock(&mut self, secs: f64) {
        self.clock += secs;
    }
}

fn sanitize(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}

fn sanitize_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        v
    } else if v == 0.0 {
        0.0
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    mod reload;
    use std::sync::mpsc::{self, Receiver};
    use std::time::{Duration, Instant};

    use super::*;
    use crate::mixer::Mixer;
    use crate::sound::encode_wav;

    fn wav_asset(value: f32, frames: usize, rate: u32) -> AudioAsset {
        AudioAsset {
            path: "proc/test.wav".to_owned(),
            format: AudioFormat::Wav,
            bytes: encode_wav(&vec![value; frames], 1, rate),
            loop_meta: None,
        }
    }

    /// Front-end wired to a test channel, plus resources holding an `AssetServer`.
    fn setup() -> (Audio, Receiver<MixerCommand>, Resources, AssetServer) {
        let (tx, rx) = mpsc::channel();
        let audio = Audio::with_output(AudioSettings::default(), OutputLink::with_sender(tx));
        // Initial bus volumes are sent first.
        let initial: Vec<_> = rx.try_iter().collect();
        assert_eq!(initial.len(), 4);
        (audio, rx, Resources::new(), AssetServer::new(""))
    }

    /// Pumps asset events and runs `update` until `done` or a timeout (the native decoder
    /// runs on a worker thread).
    fn run_until(
        audio: &mut Audio,
        res: &mut Resources,
        server: &mut AssetServer,
        reader: &mut EventReader<AssetEvent<AudioAsset>>,
        mut done: impl FnMut(&Audio) -> bool,
    ) {
        // Web decodes inline and has no std::time::Instant or thread sleep.
        let start = (!cfg!(target_family = "wasm")).then(Instant::now);
        loop {
            server.pump(res);
            let owned = std::mem::replace(server, AssetServer::new(""));
            res.insert(owned);
            audio.update(res, reader);
            *server = res.remove::<AssetServer>().unwrap();
            if done(audio) {
                return;
            }
            assert!(
                start
                    .expect("inline decode must complete in one update")
                    .elapsed()
                    < Duration::from_secs(5),
                "timed out waiting for the decoder"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn menu_caption_queues_one_effect_per_show_and_reports_decode_failure_once() {
        let (audio, rx, mut res, server) = setup();
        res.insert(audio);
        res.insert(server);
        let mut menu = MenuSounds::new(Ok([
            ("bell".into(), "sounds/bell.wav".into()),
            ("bad".into(), "bad.wav".into()),
        ]
        .into()));
        let first = menu
            .play(&mut res, "ferry", "bell", |assets, path| {
                assert_eq!(path, "sounds/bell.wav");
                Ok(assets.insert(wav_asset(0.5, 100, 1_000)))
            })
            .unwrap();
        menu.play(&mut res, "ferry", "bad", |assets, _| {
            Ok(assets.insert(wav_asset(0.5, 0, 1_000)))
        })
        .unwrap();
        menu.check(&res, |_, _, _| panic!("still decoding"));
        let mut audio = res.remove::<Audio>().unwrap();
        let mut server = res.remove::<AssetServer>().unwrap();
        run_until(
            &mut audio,
            &mut res,
            &mut server,
            &mut EventReader::default(),
            |a| a.pending_len() == 0,
        );
        res.insert(audio);
        res.insert(server);
        assert!(
            matches!(rx.try_recv(), Ok(MixerCommand::PlaySfx { id, bus: Bus::Sfx, .. }) if id == first)
        );
        assert!(rx.try_recv().is_err());
        let mut failures = Vec::new();
        menu.check(&res, |page, cue, why| {
            assert_eq!(page, "ferry");
            failures.push((cue.to_owned(), why.to_owned()));
        });
        // The test link captures commands without opening a device.
        assert_eq!(
            failures,
            [
                (
                    "bell".into(),
                    "`sounds/bell.wav`: audio output is silent".into()
                ),
                ("bad".into(), "`bad.wav`: audio decoding failed".into()),
            ]
        );
        menu.check(&res, |_, _, _| panic!("duplicate warning"));
        let next = menu
            .play(&mut res, "back", "bell", |_, _| panic!("already loaded"))
            .unwrap();
        assert!(matches!(rx.try_recv(), Ok(MixerCommand::PlaySfx { id, .. }) if id == next));
    }

    #[test]
    fn queued_sfx_plays_once_decoded_and_reaches_the_mixer() {
        let (mut audio, rx, mut res, mut server) = setup();
        let mut reader = EventReader::default();
        let blip = server.insert(wav_asset(0.5, 100, 1_000));
        let id = audio.play_sfx(&blip, SfxParams::default());
        assert_eq!(audio.pending_len(), 1);
        assert!(!audio.is_ready(&blip));
        run_until(&mut audio, &mut res, &mut server, &mut reader, |a| {
            a.pending_len() == 0
        });
        assert!(audio.is_ready(&blip));
        let cmds: Vec<_> = rx.try_iter().collect();
        assert_eq!(cmds.len(), 1);
        let MixerCommand::PlaySfx {
            id: cmd_id,
            ref sound,
            key,
            bus,
            ..
        } = cmds[0]
        else {
            panic!("expected PlaySfx, got {:?}", cmds[0]);
        };
        assert_eq!((cmd_id, key, bus), (id, blip.id().raw(), Bus::Sfx));
        assert_eq!(sound.frames(), 100);

        // The command drives a real mixer.
        let mut mixer = Mixer::new(1_000, 2, 8);
        for cmd in cmds {
            mixer.apply(cmd);
        }
        let mut out = vec![0.0; 20];
        mixer.render(&mut out);
        assert!(out.iter().all(|&s| (s - 0.5).abs() < 1e-4));

        // Ready sounds play immediately, with pitch variation inside the range.
        audio.play_sfx(
            &blip,
            SfxParams {
                pitch_variation: 2.0,
                volume: 0.25,
                ..SfxParams::default()
            },
        );
        match rx.try_recv().unwrap() {
            MixerCommand::PlaySfx { pitch, gain, .. } => {
                assert!(pitch >= 2f32.powf(-2.0 / 12.0) - 1e-6);
                assert!(pitch <= 2f32.powf(2.0 / 12.0) + 1e-6);
                assert_eq!(gain, 0.25);
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn moving_positional_voice_reaches_stereo_output_before_and_after_decode() {
        let (mut audio, rx, mut res, mut server) = setup();
        let blip = server.insert(wav_asset(0.5, 100, 1_000));
        let mut emitter = crate::AudioEmitter2d {
            position: [4., 0., 0.],
            near_px: 0.,
            far_px: 8.,
        };
        let id = audio.play_sfx_at(&blip, SfxParams::default(), emitter, [0.; 3]);
        emitter.position[0] = -4.;
        audio.update_emitter(id, emitter, [0.; 3]);
        run_until(
            &mut audio,
            &mut res,
            &mut server,
            &mut EventReader::default(),
            |a| a.pending_len() == 0,
        );
        let mut mixer = Mixer::new(1_000, 2, 8);
        mixer.apply(rx.try_recv().unwrap());
        let mut frame = [0.; 2];
        mixer.render(&mut frame);
        assert!((frame[0] - 0.25).abs() < 1e-4 && frame[1] == 0.);
        audio.update_emitter(id, emitter, [-8., 0., 0.]);
        mixer.apply(rx.try_recv().unwrap());
        mixer.render(&mut frame);
        assert!(frame[0] == 0. && (frame[1] - 0.25).abs() < 1e-4);
    }

    #[test]
    fn streaming_music_never_allocates_resident_pcm_even_before_cue_selection() {
        let (mut audio, rx, mut res, mut server) = setup();
        audio.stream_vorbis = true; // Exercise the WebAudio code path on a headless mixer.
        audio.settings.max_decoded_bytes = 0;
        let track = server.insert(AudioAsset {
            path: "music.ogg".into(),
            format: AudioFormat::OggVorbis,
            bytes: include_bytes!("../tests/fixtures/tone.ogg").to_vec(),
            loop_meta: None,
        });
        let mut events = EventReader::default();
        run_until(&mut audio, &mut res, &mut server, &mut events, |a| {
            a.is_music_ready(&track)
        });
        audio.set_music(&track, Fade::NONE);
        assert!(matches!(
            rx.try_recv().unwrap(),
            MixerCommand::PlayVorbisMusic { .. }
        ));
        assert_eq!(audio.resident_decoded_bytes(), 0);
        assert!(!audio.is_ready(&track));
    }

    #[test]
    fn pcm_cap_counts_live_voice_after_eviction_and_retries_after_release() {
        let (mut audio, rx, mut res, mut server) = setup();
        audio.settings.max_decoded_bytes = 400;
        let first = server.insert(wav_asset(0.4, 100, 1000));
        let mut events = EventReader::default();
        audio.play_sfx(&first, SfxParams::default());
        run_until(&mut audio, &mut res, &mut server, &mut events, |a| {
            a.is_ready(&first)
        });
        let voice = rx.try_recv().unwrap();
        assert!(server.unload(first.id()));
        let second = server.insert(wav_asset(0.2, 100, 1000));
        audio.play_sfx(&second, SfxParams::default());
        run_until(&mut audio, &mut res, &mut server, &mut events, |a| {
            a.pending.is_empty()
        });
        assert!(rx.try_recv().is_err());
        assert_eq!(audio.resident_decoded_bytes(), 400);
        drop(voice);
        assert_eq!(audio.resident_decoded_bytes(), 0);
        audio.play_sfx(&second, SfxParams::default());
        run_until(&mut audio, &mut res, &mut server, &mut events, |a| {
            a.is_ready(&second)
        });
        assert_eq!(audio.resident_decoded_bytes(), 400);
    }

    #[test]
    fn music_states_crossfade_and_repeat_cues_are_ignored() {
        let (mut audio, rx, mut res, mut server) = setup();
        let mut reader = EventReader::default();
        let calm = server.insert(wav_asset(0.1, 50, 1_000));
        let battle = server.insert(wav_asset(0.2, 50, 1_000));
        audio.define_music_state("calm", calm.clone());
        audio.define_music_state("battle", battle.clone());
        run_until(&mut audio, &mut res, &mut server, &mut reader, |a| {
            a.is_ready(&calm) && a.is_ready(&battle)
        });

        audio.set_music("calm", Fade::NONE);
        audio.set_music("calm", Fade::DEFAULT); // already current: no command
        audio.set_music("nope", Fade::DEFAULT); // unknown: ignored
        assert_eq!(audio.current_music(), Some(&MusicCue::from("calm")));
        audio.set_music(MusicCue::State("battle".into()), Fade::millis(250));
        audio.set_music(MusicCue::Silence, Fade::DEFAULT);
        let cmds: Vec<_> = rx.try_iter().collect();
        assert_eq!(cmds.len(), 3, "{cmds:?}");
        assert!(matches!(cmds[0], MixerCommand::PlayMusic { fade_secs, .. } if fade_secs == 0.0));
        assert!(matches!(cmds[1], MixerCommand::PlayMusic { fade_secs, .. } if fade_secs == 0.25));
        assert!(matches!(cmds[2], MixerCommand::StopMusic { fade_secs } if fade_secs == 0.6));

        audio.play_stinger(&calm, StingerParams::default());
        assert!(matches!(
            rx.try_recv().unwrap(),
            MixerCommand::PlayStinger { duck_to, bus: Bus::Music, .. } if duck_to == 0.3
        ));
        audio.set_bus_volume(Bus::Music, -2.0);
        assert_eq!(audio.bus_volume(Bus::Music), 0.0);
        assert!(matches!(
            rx.try_recv().unwrap(),
            MixerCommand::SetBusGain(Bus::Music, g) if g == 0.0
        ));
        audio.stop_all();
        assert_eq!(audio.current_music(), None);
        assert!(matches!(rx.try_recv().unwrap(), MixerCommand::StopAll));
    }

    #[test]
    fn active_music_keeps_its_loop_and_replay_uses_the_reloaded_loop() {
        fn loop_range(start: u64, end: u64) -> Option<AudioLoopMeta> {
            Some(AudioLoopMeta {
                loop_start_samples: Some(start),
                loop_end_samples: Some(end),
                ..Default::default()
            })
        }

        for format in [AudioFormat::Wav, AudioFormat::OggVorbis] {
            let (mut audio, rx, mut res, mut server) = setup();
            let mut events = EventReader::default();
            audio.stream_vorbis = format == AudioFormat::OggVorbis;
            let (path, bytes) = match format {
                AudioFormat::OggVorbis => (
                    "tone.ogg",
                    include_bytes!("../tests/fixtures/tone.ogg").to_vec(),
                ),
                AudioFormat::Wav => {
                    let ramp: Vec<_> = (0..64).map(|i| i as f32 / 64.).collect();
                    ("ramp.wav", encode_wav(&ramp, 1, 1_000))
                }
            };
            let pcm = crate::sound::decode_audio(&bytes, format, None).unwrap();
            assert_eq!(pcm.channels, 1);
            let mut mixer = Mixer::new(pcm.sample_rate, 1, 4);
            let expected = |start: usize, end: usize, offset: usize| -> Vec<f32> {
                (0..end)
                    .chain((start..end).cycle())
                    .skip(offset)
                    .take(32)
                    .map(|i| pcm.samples[i])
                    .collect()
            };
            let track = server.insert(AudioAsset {
                path: path.into(),
                format,
                bytes,
                loop_meta: loop_range(2, 8),
            });
            run_until(&mut audio, &mut res, &mut server, &mut events, |a| {
                a.is_music_ready(&track)
            });
            audio.set_music(&track, Fade::NONE);
            mixer.apply(rx.try_recv().unwrap());
            let mut block = [0.; 32];
            mixer.render(&mut block);
            assert_eq!(block.as_slice(), expected(2, 8, 0));

            server.get_mut(&track).unwrap().loop_meta = loop_range(12, 20);
            run_until(&mut audio, &mut res, &mut server, &mut events, |a| {
                a.is_music_ready(&track)
            });
            assert!(rx.try_recv().is_err());
            mixer.render(&mut block);
            assert_eq!(block.as_slice(), expected(2, 8, 32));

            audio.set_music(&track, Fade::NONE);
            audio.set_music(&track, Fade::NONE);
            mixer.apply(rx.try_recv().unwrap());
            assert!(rx.try_recv().is_err());
            mixer.render(&mut block);
            assert_ne!(expected(2, 8, 0), expected(12, 20, 0));
            assert_eq!(block.as_slice(), expected(12, 20, 0));
        }
    }

    #[test]
    fn stale_sfx_are_dropped_but_music_waits_for_its_track() {
        let (mut audio, rx, mut res, mut server) = setup();
        let mut reader = EventReader::default();
        // A handle whose asset is never available (inserted into another server).
        let mut other = AssetServer::new("");
        let missing = other.insert(wav_asset(0.1, 10, 1_000));
        audio.play_sfx(&missing, SfxParams::default());
        audio.set_music(&missing, Fade::DEFAULT);
        assert_eq!(audio.pending_len(), 2);
        audio.advance_clock(1.0);
        server.pump(&mut res);
        res.insert(AssetServer::new(""));
        audio.update(&res, &mut reader);
        assert_eq!(audio.pending_len(), 1, "only the music stays queued");
        assert_eq!(rx.try_iter().count(), 0);

        // Stopping a queued voice cancels it.
        let id = audio.play_sfx(&missing, SfxParams::default());
        audio.stop_voice(id);
        assert_eq!(audio.pending_len(), 1);
    }

    #[test]
    fn disabled_audio_is_silent_and_never_panics() {
        let mut audio = Audio::new(AudioSettings {
            enabled: false,
            ..AudioSettings::default()
        });
        assert_eq!(audio.status(), AudioStatus::Silent);
        assert_eq!(audio.active_voices(), 0);
        let mut server = AssetServer::new("");
        let mut res = Resources::new();
        let mut reader = EventReader::default();
        let blip = server.insert(wav_asset(0.3, 64, 8_000));
        let garbage = server.insert(AudioAsset {
            path: "bad.ogg".into(),
            format: AudioFormat::OggVorbis,
            bytes: vec![1, 2, 3],
            loop_meta: None,
        });
        audio.play_sfx(&blip, SfxParams::default());
        audio.play_sfx(&garbage, SfxParams::default());
        audio.set_music(&blip, Fade::DEFAULT);
        audio.play_stinger(&blip, StingerParams::default());
        run_until(&mut audio, &mut res, &mut server, &mut reader, |a| {
            a.pending_len() == 0
        });
        assert!(audio.is_ready(&blip));
        assert!(!audio.is_ready(&garbage));
        // Failed sounds are not queued again.
        audio.play_sfx(&garbage, SfxParams::default());
        assert_eq!(audio.pending_len(), 0);
        audio.stop_all();
        assert!(format!("{audio:?}").contains("Silent"));
    }

    #[test]
    fn music_cue_conversions() {
        let mut server = AssetServer::new("");
        let track = server.insert(wav_asset(0.1, 10, 1_000));
        assert_eq!(MusicCue::from("calm"), MusicCue::State("calm".into()));
        assert_eq!(
            MusicCue::from(String::from("battle")),
            MusicCue::State("battle".into())
        );
        assert_eq!(MusicCue::from(&track), MusicCue::Track(track.clone()));
        assert_eq!(MusicCue::from(track.clone()), MusicCue::Track(track));
        assert_eq!(Fade::default(), Fade::DEFAULT);
        assert_eq!(Fade::millis(600), Fade::DEFAULT);
        assert_eq!(Fade::NONE.secs, 0.0);
    }
}
