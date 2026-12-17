#![forbid(unsafe_code)]
//! Permissively licensed audio (ADR-0003 §3): a small real-time mixer with four buses, OGG
//! Vorbis (`lewton`) and WAV (`hound`) decoding off the audio thread, music loop points,
//! equal-power crossfades between music states, ducking stingers, and SFX with polyphony
//! limits and pitch variation.
//!
//! # Output
//!
//! - **Desktop:** `cpal`'s default host and output device. The stream is built and owned by a
//!   dedicated `engine-audio-output` thread (`cpal::Stream` is not `Send`); the [`Mixer`]
//!   lives inside the device callback and receives [`MixerCommand`]s over a channel without
//!   locking.
//! - **Web (`wasm32`):** WebAudio through `web-sys`. `cpal`'s own WebAudio host sits behind its
//!   `wasm-bindgen` feature, which is not enabled in the workspace, so this crate drives an
//!   `AudioContext` directly: every frame the main thread mixes ahead and schedules
//!   `AudioBuffer`s back to back (about 120 ms of lead). The context is resumed synchronously
//!   inside the first user gesture (`engine_platform::register_gesture_unlock_callback`, as iOS
//!   requires) and again on `FirstUserGestureEvent` as a fallback. While locked, one-shots are
//!   dropped and music waits.
//! - **No device** (CI, headless, `AudioSettings::enabled == false`): a warning is logged once
//!   and everything runs silently ([`AudioStatus::Silent`]); nothing panics.
//!
//! # Decoding
//!
//! On the web, loading a Vorbis asset indexes its compressed packets. Music voices decode
//! packets as playback advances and keep two decoded packets for interpolation and loop seeks.
//! Playing the same asset as a sound effect requests resident PCM. WAV assets on the web and
//! WAV/Vorbis assets on desktop decode to resident PCM at load time. Desktop decoding runs on
//! the `engine-audio-decode` thread, web decoding on the main thread. [`AudioSettings::max_decoded_bytes`]
//! caps resident PCM, including clips still held by playing voices after asset unload.
//!
//! # Example
//!
//! ```ignore
//! app.add_plugin(AudioPlugin::default());
//! // later, with `audio: &mut Audio` from the resources:
//! audio.play_sfx(&blip, SfxParams { pitch_variation: 0.5, ..SfxParams::default() });
//! audio.define_music_state("battle", battle_track);
//! audio.set_music("battle", Fade::DEFAULT); // 600 ms equal-power crossfade
//! audio.play_stinger(&victory, StingerParams::default());
//! ```

#[cfg(feature = "adaptive")]
pub mod adaptive;
mod audio;
mod mixer;
mod output;
mod sound;
mod spatial;
mod stream;
pub mod sync;
mod types;

pub use audio::{Audio, MenuSounds};
pub use mixer::{Mixer, MixerCommand, equal_power_crossfade};
pub use sound::{AudioError, Sound, decode_audio, encode_wav};
pub use spatial::AudioEmitter2d;
pub use stream::VorbisMusic;
pub use sync::sync_authored_audio_emitters;
pub use types::{AudioStatus, Bus, BusVolumes, Fade, MusicCue, SfxParams, StingerParams, VoiceId};

use engine_assets::{AssetEvent, AudioAsset};
use engine_core::{App, EventReader, Plugin, Stage};
use serde::{Deserialize, Serialize};

/// Check one effect against the default player's decoded audio budget without opening a device.
///
/// # Errors
/// The recording cannot be decoded or its samples would exceed the budget.
pub fn check_sfx(bytes: &[u8], format: engine_assets::AudioFormat) -> Result<(), AudioError> {
    sound::decode_bounded(
        bytes,
        format,
        None,
        AudioSettings::default().max_decoded_bytes,
    )
    .map(drop)
}

/// Audio configuration (data-friendly; every field has a default).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioSettings {
    /// Open an output device (default `true`). `false` runs silently, which suits tests and
    /// dedicated servers.
    pub enabled: bool,
    /// Maximum simultaneous voices (default `32`); new SFX beyond it steal the oldest SFX.
    pub max_voices: u32,
    /// Maximum resident decoded PCM bytes across the asset cache and voices still playing.
    /// Web Vorbis music uses packet decoding outside the resident clip cache.
    pub max_decoded_bytes: usize,
    /// Initial bus volumes.
    pub bus_volumes: BusVolumes,
    /// Default music fade, returned by [`Audio::default_fade`] (600 ms).
    pub default_fade: Fade,
}

impl Default for AudioSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            max_voices: 32,
            max_decoded_bytes: 32 * 1024 * 1024,
            bus_volumes: BusVolumes::default(),
            default_fade: Fade::DEFAULT,
        }
    }
}

/// Registers the [`Audio`] resource and its `Stage::Update` system, which decodes loaded
/// `AudioAsset`s, starts queued plays and (on the web) schedules output buffers.
///
/// Works without `AssetPlugin` or `PlatformPlugin` (there is simply nothing to decode or no
/// gesture event to read).
#[derive(Debug, Clone, Default)]
pub struct AudioPlugin {
    /// Output and mixer settings.
    pub settings: AudioSettings,
}

impl Plugin for AudioPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(Audio::new(self.settings.clone()));
        let mut asset_reader = EventReader::<AssetEvent<AudioAsset>>::default();
        #[cfg(target_family = "wasm")]
        let mut gesture_reader = EventReader::<engine_platform::FirstUserGestureEvent>::default();
        app.add_system(Stage::Update, move |world, res| {
            sync::sync_authored_audio_emitters(world, res);
            let Some(mut audio) = res.remove::<Audio>() else {
                return;
            };
            audio.update(res, &mut asset_reader);
            #[cfg(target_family = "wasm")]
            {
                if let Some(events) = res.events::<engine_platform::FirstUserGestureEvent>()
                    && gesture_reader.read(events).next().is_some()
                {
                    output::web::resume();
                }
                output::web::pump();
            }
            res.insert(audio);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::AppConfig;

    #[test]
    fn plugin_runs_headless_without_other_plugins() {
        let mut app = App::new(AppConfig::default());
        app.add_plugin(AudioPlugin {
            settings: AudioSettings {
                enabled: false,
                ..AudioSettings::default()
            },
        });
        app.tick_frame_with_dt(std::time::Duration::from_millis(16));
        app.tick_frame_with_dt(std::time::Duration::from_millis(16));
        let audio = app.resources.get::<Audio>().unwrap();
        assert_eq!(audio.status(), AudioStatus::Silent);
        assert_eq!(audio.default_fade(), Fade::DEFAULT);
    }

    #[test]
    fn settings_round_trip_through_json_with_defaults() {
        let settings: AudioSettings =
            serde_json::from_str(r#"{ "max_voices": 12, "bus_volumes": { "music": 0.5 } }"#)
                .unwrap();
        assert_eq!(settings.max_voices, 12);
        assert!(settings.enabled);
        assert_eq!(settings.bus_volumes.music, 0.5);
        assert_eq!(settings.bus_volumes.sfx, 1.0);
        let json = serde_json::to_string(&settings).unwrap();
        assert_eq!(
            serde_json::from_str::<AudioSettings>(&json).unwrap(),
            settings
        );
        let params: SfxParams = serde_json::from_str(r#"{ "pitch_variation": 1.0 }"#).unwrap();
        assert_eq!(params.max_polyphony, 4);
        assert_eq!(params.bus, Bus::Sfx);
    }
}
