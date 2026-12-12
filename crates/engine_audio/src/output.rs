//! Output backends: `cpal` on desktop (a dedicated thread owns the stream), WebAudio on
//! `wasm32` (the main thread mixes ahead and schedules buffers), or none (silent).

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

use crate::mixer::MixerCommand;
use crate::types::AudioStatus;

/// The front-end's link to whatever renders audio: a command channel plus shared status.
#[derive(Debug)]
pub(crate) struct OutputLink {
    tx: Option<Sender<MixerCommand>>,
    status: Arc<Mutex<AudioStatus>>,
    voices: Arc<AtomicU32>,
    /// Native: dropping this sender stops the output thread (and its `cpal` stream).
    #[cfg(not(target_family = "wasm"))]
    _shutdown: Option<Sender<()>>,
}

impl OutputLink {
    /// No device: commands are discarded, status is `Silent`.
    pub(crate) fn silent() -> Self {
        Self {
            tx: None,
            status: Arc::new(Mutex::new(AudioStatus::Silent)),
            voices: Arc::new(AtomicU32::new(0)),
            #[cfg(not(target_family = "wasm"))]
            _shutdown: None,
        }
    }

    /// Commands go to `tx` (tests feed them into their own `Mixer`).
    #[cfg(test)]
    pub(crate) fn with_sender(tx: Sender<MixerCommand>) -> Self {
        Self {
            tx: Some(tx),
            ..Self::silent()
        }
    }

    /// Opens the platform's default output.
    pub(crate) fn open(max_voices: u32) -> Self {
        #[cfg(all(not(target_family = "wasm"), feature = "device"))]
        {
            native::open(max_voices)
        }
        #[cfg(all(not(target_family = "wasm"), not(feature = "device")))]
        {
            let _ = max_voices;
            Self::silent()
        }
        #[cfg(target_family = "wasm")]
        {
            web::open(max_voices)
        }
    }

    pub(crate) fn send(&self, cmd: MixerCommand) {
        if let Some(tx) = &self.tx {
            // The receiver is gone when the device failed; the command is simply dropped.
            let _ = tx.send(cmd);
        }
    }

    pub(crate) fn status(&self) -> AudioStatus {
        *self.status.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn active_voices(&self) -> u32 {
        self.voices.load(Ordering::Relaxed)
    }
}

#[cfg(any(target_family = "wasm", feature = "device"))]
fn set_status(status: &Mutex<AudioStatus>, value: AudioStatus) {
    *status.lock().unwrap_or_else(|e| e.into_inner()) = value;
}

#[cfg(all(not(target_family = "wasm"), feature = "device"))]
mod native {
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::mpsc::{self, Receiver};
    use std::sync::{Arc, Mutex};

    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use cpal::{FromSample, SampleFormat, SizedSample};

    use super::{OutputLink, set_status};
    use crate::mixer::{Mixer, MixerCommand};
    use crate::types::AudioStatus;

    /// Spawns the output thread. It opens the default device, plays the stream and keeps it
    /// alive until the front-end drops its shutdown sender. Failures log a warning once and
    /// leave the status `Silent`.
    pub(super) fn open(max_voices: u32) -> OutputLink {
        let (tx, rx) = mpsc::channel::<MixerCommand>();
        let (shutdown_tx, shutdown_rx) = mpsc::channel::<()>();
        let status = Arc::new(Mutex::new(AudioStatus::Starting));
        let voices = Arc::new(AtomicU32::new(0));
        let (thread_status, thread_voices) = (Arc::clone(&status), Arc::clone(&voices));
        let spawned = std::thread::Builder::new()
            .name("engine-audio-output".to_owned())
            .spawn(move || {
                match start_stream(rx, max_voices, thread_voices) {
                    Ok((stream, sample_rate, channels)) => {
                        set_status(
                            &thread_status,
                            AudioStatus::Running {
                                sample_rate,
                                channels,
                            },
                        );
                        log::info!(
                            "engine_audio: output running at {sample_rate} Hz, {channels} channel(s)"
                        );
                        // Blocks until the front-end is dropped (the sender disconnects).
                        let _ = shutdown_rx.recv();
                        drop(stream);
                    }
                    Err(error) => {
                        log::warn!("engine_audio: no audio output ({error}); running silently");
                        set_status(&thread_status, AudioStatus::Silent);
                    }
                }
            });
        if let Err(error) = spawned {
            log::warn!("engine_audio: cannot start the output thread ({error}); running silently");
            set_status(&status, AudioStatus::Silent);
        }
        OutputLink {
            tx: Some(tx),
            status,
            voices,
            _shutdown: Some(shutdown_tx),
        }
    }

    fn start_stream(
        rx: Receiver<MixerCommand>,
        max_voices: u32,
        voices: Arc<AtomicU32>,
    ) -> Result<(cpal::Stream, u32, u16), String> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| "no default output device".to_owned())?;
        let supported = device
            .default_output_config()
            .map_err(|e| format!("no output configuration: {e}"))?;
        let format = supported.sample_format();
        let config = supported.config();
        let mixer = Mixer::new(config.sample_rate, config.channels, max_voices);
        let stream = match format {
            SampleFormat::F32 => build::<f32>(&device, &config, mixer, rx, voices),
            SampleFormat::I16 => build::<i16>(&device, &config, mixer, rx, voices),
            SampleFormat::U16 => build::<u16>(&device, &config, mixer, rx, voices),
            SampleFormat::I32 => build::<i32>(&device, &config, mixer, rx, voices),
            SampleFormat::U8 => build::<u8>(&device, &config, mixer, rx, voices),
            SampleFormat::I8 => build::<i8>(&device, &config, mixer, rx, voices),
            SampleFormat::F64 => build::<f64>(&device, &config, mixer, rx, voices),
            other => Err(format!("unsupported sample format {other:?}")),
        }?;
        stream
            .play()
            .map_err(|e| format!("cannot start the stream: {e}"))?;
        Ok((stream, config.sample_rate, config.channels))
    }

    /// Builds the stream. The mixer lives inside the callback, which drains commands without
    /// blocking (`try_recv`), renders into an `f32` scratch buffer and converts to `T`.
    fn build<T>(
        device: &cpal::Device,
        config: &cpal::StreamConfig,
        mut mixer: Mixer,
        rx: Receiver<MixerCommand>,
        voices: Arc<AtomicU32>,
    ) -> Result<cpal::Stream, String>
    where
        T: SizedSample + FromSample<f32>,
    {
        let mut scratch: Vec<f32> = Vec::new();
        device
            .build_output_stream::<T, _, _>(
                *config,
                move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
                    while let Ok(cmd) = rx.try_recv() {
                        mixer.apply(cmd);
                    }
                    if scratch.len() < data.len() {
                        scratch.resize(data.len(), 0.0);
                    }
                    let buf = &mut scratch[..data.len()];
                    mixer.render(buf);
                    for (dst, &src) in data.iter_mut().zip(buf.iter()) {
                        *dst = T::from_sample(src);
                    }
                    voices.store(mixer.active_voices(), Ordering::Relaxed);
                },
                |error| log::warn!("engine_audio: output stream error: {error}"),
                None,
            )
            .map_err(|e| format!("cannot build the output stream: {e}"))
    }
}

#[cfg(target_family = "wasm")]
pub(crate) mod web {
    //! WebAudio output without `cpal` (its WebAudio host needs a feature that is not enabled):
    //! the main thread mixes ahead into `AudioBuffer`s scheduled back to back on the
    //! `AudioContext` clock. The `!Send` JS objects live in a thread-local (wasm is
    //! single-threaded); the `Send` front-end only holds the command channel and status.

    use std::cell::RefCell;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::mpsc::{self, Receiver};
    use std::sync::{Arc, Mutex};

    use wasm_bindgen::JsValue;
    use web_sys::{AudioContext, AudioContextState};

    use super::{OutputLink, set_status};
    use crate::mixer::{Mixer, MixerCommand};
    use crate::types::AudioStatus;

    /// Frames per scheduled buffer (~21 ms at 48 kHz).
    const CHUNK_FRAMES: u32 = 1024;
    /// How far ahead of the context clock audio is kept scheduled.
    const TARGET_LEAD_SECS: f64 = 0.12;
    /// Restart lead after an underrun (hidden tab, long frame).
    const UNDERRUN_LEAD_SECS: f64 = 0.03;
    /// Safety bound on buffers scheduled per pump.
    const MAX_CHUNKS_PER_PUMP: u32 = 16;

    struct WebOutput {
        ctx: AudioContext,
        mixer: Mixer,
        rx: Receiver<MixerCommand>,
        next_time: f64,
        interleaved: Vec<f32>,
        left: Vec<f32>,
        right: Vec<f32>,
        status: Arc<Mutex<AudioStatus>>,
        voices: Arc<AtomicU32>,
    }

    thread_local! {
        static OUTPUT: RefCell<Option<WebOutput>> = const { RefCell::new(None) };
    }

    pub(super) fn open(max_voices: u32) -> OutputLink {
        let ctx = match AudioContext::new() {
            Ok(ctx) => ctx,
            Err(error) => {
                log::warn!("engine_audio: WebAudio unavailable ({error:?}); running silently");
                return OutputLink::silent();
            }
        };
        let (tx, rx) = mpsc::channel();
        let status = Arc::new(Mutex::new(AudioStatus::Locked));
        let voices = Arc::new(AtomicU32::new(0));
        let rate = ctx.sample_rate().round().max(1.0) as u32;
        let output = WebOutput {
            ctx,
            mixer: Mixer::new(rate, 2, max_voices),
            rx,
            next_time: 0.0,
            interleaved: Vec::new(),
            left: Vec::with_capacity(CHUNK_FRAMES as usize),
            right: Vec::with_capacity(CHUNK_FRAMES as usize),
            status: Arc::clone(&status),
            voices: Arc::clone(&voices),
        };
        OUTPUT.with(|slot| *slot.borrow_mut() = Some(output));
        // Runs synchronously inside the browser's trusted gesture handler (iOS requires it),
        // or immediately if the page already had a gesture.
        engine_platform::register_gesture_unlock_callback(resume);
        pump();
        OutputLink {
            tx: Some(tx),
            status,
            voices,
        }
    }

    /// Resumes the `AudioContext` (call from a user gesture).
    pub(crate) fn resume() {
        OUTPUT.with(|slot| {
            if let Ok(slot) = slot.try_borrow()
                && let Some(out) = slot.as_ref()
                && out.ctx.state() == AudioContextState::Suspended
            {
                let _ = out.ctx.resume();
            }
        });
    }

    /// Applies pending commands and keeps ~120 ms of audio scheduled. Call once per frame.
    pub(crate) fn pump() {
        OUTPUT.with(|slot| {
            if let Ok(mut slot) = slot.try_borrow_mut()
                && let Some(out) = slot.as_mut()
            {
                out.pump();
            }
        });
    }

    impl WebOutput {
        fn pump(&mut self) {
            let state = self.ctx.state();
            let running = state == AudioContextState::Running;
            while let Ok(cmd) = self.rx.try_recv() {
                // One-shots requested while the context is locked would all fire at once on
                // unlock; drop them. Music and bus changes still apply.
                #[cfg(feature = "adaptive")]
                if !running
                    && matches!(
                        cmd,
                        MixerCommand::PlayAcousticSfx { .. } | MixerCommand::BarStinger(..)
                    )
                {
                    continue;
                }
                if !running
                    && matches!(
                        cmd,
                        MixerCommand::PlaySfx { .. }
                            | MixerCommand::PlaySpatialSfx { .. }
                            | MixerCommand::PlayStinger { .. }
                    )
                {
                    continue;
                }
                self.mixer.apply(cmd);
            }
            let status = match state {
                AudioContextState::Running => AudioStatus::Running {
                    sample_rate: self.mixer.sample_rate(),
                    channels: 2,
                },
                AudioContextState::Closed => AudioStatus::Silent,
                _ => AudioStatus::Locked,
            };
            set_status(&self.status, status);
            if !running {
                return;
            }
            let now = self.ctx.current_time();
            if self.next_time < now + 0.005 {
                self.next_time = now + UNDERRUN_LEAD_SECS;
            }
            let chunk_secs = f64::from(CHUNK_FRAMES) / f64::from(self.mixer.sample_rate());
            let mut scheduled = 0;
            while self.next_time < now + TARGET_LEAD_SECS && scheduled < MAX_CHUNKS_PER_PUMP {
                if let Err(error) = self.schedule_chunk() {
                    log::warn!("engine_audio: WebAudio scheduling failed: {error:?}");
                    break;
                }
                self.next_time += chunk_secs;
                scheduled += 1;
            }
            self.voices
                .store(self.mixer.active_voices(), Ordering::Relaxed);
        }

        fn schedule_chunk(&mut self) -> Result<(), JsValue> {
            let frames = CHUNK_FRAMES as usize;
            self.interleaved.resize(frames * 2, 0.0);
            self.mixer.render(&mut self.interleaved);
            self.left.clear();
            self.right.clear();
            for frame in self.interleaved.as_chunks::<2>().0 {
                self.left.push(frame[0]);
                self.right.push(frame[1]);
            }
            let buffer =
                self.ctx
                    .create_buffer(2, CHUNK_FRAMES, self.mixer.sample_rate() as f32)?;
            buffer.copy_to_channel(&self.left, 0)?;
            buffer.copy_to_channel(&self.right, 1)?;
            let source = self.ctx.create_buffer_source()?;
            source.set_buffer(Some(&buffer));
            source.connect_with_audio_node(&self.ctx.destination())?;
            source.start_with_when(self.next_time)?;
            Ok(())
        }
    }
}
