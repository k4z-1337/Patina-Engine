//! Decoded PCM sounds: WAV (`hound`) and OGG Vorbis (`lewton`) decoding, loop metadata, and
//! in-memory WAV encoding for procedural sounds.

use std::fmt;
use std::io::Cursor;

use engine_assets::{AudioFormat, AudioLoopMeta};

/// A fully decoded sound: interleaved `f32` samples in `[-1, 1]`, one or two channels.
#[derive(Debug, Clone, PartialEq)]
pub struct Sound {
    /// Channel count (`1` or `2`).
    pub channels: u16,
    /// Source sample rate in Hz.
    pub sample_rate: u32,
    /// Interleaved samples (`frames × channels`).
    pub samples: Vec<f32>,
    /// Music loop `[start, end)` in frames. Music without a loop range loops the whole sound.
    pub loop_frames: Option<(u64, u64)>,
    /// Linear gain from the sidecar `volume_db` (default `1.0`).
    pub gain: f32,
}

impl Sound {
    /// A sound from interleaved samples, without a loop range and at unit gain.
    pub fn from_samples(samples: Vec<f32>, channels: u16, sample_rate: u32) -> Self {
        Self {
            channels: channels.clamp(1, 2),
            sample_rate: sample_rate.max(1),
            samples,
            loop_frames: None,
            gain: 1.0,
        }
    }

    /// Number of frames (samples per channel).
    pub fn frames(&self) -> u64 {
        (self.samples.len() / usize::from(self.channels.max(1))) as u64
    }

    /// Duration in seconds.
    pub fn duration_secs(&self) -> f64 {
        self.frames() as f64 / f64::from(self.sample_rate.max(1))
    }

    /// Applies sidecar loop points and gain. Sample indices (frames) win over seconds; a start
    /// without an end loops to the end of the sound; invalid or empty ranges are ignored.
    pub fn apply_loop_meta(&mut self, meta: &AudioLoopMeta) {
        (self.loop_frames, self.gain) = loop_metadata(Some(meta), self.frames(), self.sample_rate);
    }
}

pub(crate) fn loop_metadata(
    meta: Option<&AudioLoopMeta>,
    frames: u64,
    sample_rate: u32,
) -> (Option<(u64, u64)>, f32) {
    let Some(meta) = meta else {
        return (None, 1.0);
    };
    let rate = f64::from(sample_rate);
    let to_frames = |secs: f64| (secs.max(0.0) * rate).round() as u64;
    let start = meta
        .loop_start_samples
        .or_else(|| meta.loop_start_secs.map(to_frames));
    let end = meta
        .loop_end_samples
        .or_else(|| meta.loop_end_secs.map(to_frames));
    let looping = match (start, end) {
        (None, None) => None,
        (start, end) => {
            let start = start.unwrap_or(0);
            let end = end.unwrap_or(frames).min(frames);
            (start < end).then_some((start, end))
        }
    };
    let gain = meta
        .volume_db
        .filter(|v| v.is_finite())
        .map_or(1.0, |db| 10f32.powf(db / 20.0));
    (looping, gain)
}

/// Why decoding or encoding a sound failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioError {
    /// The WAV data is invalid or unsupported.
    Wav(String),
    /// The OGG Vorbis data is invalid or unsupported.
    Ogg(String),
    /// The stream decoded to no usable audio (zero channels, zero rate, or no frames).
    Empty,
    /// Insufficient room in the configured decoded PCM budget.
    PcmBudget,
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Wav(e) => write!(f, "WAV decode error: {e}"),
            Self::Ogg(e) => write!(f, "OGG Vorbis decode error: {e}"),
            Self::PcmBudget => write!(f, "decoded PCM budget exceeded"),
            Self::Empty => write!(f, "the audio stream contains no samples"),
        }
    }
}

impl std::error::Error for AudioError {}

/// Decodes a whole WAV or OGG Vorbis file into a [`Sound`] and applies optional loop metadata.
///
/// WAV accepts integer PCM of any bit depth up to 32 and 32-bit float. Streams with more than
/// two channels keep the first two.
pub fn decode_audio(
    bytes: &[u8],
    format: AudioFormat,
    meta: Option<&AudioLoopMeta>,
) -> Result<Sound, AudioError> {
    decode_bounded(bytes, format, meta, usize::MAX)
}

pub(crate) fn decode_bounded(
    bytes: &[u8],
    format: AudioFormat,
    meta: Option<&AudioLoopMeta>,
    max_bytes: usize,
) -> Result<Sound, AudioError> {
    let max_samples = max_bytes / size_of::<f32>();
    let mut sound = match format {
        AudioFormat::Wav => decode_wav(bytes, max_samples)?,
        AudioFormat::OggVorbis => decode_ogg(bytes, max_samples)?,
    };
    if sound.samples.is_empty() {
        return Err(AudioError::Empty);
    }
    if let Some(meta) = meta {
        sound.apply_loop_meta(meta);
    }
    Ok(sound)
}

fn decode_wav(bytes: &[u8], max_samples: usize) -> Result<Sound, AudioError> {
    let mut reader =
        hound::WavReader::new(Cursor::new(bytes)).map_err(|e| AudioError::Wav(e.to_string()))?;
    let spec = reader.spec();
    if spec.channels == 0 || spec.sample_rate == 0 {
        return Err(AudioError::Empty);
    }
    let channels = spec.channels.min(2);
    let count = (reader.duration() as usize)
        .checked_mul(usize::from(channels))
        .filter(|n| *n <= max_samples)
        .ok_or(AudioError::PcmBudget)?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(count)
        .map_err(|_| AudioError::PcmBudget)?;
    let keep = |i: usize| i % usize::from(spec.channels) < usize::from(channels);
    match spec.sample_format {
        hound::SampleFormat::Float => {
            for (i, s) in reader.samples::<f32>().enumerate() {
                let s = s.map_err(|e| AudioError::Wav(e.to_string()))?;
                if keep(i) {
                    samples.push(s);
                }
            }
        }
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample.clamp(1, 32) - 1)) as f64;
            for (i, s) in reader.samples::<i32>().enumerate() {
                let s = s.map_err(|e| AudioError::Wav(e.to_string()))?;
                if keep(i) {
                    samples.push((f64::from(s) * scale) as f32);
                }
            }
        }
    }
    Ok(Sound::from_samples(samples, channels, spec.sample_rate))
}

fn decode_ogg(bytes: &[u8], max_samples: usize) -> Result<Sound, AudioError> {
    let mut reader = lewton::inside_ogg::OggStreamReader::new(Cursor::new(bytes))
        .map_err(|e| AudioError::Ogg(e.to_string()))?;
    let channels = u16::from(reader.ident_hdr.audio_channels);
    let rate = reader.ident_hdr.audio_sample_rate;
    if channels == 0 || rate == 0 {
        return Err(AudioError::Empty);
    }
    let mut samples = Vec::new();
    while let Some(packet) = reader
        .read_dec_packet_itl()
        .map_err(|e| AudioError::Ogg(e.to_string()))?
    {
        let stride = usize::from(channels);
        let count = packet.len() / stride * stride.min(2);
        let next = samples
            .len()
            .checked_add(count)
            .filter(|n| *n <= max_samples)
            .ok_or(AudioError::PcmBudget)?;
        if next > samples.capacity() {
            let capacity = next
                .max(samples.capacity().saturating_mul(2))
                .min(max_samples);
            samples
                .try_reserve_exact(capacity - samples.len())
                .map_err(|_| AudioError::PcmBudget)?;
        }
        for frame in packet.chunks_exact(stride) {
            samples.extend(
                frame[..stride.min(2)]
                    .iter()
                    .map(|s| f32::from(*s) / 32768.0),
            );
        }
    }
    Ok(Sound::from_samples(samples, channels.min(2), rate))
}

// Check the on-disk fields before hound computes them or we allocate the output.
fn pcm16_wav_size(samples: u64, channels: u16, sample_rate: u32) -> Option<u64> {
    let block_align = channels.checked_mul(2)?;
    sample_rate.checked_mul(u32::from(block_align))?;
    if samples.checked_rem(u64::from(channels))? != 0 {
        return None;
    }
    // Hound uses WAVEFORMATEXTENSIBLE above stereo. RIFF excludes the first
    // eight bytes from its size field, but the output buffer includes them.
    let header = if channels <= 2 { 44 } else { 68 };
    let size = samples.checked_mul(2)?.checked_add(header)?;
    u32::try_from(size - 8).ok()?;
    Some(size)
}

/// Encodes interleaved `f32` samples (clamped to `[-1, 1]`) as a 16-bit PCM WAV file in memory.
///
/// Handy for procedural sounds: wrap the bytes in an `AudioAsset` with `AudioFormat::Wav` and
/// insert it into the `AssetServer`. Zero channels and zero sample rate default to mono and 1 Hz.
/// Returns an empty vector for incomplete frames, values outside WAV limits or encoding failure.
pub fn encode_wav(samples: &[f32], channels: u16, sample_rate: u32) -> Vec<u8> {
    let spec = hound::WavSpec {
        channels: channels.max(1),
        sample_rate: sample_rate.max(1),
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let Some(size) = u64::try_from(samples.len())
        .ok()
        .and_then(|count| pcm16_wav_size(count, spec.channels, spec.sample_rate))
        .and_then(|bytes| usize::try_from(bytes).ok())
    else {
        log::warn!("engine_audio: incomplete PCM16 frames or WAV header fields out of range");
        return Vec::new();
    };
    let mut bytes = Vec::new();
    if bytes.try_reserve_exact(size).is_err() {
        log::warn!("engine_audio: cannot reserve {size} bytes for WAV output");
        return Vec::new();
    }
    let mut cursor = Cursor::new(bytes);
    let result = (|| -> Result<(), hound::Error> {
        let mut writer = hound::WavWriter::new(&mut cursor, spec)?;
        for &s in samples {
            let v = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
            writer.write_sample(v)?;
        }
        writer.finalize()
    })();
    match result {
        Ok(()) => cursor.into_inner(),
        Err(e) => {
            log::warn!("engine_audio: WAV encoding failed: {e}");
            Vec::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn riff_size_limit_includes_the_format_header() {
        for channels in [1u16, 2, 3, 6] {
            let header = u64::try_from(encode_wav(&[], channels, 48_000).len()).unwrap();
            let stride = u64::from(channels);
            let frames = (u64::from(u32::MAX) + 8 - header) / (2 * stride);
            let size = |frames| pcm16_wav_size(frames * stride, channels, 48_000);
            assert_eq!(size(frames), Some(header + frames * stride * 2));
            assert_eq!(size(frames + 1), None);
        }
        assert_eq!(pcm16_wav_size(u64::MAX, 1, 1), None);
    }

    fn sine(frames: usize, rate: u32) -> Vec<f32> {
        (0..frames)
            .map(|i| (i as f32 / rate as f32 * 440.0 * std::f32::consts::TAU).sin() * 0.5)
            .collect()
    }

    #[test]
    fn wav_round_trip_keeps_samples_within_16_bit_precision() {
        let samples = sine(1000, 22_050);
        let bytes = encode_wav(&samples, 1, 22_050);
        assert_eq!(&bytes[..4], b"RIFF");
        let sound = decode_audio(&bytes, AudioFormat::Wav, None).unwrap();
        assert_eq!((sound.channels, sound.sample_rate), (1, 22_050));
        assert_eq!(sound.frames(), 1000);
        assert_eq!(sound.loop_frames, None);
        assert_eq!(sound.gain, 1.0);
        for (a, b) in samples.iter().zip(&sound.samples) {
            assert!((a - b).abs() <= 1.0 / 32_767.0, "{a} vs {b}");
        }

        let stereo = encode_wav(&[0.25, -0.25, 1.5, -1.5], 2, 48_000);
        let sound = decode_audio(&stereo, AudioFormat::Wav, None).unwrap();
        assert_eq!((sound.channels, sound.frames()), (2, 2));
        // Out-of-range input is clamped to full scale.
        assert!((sound.samples[2] - 32_767.0 / 32_768.0).abs() < 1e-6);
        assert!((sound.samples[3] + 32_767.0 / 32_768.0).abs() < 1e-6);
    }

    #[test]
    fn loop_meta_in_samples_wins_over_seconds_and_gain_applies() {
        let bytes = encode_wav(&vec![0.1; 48_000], 1, 48_000);
        let meta = AudioLoopMeta {
            loop_start_secs: Some(0.25),
            loop_end_secs: Some(0.75),
            loop_start_samples: Some(1_000),
            loop_end_samples: Some(40_000),
            volume_db: Some(-6.0),
            ..AudioLoopMeta::default()
        };
        let sound = decode_audio(&bytes, AudioFormat::Wav, Some(&meta)).unwrap();
        assert_eq!(sound.loop_frames, Some((1_000, 40_000)));
        assert!((sound.gain - 0.501_187).abs() < 1e-5);

        let secs = AudioLoopMeta {
            loop_start_secs: Some(0.25),
            loop_end_secs: Some(0.75),
            ..AudioLoopMeta::default()
        };
        let sound = decode_audio(&bytes, AudioFormat::Wav, Some(&secs)).unwrap();
        assert_eq!(sound.loop_frames, Some((12_000, 36_000)));

        // Start only: loops to the end. End beyond the sound is clamped.
        let start_only = AudioLoopMeta {
            loop_start_samples: Some(500),
            ..AudioLoopMeta::default()
        };
        let mut sound = decode_audio(&bytes, AudioFormat::Wav, Some(&start_only)).unwrap();
        assert_eq!(sound.loop_frames, Some((500, 48_000)));
        sound.apply_loop_meta(&AudioLoopMeta {
            loop_start_samples: Some(10),
            loop_end_samples: Some(1_000_000),
            ..AudioLoopMeta::default()
        });
        assert_eq!(sound.loop_frames, Some((10, 48_000)));

        // Inverted or empty ranges are ignored.
        sound.apply_loop_meta(&AudioLoopMeta {
            loop_start_samples: Some(900),
            loop_end_samples: Some(900),
            ..AudioLoopMeta::default()
        });
        assert_eq!(sound.loop_frames, None);
    }

    #[test]
    fn float_and_24_bit_wav_decode_and_extra_channels_are_dropped() {
        // 24-bit integer, 3 channels.
        let spec = hound::WavSpec {
            channels: 3,
            sample_rate: 8_000,
            bits_per_sample: 24,
            sample_format: hound::SampleFormat::Int,
        };
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut w = hound::WavWriter::new(&mut cursor, spec).unwrap();
            for v in [4_194_304i32, -4_194_304, 7, 0, 8_388_607, 9] {
                w.write_sample(v).unwrap();
            }
            w.finalize().unwrap();
        }
        let sound = decode_audio(cursor.get_ref(), AudioFormat::Wav, None).unwrap();
        assert_eq!((sound.channels, sound.frames()), (2, 2));
        assert_eq!(sound.samples[0], 0.5);
        assert_eq!(sound.samples[1], -0.5);
        assert_eq!(sound.samples[2], 0.0);

        // 32-bit float.
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 8_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut w = hound::WavWriter::new(&mut cursor, spec).unwrap();
            w.write_sample(0.375f32).unwrap();
            w.finalize().unwrap();
        }
        let sound = decode_audio(cursor.get_ref(), AudioFormat::Wav, None).unwrap();
        assert_eq!(sound.samples, vec![0.375]);
    }

    #[test]
    fn garbage_bytes_report_errors_instead_of_panicking() {
        let garbage = [0x13u8, 0x37, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        assert!(matches!(
            decode_audio(&garbage, AudioFormat::OggVorbis, None),
            Err(AudioError::Ogg(_))
        ));
        assert!(matches!(
            decode_audio(&garbage, AudioFormat::Wav, None),
            Err(AudioError::Wav(_))
        ));
        assert!(matches!(
            decode_audio(&[], AudioFormat::OggVorbis, None),
            Err(AudioError::Ogg(_))
        ));
        // A valid WAV header with no frames is empty, not a panic.
        let empty = encode_wav(&[], 1, 44_100);
        assert_eq!(
            decode_audio(&empty, AudioFormat::Wav, None),
            Err(AudioError::Empty)
        );
        assert!(!AudioError::Empty.to_string().is_empty());
    }
}
