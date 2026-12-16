//! PCM16 WAV fields must fit their on-disk widths on every target.
use engine_assets::AudioFormat;
use engine_audio::{AudioError, decode_audio, encode_wav};

#[test]
fn encoder_refuses_unrepresentable_byte_rate() {
    for channels in [1u16, 2, 3, u16::MAX / 2] {
        let rate = u32::MAX / (2 * u32::from(channels)) + 1;
        assert!(encode_wav(&vec![0.25; usize::from(channels)], channels, rate).is_empty());
    }
}

#[test]
fn encoder_refuses_unrepresentable_block_alignment() {
    for channels in [u16::MAX / 2 + 1, u16::MAX] {
        let samples = vec![0.25; usize::from(channels)];
        assert!(encode_wav(&samples, channels, 8_000).is_empty());
    }
}

#[test]
fn largest_pcm16_byte_rates_round_trip() {
    for channels in [1u16, 2, 3, u16::MAX / 2] {
        let align = 2 * channels;
        let rate = u32::MAX / u32::from(align);
        let bytes = encode_wav(&vec![0.25; usize::from(channels)], channels, rate);
        assert_eq!(bytes[28..32], (rate * u32::from(align)).to_le_bytes());
        assert_eq!(bytes[32..34], align.to_le_bytes());
        let sound = decode_audio(&bytes, AudioFormat::Wav, None).unwrap();
        assert_eq!(sound.channels, channels.min(2));
        assert_eq!(sound.sample_rate, rate);
        assert_eq!(sound.frames(), 1);
    }
}

#[test]
fn zero_defaults_and_whole_frame_requirement_are_preserved() {
    assert_eq!(encode_wav(&[0.25], 0, 0), encode_wav(&[0.25], 1, 1));
    assert!(encode_wav(&[0.25], 2, 48_000).is_empty());
    let empty = encode_wav(&[], 2, 48_000);
    assert_eq!(
        decode_audio(&empty, AudioFormat::Wav, None),
        Err(AudioError::Empty)
    );
}
