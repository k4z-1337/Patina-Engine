//! Reload a published handle through the same event and mixer path as a game.
use super::*;

fn tone() -> AudioAsset {
    AudioAsset {
        path: "tone.ogg".into(),
        format: AudioFormat::OggVorbis,
        bytes: include_bytes!("../../../tests/fixtures/tone.ogg").to_vec(),
        loop_meta: None,
    }
}

#[test]
fn truncated_wav_keeps_the_last_playable_clip() {
    check_replay(wav_asset(0.25, 64, 8_000));
}

#[test]
fn truncated_ogg_keeps_the_last_playable_stream() {
    check_replay(tone());
}

fn check_replay(asset: AudioAsset) {
    let (mut audio, rx, mut res, mut server) = setup();
    let mut events = EventReader::default();
    let pcm = crate::decode_audio(&asset.bytes, asset.format, None).unwrap();
    let streamed = asset.format == AudioFormat::OggVorbis;
    audio.stream_vorbis = streamed;
    if streamed {
        audio.settings.max_decoded_bytes = 0;
    }
    let track = server.insert(asset.clone());
    let mut pump = |audio: &mut Audio, server: &mut AssetServer| {
        run_until(audio, &mut res, server, &mut events, |a| {
            !matches!(
                a.sounds.get(&track.id().raw()),
                Some(SoundSlot::Decoding(..))
            )
        });
    };
    pump(&mut audio, &mut server);
    assert!(audio.is_music_ready(&track));
    let resident = audio.resident_decoded_bytes();

    server.get_mut(&track).unwrap().bytes.truncate(12);
    pump(&mut audio, &mut server);
    assert!(audio.is_music_ready(&track));
    assert_eq!(audio.is_ready(&track), !streamed);
    assert_eq!(audio.resident_decoded_bytes(), resident);
    assert_eq!(server.get(&track).unwrap().bytes.len(), 12);
    assert!(rx.try_recv().is_err());

    let mut mixer = Mixer::new(pcm.sample_rate, 1, 4);
    audio.set_music(&track, Fade::NONE);
    audio.set_music(&track, Fade::NONE);
    mixer.apply(rx.try_recv().unwrap());
    assert!(rx.try_recv().is_err());
    let mut block = [0.; 32];
    mixer.render(&mut block);
    assert_eq!(block, pcm.samples[..32]);

    // A valid edit takes effect on the next explicit replay.
    let mut repaired = asset;
    repaired.loop_meta = Some(AudioLoopMeta {
        loop_start_samples: Some(2),
        loop_end_samples: Some(8),
        ..Default::default()
    });
    *server.get_mut(&track).unwrap() = repaired;
    pump(&mut audio, &mut server);
    audio.set_music(&track, Fade::NONE);
    let replay = rx.try_recv().unwrap();
    let range = match &replay {
        MixerCommand::PlayMusic { sound, .. } => sound.loop_frames,
        MixerCommand::PlayVorbisMusic { track, .. } => track.looping,
        _ => panic!("expected replay, got {replay:?}"),
    };
    assert_eq!(range, Some((2, 8)));
    mixer.apply(replay);
    mixer.render(&mut block);
    assert_eq!(block[8..14], pcm.samples[2..8]);

    assert!(server.unload(track.id()));
    pump(&mut audio, &mut server);
    assert!(!audio.is_music_ready(&track));
    assert!(!audio.is_ready(&track));
}

#[test]
fn a_stream_and_its_cached_effect_survive_failed_format_changes() {
    let (mut audio, rx, mut res, mut server) = setup();
    let mut events = EventReader::default();
    audio.stream_vorbis = true;
    let track = server.insert(tone());
    audio.play_sfx(&track, SfxParams::default());
    let mut pump = |audio: &mut Audio, server: &mut AssetServer| {
        run_until(audio, &mut res, server, &mut events, |a| a.is_ready(&track));
    };
    pump(&mut audio, &mut server);
    let MixerCommand::PlaySfx {
        sound: original, ..
    } = rx.try_recv().unwrap()
    else {
        panic!("expected the initial effect");
    };
    for mut invalid in [tone(), wav_asset(0.75, 32, 8_000)] {
        invalid.bytes.truncate(12);
        *server.get_mut(&track).unwrap() = invalid;
        pump(&mut audio, &mut server);
        audio.play_sfx(&track, SfxParams::default());
        assert!(
            matches!(rx.try_recv().unwrap(), MixerCommand::PlaySfx { sound, .. } if Arc::ptr_eq(&sound, &original))
        );
        audio.set_music(&track, Fade::NONE);
        assert!(matches!(
            rx.try_recv().unwrap(),
            MixerCommand::PlayVorbisMusic { .. }
        ));
    }

    *server.get_mut(&track).unwrap() = wav_asset(0.75, 32, 8_000);
    pump(&mut audio, &mut server);
    audio.set_music(&track, Fade::NONE);
    assert!(
        matches!(rx.try_recv().unwrap(), MixerCommand::PlayMusic { sound, .. } if sound.frames() == 32)
    );
    *server.get_mut(&track).unwrap() = tone();
    run_until(&mut audio, &mut res, &mut server, &mut events, |a| {
        a.is_music_ready(&track)
    });
    assert!(!audio.is_ready(&track));
    audio.set_music(&track, Fade::NONE);
    assert!(matches!(
        rx.try_recv().unwrap(),
        MixerCommand::PlayVorbisMusic { .. }
    ));
}

#[test]
fn rejected_replacement_stays_within_the_pcm_budget() {
    let (mut audio, rx, mut res, mut server) = setup();
    audio.settings.max_decoded_bytes = 400;
    let mut events = EventReader::default();
    let track = server.insert(wav_asset(0.25, 60, 8_000));
    let mut pump = |audio: &mut Audio, server: &mut AssetServer| {
        run_until(audio, &mut res, server, &mut events, |a| a.is_ready(&track));
    };
    pump(&mut audio, &mut server);
    for (requested, expected) in [(101, 60), (41, 60), (40, 40)] {
        *server.get_mut(&track).unwrap() = wav_asset(0.75, requested, 8_000);
        pump(&mut audio, &mut server);
        assert_eq!(audio.resident_decoded_bytes(), expected * 4);
        audio.play_sfx(&track, SfxParams::default());
        assert!(
            matches!(rx.try_recv().unwrap(), MixerCommand::PlaySfx { sound, .. } if sound.samples.len() == expected)
        );
    }

    // Explicit eviction permits a clip that needs the entire budget.
    assert!(server.unload(track.id()));
    let replacement = server.insert(wav_asset(0.5, 100, 8_000));
    run_until(&mut audio, &mut res, &mut server, &mut events, |a| {
        a.is_ready(&replacement)
    });
    assert!(!audio.is_ready(&track));
    assert_eq!(audio.resident_decoded_bytes(), 400);
}

#[test]
fn queued_play_uses_the_last_good_clip_but_unload_discards_pending_work() {
    let (mut audio, rx, mut res, mut server) = setup();
    let mut events = EventReader::default();
    let track = server.insert(wav_asset(0.5, 64, 8_000));
    run_until(&mut audio, &mut res, &mut server, &mut events, |a| {
        a.is_ready(&track)
    });

    // Submit twice without collecting, then reject the latest request before
    // either reply can publish. The queued cue must still resolve exactly once.
    audio.request_decode(&track, &server, true);
    audio.set_music(&track, Fade::NONE);
    assert_eq!(audio.pending_len(), 1);
    audio.request_decode(&track, &server, true);
    res.send_event(AssetEvent::Failed {
        handle: track.clone(),
        error: "read failed".into(),
    });
    audio.update(&res, &mut events);
    assert!(audio.is_ready(&track));
    assert!(matches!(
        rx.try_recv().unwrap(),
        MixerCommand::PlayMusic { .. }
    ));
    assert!(rx.try_recv().is_err());

    audio.request_decode(&track, &server, true);
    audio.play_sfx(&track, SfxParams::default());
    assert_eq!(audio.pending_len(), 1);
    assert!(server.unload(track.id()));
    server.pump(&mut res);
    audio.update(&res, &mut events);
    assert!(!audio.is_music_ready(&track));
    assert_eq!(audio.pending_len(), 0);
    assert!(rx.try_recv().is_err());
}
