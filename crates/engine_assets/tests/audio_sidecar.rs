//! The Studio loop-point editor replaces only the optional metadata file. The shared audio
//! handle must update on create, overwrite and deletion without rewriting the encoded track.
#![cfg(not(target_family = "wasm"))]
use engine_assets::{AssetEvent, AssetLoadState, AssetManifest, AssetServer, AudioAsset};
use engine_core::{EventReader, Resources};
use std::{
    fs,
    io::Write,
    path::PathBuf,
    time::{Duration, SystemTime},
};

fn mapped_audio(case: &str) -> (PathBuf, AssetServer) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target")
        .join(format!("loop-meta-{case}-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let track = dir.join("track.hash.wav");
    fs::write(track, b"encoded audio fixture").unwrap();
    let mut server = AssetServer::new(dir.to_str().unwrap());
    server.set_manifest(AssetManifest {
        files: [
            ("track.wav".into(), "track.hash.wav".into()),
            ("track.wav.meta.json".into(), "loop.hash.json".into()),
        ]
        .into(),
        ..Default::default()
    });
    (dir, server)
}

#[test]
fn loop_metadata_lifecycle_reloads_the_existing_mapped_audio_handle() {
    let (dir, mut server) = mapped_audio("lifecycle");
    let path = dir.join("loop.hash.json");
    let h = server.load_audio("track.wav");
    let mut res = Resources::new();
    let mut events = EventReader::<AssetEvent<AudioAsset>>::default();
    server.pump(&mut res);
    assert!(server.get(&h).unwrap().loop_meta.is_none());
    let published = events
        .read(res.events::<AssetEvent<AudioAsset>>().unwrap())
        .next();
    assert!(matches!(published, Some(AssetEvent::Loaded(loaded)) if loaded == &h));
    for (i, value) in (0_u64..).zip([Some(24u64), Some(48), None]) {
        if let Some(start) = value {
            let mut file = fs::File::create(&path).unwrap();
            write!(
                file,
                r#"{{"loop_start_samples":{start},"loop_end_samples":100}}"#
            )
            .unwrap();
            let time = SystemTime::UNIX_EPOCH + Duration::from_secs(1600000000 + i);
            file.set_modified(time).unwrap();
        } else {
            fs::remove_file(&path).unwrap();
        }
        let before = server.revision(&h);
        server.pump(&mut res);
        let asset = server.get(&h).unwrap();
        assert_eq!(
            asset.loop_meta.as_ref().and_then(|m| m.loop_start_samples),
            value
        );
        assert_eq!(asset.bytes, b"encoded audio fixture");
        let published = events
            .read(res.events::<AssetEvent<AudioAsset>>().unwrap())
            .next();
        assert!(matches!(published, Some(AssetEvent::Modified(updated)) if updated == &h));
        assert_eq!(server.revision(&h), before.map(|n| n + 1));
        server.pump(&mut res);
        assert_eq!(
            events
                .read(res.events::<AssetEvent<AudioAsset>>().unwrap())
                .count(),
            0
        );
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn malformed_initial_sidecar_fails_without_publishing_audio() {
    check_failure_and_recovery(false);
}

#[test]
fn malformed_sidecar_reload_keeps_last_good_audio_and_revision() {
    check_failure_and_recovery(true);
}

fn check_failure_and_recovery(reload: bool) {
    let (dir, mut server) = mapped_audio(if reload { "reload" } else { "initial" });
    let save = |json: &str, tick: u64| {
        let mut file = fs::File::create(dir.join("loop.hash.json")).unwrap();
        file.write_all(json.as_bytes()).unwrap();
        file.set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(1_600_000_000 + tick))
            .unwrap();
    };
    let good = r#"{"loop_start_samples":24,"extra":{"ignored":true}}"#;
    save(if reload { good } else { "{" }, 0);
    let h = server.load_audio("track.wav");
    assert_eq!(server.state(&h), AssetLoadState::Loading);
    let mut res = Resources::new();
    let mut events = EventReader::<AssetEvent<AudioAsset>>::default();
    if reload {
        server.pump(&mut res);
        assert_eq!(server.state(&h), AssetLoadState::Loaded);
        assert_eq!(server.revision(&h), Some(1));
        let mut published = events.read(res.events().unwrap());
        assert!(matches!(published.next(), Some(AssetEvent::Loaded(id)) if id == &h));
        assert!(published.next().is_none());
        save(r#"{"loop_start_samples":"bad"}"#, 2);
    }
    server.pump(&mut res);
    let AssetLoadState::Failed(reason) = server.state(&h) else {
        panic!(
            "malformed sidecar must fail decoding, got {:?}",
            server.state(&h)
        );
    };
    assert!(reason.contains("track.wav.meta.json"), "{reason}");
    let problem = if reload { "invalid type" } else { "EOF" };
    assert!(reason.contains(problem), "{reason}");
    assert!(reason.contains("line 1 column"), "{reason}");
    assert_eq!(server.load_audio("track.wav"), h);
    assert_eq!(server.revision(&h), reload.then_some(1));
    if reload {
        let asset = server.get(&h).unwrap();
        assert_eq!(asset.bytes, b"encoded audio fixture");
        assert_eq!(
            asset.loop_meta.as_ref().unwrap().loop_start_samples,
            Some(24)
        );
    } else {
        assert!(server.get(&h).is_none());
    }
    {
        let mut published = events.read(res.events().unwrap());
        assert!(
            matches!(published.next(), Some(AssetEvent::Failed { handle, error })
            if handle == &h && error == &reason)
        );
        assert!(published.next().is_none());
    }
    server.pump(&mut res);
    assert_eq!(events.read(res.events().unwrap()).count(), 0);

    save(r#"{"loop_start_samples":48,"extra":true}"#, 4);
    server.pump(&mut res);
    assert_eq!(server.state(&h), AssetLoadState::Loaded);
    assert_eq!(server.revision(&h), Some(if reload { 2 } else { 1 }));
    let meta = server.get(&h).unwrap().loop_meta.as_ref().unwrap();
    assert_eq!(meta.version, 0);
    assert_eq!(meta.loop_start_samples, Some(48));
    // A file change uses the reload path even if the first decode failed.
    let mut published = events.read(res.events().unwrap());
    assert!(matches!(published.next(), Some(AssetEvent::Modified(id)) if id == &h));
    assert!(published.next().is_none());
    fs::remove_dir_all(dir).unwrap();
}
