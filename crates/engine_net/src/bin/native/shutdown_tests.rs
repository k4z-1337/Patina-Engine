use super::finish_replay;
use engine_net::{
    DedicatedServerHost, InterestScope, Net, NetReplayJournal, ReplicatedId, ReplicatedState2d,
    memory_pair, verify_and_bisect_replay,
};
use std::fs;
use std::path::PathBuf;

struct Output(PathBuf);

impl Output {
    fn new() -> Self {
        let mut nonce = [0; 8];
        getrandom::getrandom(&mut nonce).unwrap();
        let dir = std::env::temp_dir().join(format!("patina-replay-{}", u64::from_le_bytes(nonce)));
        fs::create_dir(&dir).unwrap();
        Self(dir.join("match.json"))
    }

    fn exported_ticks(&self) -> Vec<u64> {
        let text = fs::read_to_string(&self.0).unwrap();
        let journal = NetReplayJournal::from_json_str(&text).unwrap();
        assert!(verify_and_bisect_replay(&journal).verified);
        journal.frames.iter().map(|frame| frame.tick).collect()
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        let _ = fs::remove_dir(self.0.parent().unwrap());
    }
}

fn check_warning(host: &DedicatedServerHost, warnings: &[u8]) {
    assert_eq!(warnings.last(), Some(&b'\n'));
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(warnings).unwrap(),
        serde_json::json!({
            "event": "patina_replay_coverage_warning",
            "ticks_completed": host.tick,
            "journal": host.journal_status(),
        })
    );
}

fn overflow(host: &mut DedicatedServerHost, count: u32) {
    host.edit_sim(|sim| {
        for id in 1..=count {
            sim.replication_mut()
                .upsert_entity(ReplicatedState2d::from_pixels(
                    ReplicatedId(id),
                    [8.0, 24.0],
                    [0.0, 0.0],
                    100,
                    0,
                    None,
                    InterestScope::SpatialPublic,
                ));
        }
    });
}

fn assert_refused(host: &DedicatedServerHost) {
    let out = Output::new();
    let original = b"existing replay\x00\xff";
    fs::write(&out.0, original).unwrap();
    let mut warnings = Vec::new();
    let error = finish_replay(host, Some(&out.0), false, &mut warnings).unwrap_err();
    assert!(error.starts_with("replay export refused:"), "{error}");
    assert!(error.contains("replay_not_current"), "{error}");
    assert_eq!(fs::read(&out.0).unwrap().as_slice(), original);
    check_warning(host, &warnings);
}

#[test]
fn empty_recording_preserves_the_destination() {
    let host = DedicatedServerHost::new("empty", Net::coop().dedicated());
    assert_refused(&host);
}

#[test]
fn stale_recording_without_a_pause_preserves_the_destination() {
    let mut host = DedicatedServerHost::new("stale", Net::coop().dedicated());
    let (mut server, _client) = memory_pair("stale");
    host.step(&mut server, 16);
    host.step(&mut server, 32);
    host.journal.frames.pop_back();
    assert!(!host.journal_status().paused);
    assert_eq!(host.journal_status().last_tick, Some(1));
    assert_refused(&host);
}

#[test]
fn paused_recording_preserves_the_destination() {
    let mut host = DedicatedServerHost::new("paused", Net::coop().dedicated());
    let (mut server, _client) = memory_pair("paused");
    host.step(&mut server, 16);
    overflow(&mut host, 7_000);
    host.step(&mut server, 32);
    assert!(host.journal_status().paused);
    assert_eq!(host.journal_status().last_tick, Some(1));
    assert_refused(&host);
}

#[test]
fn complete_export_is_silent_but_ordinary_eviction_warns_without_a_gap() {
    let mut host = DedicatedServerHost::new("window", Net::coop().dedicated());
    let (mut server, _client) = memory_pair("window");
    host.journal.max_frames = 3;
    let out = Output::new();
    let mut warnings = Vec::new();
    host.step(&mut server, 16);
    finish_replay(&host, Some(&out.0), false, &mut warnings).unwrap();
    assert!(warnings.is_empty());
    assert_eq!(out.exported_ticks(), [1]);
    for tick in 2..=6 {
        host.step(&mut server, tick * 16);
    }
    assert_eq!(host.journal_status().gaps, 0);
    finish_replay(&host, None, false, &mut warnings).unwrap();
    assert!(warnings.is_empty());
    // If the warning cannot be delivered, don't silently replace a complete replay.
    let err = finish_replay(&host, Some(&out.0), false, &mut [][..]).unwrap_err();
    assert!(err.contains("failed writing replay coverage warning"));
    assert_eq!(out.exported_ticks(), [1]);
    finish_replay(&host, Some(&out.0), false, &mut warnings).unwrap();
    check_warning(&host, &warnings);
    assert_eq!(out.exported_ticks(), [4, 5, 6]);
}

#[test]
fn recovered_gap_always_warns_and_exports_only_the_current_window() {
    let mut host = DedicatedServerHost::new("gap", Net::coop().dedicated());
    let (mut server, _client) = memory_pair("gap");
    host.step(&mut server, 16);
    let prefix = host.journal.to_json_string().unwrap();
    overflow(&mut host, 4_000);
    host.step(&mut server, 32);
    host.step(&mut server, 48);
    let status = host.journal_status();
    assert_eq!((status.gaps, status.missed_ticks), (1, 1));
    assert_eq!(status.previous_last_tick, Some(1));
    let out = Output::new();
    for path in [None, Some(out.0.as_path())] {
        let mut warnings = Vec::new();
        finish_replay(&host, path, false, &mut warnings).unwrap();
        check_warning(&host, &warnings);
    }
    assert_eq!(out.exported_ticks(), [3]);
    let previous = host.take_previous_journal().unwrap();
    assert_eq!(previous.to_json_string().unwrap(), prefix);
}

#[test]
fn ticket_mode_replay_cannot_replace_a_file_created_after_startup() {
    let mut host = DedicatedServerHost::new("admission", Net::coop().dedicated());
    let (mut server, _client) = memory_pair("admission");
    host.step(&mut server, 16);
    let out = Output::new();
    finish_replay(&host, Some(&out.0), true, &mut Vec::new()).unwrap();
    assert_eq!(out.exported_ticks(), [1]);
    let original = fs::read(&out.0).unwrap();
    host.step(&mut server, 32);
    // Match this platform's diagnostic without depending on its language or OS error number.
    let collision = fs::File::create_new(&out.0).unwrap_err();
    assert_eq!(collision.kind(), std::io::ErrorKind::AlreadyExists);
    let error = finish_replay(&host, Some(&out.0), true, &mut Vec::new()).unwrap_err();
    assert_eq!(error, format!("failed writing replay journal: {collision}"));
    assert_eq!(fs::read(&out.0).unwrap(), original);
    let fresh = Output::new();
    finish_replay(&host, Some(&fresh.0), true, &mut Vec::new()).unwrap();
    assert_eq!(fresh.exported_ticks(), [1, 2]);
}
