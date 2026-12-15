//! Observe the retained replay across a single large world edit, with no network or wall clock.
#![forbid(unsafe_code)]

use engine_net::{
    BuiltInMoveSim, DedicatedServerHost, DedicatedSimHook, InterestScope, MAX_CHECKPOINT_BYTES,
    MAX_REPLAY_FRAME_EVENT_BYTES, Net, NetReplayJournal, ReplicatedId, ReplicatedState2d,
    memory_pair, verify_and_bisect_replay,
};

fn populate(sim: &mut BuiltInMoveSim, count: u32) {
    for id in 1..=count {
        sim.replication_mut()
            .upsert_entity(ReplicatedState2d::from_pixels(
                ReplicatedId(id),
                [256.0, 64.0],
                [0.0, 0.0],
                100,
                0,
                None,
                InterestScope::SpatialPublic,
            ));
    }
}

fn retained_ticks(host: &DedicatedServerHost) -> Vec<u64> {
    let json = host.journal.to_json_string().unwrap();
    let journal = NetReplayJournal::from_json_str(&json).unwrap();
    let result = verify_and_bisect_replay(&journal);
    let ticks: Vec<_> = journal.frames.iter().map(|f| f.tick).collect();
    eprintln!(
        "entities={} host_tick={} retained={ticks:?} restarts={} verified_ticks={} bundle_bytes={} error={:?}",
        host.replication().entity_ids().count(),
        host.tick,
        host.journal_restarts(),
        result.ticks_verified,
        json.len(),
        host.journal_error(),
    );
    assert!(result.verified, "{result:?}");
    assert_eq!(result.ticks_verified, u64::try_from(ticks.len()).unwrap());
    ticks
}

#[test]
fn oversized_frame_after_insert_or_dense_edit() {
    const COUNT: u32 = 4_000;
    for existing in [false, true] {
        let mut sim = BuiltInMoveSim::new(128.0, 64);
        if existing {
            populate(&mut sim, COUNT);
        }
        let mut host = DedicatedServerHost::with_sim("frame", Net::coop().dedicated(), sim);
        let (mut server, _client) = memory_pair("frame");
        host.step(&mut server, 16);
        assert_eq!(host.journal.frames.len(), 1);
        host.edit_sim(|sim| {
            if existing {
                // One changed byte per record needs thousands of separate patch runs.
                for id in 1..=COUNT {
                    sim.replication_mut()
                        .entity_mut(ReplicatedId(id))
                        .unwrap()
                        .health = 99;
                }
            } else {
                populate(sim, COUNT);
            }
        });
        let size = host.sim().capture_checkpoint().unwrap().len();
        eprintln!(
            "existing={existing} checkpoint_bytes={size} frame_cap={MAX_REPLAY_FRAME_EVENT_BYTES}"
        );
        assert!(size > MAX_REPLAY_FRAME_EVENT_BYTES && size <= MAX_CHECKPOINT_BYTES);
        host.step(&mut server, 32);
        assert!(
            host.journal_for_export().is_err(),
            "no frames after the gap yet"
        );
        let status = host.journal_status();
        assert_eq!(
            (status.gaps, status.missed_ticks, status.event_overflows),
            (1, 1, 1)
        );
        assert_eq!(
            (status.last_gap_start, status.last_gap_end),
            (Some(2), Some(2))
        );
        assert_eq!(
            (status.previous_first_tick, status.previous_last_tick),
            (Some(1), Some(1))
        );
        let prefix = host.take_previous_journal().unwrap();
        assert!(verify_and_bisect_replay(&prefix).verified);
        assert!(host.take_previous_journal().is_none());
        host.step(&mut server, 48);
        let ticks = retained_ticks(&host);
        assert_eq!(host.journal_error(), None);
        assert_eq!(host.journal_restarts(), 1);
        assert_eq!(ticks, [3]);
        assert_eq!(
            host.journal_for_export()
                .unwrap()
                .frames
                .front()
                .unwrap()
                .tick,
            3
        );
    }
}

#[test]
fn oversized_checkpoint_after_edit() {
    let mut host = DedicatedServerHost::new("checkpoint", Net::coop().dedicated());
    let (mut server, _client) = memory_pair("checkpoint");
    host.step(&mut server, 16);
    assert_eq!(host.journal.frames.len(), 1);
    host.edit_sim(|sim| populate(sim, 7_000));
    host.step(&mut server, 32);
    host.step(&mut server, 48);
    let ticks = retained_ticks(&host);
    assert_eq!(host.replication().entity_ids().count(), 7_000);
    assert!(host.sim().capture_checkpoint().is_err());
    assert!(host.journal_error().unwrap().contains("checkpoint cap"));
    assert_eq!(host.journal_restarts(), 0);
    assert_eq!(ticks, [1]);
    let metrics = host.metrics_snapshot(&server);
    let status = metrics.journal;
    assert!(status.paused);
    assert_eq!(status.missed_ticks, 2);
    assert_eq!(status.checkpoint_failures, 1);
    assert_eq!(status.last_tick, Some(1));
    assert!(
        metrics
            .to_prometheus_text()
            .contains("patina_net_journal_missed_ticks_total 2")
    );
    assert!(host.journal_for_export().is_err());
    // Edits while paused can shrink the world. Do not record this edit
    // against the stale state. Capture once at the end of the tick.
    host.edit_sim(|sim| {
        for id in 1..=1_000 {
            sim.replication_mut().despawn_entity(ReplicatedId(id));
        }
    });
    host.step(&mut server, 64);
    assert!(host.journal_error().is_none());
    assert!(host.journal_for_export().is_err());
    host.step(&mut server, 80);
    let status = host.journal_status();
    assert_eq!(
        (
            status.last_gap_start,
            status.last_gap_end,
            status.missed_ticks
        ),
        (Some(2), Some(4), 3)
    );
    assert_eq!(status.previous_last_tick, Some(1));
    assert_eq!(retained_ticks(&host), [5]);
    assert!(verify_and_bisect_replay(host.journal_for_export().unwrap()).verified);
}

#[test]
fn bounded_previous_slot_survives_consecutive_overflows_and_counts_displacement() {
    let mut host = DedicatedServerHost::new("repeat", Net::coop().dedicated());
    let (mut server, _client) = memory_pair("repeat");
    for tick in 1..=7 {
        if [2, 3, 5, 6].contains(&tick) {
            host.edit_sim(|sim| {
                if tick == 2 {
                    populate(sim, 4000);
                } else {
                    for id in 1..=4000 {
                        sim.replication_mut()
                            .entity_mut(ReplicatedId(id))
                            .unwrap()
                            .health -= 1;
                    }
                }
            });
        }
        host.step(&mut server, tick * 16);
    }
    let status = host.journal_status();
    assert_eq!(
        (status.gaps, status.event_overflows, status.missed_ticks),
        (2, 4, 4)
    );
    assert_eq!(
        (status.previous_last_tick, status.displaced_segments),
        (Some(4), 1)
    );
    assert_eq!(retained_ticks(&host), [7]);
    let previous = host.take_previous_journal().unwrap();
    assert_eq!(previous.frames.len(), 1);
    assert_eq!(previous.frames[0].tick, 4);
    assert!(verify_and_bisect_replay(&previous).verified);
}

#[test]
fn initial_oversize_recovers_as_a_simulation_and_never_exports_an_empty_legacy_replay() {
    let mut sim = BuiltInMoveSim::new(128.0, 64);
    populate(&mut sim, 7000);
    let mut host = DedicatedServerHost::with_sim("initial", Net::coop().dedicated(), sim);
    let (mut server, _client) = memory_pair("initial");
    assert!(host.journal_for_export().is_err());
    for tick in 1..=65 {
        host.step(&mut server, tick * 16);
    }
    assert_eq!(host.journal_status().checkpoint_failures, 2);
    assert_eq!(host.journal_status().missed_ticks, 65);
    host.edit_sim(|sim| {
        for id in 1..=7000 {
            sim.replication_mut().despawn_entity(ReplicatedId(id));
        }
    });
    host.step(&mut server, 1056);
    host.step(&mut server, 1072);
    assert_eq!(host.journal_for_export().unwrap().format_version, 3);
    assert!(host.take_previous_journal().is_none());
    assert_eq!(retained_ticks(&host), [67]);
}

#[test]
fn normal_eviction_is_not_a_gap_and_old_metrics_still_load() {
    let mut host = DedicatedServerHost::new("window", Net::coop().dedicated());
    let (mut server, _client) = memory_pair("window");
    host.journal.max_frames = 3;
    for tick in 1..=6 {
        host.step(&mut server, tick * 16);
    }
    assert_eq!(retained_ticks(&host), [4, 5, 6]);
    let metrics = host.metrics_snapshot(&server);
    assert_eq!(metrics.journal.first_tick, Some(4));
    assert_eq!(metrics.journal.missed_ticks, 0);
    let mut old = serde_json::to_value(&metrics).unwrap();
    old.as_object_mut().unwrap().remove("journal");
    let decoded: engine_net::ServerMetricsSnapshot = serde_json::from_value(old).unwrap();
    assert_eq!(decoded.journal, engine_net::JournalStatus::default());
}

// A custom simulation can keep running when its periodic capture temporarily fails.
// The diagnostic belongs to the game, never to replay evidence or scraped metrics.
mod custom {
    use super::*;
    use engine_net::{
        AnomalyEvent, AssignRefusal, NetError, PeerId, PlayerId, SimInputOutcome,
        verify_and_bisect_replay_with,
    };

    const PRIVATE: &str = "private game diagnostic";
    #[derive(Default)]
    struct Clock(u64);

    impl DedicatedSimHook for Clock {
        fn sim_id(&self) -> &str {
            "test.clock.v1"
        }
        fn admit(
            &mut self,
            _: PeerId,
            _: PlayerId,
            _: u64,
        ) -> Result<Option<ReplicatedId>, AssignRefusal> {
            Ok(None)
        }
        fn remove(&mut self, _: PeerId, _: u64) {}
        fn apply_input(
            &mut self,
            _: PeerId,
            _: u64,
            _: &[u8],
            _: u64,
            _: &mut Vec<AnomalyEvent>,
        ) -> SimInputOutcome {
            SimInputOutcome::Ignored
        }
        fn step_tick(&mut self, _: u64, _: &mut Vec<AnomalyEvent>) {
            self.0 += 1;
        }
        fn snapshot_for(&mut self, _: PeerId, _: u64) -> Option<Vec<u8>> {
            None
        }
        fn state_checksum(&self, _: u64) -> String {
            engine_core::digest::sha256_hex(&self.0.to_le_bytes())
        }
        fn capture_checkpoint(&self) -> Result<Vec<u8>, NetError> {
            match self.0 {
                64 => Err(NetError::Malformed {
                    reason: PRIVATE.into(),
                }),
                128 => Ok(vec![0; MAX_CHECKPOINT_BYTES + 1]),
                _ => Ok(self.0.to_le_bytes().to_vec()),
            }
        }
        fn restore_checkpoint(&mut self, bytes: &[u8]) -> Result<(), NetError> {
            self.0 = u64::from_le_bytes(bytes.try_into().map_err(|_| NetError::Malformed {
                reason: "expected u64".into(),
            })?);
            Ok(())
        }
    }

    #[test]
    fn periodic_capture_retries_without_edits_and_keeps_private_errors_local() {
        let mut host =
            DedicatedServerHost::with_sim("game", Net::coop().dedicated(), Clock::default());
        let (mut server, _client) = memory_pair("custom");
        for tick in 1..=200 {
            host.step(&mut server, tick * 16);
            if tick == 64 {
                assert!(host.journal_error().unwrap().contains(PRIVATE));
                let metrics = host.metrics_snapshot(&server);
                assert!(!serde_json::to_string(&metrics).unwrap().contains(PRIVATE));
                assert!(!metrics.to_prometheus_text().contains(PRIVATE));
                assert!(
                    !host
                        .journal_for_export()
                        .unwrap_err()
                        .to_string()
                        .contains(PRIVATE)
                );
            }
        }
        let status = host.journal_status();
        assert_eq!(status.checkpoint_failures, 2);
        assert_eq!(
            (
                status.last_gap_start,
                status.last_gap_end,
                status.missed_ticks
            ),
            (Some(64), Some(192), 129)
        );
        assert_eq!(
            (status.first_tick, status.last_tick),
            (Some(193), Some(200))
        );
        assert_eq!(host.sim().0, 200);
        let prior = host.take_previous_journal().unwrap();
        for (expected, journal) in [(63, &prior), (8, host.journal_for_export().unwrap())] {
            let json = journal.to_json_string().unwrap();
            assert!(!json.contains(PRIVATE));
            let parsed = NetReplayJournal::from_json_str(&json).unwrap();
            let result = verify_and_bisect_replay_with(&parsed, &mut Clock::default()).unwrap();
            assert!(result.verified && result.ticks_verified == expected);
        }
    }
}
