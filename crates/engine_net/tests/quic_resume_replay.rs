//! A real loopback QUIC disconnect, with a logical host clock for the long match.
#![forbid(unsafe_code)]
#![cfg(all(feature = "quic", not(target_family = "wasm")))]

use engine_net::{
    DedicatedServerHost, MAX_DATAGRAM_BYTES, MoveInput2d, Net, NetReplayJournal, PeerId,
    QuicClientAdapter, QuicClientConfig, QuicServerAdapter, QuicServerConfig, RejectCode,
    ReplayEvent, SessionClient, SessionEvent, SnapshotDelta, TransportAdapter,
    loopback_test_credentials, verify_and_bisect_replay,
};
use std::time::{Duration, Instant};

#[track_caller]
fn wait_until(mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !done() {
        assert!(Instant::now() < deadline, "QUIC loopback timed out");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// On both connections, input 1 must move the assigned avatar and reach the client
/// in an acknowledged snapshot from the current replication epoch.
fn join_and_move(
    host: &mut DedicatedServerHost,
    server: &mut QuicServerAdapter,
    client: &mut QuicClientAdapter,
    session: &mut SessionClient,
    now_ms: u64,
    axis_x: i8,
) -> PeerId {
    let mut events = Vec::new();
    wait_until(|| {
        host.step(server, now_ms);
        session.poll(client, now_ms, &mut events);
        assert_eq!(session.session().last_reject, None);
        session.is_active()
    });
    let entity = session.session().controlled_entity.unwrap();
    let before = host.replication().entity(entity).unwrap().pos_x_q64;
    let input = MoveInput2d {
        tick: 1,
        axis_x,
        axis_y: 0,
        actions: 0,
    };
    session
        .send_input(client, 1, input.encode().unwrap())
        .unwrap();
    wait_until(|| {
        host.step(server, now_ms);
        session.poll(client, now_ms, &mut events);
        events.drain(..).any(|event| {
            let SessionEvent::State { payload, .. } = event else {
                return false;
            };
            let snap = SnapshotDelta::decode(&payload).unwrap();
            if snap.last_processed_input_tick != 1 {
                return false;
            }
            let avatar = snap.upserts.iter().find(|s| s.id == entity).unwrap();
            assert_eq!(avatar.owner, session.session().player_id);
            assert_eq!(avatar.pos_x_q64.cmp(&before), axis_x.cmp(&0));
            true
        })
    });
    assert_eq!(host.peer_count(), 1);
    host.peer_ids()[0]
}

#[test]
fn long_match_resumes_over_quic_and_replays_both_avatars() {
    let (cert_der, key_der, pin) = loopback_test_credentials();
    let mut server = QuicServerAdapter::bind(QuicServerConfig {
        bind_addr: "127.0.0.1:0".into(),
        cert_der,
        key_der,
        max_peers: 4,
        max_datagram_bytes: MAX_DATAGRAM_BYTES,
    })
    .unwrap();
    let config = QuicClientConfig {
        server_addr: server.local_addr().to_string(),
        server_name: "localhost".into(),
        pinned_cert_sha256: pin,
        max_datagram_bytes: MAX_DATAGRAM_BYTES,
    };
    let mut host = DedicatedServerHost::new("resume-replay", Net::fps().dedicated());
    let target = host.session_target();
    let mut original = SessionClient::new(target, b"player".to_vec(), [1; 16]);
    let mut first = QuicClientAdapter::connect(config.clone()).unwrap();
    let a = join_and_move(&mut host, &mut server, &mut first, &mut original, 0, 127);
    let player = original.session().player_id.unwrap();
    let secret = original.session().resume_secret.unwrap();

    // Advance past the 120 s window while still connected. Only the next 10 s are offline.
    host.step(&mut server, 3_000_000);
    first.disconnect(PeerId(1), "leaving");
    wait_until(|| {
        host.step(&mut server, 3_000_000);
        host.peer_count() == 0
    });
    let mut resumed = SessionClient::resuming(target, secret, [2; 16]);
    let mut second = QuicClientAdapter::connect(config.clone()).unwrap();
    let b = join_and_move(
        &mut host,
        &mut server,
        &mut second,
        &mut resumed,
        3_010_000,
        -127,
    );
    assert_ne!(a, b);
    assert_eq!(resumed.session().player_id, Some(player));
    assert_eq!(
        resumed.session().session_id.unwrap(),
        original.session().session_id.unwrap()
    );
    assert_eq!(resumed.session().replication_epoch, 2);
    assert!(resumed.session().resume_secret.is_some_and(|s| s != secret));
    assert_ne!(
        resumed.session().controlled_entity,
        original.session().controlled_entity
    );

    let mut stale = SessionClient::resuming(target, secret, [3; 16]);
    let mut third = QuicClientAdapter::connect(config).unwrap();
    wait_until(|| {
        host.step(&mut server, 3_010_001);
        stale.poll(&mut third, 3_010_001, &mut Vec::new());
        stale.session().last_reject.is_some() || stale.is_active()
    });
    assert!(matches!(
        stale.session().last_reject,
        Some((RejectCode::ResumeInvalid, _))
    ));
    assert_eq!(host.peer_ids(), [b]);

    assert_eq!(host.journal_error(), None);
    assert_eq!(host.journal_restarts(), 0);
    let mut journal =
        NetReplayJournal::from_json_str(&host.journal.to_json_string().unwrap()).unwrap();
    let verified = verify_and_bisect_replay(&journal);
    assert!(verified.verified, "{verified:?}");
    assert_eq!(verified.ticks_verified, host.tick);
    let mut events = journal.frames.iter().flat_map(|f| &f.events);
    for (peer, session) in [(a, original), (b, resumed)] {
        assert_eq!(
            events.next(),
            Some(&ReplayEvent::Join {
                peer,
                player,
                entity: session.session().controlled_entity,
            })
        );
        assert!(
            matches!(events.next(), Some(ReplayEvent::Input { peer: p, input_tick: 1, .. }) if *p == peer)
        );
        if peer == a {
            assert_eq!(events.next(), Some(&ReplayEvent::Leave { peer }));
        }
    }
    assert_eq!(events.next(), None);

    // A replay omitting the resumed player's movement must fail right at that tick.
    let frame = journal
        .frames
        .iter_mut()
        .rev()
        .find(|f| !f.events.is_empty())
        .unwrap();
    frame.events.pop();
    let tick = frame.tick;
    assert_eq!(
        verify_and_bisect_replay(&journal).first_divergent_tick,
        Some(tick)
    );
}
