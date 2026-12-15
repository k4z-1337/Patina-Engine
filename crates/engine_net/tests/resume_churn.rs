//! Rejoining creates new avatars. Their spawn positions must survive replication.
#![forbid(unsafe_code)]

use engine_net::{
    DedicatedServerHost, MoveInput2d, Net, NetProfile, NetReplayJournal, PeerId, SessionClient,
    SessionEvent, SimulatedEndpoint, SimulatedLink, SnapshotDelta, TransportAdapter,
    verify_and_bisect_replay,
};

fn snapshot(
    host: &mut DedicatedServerHost,
    client: &mut SessionClient,
    link: &mut SimulatedLink,
    input_tick: u64,
) -> SnapshotDelta {
    let mut events = Vec::new();
    for _ in 0..12 {
        let now = host.tick * 17;
        link.pump(now);
        client.poll(&mut link.client, now, &mut events);
        host.step(&mut link.server, now);
        assert_eq!(client.session().last_reject, None);
        for event in events.drain(..) {
            if let SessionEvent::State { payload, .. } = event {
                let state = SnapshotDelta::decode(&payload).unwrap();
                if state.last_processed_input_tick == input_tick {
                    return state;
                }
            }
        }
    }
    panic!("no snapshot acknowledging input {input_tick}");
}

#[test]
fn repeated_resumes_keep_the_spawn_and_first_move_in_sync() {
    let mut host = DedicatedServerHost::new("churn", Net::fps().dedicated());
    let target = host.session_target();
    let mut client = SessionClient::new(target, b"ticket".to_vec(), [1; 16]);
    let mut identity = None;
    // The 87th admission used to spawn beyond the snapshot's X range.
    for epoch in 1..=87_u8 {
        let peer = PeerId(u64::from(epoch));
        let mut link = SimulatedLink {
            client: SimulatedEndpoint::new(PeerId(1), "server", NetProfile::InProcess, 1),
            server: SimulatedEndpoint::new(peer, "client", NetProfile::InProcess, 2),
        };
        let initial = snapshot(&mut host, &mut client, &mut link, 0);
        let session = client.session();
        let ids = (session.player_id.unwrap(), session.session_id.unwrap());
        assert_eq!(*identity.get_or_insert(ids), ids);
        assert_eq!(session.replication_epoch, u32::from(epoch));
        assert_eq!(host.peer_ids(), [peer]);
        let avatar = session.controlled_entity.unwrap();
        let secret = session.resume_secret.unwrap();
        let before = *host.replication().entity(avatar).unwrap();
        assert_eq!(initial.upserts, [before], "spawn at admission {epoch}");

        let input = MoveInput2d {
            tick: 1,
            axis_x: 127,
            ..Default::default()
        };
        client
            .send_input(&mut link.client, 1, input.encode().unwrap())
            .unwrap();
        let moved = snapshot(&mut host, &mut client, &mut link, 1);
        let after = *host.replication().entity(avatar).unwrap();
        assert_eq!(moved.upserts, [after], "movement at admission {epoch}");
        assert!(
            after.pos_x_q64 > before.pos_x_q64,
            "no room to move at admission {epoch}"
        );

        if epoch < 87 {
            let now = host.tick * 17;
            link.client.disconnect(PeerId(1), "outage");
            link.pump(now);
            host.step(&mut link.server, now);
            assert_eq!(host.peer_count(), 0);
            client = SessionClient::resuming(target, secret, [epoch + 1; 16]);
        }
    }
    assert_eq!(host.journal_error(), None);
    assert_eq!(host.journal_restarts(), 0);
    let journal = NetReplayJournal::from_json_str(&host.journal.to_json_string().unwrap()).unwrap();
    let replay = verify_and_bisect_replay(&journal);
    assert_eq!(host.tick, 695);
    assert_eq!(
        journal.canonical_bundle_digest(),
        "905bcf570e10b715447f407804da98eb554185d62b3002fbbe4261e2ea9dee3a"
    );
    assert!(replay.verified, "{replay:?}");
    assert_eq!(replay.ticks_verified, host.tick);
}
