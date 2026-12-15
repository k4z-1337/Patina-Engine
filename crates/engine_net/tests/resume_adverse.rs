//! A delayed resume is decided when the host processes the ticket, not when the
//! client connects or when the Welcome reaches it. Advance only the link clock
//! across the outage so the journal retains both sides of the disconnect.
#![forbid(unsafe_code)]

use engine_net::{
    DedicatedServerHost, MoveInput2d, Net, NetProfile, NetReplayJournal, PeerId, RejectCode,
    ReplayEvent, SessionClient, SessionEvent, SimulatedEndpoint, SimulatedLink, TransportAdapter,
    verify_and_bisect_replay,
};

// One reliable leg on BadMobile takes at most 95 ms + 55 ms jitter + 190 ms retransmit.
const LEG: u64 = 350;

fn handshake(
    host: &mut DedicatedServerHost,
    client: &mut SessionClient,
    peer: PeerId,
    ticket_ms: u64,
) -> SimulatedLink {
    let mut link = SimulatedLink {
        client: SimulatedEndpoint::new(PeerId(1), "server", NetProfile::BadMobile, 0xA5A5),
        server: SimulatedEndpoint::new(peer, "client", NetProfile::BadMobile, 0x5A5A),
    };
    // Connect, ClientHello, ServerHello, AuthTicket, Welcome or Reject.
    let mut events = Vec::new();
    for leg in 0..=4 {
        let now = ticket_ms - 3 * LEG + leg * LEG;
        link.pump(now);
        client.poll(&mut link.client, now, &mut events);
        host.step(&mut link.server, now);
        if now == ticket_ms {
            assert!(!client.is_active());
        }
    }
    link
}

fn play(
    host: &mut DedicatedServerHost,
    client: &mut SessionClient,
    link: &mut SimulatedLink,
    start_ms: u64,
) {
    let mut events = Vec::new();
    let start_tick = host.tick;
    for i in 1..=80 {
        let now = start_ms + i * 17;
        link.pump(now);
        client.poll(&mut link.client, now, &mut events);
        let tick = host.tick + 1;
        let input = MoveInput2d {
            tick,
            axis_x: 100,
            ..Default::default()
        };
        client
            .send_input(&mut link.client, tick, input.encode().unwrap())
            .unwrap();
        host.step(&mut link.server, now);
    }
    assert!(link.client.stats().packets_dropped_simulated > 0);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, SessionEvent::State { tick, .. } if *tick > start_tick))
    );
}

#[test]
fn a_delayed_resume_ticket_on_either_side_of_expiry_replays() {
    const DISCONNECT: u64 = 3_010_000;
    const DEADLINE: u64 = DISCONNECT + 120_000;
    for ticket_ms in [DEADLINE - 1, DEADLINE] {
        let mut host = DedicatedServerHost::new("mobile", Net::fps().dedicated());
        let target = host.session_target();
        let mut first = SessionClient::new(target, b"ticket".to_vec(), [1; 16]);
        let mut original = handshake(&mut host, &mut first, PeerId(1), 2_000);
        // A long match followed by 10 s of silence before the disconnect.
        play(
            &mut host,
            &mut first,
            &mut original,
            DISCONNECT - 10_000 - 80 * 17,
        );
        let old = first.session();
        let secret = old.resume_secret.unwrap();
        original.client.disconnect(PeerId(1), "idle");
        original.pump(DISCONNECT);
        host.step(&mut original.server, DISCONNECT);
        assert_eq!(host.peer_count(), 0);

        let mut client = SessionClient::resuming(target, secret, [2; 16]);
        let mut link = handshake(&mut host, &mut client, PeerId(2), ticket_ms);
        let (peer, delivered_ms) = if ticket_ms < DEADLINE {
            // By delivery the deadline has passed, but the ticket reached the host in time.
            assert_eq!(client.session().player_id, old.player_id);
            assert_eq!(client.session().session_id, old.session_id);
            assert_eq!(client.session().replication_epoch, 2);
            assert!(
                client
                    .session()
                    .resume_secret
                    .is_some_and(|key| key != secret)
            );
            (PeerId(2), ticket_ms + LEG)
        } else {
            // An earlier ClientHello cannot reserve an expired credential.
            assert!(matches!(
                client.session().last_reject,
                Some((RejectCode::ResumeInvalid, _))
            ));
            assert_eq!(host.peer_count(), 0);
            client = SessionClient::new(target, b"ticket".to_vec(), [3; 16]);
            link = handshake(&mut host, &mut client, PeerId(3), ticket_ms + 5 * LEG);
            assert_ne!(client.session().player_id, old.player_id);
            assert_ne!(client.session().session_id, old.session_id);
            assert_eq!(client.session().replication_epoch, 1);
            (PeerId(3), ticket_ms + 6 * LEG)
        };
        assert!(client.is_active());
        assert_eq!(host.peer_ids(), [peer]);
        assert_ne!(client.session().controlled_entity, old.controlled_entity);
        play(&mut host, &mut client, &mut link, delivered_ms);

        let json = host.journal.to_json_string().unwrap();
        let journal = NetReplayJournal::from_json_str(&json).unwrap();
        let events = journal.frames.iter().flat_map(|frame| &frame.events);
        let roster: Vec<_> = events
            .clone()
            .filter(|e| !matches!(e, ReplayEvent::Input { .. }))
            .collect();
        assert!(matches!(roster.as_slice(), [
            ReplayEvent::Join { peer: PeerId(1), .. },
            ReplayEvent::Leave { peer: PeerId(1) },
            ReplayEvent::Join { peer: joined, .. },
        ] if *joined == peer));
        for expected in [PeerId(1), peer] {
            assert!(
                events
                    .clone()
                    .any(|e| matches!(e, ReplayEvent::Input { peer, .. } if *peer == expected))
            );
        }
        let replay = verify_and_bisect_replay(&journal);
        assert!(replay.verified, "{replay:?}");
        assert_eq!(replay.ticks_verified, host.tick);
    }
}

#[test]
fn two_outages_renew_the_resume_window_and_replay_edited_avatars() {
    const FIRST_DROP: u64 = 3_010_000;
    const SECOND_DROP: u64 = FIRST_DROP + 30_000;
    let mut host = DedicatedServerHost::new("repeat", Net::fps().dedicated());
    let target = host.session_target();
    let mut client = SessionClient::new(target, b"ticket".to_vec(), [1; 16]);
    let mut identity = None;
    let mut secrets = Vec::new();
    let mut avatars = Vec::new();
    let mut patches = Vec::new();
    for (epoch, peer, ticket_ms, drop_ms) in [
        (1, PeerId(1), FIRST_DROP - 15_000, Some(FIRST_DROP)),
        (2, PeerId(2), FIRST_DROP + 15_000, Some(SECOND_DROP)),
        // The first window is closed. The second ticket reaches the host
        // 1 ms before the renewed deadline, with Welcome arriving later.
        (3, PeerId(4), SECOND_DROP + 119_999, None),
    ] {
        let mut link = handshake(&mut host, &mut client, peer, ticket_ms);
        assert!(client.is_active());
        assert_eq!(host.peer_ids(), [peer]);
        let session = client.session();
        let ids = (session.player_id.unwrap(), session.session_id.unwrap());
        assert_eq!(*identity.get_or_insert(ids), ids);
        assert_eq!(session.replication_epoch, epoch);
        let secret = session.resume_secret.unwrap();
        assert!(!secrets.contains(&secret));
        secrets.push(secret);
        let entity = session.controlled_entity.unwrap();
        assert!(!avatars.contains(&entity));
        avatars.push(entity);
        host.edit_sim(|sim| sim.replication_mut().entity_mut(entity).unwrap().health = 90);
        patches.push(host.tick + 1);
        let start_x = host.replication().entity(entity).unwrap().pos_x_q64;
        play(&mut host, &mut client, &mut link, ticket_ms + LEG);
        let state = host.replication().entity(entity).unwrap();
        assert!(state.pos_x_q64 > start_x);
        assert_eq!(state.health, 90);
        let Some(now) = drop_ms else { break };
        link.client.disconnect(PeerId(1), "outage");
        link.pump(now);
        host.step(&mut link.server, now);
        assert_eq!(host.peer_count(), 0);
        assert!(host.replication().entity(entity).is_none());
        if now == SECOND_DROP {
            // Still within the original window: rotation alone must invalidate it.
            let mut stale = SessionClient::resuming(target, secrets[0], [3; 16]);
            handshake(&mut host, &mut stale, PeerId(3), now + 2_000);
            assert!(matches!(
                stale.session().last_reject,
                Some((RejectCode::ResumeInvalid, _))
            ));
            assert_eq!(host.peer_count(), 0);
        }
        let nonce = if now == FIRST_DROP { [2; 16] } else { [4; 16] };
        client = SessionClient::resuming(target, secret, nonce);
    }

    assert_eq!(host.journal_error(), None);
    assert_eq!(host.journal_restarts(), 0);
    let json = host.journal.to_json_string().unwrap();
    let mut journal = NetReplayJournal::from_json_str(&json).unwrap();
    assert_eq!(journal.format_version, 4);
    assert_eq!(journal.frames.len(), 262);
    // Three avatars, all below the first v2 grid ID: v1 records the same journal
    // apart from the simulation ID, so the v1 golden still holds.
    let mut legacy = journal.clone();
    legacy.sim_id = engine_net::LEGACY_MOVE2D_SIM_ID.into();
    assert!(verify_and_bisect_replay(&legacy).verified);
    assert_eq!(
        legacy.canonical_bundle_digest(),
        "b0e10876caf01817175ede9924b8cf56f7a59ce706821a9f89376d9f4dc7523e"
    );
    assert_eq!(
        journal.canonical_bundle_digest(),
        "40b2ff2fa3b94c1403c20bc8f26bcefe2ee47396ae487f8f6a057bc531cbf45b"
    );
    let mut joins = Vec::new();
    let mut leaves = Vec::new();
    let mut inputs = std::collections::BTreeSet::new();
    let mut edits = Vec::new();
    for frame in &journal.frames {
        for event in &frame.events {
            match event {
                ReplayEvent::Join {
                    peer,
                    player,
                    entity,
                } => {
                    assert_eq!(*player, identity.unwrap().0);
                    joins.push((*peer, entity.unwrap()));
                }
                ReplayEvent::Leave { peer } => leaves.push(*peer),
                ReplayEvent::Input { peer, .. } => {
                    inputs.insert(*peer);
                }
                ReplayEvent::Patch { .. } => edits.push(frame.tick),
                ReplayEvent::Restore { .. } => panic!("expected a sparse health patch"),
            }
        }
    }
    let peers = [PeerId(1), PeerId(2), PeerId(4)];
    assert_eq!(joins, peers.into_iter().zip(avatars).collect::<Vec<_>>());
    assert_eq!(leaves, peers[..2]);
    assert_eq!(inputs, peers.into_iter().collect());
    assert_eq!(edits, patches);
    let result = verify_and_bisect_replay(&journal);
    assert!(result.verified, "{result:?}");
    assert_eq!(result.ticks_verified, host.tick);

    let last = *edits.last().unwrap();
    let frame = journal.frames.iter_mut().find(|f| f.tick == last).unwrap();
    frame
        .events
        .retain(|e| !matches!(e, ReplayEvent::Patch { .. }));
    let changed = verify_and_bisect_replay(&journal);
    assert!(!changed.verified);
    assert_eq!(changed.first_divergent_tick, Some(last));
    assert_eq!(changed.ticks_verified, last - 1);
}
