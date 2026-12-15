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
