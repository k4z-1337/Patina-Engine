//! Manual local measurement. Run on the same machine and compare identical
//! release builds with only the QUIC provider and key exchange differing.
use super::*;
use crate::{MoveInput2d, SessionMessage};
use std::time::{Duration, Instant};

fn ns(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap()
}

fn connect(server: &mut QuicServerAdapter, pin: CertSha256Pin) -> (QuicClientAdapter, u64) {
    let cfg = QuicClientConfig {
        server_addr: server.local_addr().to_string(),
        server_name: "localhost".into(),
        pinned_cert_sha256: pin,
        max_datagram_bytes: MAX_DATAGRAM_BYTES,
    };
    let start = Instant::now();
    let client = QuicClientAdapter::connect(cfg).unwrap();
    let ready = ns(start);
    let mut events = Vec::new();
    loop {
        server.poll(0, &mut events);
        if events
            .drain(..)
            .any(|e| matches!(e, TransportEvent::Connected { .. }))
        {
            return (client, ready);
        }
        assert!(start.elapsed() < Duration::from_secs(5));
        std::thread::yield_now();
    }
}

fn connection(client: &QuicClientAdapter) -> quinn::Connection {
    lock_or_recover(&client.peers)
        .values()
        .next()
        .unwrap()
        .conn
        .clone()
}

#[test]
#[ignore = "manual pinned loopback timing, run in release mode with one test thread"]
fn measure_quic_connect() {
    let (mut server, pin) = loopback_server();
    for index in 0..55 {
        // A fresh config on every iteration prevents session resumption.
        let (client, elapsed) = connect(&mut server, pin);
        // Let ACKs and post-handshake packets arrive. No application
        // traffic or close frames are included. Bytes exclude IP/UDP headers.
        std::thread::sleep(Duration::from_millis(50));
        let stats = connection(&client).stats();
        if index >= 5 {
            println!(
                "CONNECT {elapsed} {} {} {} {}",
                stats.udp_tx.bytes,
                stats.udp_rx.bytes,
                stats.udp_tx.datagrams,
                stats.udp_rx.datagrams
            );
        }
    }
}

fn input(seq: u32) -> Vec<u8> {
    let tick = u64::from(seq);
    let payload = MoveInput2d {
        tick,
        axis_x: 127,
        ..Default::default()
    }
    .encode()
    .unwrap();
    SessionMessage::InputFrame { seq, tick, payload }
        .encode()
        .unwrap()
}

#[test]
#[ignore = "manual pinned loopback timing, run in release mode with one test thread"]
fn measure_quic_inputs() {
    let (mut server, pin) = loopback_server();
    let (mut client, _) = connect(&mut server, pin);
    let conn = connection(&client);
    std::thread::sleep(Duration::from_millis(100));
    let mut events = Vec::new();
    for batch in [1_u32, 64] {
        for round in 0..520_u32 {
            let packets: Vec<_> = (0..batch).map(|n| input(1 + round * batch + n)).collect();
            let mut order = packets.iter().collect::<Vec<_>>();
            order.sort_unstable();
            let mut seen = vec![false; packets.len()];
            let before = conn.stats();
            let start = Instant::now();
            for packet in &packets {
                client
                    .send(PeerId(1), Lane::InputUnreliable, packet)
                    .unwrap();
            }
            let mut remaining = batch;
            while remaining != 0 {
                server.poll(0, &mut events);
                for event in events.drain(..) {
                    let TransportEvent::Message {
                        lane: Lane::InputUnreliable,
                        payload,
                        ..
                    } = event
                    else {
                        panic!("unexpected event: {event:?}");
                    };
                    let i = order.binary_search(&&payload).unwrap();
                    assert!(!seen[i], "duplicate datagram");
                    seen[i] = true;
                    remaining -= 1;
                }
                assert!(
                    start.elapsed() < Duration::from_secs(2),
                    "{remaining} datagrams missing"
                );
                std::hint::spin_loop();
            }
            let elapsed = ns(start);
            let after = conn.stats();
            if round >= 20 {
                println!(
                    "INPUT {batch} {} {elapsed} {} {}",
                    u64::try_from(packets[0].len()).unwrap(),
                    after.udp_tx.bytes - before.udp_tx.bytes,
                    after.udp_tx.datagrams - before.udp_tx.datagrams
                );
            }
        }
    }
}
