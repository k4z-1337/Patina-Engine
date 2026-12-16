#![cfg(all(feature = "quic", not(target_family = "wasm")))]
#![forbid(unsafe_code)]

use engine_net::{
    CertSha256Pin, MAX_DATAGRAM_BYTES, MoveInput2d, NET_API_VERSION, NetReplayJournal,
    PinnedInviteCode, QuicClientAdapter, QuicClientConfig, SessionClient, SessionEvent,
    SessionTarget, SnapshotDelta, TransportAdapter, TransportEvent, verify_and_bisect_replay,
};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn http_get(addr: &str, path: &str) -> String {
    let mut stream = TcpStream::connect(addr).expect("connect metrics HTTP server");
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).unwrap();
    let mut buf = String::new();
    stream.read_to_string(&mut buf).unwrap();
    buf
}

/// The session target the server's ready line advertises.
fn session_target(ready: &serde_json::Value) -> SessionTarget {
    let session = &ready["session"];
    assert_eq!(session["protocol_version"], NET_API_VERSION);
    let hash = |key: &str| u64::from_str_radix(session[key].as_str().unwrap(), 16).unwrap();
    SessionTarget {
        schema_hash: hash("schema_hash"),
        content_hash: hash("content_hash"),
        mode_id: u8::try_from(session["mode_id"].as_u64().unwrap()).unwrap(),
    }
}

/// Complete the session handshake with the subprocess within 5 s.
fn join(ready: &serde_json::Value, client: &mut QuicClientAdapter) -> SessionClient {
    let mut session = SessionClient::new(session_target(ready), b"player".to_vec(), [3; 16]);
    let mut events = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline && !session.is_active() {
        session.poll(client, 0, &mut events);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(session.is_active(), "not welcomed: {events:?}");
    let welcomed = events
        .iter()
        .find_map(|e| match e {
            SessionEvent::Welcomed {
                controlled_entity, ..
            } => Some(*controlled_entity),
            _ => None,
        })
        .expect("Welcome event");
    assert!(welcomed.is_some(), "the server names the player's avatar");
    session
}

#[test]
fn dedicated_server_subprocess_serves_encrypted_quic_prometheus_metrics_and_verified_replay() {
    let exe = env!("CARGO_BIN_EXE_patina-net-server");
    let replay_path = std::env::temp_dir().join(format!(
        "patina_dedicated_replay_{}.json",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&replay_path);

    let mut child = Command::new(exe)
        .args([
            "--bind",
            "127.0.0.1:0",
            "--metrics-bind",
            "127.0.0.1:0",
            "--preset",
            "coop",
            "--dev-loopback-cert",
            // 5 s at 60 Hz: the server must outlive the QUIC handshake and metrics scrapes below,
            // which take far longer on slow CI runners than on a desktop.
            "--max-ticks",
            "300",
            "--export-replay",
            replay_path.to_str().unwrap(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn dedicated_server example");

    let stdout = child.stdout.take().expect("child stdout");
    let mut reader = BufReader::new(stdout);
    let mut ready_line = String::new();
    reader
        .read_line(&mut ready_line)
        .expect("read dedicated_server ready JSON");
    let ready: serde_json::Value =
        serde_json::from_str(ready_line.trim()).expect("parse ready JSON");
    assert_eq!(ready["event"], "patina_dedicated_ready");
    assert_eq!(ready["alpn"], "patina-1");
    assert_eq!(ready["authenticator"], "allow_all_local_dev");
    assert_eq!(ready["allow_unencrypted"], false);

    let invite = PinnedInviteCode::parse_uri(ready["invite_uri"].as_str().unwrap())
        .expect("parse server invite URI");
    let metrics_addr = ready["metrics_addr"].as_str().unwrap().to_owned();

    // Connect a real encrypted QUIC TLS 1.3 client to the live OS subprocess.
    let mut client = QuicClientAdapter::connect(QuicClientConfig {
        server_addr: invite.addr,
        server_name: invite.server_name,
        pinned_cert_sha256: invite.cert_pin,
        max_datagram_bytes: MAX_DATAGRAM_BYTES,
    })
    .expect("connect QUIC client to dedicated_server subprocess");
    let mut session = join(&ready, &mut client);

    // Send 8 encrypted inputs and receive live SnapshotDeltas from the separate OS process.
    let mut snaps_rx = 0u32;
    let mut evs = Vec::new();
    for tick in 1..=8u64 {
        let inp = MoveInput2d {
            tick,
            axis_x: 127,
            axis_y: 0,
            actions: 0,
        };
        let _ = session.send_input(&mut client, tick, inp.encode().unwrap());
        std::thread::sleep(Duration::from_millis(12));
        session.poll(&mut client, tick * 16, &mut evs);
        for ev in evs.drain(..) {
            if let SessionEvent::State { payload, .. } = ev
                && SnapshotDelta::decode(&payload).is_ok()
            {
                snaps_rx = snaps_rx.saturating_add(1);
            }
        }
    }

    // Scrape live Prometheus /metrics, JSON /metrics.json, and confirm 404 on unknown route.
    let prom = http_get(&metrics_addr, "/metrics");
    assert!(prom.starts_with("HTTP/1.1 200 OK"), "prom response: {prom}");
    assert!(prom.contains("patina_net_active_peers 1"));
    assert!(prom.contains("patina_net_tick_us{quantile=\"0.99\"}"));
    assert!(prom.lines().any(|s| s == "patina_net_journal_paused 0"));
    assert!(
        prom.lines()
            .any(|s| s == "patina_net_journal_missed_ticks_total 0")
    );

    let json_resp = http_get(&metrics_addr, "/metrics.json");
    assert!(json_resp.starts_with("HTTP/1.1 200 OK"));
    let metrics: serde_json::Value =
        serde_json::from_str(json_resp.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(metrics["active_peers"], 1);
    let completed = metrics["ticks_completed"].as_u64().unwrap();
    assert!((1..=300).contains(&completed));
    let coverage = &metrics["journal"];
    assert_eq!(coverage["paused"], false);
    assert_eq!(coverage["missed_ticks"], 0);
    assert_eq!(coverage["checkpoint_failures"], 0);
    assert_eq!(coverage["event_overflows"], 0);
    assert_eq!(coverage["first_tick"], 1);
    assert_eq!(coverage["last_tick"], completed);

    let not_found = http_get(&metrics_addr, "/admin");
    assert!(not_found.starts_with("HTTP/1.1 404 Not Found"));

    // Wait for clean exit and verify exported replay journal!
    let deadline = Instant::now() + Duration::from_secs(15);
    let status = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break st;
        }
        assert!(Instant::now() < deadline, "dedicated_server timed out");
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!(status.success(), "dedicated_server exited with {status}");
    assert_eq!(reader.read_line(&mut ready_line).unwrap(), 0);
    assert!(
        snaps_rx >= 1,
        "expected >= 1 encrypted SnapshotDelta from subprocess"
    );

    let raw_journal = std::fs::read_to_string(&replay_path).expect("read exported replay journal");
    let _ = std::fs::remove_file(&replay_path);
    let journal = NetReplayJournal::from_json_str(&raw_journal).expect("parse replay journal");
    assert_eq!(journal.frames.len(), 300);
    assert_eq!(journal.frames.front().unwrap().tick, 1);
    assert_eq!(journal.frames.back().unwrap().tick, 300);
    let bisect = verify_and_bisect_replay(&journal);
    assert!(
        bisect.verified,
        "exported subprocess replay failed deterministic verification: {bisect:?}"
    );
}

/// A running server, killed and reaped when dropped: an unbounded server outlives a failed
/// assertion otherwise, and holds the test's output pipe open forever.
struct Server(std::process::Child);

impl std::ops::Deref for Server {
    type Target = std::process::Child;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for Server {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Start an unbounded server (`--max-ticks 0`) and return it with its parsed ready line.
fn spawn_unbounded(extra: &[&str]) -> (Server, serde_json::Value) {
    spawn_with_cert("--dev-loopback-cert", extra)
}

fn spawn_with_cert(cert: &str, extra: &[&str]) -> (Server, serde_json::Value) {
    let mut child = spawn_server(cert, extra, Stdio::inherit());
    let ready = read_ready(&mut child);
    (child, ready)
}

fn spawn_server(cert: &str, extra: &[&str], stderr: Stdio) -> Server {
    let child = Command::new(env!("CARGO_BIN_EXE_patina-net-server"))
        .args([
            "--bind",
            "127.0.0.1:0",
            "--metrics-bind",
            "127.0.0.1:0",
            "--preset",
            "coop",
            cert,
            "--max-ticks",
            "0",
        ])
        .args(extra)
        .stdout(Stdio::piped())
        .stderr(stderr)
        .spawn()
        .expect("spawn patina-net-server");
    Server(child)
}

fn read_ready(child: &mut Server) -> serde_json::Value {
    let stdout = child.stdout.take().unwrap().take(64 * 1024 + 1);
    let (send, receive) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut line = String::new();
        let result = BufReader::new(stdout).read_line(&mut line).map(|_| line);
        let _ = send.send(result);
    });
    let line = receive
        .recv_timeout(Duration::from_secs(10))
        .expect("server startup timed out")
        .expect("read ready JSON");
    assert!(line.len() <= 64 * 1024, "oversized server ready line");
    serde_json::from_str(line.trim()).expect("parse ready JSON")
}

mod ticket_file {
    use super::*;
    use engine_net::{PeerId, PlayerId, RejectCode, ServerMetricsSnapshot};
    use serde_json::Value;
    use std::fs;
    use std::path::{Path, PathBuf};

    fn random<const N: usize>() -> [u8; N] {
        let mut bytes = [0; N];
        getrandom::getrandom(&mut bytes).unwrap();
        bytes
    }

    fn hex(bytes: &[u8]) -> String {
        use std::fmt::Write as _;
        let mut text = String::new();
        for byte in bytes {
            write!(text, "{byte:02x}").unwrap();
        }
        text
    }

    struct TicketFile(PathBuf);

    impl TicketFile {
        fn new(player: PlayerId, ticket: &[u8]) -> Self {
            let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
                .join(format!("tickets-{}", hex(&random::<16>())));
            let mut options = fs::OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            let mut file = options.open(&path).unwrap();
            let guard = Self(path);
            writeln!(file, "{}\t{}", player.0, hex(ticket)).unwrap();
            guard
        }
    }

    impl Drop for TicketFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn connect(ready: &Value) -> QuicClientAdapter {
        let invite = PinnedInviteCode::parse_uri(ready["invite_uri"].as_str().unwrap()).unwrap();
        QuicClientAdapter::connect(QuicClientConfig {
            server_addr: invite.addr,
            server_name: invite.server_name,
            pinned_cert_sha256: invite.cert_pin,
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
        })
        .unwrap()
    }

    /// Require a live welcome and an authoritative snapshot for that player's avatar.
    fn admitted(ready: &Value, session: &mut SessionClient) -> (QuicClientAdapter, u64) {
        let mut client = connect(ready);
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut events = Vec::new();
        loop {
            session.poll(&mut client, 0, &mut events);
            for event in events.drain(..) {
                match event {
                    SessionEvent::Welcomed { .. } => {}
                    SessionEvent::Rejected { .. } | SessionEvent::Disconnected { .. } => {
                        panic!("expected admission")
                    }
                    SessionEvent::State { tick, payload } => {
                        assert!(session.is_active());
                        let player = session.session().player_id.unwrap();
                        let entity = session.session().controlled_entity.unwrap();
                        let snapshot = SnapshotDelta::decode(&payload).unwrap();
                        if snapshot
                            .upserts
                            .iter()
                            .any(|s| s.id == entity && s.owner == Some(player))
                        {
                            return (client, tick);
                        }
                    }
                }
            }
            assert!(Instant::now() < deadline, "no owned avatar snapshot");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn refused(ready: &Value, ticket: Vec<u8>) {
        let mut client = connect(ready);
        let mut session = SessionClient::new(session_target(ready), ticket, random());
        let mut events = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut rejected = false;
        loop {
            session.poll(&mut client, 0, &mut events);
            for event in events.drain(..) {
                match event {
                    SessionEvent::Rejected { code, detail } => {
                        assert_eq!(code, Some(RejectCode::AuthRefused));
                        assert!(detail == "Ticket not accepted.");
                        rejected = true;
                    }
                    SessionEvent::Disconnected { .. } => {
                        // SessionClient recovers the rejection from the close if it arrived first.
                        assert!(rejected && !session.is_active());
                        return;
                    }
                    _ => panic!("unlisted ticket was admitted"),
                }
            }
            assert!(Instant::now() < deadline, "no disconnect after refusal");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    const STDERR_LIMIT: u64 = 64 * 1024;

    struct StderrCapture {
        bytes: Vec<u8>,
        total: u64,
    }

    // Bound what we keep, but always drain through EOF. Closing the read
    // end early can break a server write or leave it blocked on a full pipe.
    fn read_stderr(mut stderr: impl Read) -> std::io::Result<StderrCapture> {
        let mut bytes = Vec::new();
        stderr.by_ref().take(STDERR_LIMIT).read_to_end(&mut bytes)?;
        let discarded = std::io::copy(&mut stderr, &mut std::io::sink())?;
        let total = u64::try_from(bytes.len())
            .ok()
            .and_then(|kept| kept.checked_add(discarded))
            .ok_or_else(|| std::io::Error::other("stderr length overflow"))?;
        Ok(StderrCapture { bytes, total })
    }

    fn capture_stderr(
        stderr: impl Read + Send + 'static,
    ) -> std::sync::mpsc::Receiver<std::io::Result<StderrCapture>> {
        let (send, capture) = std::sync::mpsc::sync_channel(1);
        std::thread::spawn(move || {
            let _ = send.send(read_stderr(stderr));
        });
        capture
    }

    // Every passing run checks the complete stream. Never format captured
    // bytes or credentials in a failure, even when the server is too noisy.
    fn check_stderr(
        capture: std::sync::mpsc::Receiver<std::io::Result<StderrCapture>>,
        secrets: &[&[u8]],
    ) {
        let stderr = capture
            .recv_timeout(Duration::from_secs(5))
            .expect("server stderr did not close")
            .expect("read server stderr");
        assert!(
            stderr.total <= STDERR_LIMIT,
            "server stderr truncated ({} bytes total, {} retained, limit {STDERR_LIMIT})",
            stderr.total,
            stderr.bytes.len()
        );
        for &value in secrets {
            let encoded = hex(value);
            assert!(!stderr.bytes.windows(value.len()).any(|w| w == value));
            assert!(
                !stderr
                    .bytes
                    .windows(encoded.len())
                    .any(|w| w.eq_ignore_ascii_case(encoded.as_bytes()))
            );
        }
    }

    #[test]
    fn stderr_capture_counts_exact_and_oversized_streams() {
        for size in [
            0,
            STDERR_LIMIT - 1,
            STDERR_LIMIT,
            STDERR_LIMIT + 1,
            STDERR_LIMIT * 4,
        ] {
            let capture = read_stderr(std::io::repeat(0).take(size)).unwrap();
            assert_eq!(capture.total, size);
            assert_eq!(
                u64::try_from(capture.bytes.len()).unwrap(),
                size.min(STDERR_LIMIT)
            );
        }
    }

    #[test]
    #[should_panic(
        expected = "server stderr truncated (65537 bytes total, 65536 retained, limit 65536)"
    )]
    fn stderr_capture_rejects_even_one_discarded_byte() {
        let capture = capture_stderr(std::io::repeat(0).take(STDERR_LIMIT + 1));
        check_stderr(capture, &[]);
    }

    #[test]
    fn stderr_capture_keeps_the_pipe_open_until_eof() {
        oversized_stderr_pipe(false);
    }

    #[test]
    fn stderr_capture_drains_even_with_another_reader_open() {
        oversized_stderr_pipe(true);
    }

    fn oversized_stderr_pipe(duplicate: bool) {
        let (reader, mut writer) = std::io::pipe().unwrap();
        // A duplicate keeps writes blocked instead of returning BrokenPipe
        // if the capture thread exits before the writer has finished.
        let guard = duplicate.then(|| reader.try_clone().unwrap());
        let capture = capture_stderr(reader);
        let (send, done) = std::sync::mpsc::sync_channel(1);
        let size = STDERR_LIMIT * 64;
        std::thread::spawn(move || {
            let result = std::io::copy(&mut std::io::repeat(0).take(size), &mut writer);
            drop(writer);
            let _ = send.send(result);
        });
        let result = done.recv_timeout(Duration::from_secs(3));
        drop(guard);
        assert_eq!(
            result
                .expect("stderr writer blocked")
                .expect("stderr pipe closed early"),
            size
        );
        let capture = capture
            .recv_timeout(Duration::from_secs(3))
            .expect("stderr did not drain")
            .unwrap();
        assert_eq!(capture.total, size);
        assert_eq!(u64::try_from(capture.bytes.len()).unwrap(), STDERR_LIMIT);
    }

    #[test]
    fn pinned_quic_refuses_unlisted_tickets_and_resumes_the_listed_player() {
        let player = PlayerId(9_007_199_254_740_993);
        let ticket = random::<32>();
        let mut unknown = ticket;
        unknown[31] ^= 1;
        {
            // The same unlisted ticket is admitted by the explicit local development default.
            let mut server = spawn_server("--dev-loopback-cert", &[], Stdio::piped());
            let capture = capture_stderr(server.stderr.take().unwrap());
            let ready = read_ready(&mut server);
            assert!(ready["authenticator"] == "allow_all_local_dev");
            let mut control =
                SessionClient::new(session_target(&ready), unknown.to_vec(), random());
            admitted(&ready, &mut control);
            let control_secret = control.session().resume_secret.unwrap();
            drop(server);
            check_stderr(capture, &[&unknown, &control_secret]);
        }

        let file = TicketFile::new(player, &ticket);
        let mut server = spawn_server(
            "--dev-loopback-cert",
            &["--ticket-file", file.0.to_str().unwrap()],
            Stdio::piped(),
        );
        // Drain from startup through the final resume so a full pipe cannot stall the server.
        let capture = capture_stderr(server.stderr.take().unwrap());
        let ready = read_ready(&mut server);
        assert!(ready["authenticator"] == "ticket_file");
        assert!(!ready.to_string().contains(&hex(&ticket)));
        refused(&ready, unknown.to_vec());
        refused(&ready, Vec::new());
        let target = session_target(&ready);
        let mut first = SessionClient::new(target, ticket.to_vec(), random());
        let (mut client, tick) = admitted(&ready, &mut first);
        let first = first.session();
        assert_eq!(first.player_id, Some(player));
        assert_eq!(first.replication_epoch, 1);
        let secret = first.resume_secret.unwrap();
        let addr = ready["metrics_addr"].as_str().unwrap();
        let metrics = |path| {
            let response = http_get(addr, path);
            assert!(response.starts_with("HTTP/1.1 200 OK"));
            for value in [hex(&ticket), hex(&unknown), hex(&secret)] {
                assert!(!response.contains(&value));
            }
            response
        };
        let wait_peers = |count| {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                let response = metrics("/metrics.json");
                let body = response.split_once("\r\n\r\n").unwrap().1;
                let snapshot: ServerMetricsSnapshot = serde_json::from_str(body).unwrap();
                if snapshot.active_peers == count {
                    return snapshot.per_peer;
                }
                assert!(Instant::now() < deadline, "expected {count} active peers");
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        assert_eq!(wait_peers(1)[0].player_id, player.0);
        assert!(metrics("/metrics").contains("patina_net_active_peers 1"));
        client.disconnect(PeerId(1), "leaving");
        // The server creates the resume record only once it observes the disconnect.
        assert!(wait_peers(0).is_empty());
        let mut resumed = SessionClient::resuming(target, secret, random());
        let (_connection, next_tick) = admitted(&ready, &mut resumed);
        let resumed = resumed.session();
        assert!(next_tick > tick);
        assert_eq!(resumed.player_id, Some(player));
        assert_eq!(resumed.session_id.unwrap(), first.session_id.unwrap());
        assert_eq!(resumed.replication_epoch, 2);
        assert!(resumed.resume_secret.is_some_and(|next| next != secret));
        assert_ne!(resumed.controlled_entity, first.controlled_entity);
        let peers = wait_peers(1);
        assert_eq!(peers[0].player_id, player.0);
        assert_eq!(peers[0].entity_id, resumed.controlled_entity.unwrap().0);

        drop(server); // Kill and reap before waiting for EOF on the child's pipe.
        let next_secret = resumed.resume_secret.unwrap();
        check_stderr(capture, &[&ticket, &unknown, &secret, &next_secret]);
    }
}

#[cfg(unix)]
fn wait_exit(child: &mut std::process::Child, within: Duration) -> std::process::ExitStatus {
    let deadline = Instant::now() + within;
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            return status;
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            panic!("patina-net-server did not exit within {within:?}");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[cfg(unix)]
#[test]
fn patina_net_server_exports_verified_replay_on_sigterm() {
    let replay_path =
        std::env::temp_dir().join(format!("patina_sigterm_replay_{}.json", std::process::id()));
    let _ = std::fs::remove_file(&replay_path);
    let (mut child, ready) = spawn_unbounded(&["--export-replay", replay_path.to_str().unwrap()]);
    let invite = PinnedInviteCode::parse_uri(ready["invite_uri"].as_str().unwrap()).unwrap();
    let mut client = QuicClientAdapter::connect(QuicClientConfig {
        server_addr: invite.addr,
        server_name: invite.server_name,
        pinned_cert_sha256: invite.cert_pin,
        max_datagram_bytes: MAX_DATAGRAM_BYTES,
    })
    .expect("connect QUIC client");
    let mut session = join(&ready, &mut client);
    let mut events = Vec::new();
    for tick in 1..=10u64 {
        let input = MoveInput2d {
            tick,
            axis_x: 64,
            axis_y: 0,
            actions: 0,
        };
        let _ = session.send_input(&mut client, tick, input.encode().unwrap());
        std::thread::sleep(Duration::from_millis(17));
        session.poll(&mut client, tick * 17, &mut events);
        events.clear();
    }
    // `kill` keeps this test free of unsafe FFI.
    let sent = Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .unwrap();
    assert!(sent.success());
    let status = wait_exit(&mut child, Duration::from_secs(2));
    assert!(status.success(), "SIGTERM exit status {status}");

    let raw = std::fs::read_to_string(&replay_path).expect("replay written on SIGTERM");
    let _ = std::fs::remove_file(&replay_path);
    let journal = NetReplayJournal::from_json_str(&raw).expect("parse replay journal");
    assert!(
        journal.frames.len() >= 10,
        "{} frames",
        journal.frames.len()
    );
    // The client joined after the first frame, so the journal carries it as a join.
    assert!(journal.frames.iter().any(|f| {
        f.events
            .iter()
            .any(|e| matches!(e, engine_net::ReplayEvent::Join { .. }))
    }));
    let bisect = verify_and_bisect_replay(&journal);
    assert!(bisect.verified, "{bisect:?}");
}

#[test]
fn metrics_endpoint_serves_while_another_client_idles() {
    let (mut child, ready) = spawn_unbounded(&[]);
    let metrics_addr = ready["metrics_addr"].as_str().unwrap().to_owned();
    // Hold one connection open without sending a request.
    let _idle = TcpStream::connect(&metrics_addr).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    let started = Instant::now();
    let response = http_get(&metrics_addr, "/metrics");
    let elapsed = started.elapsed();
    let _ = child.kill();
    let _ = child.wait();
    assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
    assert!(response.contains("patina_net_ticks_total"), "{response}");
    assert!(
        elapsed < Duration::from_millis(150),
        "scrape took {elapsed:?} behind an idle client"
    );
}

/// With a browser certificate and a WebTransport path, the server reports the session URL and a
/// pin under the 14-day browser limit, native clients still connect with that pin, and
/// inconsistent flags are refused before anything binds.
#[test]
fn patina_net_server_advertises_webtransport_with_a_browser_certificate() {
    let (mut child, ready) = spawn_with_cert(
        "--dev-browser-cert",
        &[
            "--webtransport-path",
            "/patina",
            "--webtransport-origin",
            "http://127.0.0.1:8080",
        ],
    );
    let port = ready["quic_addr"]
        .as_str()
        .unwrap()
        .rsplit(':')
        .next()
        .unwrap()
        .to_owned();
    assert_eq!(
        ready["webtransport_url"],
        format!("https://localhost:{port}/patina")
    );
    assert_eq!(ready["webtransport_origins"][0], "http://127.0.0.1:8080");
    // No WebSocket fallback is bound, so none admits these origins.
    assert_eq!(ready["ws_fallback_addr"], serde_json::Value::Null);
    assert_eq!(ready["ws_origins"], serde_json::json!([]));
    let pin = ready["cert_sha256"].as_str().unwrap();
    assert_eq!(pin.len(), 64);
    let not_after = ready["cert_not_after_unix"].as_u64().unwrap();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    assert!(not_after > now && not_after - now <= 14 * 24 * 60 * 60);

    let mut client = QuicClientAdapter::connect(QuicClientConfig {
        server_addr: ready["quic_addr"].as_str().unwrap().to_owned(),
        server_name: "localhost".into(),
        pinned_cert_sha256: CertSha256Pin::from_hex(pin).unwrap(),
        max_datagram_bytes: MAX_DATAGRAM_BYTES,
    })
    .expect("native client pins the browser certificate");
    let mut events = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline
        && !events
            .iter()
            .any(|e| matches!(e, TransportEvent::Connected { .. }))
    {
        client.poll(0, &mut events);
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        events
            .iter()
            .any(|e| matches!(e, TransportEvent::Connected { .. }))
    );
    drop(client);
    let _ = child.kill();
    let _ = child.wait();

    for bad in [
        &["--dev-browser-cert", "--webtransport-path", "/patina"][..],
        &[
            "--dev-loopback-cert",
            "--webtransport-path",
            "/patina",
            "--webtransport-origin",
            "http://127.0.0.1:8080",
        ],
        &["--dev-loopback-cert", "--dev-browser-cert"],
        &["--dev-browser-cert", "--webtransport-path", "patina"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_patina-net-server"))
            .args(["--bind", "127.0.0.1:0"])
            .args(bad)
            .output()
            .unwrap();
        assert!(!output.status.success(), "{bad:?} should be refused");
        assert!(output.stdout.is_empty(), "{bad:?} must not report ready");
    }
}

/// HTTP status of a raw WebSocket upgrade to `addr`, with `Origin: origin` if given.
fn ws_upgrade_status(addr: &str, origin: Option<&str>) -> u16 {
    use std::io::{Read, Write};
    let mut tcp = std::net::TcpStream::connect(addr).unwrap();
    let origin = origin.map_or(String::new(), |o| format!("Origin: {o}\r\n"));
    write!(
        tcp,
        "GET / HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\
         Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n{origin}\r\n"
    )
    .unwrap();
    tcp.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut response = Vec::new();
    let mut buf = [0u8; 512];
    while !response.windows(4).any(|w| w == b"\r\n\r\n") {
        let n = tcp.read(&mut buf).expect("upgrade response");
        assert!(n > 0, "closed before responding");
        response.extend_from_slice(&buf[..n]);
    }
    String::from_utf8_lossy(&response)
        .split(' ')
        .nth(1)
        .unwrap()
        .parse()
        .unwrap()
}

/// The WebSocket fallback admits browsers only from the WebTransport page origins unless
/// `--ws-origin` says otherwise, admits native clients (no `Origin`) unless
/// `--ws-require-origin`, and origin flags without a fallback are refused.
#[test]
fn patina_net_server_websocket_fallback_checks_browser_origins() {
    let page = "http://127.0.0.1:8080";
    let (mut child, ready) = spawn_with_cert(
        "--dev-browser-cert",
        &[
            "--webtransport-path",
            "/patina",
            "--webtransport-origin",
            page,
            "--ws-fallback-bind",
            "127.0.0.1:0",
        ],
    );
    assert_eq!(ready["ws_origins"], serde_json::json!([page]));
    assert_eq!(ready["ws_require_origin"], false);
    let ws = ready["ws_fallback_addr"].as_str().unwrap().to_owned();
    assert_eq!(ws_upgrade_status(&ws, Some("https://evil.example")), 403);
    assert_eq!(ws_upgrade_status(&ws, Some(page)), 101);
    assert_eq!(ws_upgrade_status(&ws, None), 101);
    let _ = child.kill();
    let _ = child.wait();

    let (mut child, ready) = spawn_unbounded(&[
        "--ws-fallback-bind",
        "127.0.0.1:0",
        "--ws-origin",
        "https://game.example",
        "--ws-require-origin",
    ]);
    assert_eq!(
        ready["ws_origins"],
        serde_json::json!(["https://game.example"])
    );
    let ws = ready["ws_fallback_addr"].as_str().unwrap().to_owned();
    assert_eq!(ws_upgrade_status(&ws, None), 403);
    assert_eq!(ws_upgrade_status(&ws, Some("https://game.example")), 101);
    let _ = child.kill();
    let _ = child.wait();

    for bad in [
        &["--ws-origin", "https://game.example"][..],
        &["--ws-require-origin"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_patina-net-server"))
            .args(["--bind", "127.0.0.1:0", "--dev-loopback-cert"])
            .args(bad)
            .output()
            .unwrap();
        assert!(!output.status.success(), "{bad:?} should be refused");
        assert!(output.stdout.is_empty(), "{bad:?} must not report ready");
    }
}
