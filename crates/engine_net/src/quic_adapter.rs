//! Native encrypted `QUIC` (`quinn` + `rustls` TLS 1.3) wire adapter implementing Patina's
//! synchronous [`TransportAdapter`] trait (`#![forbid(unsafe_code)]`, pointer-width clean).
//!
//! Security & architecture guarantees:
//! - **Quarantined async runtime:** `tokio` runs exclusively on a dedicated background OS thread
//!   (`new_current_thread`) behind bounded non-blocking queues. Zero `tokio`, `quinn`, or `rustls`
//!   types appear in the public API, and the crate compiles with zero async dependencies on Wasm.
//! - **TLS 1.3 only, 0-RTT disabled:** `rustls::version::TLS13` enforced; `max_early_data_size = 0`
//!   and `enable_early_data = false` prevent 0-RTT gameplay replay.
//! - **ALPN `patina-1`:** identifies Patina's native framing on the authenticated TLS transcript.
//! - **Explicit SHA-256 certificate pinning:** constant-time comparison against `CertSha256Pin`
//!   plus vetted `rustls::crypto::verify_tls13_signature` — never an "accept any certificate" mode.
//! - **Lane mapping:** `StateUnreliable` / `InputUnreliable` -> QUIC RFC 9221 DATAGRAM frames;
//!   `ControlReliable` / `GameplayReliable` -> bounded length-prefixed QUIC unidirectional streams
//!   (cap checked before allocation).
#![forbid(unsafe_code)]

use crate::lock_or_recover;
use crate::traits::{
    Lane, MAX_DATAGRAM_BYTES, MAX_RELIABLE_MESSAGE_BYTES, NetError, PeerId, TransportAdapter,
    TransportEvent, TransportSecurity, TransportStats,
};
use crate::webtransport_adapter::CertSha256Pin;
use engine_core::digest::sha256_hex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::net::SocketAddr;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

/// Provisional native ALPN identifier negotiated inside the TLS 1.3 handshake.
pub const PATINA_QUIC_ALPN: &[u8] = b"patina-1";

/// Unreliable datagrams waiting for `poll`. Past this, new datagrams are dropped (and counted
/// in `packets_dropped_stale`), as a congested network would drop them; queued connection and
/// reliable events are never evicted to make room.
const MAX_INBOUND_DATAGRAMS: usize = 2048;
/// Reliable message bytes one peer may have waiting for `poll`. Past this, that peer's stream
/// readers wait, so QUIC flow control slows the sender instead of the queue growing or dropping
/// reliable data. A single message is always admitted when the peer has nothing waiting.
const MAX_PENDING_RELIABLE_BYTES_PER_PEER: usize = 4 * MAX_RELIABLE_MESSAGE_BYTES;
const MAX_OUTBOUND_CMDS: usize = 512;
/// Outbound command slots datagrams may not take, so a burst of them never leaves reliable
/// messages or a disconnect without room. Past their share, datagrams are refused with
/// `QueueFull`; they were stale anyway.
const RESERVED_NON_DATAGRAM_CMDS: usize = 128;
/// Outbound command slots reliable messages may not take either, kept for disconnects. A
/// disconnect that still finds the queue full closes its peer directly; see `close_peer_now`.
const RESERVED_CONTROL_CMDS: usize = 32;
/// Each reliable lane is one long-lived unidirectional stream per direction, so a well-behaved
/// peer keeps two open. QUIC flow control caps how many a peer may open, and the reader serves at
/// most this many at once.
const MAX_CONCURRENT_UNI_STREAMS_PER_PEER: u32 = 8;
/// Reliable frames waiting for their lane's stream. A peer that stops reading until this fills is
/// disconnected rather than buffered without limit.
const MAX_QUEUED_RELIABLE_FRAMES: usize = 1024;
/// A connection that has not finished its TLS handshake by then is dropped and its slot freed.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
/// How long a closed connection's reader waits for its WebTransport session to say why it
/// ended, before reporting a plain connection close.
const SESSION_END_WAIT: Duration = Duration::from_millis(250);
/// A reliable message whose bytes have not all arrived this long after its header is dropped,
/// together with the rest of its stream. A stream may idle between messages.
const STREAM_READ_TIMEOUT: Duration = Duration::from_secs(5);
const STREAM_READ_CHUNK_BYTES: usize = 4096;
/// Longest a dropped client waits for the server to acknowledge its close.
const CLIENT_CLOSE_DRAIN: Duration = Duration::from_millis(250);
/// Longest the server waits, on a deliberate disconnect, for the peer to acknowledge the
/// reliable messages queued before it (a `Reject`, say). Closing discards anything the peer
/// has not acknowledged.
const CLOSE_FLUSH_WAIT: Duration = Duration::from_secs(1);
/// Longest close reason from the peer passed on, in bytes. The reason is untrusted text.
const MAX_REPORTED_CLOSE_REASON_BYTES: usize = 256;

/// A live connection. A server entry owns its peer-slot permit, so removing the entry is what
/// frees the slot, exactly once whichever side closed first.
struct PeerEntry {
    conn: quinn::Connection,
    wire: Wire,
    /// For a WebTransport peer: closes its session with a reason before the connection closes.
    session_close: Option<tokio::sync::mpsc::Sender<String>>,
    reliable: ReliableLanes,
    _slot: Option<tokio::sync::OwnedSemaphorePermit>,
}

/// Closes one peer's connection with a reason. A WebTransport peer hears the reason in a session
/// close first, as on a deliberate disconnect.
#[derive(Clone)]
struct PeerCloser {
    conn: quinn::Connection,
    session_close: Option<tokio::sync::mpsc::Sender<String>>,
}

impl PeerCloser {
    fn close(&self, reason: &str) {
        if let Some(session_close) = &self.session_close {
            match session_close.try_send(reason.to_owned()) {
                // Sent, or a session close is already under way: let it drain.
                Ok(()) | Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => return,
                Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {}
            }
        }
        self.conn.close(0u32.into(), reason.as_bytes());
    }
}

/// The sending side of a connection's reliable lanes: one long-lived unidirectional stream per
/// lane, opened on first use and written in order by its own task.
#[derive(Default)]
struct ReliableLanes {
    writers: [Option<tokio::sync::mpsc::Sender<Vec<u8>>>; 2],
    tasks: [Option<tokio::task::JoinHandle<()>>; 2],
}

impl ReliableLanes {
    /// Queue one framed message on `lane`'s stream. Must run inside the I/O runtime. Fails with
    /// the reason to close the peer when the lane's queue is full (the peer stopped reading) or
    /// its stream has failed; either way, later messages on the lane could never arrive.
    fn send(
        &mut self,
        closer: &PeerCloser,
        wire: Wire,
        lane: Lane,
        frame: Vec<u8>,
    ) -> Result<(), &'static str> {
        let index = usize::from(lane == Lane::GameplayReliable);
        if self.writers[index].is_none() {
            let (tx, rx) = tokio::sync::mpsc::channel(MAX_QUEUED_RELIABLE_FRAMES);
            self.tasks[index] = Some(tokio::spawn(run_lane_writer(closer.clone(), wire, rx)));
            self.writers[index] = Some(tx);
        }
        let Some(writer) = &self.writers[index] else {
            return Err(RELIABLE_LANE_FAILED_REASON);
        };
        match writer.try_send(frame) {
            Ok(()) => Ok(()),
            Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => Err(RELIABLE_BACKLOG_REASON),
            Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
                Err(RELIABLE_LANE_FAILED_REASON)
            }
        }
    }

    /// Take no more messages. Returns the lane writers, which write what is queued, finish
    /// their streams and end once the peer has acknowledged it all (or the stream fails).
    fn finish(&mut self) -> Vec<tokio::task::JoinHandle<()>> {
        self.writers = Default::default();
        self.tasks.iter_mut().filter_map(Option::take).collect()
    }
}

/// Write one lane's frames, in order, onto a single unidirectional stream.
/// If the stream fails, the lane can deliver nothing more, so the peer is closed.
async fn run_lane_writer(
    closer: PeerCloser,
    wire: Wire,
    mut frames: tokio::sync::mpsc::Receiver<Vec<u8>>,
) {
    let written = async {
        let mut stream = closer.conn.open_uni().await.ok()?;
        if let Wire::WebTransport { session } = wire {
            let header = crate::webtransport_server::uni_stream_header(session).ok()?;
            stream.write_all(&header).await.ok()?;
        }
        while let Some(frame) = frames.recv().await {
            stream.write_all(&frame).await.ok()?;
        }
        stream.finish().ok()?;
        // Wait until the peer has acknowledged every frame, so a close that follows does not
        // discard them. A stopped stream or a lost connection ends the wait.
        let _ = stream.stopped().await;
        Some(())
    };
    if written.await.is_none() {
        frames.close();
        closer.close(RELIABLE_LANE_FAILED_REASON);
    }
}

/// Test only: write the start of a 500-byte reliable message and nothing more, then wait for
/// the peer to stop the stream, as a reader with a deadline must.
#[cfg(feature = "test-hooks")]
async fn open_stalled_stream(
    conn: quinn::Connection,
    wire: Wire,
    stopped: Arc<std::sync::atomic::AtomicU64>,
) {
    let Ok(mut stream) = conn.open_uni().await else {
        return;
    };
    let mut start = Vec::new();
    if let Wire::WebTransport { session } = wire {
        let Ok(header) = crate::webtransport_server::uni_stream_header(session) else {
            return;
        };
        start.extend_from_slice(&header);
    }
    start.push(Lane::GameplayReliable.to_wire());
    start.extend_from_slice(&500u32.to_le_bytes());
    start.extend_from_slice(&[0x5a; 10]);
    if stream.write_all(&start).await.is_err() {
        return;
    }
    if matches!(stream.stopped().await, Ok(Some(_))) {
        stopped.fetch_add(1, Ordering::AcqRel);
    }
}

/// `[lane u8][len u32 LE][payload]`
fn reliable_frame(lane: Lane, payload: &[u8]) -> Option<Vec<u8>> {
    let len = u32::try_from(payload.len()).ok()?;
    let mut frame = Vec::with_capacity(5 + payload.len());
    frame.push(lane.to_wire());
    frame.extend_from_slice(&len.to_le_bytes());
    frame.extend_from_slice(payload);
    Some(frame)
}

/// Reason given when a peer's reliable queue overflows.
const RELIABLE_BACKLOG_REASON: &str = "reliable send queue full: the peer stopped reading";
/// Reason given when a reliable lane's stream fails while the connection is up, for instance
/// because the peer stopped it.
const RELIABLE_LANE_FAILED_REASON: &str = "reliable lane stream failed";

/// How a peer's lanes map onto its connection.
#[derive(Clone, Copy)]
enum Wire {
    /// ALPN `patina-1`: bare datagrams and uni streams.
    Native,
    /// ALPN `h3`: one WebTransport session (see `webtransport_server`).
    WebTransport { session: u64 },
}

type PeerMap = Arc<Mutex<BTreeMap<PeerId, PeerEntry>>>;

/// Queue `cmd`, refusing a datagram, then a reliable message, when only the slots reserved for
/// what comes after it are left.
fn enqueue(
    tx: &tokio::sync::mpsc::Sender<IoCmd>,
    cmd: IoCmd,
    peer: PeerId,
    lane: Lane,
) -> Result<(), NetError> {
    let reserved = if lane.is_reliable() {
        RESERVED_CONTROL_CMDS
    } else {
        RESERVED_NON_DATAGRAM_CMDS
    };
    if tx.capacity() <= reserved {
        return Err(NetError::QueueFull {
            lane,
            capacity: MAX_OUTBOUND_CMDS - reserved,
        });
    }
    tx.try_send(cmd).map_err(|e| queue_error(&e, peer, lane))
}

/// Whether a closed WebTransport connection's session may still report why it ended. It may
/// after a deliberate close by either side (the server's session task closes the connection once
/// a browser's close capsule arrives), not after a timeout, reset or protocol error.
fn session_may_say_why(error: Option<&quinn::ConnectionError>) -> bool {
    use quinn::ConnectionError as E;
    match error {
        Some(E::ApplicationClosed(_) | E::LocallyClosed | E::ConnectionClosed(_)) => true,
        Some(_) | None => false,
    }
}

/// Close a peer whose entry was just removed from the map, and report it. Runs on the I/O
/// thread, or on the caller's when the command queue had no room for the disconnect.
fn close_removed_peer(peer: PeerId, entry: PeerEntry, reason: String, inbound: &Inbound) {
    close_entry(&entry, &reason);
    inbound.push_lifecycle(TransportEvent::Disconnected { peer, reason });
}

fn close_entry(entry: &PeerEntry, reason: &str) {
    // A browser hears the reason in a session close first.
    let closing = entry
        .session_close
        .as_ref()
        .is_some_and(|tx| tx.try_send(reason.to_owned()).is_ok());
    if !closing {
        entry.conn.close(0u32.into(), reason.as_bytes());
    }
}

/// Close a peer the server removed, from inside the I/O runtime: report it now, but close only
/// once the peer has acknowledged the reliable messages queued before the disconnect (at most
/// [`CLOSE_FLUSH_WAIT`]). A `Reject` followed at once by a disconnect would otherwise be
/// discarded by the close, and the client would never learn why it was refused.
fn close_removed_peer_after_flush(
    peer: PeerId,
    mut entry: PeerEntry,
    reason: String,
    inbound: &Inbound,
) {
    let writers = entry.reliable.finish();
    inbound.push_lifecycle(TransportEvent::Disconnected {
        peer,
        reason: reason.clone(),
    });
    tokio::spawn(async move {
        let _ = tokio::time::timeout(CLOSE_FLUSH_WAIT, async {
            for writer in writers {
                let _ = writer.await;
            }
        })
        .await;
        close_entry(&entry, &reason);
    });
}

/// "QUIC connection closed", with the reason the peer gave when it closed the connection
/// deliberately (a server's "rejected: resume_invalid: ...", say), bounded and made printable.
fn closed_reason(error: Option<&quinn::ConnectionError>) -> String {
    let mut reason = String::from("QUIC connection closed");
    if let Some(quinn::ConnectionError::ApplicationClosed(close)) = error
        && !close.reason.is_empty()
    {
        let bytes = &close.reason[..close.reason.len().min(MAX_REPORTED_CLOSE_REASON_BYTES)];
        let text: String = String::from_utf8_lossy(bytes)
            .chars()
            .filter(|c| !c.is_control())
            .collect();
        reason.push_str(": ");
        reason.push_str(&text);
    }
    reason
}

/// Queue a disconnect for the I/O thread, behind the sends already queued. When the queue is
/// full, close the peer from this thread instead: a lost disconnect would leave the connection
/// and its peer slot open until the idle timeout.
fn queue_disconnect(
    tx: &tokio::sync::mpsc::Sender<IoCmd>,
    peers: &PeerMap,
    inbound: &Inbound,
    peer: PeerId,
    reason: &str,
) {
    let cmd = IoCmd::Disconnect {
        peer,
        reason: reason.to_owned(),
    };
    if let Err(tokio::sync::mpsc::error::TrySendError::Full(_)) = tx.try_send(cmd) {
        let removed = lock_or_recover(peers).remove(&peer);
        if let Some(entry) = removed {
            close_removed_peer(peer, entry, reason.to_owned(), inbound);
        }
    }
}

fn queue_error(
    error: &tokio::sync::mpsc::error::TrySendError<IoCmd>,
    peer: PeerId,
    lane: Lane,
) -> NetError {
    match error {
        tokio::sync::mpsc::error::TrySendError::Full(_) => NetError::QueueFull {
            lane,
            capacity: MAX_OUTBOUND_CMDS,
        },
        tokio::sync::mpsc::error::TrySendError::Closed(_) => NetError::Disconnected { peer },
    }
}

/// Stop the IO thread without blocking: set the flag, close the command channel even when it is
/// full, then join.
fn shut_down(
    stop: &AtomicBool,
    tx_cmd: &mut Option<tokio::sync::mpsc::Sender<IoCmd>>,
    io_thread: &mut Option<std::thread::JoinHandle<()>>,
) {
    stop.store(true, Ordering::Release);
    if let Some(tx) = tx_cmd.take() {
        let _ = tx.try_send(IoCmd::Shutdown);
    }
    if let Some(handle) = io_thread.take() {
        let _ = handle.join();
    }
}

/// Native QUIC server configuration (public API exposes only plain Rust/DER types).
#[derive(Clone, Debug)]
pub struct QuicServerConfig {
    /// Local UDP bind address (e.g. `"127.0.0.1:0"` or `"0.0.0.0:4433"`).
    pub bind_addr: String,
    /// DER-encoded X.509v3 leaf certificate chain (leaf first).
    pub cert_der: Vec<u8>,
    /// DER-encoded PKCS#8 private key matching `cert_der`.
    pub key_der: Vec<u8>,
    /// Maximum concurrent authenticated peers accepted.
    pub max_peers: u32,
    /// Maximum unreliable gameplay datagram payload in bytes.
    pub max_datagram_bytes: usize,
}

/// Native QUIC client configuration requiring an explicit SHA-256 leaf certificate pin.
#[derive(Clone, Debug)]
pub struct QuicClientConfig {
    /// Remote UDP `ip:port` server address.
    pub server_addr: String,
    /// TLS SNI server name (e.g. `"localhost"` or game server hostname).
    pub server_name: String,
    /// Explicit SHA-256 DER leaf certificate pin (fail-closed on mismatch).
    pub pinned_cert_sha256: CertSha256Pin,
    /// Maximum unreliable gameplay datagram payload in bytes.
    pub max_datagram_bytes: usize,
}

/// Measured results from [`run_quic_loopback_check`], runnable from Studio, MCP, and CI tests.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuicBenchReport {
    pub alpn: String,
    pub tls_version: String,
    pub zero_rtt_disabled: bool,
    pub handshake_ms: u64,
    pub datagrams_sent: u32,
    pub datagrams_received: u32,
    pub reliable_messages_received: u32,
    pub encrypted_datagram_ns_per_packet: u64,
    pub wrong_pin_rejected: bool,
    pub passed: bool,
}

enum IoCmd {
    Send {
        peer: PeerId,
        lane: Lane,
        payload: Vec<u8>,
    },
    Disconnect {
        peer: PeerId,
        reason: String,
    },
    /// Test only: open a reliable stream to `peer` that stops partway through a message, and
    /// count in `stopped` when the peer stops reading it.
    #[cfg(feature = "test-hooks")]
    OpenStalledStream {
        peer: PeerId,
        stopped: Arc<std::sync::atomic::AtomicU64>,
    },
    /// Test only: stop the I/O thread until the sender is dropped or sends.
    #[cfg(feature = "test-hooks")]
    Pause(std::sync::mpsc::Receiver<()>),
    Shutdown,
}

/// Both native endpoints use the same explicit TLS 1.3 policy. Rustls can
/// send the classical component alongside the hybrid share, so peers that
/// support only X25519 need no additional negotiation round trip.
pub(crate) fn tls_provider() -> Arc<rustls::crypto::CryptoProvider> {
    use rustls::crypto::aws_lc_rs::{default_provider, kx_group};
    let mut provider = default_provider();
    provider.kx_groups = vec![kx_group::X25519MLKEM768, kx_group::X25519];
    Arc::new(provider)
}

/// Constant-time SHA-256 leaf certificate pin verifier using the configured TLS 1.3 signature verifier.
#[derive(Debug)]
struct PinnedCertVerifier {
    expected_sha256_hex: String,
    provider: Arc<rustls::crypto::CryptoProvider>,
}

impl PinnedCertVerifier {
    fn new(pin: CertSha256Pin, provider: Arc<rustls::crypto::CryptoProvider>) -> Self {
        let mut expected_sha256_hex = String::with_capacity(64);
        for b in pin.0 {
            use std::fmt::Write as _;
            let _ = write!(&mut expected_sha256_hex, "{b:02x}");
        }
        Self {
            expected_sha256_hex,
            provider,
        }
    }
}

impl rustls::client::danger::ServerCertVerifier for PinnedCertVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &rustls::pki_types::CertificateDer<'_>,
        _intermediates: &[rustls::pki_types::CertificateDer<'_>],
        _server_name: &rustls::pki_types::ServerName<'_>,
        _ocsp_response: &[u8],
        _now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        let actual = sha256_hex(end_entity.as_ref());
        let a = actual.as_bytes();
        let b = self.expected_sha256_hex.as_bytes();
        if a.len() != b.len() {
            return Err(rustls::Error::InvalidCertificate(
                rustls::CertificateError::BadSignature,
            ));
        }
        let mut diff = 0u8;
        for (&x, &y) in a.iter().zip(b.iter()) {
            diff |= x ^ y;
        }
        if diff != 0 {
            return Err(rustls::Error::InvalidCertificate(
                rustls::CertificateError::BadSignature,
            ));
        }
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &rustls::pki_types::CertificateDer<'_>,
        _dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        Err(rustls::Error::General(
            "TLS 1.2 is disabled by Patina QUIC policy (TLS 1.3 only)".into(),
        ))
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

fn build_transport_config(webtransport: bool) -> Result<Arc<quinn::TransportConfig>, NetError> {
    let mut transport = quinn::TransportConfig::default();
    transport.datagram_receive_buffer_size(Some(65_536));
    transport.datagram_send_buffer_size(65_536);
    let idle =
        quinn::IdleTimeout::try_from(Duration::from_secs(10)).map_err(|e| NetError::Malformed {
            reason: format!("invalid QUIC idle timeout: {e}"),
        })?;
    transport.max_idle_timeout(Some(idle));
    // An HTTP/3 peer also keeps its control and QPACK streams open, and opens its session with
    // one bidirectional CONNECT stream. Native peers need neither.
    let (uni, bidi) = if webtransport {
        (
            MAX_CONCURRENT_UNI_STREAMS_PER_PEER + crate::webtransport_server::H3_CONTROL_STREAMS,
            1,
        )
    } else {
        (MAX_CONCURRENT_UNI_STREAMS_PER_PEER, 0)
    };
    transport.max_concurrent_uni_streams(quinn::VarInt::from_u32(uni));
    transport.max_concurrent_bidi_streams(quinn::VarInt::from_u32(bidi));
    Ok(Arc::new(transport))
}

/// Events waiting for `poll`, filled by the I/O tasks.
#[derive(Default)]
struct InboundState {
    events: VecDeque<TransportEvent>,
    datagrams: usize,
    reliable_bytes: BTreeMap<PeerId, usize>,
    dropped_datagrams: u64,
    /// Peers between their `Connected` and `Disconnected`. Messages for any other peer are
    /// dropped, so nothing for a peer is ever queued after its `Disconnected`.
    open: BTreeSet<PeerId>,
}

/// The inbound queue, with a wakeup for stream readers waiting for room.
#[derive(Default)]
struct Inbound {
    state: Mutex<InboundState>,
    room: tokio::sync::Notify,
}

impl Inbound {
    /// Queue a connection event. These are one per connection, so they are never refused. A
    /// disconnect wakes readers waiting for room, which then drop their message.
    fn push_lifecycle(&self, event: TransportEvent) {
        let mut g = lock_or_recover(&self.state);
        let closed = match &event {
            TransportEvent::Connected { peer, .. } => {
                g.open.insert(*peer);
                false
            }
            TransportEvent::Disconnected { peer, .. } => g.open.remove(peer),
            TransportEvent::Message { .. } => false,
        };
        g.events.push_back(event);
        drop(g);
        if closed {
            self.room.notify_waiters();
        }
    }

    /// Queue an unreliable datagram, or drop it when `MAX_INBOUND_DATAGRAMS` are waiting.
    fn push_datagram(&self, peer: PeerId, lane: Lane, payload: Vec<u8>) {
        let mut g = lock_or_recover(&self.state);
        if !g.open.contains(&peer) {
            return;
        }
        if g.datagrams >= MAX_INBOUND_DATAGRAMS {
            g.dropped_datagrams = g.dropped_datagrams.saturating_add(1);
            return;
        }
        g.datagrams += 1;
        g.events.push_back(TransportEvent::Message {
            peer,
            lane,
            payload,
        });
    }

    /// Queue a reliable message, waiting while `peer` already has
    /// `MAX_PENDING_RELIABLE_BYTES_PER_PEER` waiting.
    async fn push_reliable(&self, peer: PeerId, lane: Lane, payload: Vec<u8>) {
        loop {
            // Register before checking, so a `poll` between the check and the wait still wakes.
            let room = self.room.notified();
            {
                let mut g = lock_or_recover(&self.state);
                if !g.open.contains(&peer) {
                    // The peer disconnected while this message waited; it goes nowhere.
                    return;
                }
                let pending = g.reliable_bytes.get(&peer).copied().unwrap_or(0);
                if pending == 0 || pending + payload.len() <= MAX_PENDING_RELIABLE_BYTES_PER_PEER {
                    g.reliable_bytes.insert(peer, pending + payload.len());
                    g.events.push_back(TransportEvent::Message {
                        peer,
                        lane,
                        payload,
                    });
                    return;
                }
            }
            room.await;
        }
    }

    /// Move every waiting event to `out`, update `stats`, and wake readers waiting for room.
    fn drain(&self, out: &mut Vec<TransportEvent>, stats: &mut TransportStats) {
        let mut g = lock_or_recover(&self.state);
        for event in g.events.drain(..) {
            if let TransportEvent::Message { ref payload, .. } = event {
                stats.packets_received = stats.packets_received.saturating_add(1);
                stats.bytes_received = stats
                    .bytes_received
                    .saturating_add(u64::try_from(payload.len()).unwrap_or(u64::MAX));
            }
            out.push(event);
        }
        g.datagrams = 0;
        g.reliable_bytes.clear();
        stats.packets_dropped_stale = stats
            .packets_dropped_stale
            .saturating_add(std::mem::take(&mut g.dropped_datagrams));
        drop(g);
        self.room.notify_waiters();
    }
}

fn spawn_connection_readers(
    peer: PeerId,
    conn: quinn::Connection,
    wire: Wire,
    session_end: Option<tokio::sync::watch::Receiver<Option<String>>>,
    peers: PeerMap,
    inbound: Arc<Inbound>,
    max_datagram_bytes: usize,
) {
    // 1. Unreliable RFC 9221 datagram reader loop. Its end marks the end of the connection.
    let conn_dg = conn.clone();
    let in_dg = Arc::clone(&inbound);
    let stable_id = conn.stable_id();
    tokio::spawn(async move {
        while let Ok(datagram) = conn_dg.read_datagram().await {
            let bytes = match wire {
                Wire::Native => datagram,
                Wire::WebTransport { session } => {
                    match crate::webtransport_server::datagram_payload(&datagram, session) {
                        Some(payload) => payload,
                        None => continue,
                    }
                }
            };
            if bytes.is_empty() || bytes.len() - 1 > max_datagram_bytes {
                continue;
            }
            // Reliable lanes travel only on their streams; a datagram claiming one is dropped.
            if let Some(lane) = Lane::from_wire(bytes[0])
                && !lane.is_reliable()
            {
                in_dg.push_datagram(peer, lane, bytes[1..].to_vec());
            }
        }
        // A local disconnect already removed the entry and reported it; report remote closes
        // once. Removing the entry frees the peer slot, before any wait below.
        let removed = {
            let mut map = lock_or_recover(&peers);
            match map.get(&peer) {
                Some(entry) if entry.conn.stable_id() == stable_id => map.remove(&peer),
                _ => None,
            }
        };
        if removed.is_none() {
            return;
        }
        drop(removed);
        // A WebTransport session says why it ended (a browser's close reason, say). On a
        // graceful close the connection can end before the session's close capsule is read, so
        // wait briefly; a connection that timed out or was reset has nothing more to say.
        let mut reason = closed_reason(conn_dg.close_reason().as_ref());
        if let Some(mut ended) = session_end
            && session_may_say_why(conn_dg.close_reason().as_ref())
            && let Ok(Ok(why)) =
                tokio::time::timeout(SESSION_END_WAIT, ended.wait_for(Option::is_some)).await
            && let Some(why) = why.as_ref()
        {
            reason.clone_from(why);
        }
        in_dg.push_lifecycle(TransportEvent::Disconnected { peer, reason });
    });

    // 2. Reliable length-prefixed unidirectional stream readers, bounded per connection.
    let conn_uni = conn;
    let in_uni = inbound;
    let in_progress = Arc::new(tokio::sync::Semaphore::new(
        MAX_CONCURRENT_UNI_STREAMS_PER_PEER as usize,
    ));
    // HTTP/3 control, QPACK encoder and QPACK decoder streams this connection has opened.
    let h3_streams = Arc::new(Mutex::new([false; 3]));
    tokio::spawn(async move {
        while let Ok(recv) = conn_uni.accept_uni().await {
            let recv = match wire {
                Wire::Native => recv,
                Wire::WebTransport { session } => {
                    // Typing a stream needs a few bytes; do it off the accept loop. There is no
                    // deadline: opening a stream implicitly opens every lower-numbered one, so
                    // Chromium's lazily used QPACK streams arrive here empty and may stay empty
                    // for the whole session. Stopping them is a connection error to the browser.
                    // QUIC's stream limit bounds how many unclassified streams a peer can hold.
                    let in_stream = Arc::clone(&in_uni);
                    let in_progress = Arc::clone(&in_progress);
                    let h3_streams = Arc::clone(&h3_streams);
                    let conn = conn_uni.clone();
                    tokio::spawn(async move {
                        use crate::webtransport_server::{
                            IncomingUni, classify_uni, close_for_duplicate_stream, drain,
                        };
                        match classify_uni(recv, session).await {
                            IncomingUni::Message(recv) => {
                                let Ok(_permit) = in_progress.acquire_owned().await else {
                                    return;
                                };
                                read_into(recv, peer, &in_stream).await;
                            }
                            IncomingUni::Drain(recv, index) => {
                                let duplicate = {
                                    let mut seen = lock_or_recover(&h3_streams);
                                    seen.get_mut(index)
                                        .is_none_or(|seen| std::mem::replace(seen, true))
                                };
                                if duplicate {
                                    close_for_duplicate_stream(&conn);
                                } else {
                                    drain(recv, &conn).await;
                                }
                            }
                            IncomingUni::Refused => {}
                        }
                    });
                    continue;
                }
            };
            let Ok(permit) = Arc::clone(&in_progress).acquire_owned().await else {
                return;
            };
            let in_stream = Arc::clone(&in_uni);
            tokio::spawn(async move {
                let _permit = permit;
                read_into(recv, peer, &in_stream).await;
            });
        }
    });
}

/// Read a reliable stream's messages until it ends, queueing each as it completes.
async fn read_into(mut recv: quinn::RecvStream, peer: PeerId, inbound: &Arc<Inbound>) {
    while let Some((lane, payload)) = read_reliable_message(&mut recv).await {
        inbound.push_reliable(peer, lane, payload).await;
    }
}

/// Read the next `[lane u8][len u32 LE][payload]` message. `None` at the stream's end or on a
/// malformed, oversized or stalled message, after which the stream is dropped. Memory grows with
/// bytes that actually arrive, never with the declared length alone.
async fn read_reliable_message(recv: &mut quinn::RecvStream) -> Option<(Lane, Vec<u8>)> {
    let mut hdr = [0u8; 5];
    // Waiting for the next message has no deadline; a long-lived lane stream idles between them.
    match recv.read(&mut hdr[..1]).await {
        Ok(Some(1)) => {}
        _ => return None,
    }
    tokio::time::timeout(STREAM_READ_TIMEOUT, async {
        recv.read_exact(&mut hdr[1..]).await.ok()?;
        // Unreliable lanes travel only as datagrams; a stream claiming one is dropped.
        let lane = Lane::from_wire(hdr[0]).filter(|lane| lane.is_reliable())?;
        let len = usize::try_from(u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]])).ok()?;
        if len > MAX_RELIABLE_MESSAGE_BYTES {
            return None;
        }
        let mut payload = Vec::with_capacity(len.min(STREAM_READ_CHUNK_BYTES));
        let mut chunk = [0u8; STREAM_READ_CHUNK_BYTES];
        while payload.len() < len {
            let want = (len - payload.len()).min(chunk.len());
            match recv.read(&mut chunk[..want]).await {
                Ok(Some(n)) if n > 0 => payload.extend_from_slice(&chunk[..n]),
                _ => return None,
            }
        }
        Some((lane, payload))
    })
    .await
    .ok()
    .flatten()
}

/// Send one message: reliable lanes go to their stream's writer, unreliable lanes as datagrams.
/// Returns `false` when the peer's reliable backlog is full.
/// Send on the connection. Fails with the reason to close the peer, see [`ReliableLanes::send`].
fn dispatch_send(
    closer: &PeerCloser,
    wire: Wire,
    reliable: &mut ReliableLanes,
    lane: Lane,
    payload: &[u8],
) -> Result<(), &'static str> {
    let conn = &closer.conn;
    if lane.is_reliable() {
        return match reliable_frame(lane, payload) {
            Some(frame) => reliable.send(closer, wire, lane, frame),
            None => Ok(()),
        };
    }
    let mut buf = Vec::with_capacity(1 + payload.len());
    buf.push(lane.to_wire());
    buf.extend_from_slice(payload);
    let datagram = match wire {
        Wire::Native => buf.into(),
        Wire::WebTransport { session } => {
            match crate::webtransport_server::datagram_frame(session, &buf) {
                Ok(frame) => frame,
                Err(_) => return Ok(()),
            }
        }
    };
    let _ = conn.send_datagram(datagram);
    Ok(())
}

/// Finish the QUIC handshake and, for an `h3` connection, open its WebTransport session.
/// Returns `None` when the connection is refused or fails.
async fn accept_connection(
    incoming: quinn::Incoming,
    webtransport: Option<&crate::webtransport_server::WebTransportServerConfig>,
) -> Option<AcceptedConnection> {
    let conn = incoming.await.ok()?;
    let handshake = conn
        .handshake_data()?
        .downcast::<quinn::crypto::rustls::HandshakeData>()
        .ok()?;
    let alpn = handshake.protocol.unwrap_or_default();
    let remote = conn.remote_address();
    if alpn != crate::webtransport_server::ALPN_H3 {
        return Some(AcceptedConnection {
            conn,
            wire: Wire::Native,
            session_close: None,
            session_end: None,
            remote_label: remote.to_string(),
        });
    }
    let config = webtransport?;
    match crate::webtransport_server::accept_session(&conn, config).await {
        Ok(session) => {
            let remote_label = format!(
                "{remote} webtransport {} origin {}",
                session.path,
                session.origin.as_deref().unwrap_or("none")
            );
            // Only the interop test server reports the actual rustls negotiation.
            #[cfg(feature = "test-hooks")]
            let remote_label = format!(
                "{remote_label} kx={:?}",
                handshake.negotiated_key_exchange_group
            );
            let wire = Wire::WebTransport {
                session: session.session_id,
            };
            // The session's end closes the connection, which the readers report as a disconnect.
            let (session_close, session_end) =
                crate::webtransport_server::watch_session(conn.clone(), session);
            Some(AcceptedConnection {
                conn,
                wire,
                session_close: Some(session_close),
                session_end: Some(session_end),
                remote_label,
            })
        }
        Err(_) => {
            conn.close(
                crate::webtransport_server::H3_REQUEST_REJECTED.into(),
                b"webtransport session refused",
            );
            None
        }
    }
}

struct AcceptedConnection {
    conn: quinn::Connection,
    wire: Wire,
    session_close: Option<tokio::sync::mpsc::Sender<String>>,
    /// Why a WebTransport session ended, once it has.
    session_end: Option<tokio::sync::watch::Receiver<Option<String>>>,
    remote_label: String,
}

/// Synchronous `Send + Sync` native QUIC TLS 1.3 server implementing [`TransportAdapter`].
pub struct QuicServerAdapter {
    local_addr: SocketAddr,
    max_datagram_bytes: usize,
    tx_cmd: Option<tokio::sync::mpsc::Sender<IoCmd>>,
    peers: PeerMap,
    stop: Arc<AtomicBool>,
    inbound: Arc<Inbound>,
    stats: TransportStats,
    io_thread: Option<std::thread::JoinHandle<()>>,
    #[cfg(feature = "test-hooks")]
    stalled_streams_stopped: Arc<std::sync::atomic::AtomicU64>,
}

impl QuicServerAdapter {
    /// Test only: open a reliable stream to `peer` that stops partway through a message.
    #[cfg(feature = "test-hooks")]
    pub fn open_stalled_stream(&mut self, peer: PeerId) {
        if let Some(tx) = &self.tx_cmd {
            let _ = tx.try_send(IoCmd::OpenStalledStream {
                peer,
                stopped: Arc::clone(&self.stalled_streams_stopped),
            });
        }
    }

    /// Test only: stop the I/O thread until the returned sender is dropped, so commands queue up.
    #[cfg(feature = "test-hooks")]
    pub fn pause_io(&mut self) -> std::sync::mpsc::Sender<()> {
        let (resume, paused) = std::sync::mpsc::channel();
        if let Some(tx) = &self.tx_cmd {
            let _ = tx.try_send(IoCmd::Pause(paused));
        }
        resume
    }

    /// Test only: stalled streams the peer has stopped reading.
    #[cfg(feature = "test-hooks")]
    #[must_use]
    pub fn stalled_streams_stopped(&self) -> u64 {
        self.stalled_streams_stopped.load(Ordering::Acquire)
    }

    /// Binds a real UDP QUIC TLS 1.3 server endpoint (0-RTT disabled, ALPN `patina-1`).
    pub fn bind(config: QuicServerConfig) -> Result<Self, NetError> {
        Self::bind_with_webtransport(config, None)
    }

    /// Like [`Self::bind`], and when `webtransport` is set also accepts browsers: ALPN `h3`
    /// connections that open a WebTransport session on the configured path from an allowed
    /// origin become ordinary peers on the same socket (see [`crate::webtransport_server`]).
    pub fn bind_with_webtransport(
        config: QuicServerConfig,
        webtransport: Option<crate::webtransport_server::WebTransportServerConfig>,
    ) -> Result<Self, NetError> {
        if config.max_datagram_bytes == 0 || config.max_datagram_bytes > MAX_DATAGRAM_BYTES {
            return Err(NetError::PayloadTooLarge {
                lane: Lane::StateUnreliable,
                size: config.max_datagram_bytes,
                cap: MAX_DATAGRAM_BYTES,
            });
        }
        let bind_addr: SocketAddr = config.bind_addr.parse().map_err(|e| NetError::Malformed {
            reason: format!("invalid QUIC bind address `{}`: {e}", config.bind_addr),
        })?;
        let provider = tls_provider();
        let cert = rustls::pki_types::CertificateDer::from(config.cert_der);
        let key = rustls::pki_types::PrivateKeyDer::try_from(config.key_der).map_err(|e| {
            NetError::Malformed {
                reason: format!("invalid DER private key: {e}"),
            }
        })?;
        let mut server_crypto = rustls::ServerConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&rustls::version::TLS13])
            .map_err(|e| NetError::Rejected {
                code: "tls13_init_failed",
                detail: e.to_string(),
            })?
            .with_no_client_auth()
            .with_single_cert(vec![cert], key)
            .map_err(|e| NetError::Malformed {
                reason: format!("invalid TLS certificate/key pair: {e}"),
            })?;
        server_crypto.alpn_protocols = vec![PATINA_QUIC_ALPN.to_vec()];
        if webtransport.is_some() {
            server_crypto
                .alpn_protocols
                .push(crate::webtransport_server::ALPN_H3.to_vec());
        }
        server_crypto.max_early_data_size = 0; // 0-RTT strictly disabled

        let quic_crypto = quinn::crypto::rustls::QuicServerConfig::try_from(server_crypto)
            .map_err(|e| NetError::Rejected {
                code: "quic_server_crypto_failed",
                detail: e.to_string(),
            })?;
        let mut server_cfg = quinn::ServerConfig::with_crypto(Arc::new(quic_crypto));
        server_cfg.transport_config(build_transport_config(webtransport.is_some())?);
        let webtransport = webtransport.map(Arc::new);

        let (tx_cmd, mut rx_cmd) = tokio::sync::mpsc::channel::<IoCmd>(MAX_OUTBOUND_CMDS);
        let inbound = Arc::new(Inbound::default());
        let inbound_io = Arc::clone(&inbound);
        let (addr_tx, addr_rx) = std::sync::mpsc::channel::<Result<SocketAddr, String>>();
        let max_peers = usize::try_from(config.max_peers.max(1)).unwrap_or(64);
        let max_dg = config.max_datagram_bytes;
        let peers: PeerMap = Arc::new(Mutex::new(BTreeMap::new()));
        let peers_io = Arc::clone(&peers);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_io = Arc::clone(&stop);

        let io_thread = std::thread::Builder::new()
            .name("patina-quic-server".into())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        let _ = addr_tx.send(Err(e.to_string()));
                        return;
                    }
                };
                rt.block_on(async move {
                    let endpoint = match quinn::Endpoint::server(server_cfg, bind_addr) {
                        Ok(ep) => ep,
                        Err(e) => {
                            let _ = addr_tx.send(Err(e.to_string()));
                            return;
                        }
                    };
                    let Ok(actual_addr) = endpoint.local_addr() else {
                        let _ = addr_tx.send(Err("failed to read local UDP address".into()));
                        return;
                    };
                    let _ = addr_tx.send(Ok(actual_addr));

                    let peers = peers_io;
                    let peers_accept = Arc::clone(&peers);
                    let inbound_accept = Arc::clone(&inbound_io);
                    let ep_accept = endpoint.clone();
                    // Handshakes in progress hold a slot too, so a flood of Initial packets
                    // cannot admit more than max_peers connections.
                    let slots = Arc::new(tokio::sync::Semaphore::new(max_peers));

                    let accept_task = tokio::spawn(async move {
                        let mut next_peer_id = 1u64;
                        while let Some(incoming) = ep_accept.accept().await {
                            let Ok(slot) = Arc::clone(&slots).try_acquire_owned() else {
                                incoming.refuse();
                                continue;
                            };
                            let peers_conn = Arc::clone(&peers_accept);
                            let in_conn = Arc::clone(&inbound_accept);
                            let webtransport = webtransport.clone();
                            let peer = PeerId(next_peer_id);
                            next_peer_id = next_peer_id.saturating_add(1);
                            tokio::spawn(async move {
                                // A failed or stalled handshake drops `slot`, freeing it. For a
                                // browser the deadline also covers opening its session.
                                let Ok(Some(AcceptedConnection {
                                    conn,
                                    wire,
                                    session_close,
                                    session_end,
                                    remote_label,
                                })) = tokio::time::timeout(
                                    HANDSHAKE_TIMEOUT,
                                    accept_connection(incoming, webtransport.as_deref()),
                                )
                                .await
                                else {
                                    return;
                                };
                                lock_or_recover(&peers_conn).insert(
                                    peer,
                                    PeerEntry {
                                        conn: conn.clone(),
                                        wire,
                                        session_close,
                                        reliable: ReliableLanes::default(),
                                        _slot: Some(slot),
                                    },
                                );
                                in_conn.push_lifecycle(TransportEvent::Connected {
                                    peer,
                                    remote_label,
                                });
                                spawn_connection_readers(
                                    peer,
                                    conn,
                                    wire,
                                    session_end,
                                    peers_conn,
                                    in_conn,
                                    max_dg,
                                );
                            });
                        }
                    });

                    while let Some(cmd) = rx_cmd.recv().await {
                        if stop_io.load(Ordering::Acquire) {
                            break;
                        }
                        match cmd {
                            IoCmd::Send {
                                peer,
                                lane,
                                payload,
                            } => {
                                let mut map = lock_or_recover(&peers);
                                if let Some(entry) = map.get_mut(&peer) {
                                    let closer = PeerCloser {
                                        conn: entry.conn.clone(),
                                        session_close: entry.session_close.clone(),
                                    };
                                    if let Err(reason) = dispatch_send(
                                        &closer,
                                        entry.wire,
                                        &mut entry.reliable,
                                        lane,
                                        &payload,
                                    ) {
                                        // The readers report the close as a disconnect.
                                        closer.close(reason);
                                    }
                                }
                            }
                            IoCmd::Disconnect { peer, reason } => {
                                let removed = lock_or_recover(&peers).remove(&peer);
                                if let Some(entry) = removed {
                                    close_removed_peer_after_flush(
                                        peer,
                                        entry,
                                        reason,
                                        &inbound_io,
                                    );
                                }
                            }
                            #[cfg(feature = "test-hooks")]
                            IoCmd::Pause(resume) => {
                                // Blocks the whole runtime, so commands pile up meanwhile.
                                let _ = resume.recv();
                            }
                            #[cfg(feature = "test-hooks")]
                            IoCmd::OpenStalledStream { peer, stopped } => {
                                let entry = lock_or_recover(&peers)
                                    .get(&peer)
                                    .map(|e| (e.conn.clone(), e.wire));
                                if let Some((conn, wire)) = entry {
                                    tokio::spawn(open_stalled_stream(conn, wire, stopped));
                                }
                            }
                            IoCmd::Shutdown => break,
                        }
                    }
                    accept_task.abort();
                    endpoint.close(0u32.into(), b"server shutdown");
                });
            })
            .map_err(|e| NetError::Malformed {
                reason: format!("failed to spawn QUIC server thread: {e}"),
            })?;

        let local_addr = addr_rx
            .recv_timeout(Duration::from_secs(5))
            .map_err(|_| NetError::Rejected {
                code: "quic_server_bind_timeout",
                detail: "QUIC server thread failed to report local address".into(),
            })?
            .map_err(|reason| NetError::Rejected {
                code: "quic_server_bind_failed",
                detail: reason,
            })?;

        Ok(Self {
            local_addr,
            max_datagram_bytes: config.max_datagram_bytes,
            tx_cmd: Some(tx_cmd),
            peers,
            stop,
            inbound,
            stats: TransportStats {
                degraded: false,
                ..TransportStats::default()
            },
            io_thread: Some(io_thread),
            #[cfg(feature = "test-hooks")]
            stalled_streams_stopped: Arc::default(),
        })
    }

    #[must_use]
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }
}

impl Drop for QuicServerAdapter {
    fn drop(&mut self) {
        shut_down(&self.stop, &mut self.tx_cmd, &mut self.io_thread);
    }
}

impl TransportAdapter for QuicServerAdapter {
    fn poll(&mut self, _now_ms: u64, out: &mut Vec<TransportEvent>) {
        self.inbound.drain(out, &mut self.stats);
    }

    fn send(&mut self, peer: PeerId, lane: Lane, payload: &[u8]) -> Result<(), NetError> {
        let cap = if lane.is_reliable() {
            MAX_RELIABLE_MESSAGE_BYTES
        } else {
            self.max_datagram_bytes
        };
        if payload.len() > cap {
            return Err(NetError::PayloadTooLarge {
                lane,
                size: payload.len(),
                cap,
            });
        }
        if !lock_or_recover(&self.peers).contains_key(&peer) {
            return Err(NetError::Disconnected { peer });
        }
        let tx = self
            .tx_cmd
            .as_ref()
            .ok_or(NetError::Disconnected { peer })?;
        enqueue(
            tx,
            IoCmd::Send {
                peer,
                lane,
                payload: payload.to_vec(),
            },
            peer,
            lane,
        )?;
        self.stats.packets_sent = self.stats.packets_sent.saturating_add(1);
        self.stats.bytes_sent = self
            .stats
            .bytes_sent
            .saturating_add(u64::try_from(payload.len()).unwrap_or(0));
        Ok(())
    }

    fn disconnect(&mut self, peer: PeerId, reason: &str) {
        if let Some(tx) = &self.tx_cmd {
            queue_disconnect(tx, &self.peers, &self.inbound, peer, reason);
        }
    }

    fn security(&self) -> TransportSecurity {
        TransportSecurity::EncryptedAuthenticated {
            protocol: "Native QUIC (TLS 1.3 / ALPN patina-1)".into(),
            cipher_note: "TLS 1.3 AEAD (AES-GCM / ChaCha20-Poly1305), 0-RTT disabled".into(),
        }
    }

    fn stats(&self) -> TransportStats {
        self.stats.clone()
    }
}

/// Client configuration that accepts only the pinned leaf over TLS 1.3 with ALPN `patina-1`.
fn pinned_client_config(pin: CertSha256Pin) -> Result<quinn::ClientConfig, NetError> {
    pinned_client_config_for(pin, PATINA_QUIC_ALPN)
}

pub(crate) fn pinned_client_config_for(
    pin: CertSha256Pin,
    alpn: &[u8],
) -> Result<quinn::ClientConfig, NetError> {
    pinned_client_with_provider(pin, alpn, tls_provider())
}

fn pinned_client_with_provider(
    pin: CertSha256Pin,
    alpn: &[u8],
    provider: Arc<rustls::crypto::CryptoProvider>,
) -> Result<quinn::ClientConfig, NetError> {
    let verifier = Arc::new(PinnedCertVerifier::new(pin, Arc::clone(&provider)));
    let mut client_crypto = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| NetError::Rejected {
            code: "tls13_client_init_failed",
            detail: e.to_string(),
        })?
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_no_client_auth();
    client_crypto.alpn_protocols = vec![alpn.to_vec()];
    client_crypto.enable_early_data = false; // 0-RTT strictly disabled

    let quic_crypto =
        quinn::crypto::rustls::QuicClientConfig::try_from(client_crypto).map_err(|e| {
            NetError::Rejected {
                code: "quic_client_crypto_failed",
                detail: e.to_string(),
            }
        })?;
    let mut client_cfg = quinn::ClientConfig::new(Arc::new(quic_crypto));
    client_cfg.transport_config(build_transport_config(alpn != PATINA_QUIC_ALPN)?);
    Ok(client_cfg)
}

/// Synchronous `Send + Sync` native QUIC TLS 1.3 client implementing [`TransportAdapter`].
pub struct QuicClientAdapter {
    peer_id: PeerId,
    max_datagram_bytes: usize,
    tx_cmd: Option<tokio::sync::mpsc::Sender<IoCmd>>,
    /// Holds the server connection while it is open.
    peers: PeerMap,
    stop: Arc<AtomicBool>,
    inbound: Arc<Inbound>,
    stats: TransportStats,
    io_thread: Option<std::thread::JoinHandle<()>>,
}

impl QuicClientAdapter {
    /// Read the current TLS group and cumulative QUIC DATAGRAM frame counts for
    /// the test client. A missing handshake is never evidence of negotiation.
    #[cfg(feature = "test-hooks")]
    #[must_use]
    pub fn soak_stats(&self) -> Option<(String, u64, u64)> {
        let conn = lock_or_recover(&self.peers).values().next()?.conn.clone();
        let handshake = conn
            .handshake_data()?
            .downcast::<quinn::crypto::rustls::HandshakeData>()
            .ok()?;
        let stats = conn.stats();
        Some((
            format!("{:?}", handshake.negotiated_key_exchange_group),
            stats.frame_tx.datagram,
            stats.frame_rx.datagram,
        ))
    }

    /// Connects to a native QUIC TLS 1.3 server with mandatory SHA-256 leaf pin verification,
    /// blocking until the handshake finishes (at most about 5 s against a silent server).
    ///
    /// # Errors
    /// An invalid config, `quic_handshake_rejected` or `quic_connect_timeout`.
    pub fn connect(config: QuicClientConfig) -> Result<Self, NetError> {
        let (adapter, ready) = Self::start(config)?;
        match ready.recv_timeout(HANDSHAKE_TIMEOUT + Duration::from_secs(2)) {
            Ok(Ok(())) => Ok(adapter),
            Ok(Err(reason)) => Err(NetError::Rejected {
                code: "quic_handshake_rejected",
                detail: reason,
            }),
            // Dropping the adapter stops the handshake.
            Err(_) => Err(NetError::Rejected {
                code: "quic_connect_timeout",
                detail: "QUIC handshake timed out".into(),
            }),
        }
    }

    /// Like [`Self::connect`], but returns at once. The handshake's outcome arrives from
    /// `poll`: `Connected`, or `Disconnected` with the reason it failed. Until then `send`
    /// returns `Disconnected`. Dropping or disconnecting the adapter stops the handshake, so a
    /// [`crate::FallbackClient`] deadline applies natively as in browsers.
    ///
    /// # Errors
    /// Only an invalid config or a failure to start the IO thread.
    pub fn connect_nonblocking(config: QuicClientConfig) -> Result<Self, NetError> {
        Self::start(config).map(|(adapter, _ready)| adapter)
    }

    /// Start the IO thread, which handshakes and then serves the connection. `ready` gets the
    /// handshake's outcome; a failure is also queued as `Disconnected`.
    fn start(
        config: QuicClientConfig,
    ) -> Result<(Self, std::sync::mpsc::Receiver<Result<(), String>>), NetError> {
        if config.max_datagram_bytes == 0 || config.max_datagram_bytes > MAX_DATAGRAM_BYTES {
            return Err(NetError::PayloadTooLarge {
                lane: Lane::StateUnreliable,
                size: config.max_datagram_bytes,
                cap: MAX_DATAGRAM_BYTES,
            });
        }
        let server_addr: SocketAddr =
            config
                .server_addr
                .parse()
                .map_err(|e| NetError::Malformed {
                    reason: format!("invalid QUIC server address `{}`: {e}", config.server_addr),
                })?;
        let client_cfg = pinned_client_config(config.pinned_cert_sha256)?;

        let (tx_cmd, mut rx_cmd) = tokio::sync::mpsc::channel::<IoCmd>(MAX_OUTBOUND_CMDS);
        let inbound = Arc::new(Inbound::default());
        let inbound_io = Arc::clone(&inbound);
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), String>>();
        let server_name = config.server_name;
        let max_dg = config.max_datagram_bytes;
        let peers: PeerMap = Arc::new(Mutex::new(BTreeMap::new()));
        let peers_io = Arc::clone(&peers);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_io = Arc::clone(&stop);

        let io_thread = std::thread::Builder::new()
            .name("patina-quic-client".into())
            .spawn(move || {
                let fail = {
                    let ready_tx = ready_tx.clone();
                    let inbound = Arc::clone(&inbound_io);
                    move |reason: String| {
                        let _ = ready_tx.send(Err(reason.clone()));
                        inbound.push_lifecycle(TransportEvent::Disconnected {
                            peer: PeerId(1),
                            reason: format!("QUIC connect failed: {reason}"),
                        });
                    }
                };
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        fail(e.to_string());
                        return;
                    }
                };
                rt.block_on(async move {
                    let bind = if server_addr.is_ipv6() {
                        SocketAddr::from((std::net::Ipv6Addr::UNSPECIFIED, 0))
                    } else {
                        SocketAddr::from((std::net::Ipv4Addr::UNSPECIFIED, 0))
                    };
                    let mut endpoint = match quinn::Endpoint::client(bind) {
                        Ok(ep) => ep,
                        Err(e) => {
                            fail(e.to_string());
                            return;
                        }
                    };
                    endpoint.set_default_client_config(client_cfg);
                    let connecting = match endpoint.connect(server_addr, &server_name) {
                        Ok(c) => c,
                        Err(e) => {
                            fail(e.to_string());
                            return;
                        }
                    };
                    // Bounded inside the runtime, so a silent server cannot outlive connect(), and
                    // a disconnect or drop meanwhile stops it at once.
                    let mut handshake =
                        std::pin::pin!(tokio::time::timeout(HANDSHAKE_TIMEOUT, connecting));
                    let conn = loop {
                        // Commands first: a disconnect that arrives with the handshake's end wins,
                        // so a cancelled client never reports `Connected`.
                        let next = std::future::poll_fn(|cx| {
                            if let std::task::Poll::Ready(cmd) = rx_cmd.poll_recv(cx) {
                                return std::task::Poll::Ready(Err(cmd));
                            }
                            handshake.as_mut().poll(cx).map(Ok)
                        })
                        .await;
                        match next {
                            Ok(Ok(Ok(c))) => break c,
                            Ok(Ok(Err(e))) => {
                                fail(e.to_string());
                                return;
                            }
                            Ok(Err(_)) => {
                                fail("QUIC handshake timed out".into());
                                return;
                            }
                            // `send` refuses before the handshake, so nothing else is queued.
                            Err(Some(IoCmd::Disconnect { reason, .. })) => {
                                fail(format!("disconnected while connecting: {reason}"));
                                return;
                            }
                            Err(Some(IoCmd::Shutdown) | None) => {
                                fail("stopped while connecting".into());
                                return;
                            }
                            Err(Some(_)) => {}
                        }
                    };
                    let peer = PeerId(1);
                    lock_or_recover(&peers_io).insert(
                        peer,
                        PeerEntry {
                            conn: conn.clone(),
                            wire: Wire::Native,
                            session_close: None,
                            reliable: ReliableLanes::default(),
                            _slot: None,
                        },
                    );
                    let _ = ready_tx.send(Ok(()));
                    inbound_io.push_lifecycle(TransportEvent::Connected {
                        peer,
                        remote_label: server_addr.to_string(),
                    });
                    spawn_connection_readers(
                        peer,
                        conn.clone(),
                        Wire::Native,
                        None,
                        Arc::clone(&peers_io),
                        Arc::clone(&inbound_io),
                        max_dg,
                    );

                    let mut reliable = ReliableLanes::default();
                    while let Some(cmd) = rx_cmd.recv().await {
                        if stop_io.load(Ordering::Acquire) {
                            break;
                        }
                        match cmd {
                            IoCmd::Send { lane, payload, .. } => {
                                let closer = PeerCloser {
                                    conn: conn.clone(),
                                    session_close: None,
                                };
                                if let Err(reason) = dispatch_send(
                                    &closer,
                                    Wire::Native,
                                    &mut reliable,
                                    lane,
                                    &payload,
                                ) {
                                    closer.close(reason);
                                }
                            }
                            #[cfg(feature = "test-hooks")]
                            IoCmd::OpenStalledStream { .. } => {}
                            #[cfg(feature = "test-hooks")]
                            IoCmd::Pause(resume) => {
                                let _ = resume.recv();
                            }
                            IoCmd::Disconnect { reason, .. } => {
                                if lock_or_recover(&peers_io).remove(&peer).is_some() {
                                    inbound_io.push_lifecycle(TransportEvent::Disconnected {
                                        peer,
                                        reason: reason.clone(),
                                    });
                                }
                                conn.close(0u32.into(), reason.as_bytes());
                                break;
                            }
                            IoCmd::Shutdown => break,
                        }
                    }
                    lock_or_recover(&peers_io).remove(&peer);
                    conn.close(0u32.into(), b"client shutdown");
                    // Without a reply from the server, do not hold the dropping thread for long.
                    let _ = tokio::time::timeout(CLIENT_CLOSE_DRAIN, endpoint.wait_idle()).await;
                });
            })
            .map_err(|e| NetError::Malformed {
                reason: format!("failed to spawn QUIC client thread: {e}"),
            })?;

        Ok((
            Self {
                peer_id: PeerId(1),
                max_datagram_bytes: config.max_datagram_bytes,
                tx_cmd: Some(tx_cmd),
                peers,
                stop,
                inbound,
                stats: TransportStats {
                    degraded: false,
                    ..TransportStats::default()
                },
                io_thread: Some(io_thread),
            },
            ready_rx,
        ))
    }
}

impl Drop for QuicClientAdapter {
    fn drop(&mut self) {
        shut_down(&self.stop, &mut self.tx_cmd, &mut self.io_thread);
    }
}

impl TransportAdapter for QuicClientAdapter {
    fn poll(&mut self, _now_ms: u64, out: &mut Vec<TransportEvent>) {
        self.inbound.drain(out, &mut self.stats);
    }

    fn send(&mut self, peer: PeerId, lane: Lane, payload: &[u8]) -> Result<(), NetError> {
        if peer != self.peer_id {
            return Err(NetError::Disconnected { peer });
        }
        let cap = if lane.is_reliable() {
            MAX_RELIABLE_MESSAGE_BYTES
        } else {
            self.max_datagram_bytes
        };
        if payload.len() > cap {
            return Err(NetError::PayloadTooLarge {
                lane,
                size: payload.len(),
                cap,
            });
        }
        if !lock_or_recover(&self.peers).contains_key(&peer) {
            return Err(NetError::Disconnected { peer });
        }
        let tx = self
            .tx_cmd
            .as_ref()
            .ok_or(NetError::Disconnected { peer })?;
        enqueue(
            tx,
            IoCmd::Send {
                peer,
                lane,
                payload: payload.to_vec(),
            },
            peer,
            lane,
        )?;
        self.stats.packets_sent = self.stats.packets_sent.saturating_add(1);
        self.stats.bytes_sent = self
            .stats
            .bytes_sent
            .saturating_add(u64::try_from(payload.len()).unwrap_or(0));
        Ok(())
    }

    fn disconnect(&mut self, peer: PeerId, reason: &str) {
        if peer == self.peer_id
            && let Some(tx) = &self.tx_cmd
        {
            queue_disconnect(tx, &self.peers, &self.inbound, peer, reason);
        }
    }

    fn security(&self) -> TransportSecurity {
        TransportSecurity::EncryptedAuthenticated {
            protocol: "Native QUIC (TLS 1.3 / ALPN patina-1)".into(),
            cipher_note: "TLS 1.3 AEAD (AES-GCM / ChaCha20-Poly1305), 0-RTT disabled".into(),
        }
    }

    fn stats(&self) -> TransportStats {
        self.stats.clone()
    }
}

// TEST-ONLY LOOPBACK FIXTURE (CN=localhost, SAN=DNS:localhost,IP:127.0.0.1, ECDSA P-256).
// Used exclusively by `run_quic_loopback_check()` for localhost self-tests — NEVER use in production.
const LOOPBACK_TEST_CERT_DER: &[u8] = &[
    0x30, 0x82, 0x01, 0x98, 0x30, 0x82, 0x01, 0x3f, 0xa0, 0x03, 0x02, 0x01, 0x02, 0x02, 0x14, 0x6e,
    0x63, 0x43, 0x54, 0x37, 0xa6, 0x62, 0x63, 0xee, 0x06, 0xa5, 0xa8, 0xf4, 0xfe, 0xe8, 0xfe, 0x03,
    0xbe, 0x33, 0xc9, 0x30, 0x0a, 0x06, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02, 0x30,
    0x14, 0x31, 0x12, 0x30, 0x10, 0x06, 0x03, 0x55, 0x04, 0x03, 0x0c, 0x09, 0x6c, 0x6f, 0x63, 0x61,
    0x6c, 0x68, 0x6f, 0x73, 0x74, 0x30, 0x1e, 0x17, 0x0d, 0x32, 0x36, 0x31, 0x32, 0x31, 0x31, 0x30,
    0x35, 0x31, 0x30, 0x33, 0x39, 0x5a, 0x17, 0x0d, 0x33, 0x36, 0x31, 0x32, 0x30, 0x38, 0x30, 0x35,
    0x31, 0x30, 0x33, 0x39, 0x5a, 0x30, 0x14, 0x31, 0x12, 0x30, 0x10, 0x06, 0x03, 0x55, 0x04, 0x03,
    0x0c, 0x09, 0x6c, 0x6f, 0x63, 0x61, 0x6c, 0x68, 0x6f, 0x73, 0x74, 0x30, 0x59, 0x30, 0x13, 0x06,
    0x07, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01, 0x06, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03,
    0x01, 0x07, 0x03, 0x42, 0x00, 0x04, 0x32, 0x6e, 0x10, 0x5f, 0x78, 0x38, 0xe8, 0xce, 0xb1, 0xd6,
    0x69, 0x7a, 0x62, 0x73, 0xda, 0x72, 0x71, 0x3d, 0x6f, 0x6c, 0x5f, 0x93, 0x8e, 0xe5, 0xd5, 0xb7,
    0xf4, 0xcd, 0xac, 0xdb, 0xfb, 0xff, 0x2a, 0xc5, 0xfc, 0x22, 0x32, 0x2f, 0xe4, 0x64, 0x4f, 0xfe,
    0x30, 0x5e, 0xd6, 0xd7, 0x0c, 0x8b, 0xe2, 0x27, 0xd8, 0x38, 0xd3, 0x99, 0x7f, 0xca, 0xa2, 0xa3,
    0xa2, 0xfe, 0x5b, 0x38, 0x48, 0x39, 0xa3, 0x6f, 0x30, 0x6d, 0x30, 0x1d, 0x06, 0x03, 0x55, 0x1d,
    0x0e, 0x04, 0x16, 0x04, 0x14, 0x35, 0x0a, 0xe3, 0x4c, 0x77, 0x3c, 0x1f, 0x6e, 0x40, 0x1c, 0xde,
    0x57, 0xa2, 0x1a, 0x38, 0xd0, 0x62, 0x43, 0xb7, 0x64, 0x30, 0x1f, 0x06, 0x03, 0x55, 0x1d, 0x23,
    0x04, 0x18, 0x30, 0x16, 0x80, 0x14, 0x35, 0x0a, 0xe3, 0x4c, 0x77, 0x3c, 0x1f, 0x6e, 0x40, 0x1c,
    0xde, 0x57, 0xa2, 0x1a, 0x38, 0xd0, 0x62, 0x43, 0xb7, 0x64, 0x30, 0x0f, 0x06, 0x03, 0x55, 0x1d,
    0x13, 0x01, 0x01, 0xff, 0x04, 0x05, 0x30, 0x03, 0x01, 0x01, 0xff, 0x30, 0x1a, 0x06, 0x03, 0x55,
    0x1d, 0x11, 0x04, 0x13, 0x30, 0x11, 0x82, 0x09, 0x6c, 0x6f, 0x63, 0x61, 0x6c, 0x68, 0x6f, 0x73,
    0x74, 0x87, 0x04, 0x7f, 0x00, 0x00, 0x01, 0x30, 0x0a, 0x06, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d,
    0x04, 0x03, 0x02, 0x03, 0x47, 0x00, 0x30, 0x44, 0x02, 0x20, 0x0a, 0x8b, 0xd4, 0x47, 0x1f, 0x1f,
    0x1c, 0x07, 0x7a, 0x1c, 0x53, 0xc7, 0xc4, 0x79, 0xf6, 0x94, 0xa8, 0x79, 0x69, 0xc5, 0x24, 0x52,
    0x0c, 0xae, 0x04, 0xb4, 0xd2, 0x08, 0xc0, 0x7b, 0xf4, 0xc0, 0x02, 0x20, 0x43, 0xc3, 0x5b, 0x31,
    0x33, 0x24, 0xc7, 0x03, 0x30, 0xe3, 0xd1, 0xe4, 0xa0, 0x97, 0xef, 0x5f, 0x0e, 0xd6, 0xfd, 0x35,
    0xcd, 0xbf, 0x20, 0x7e, 0x13, 0xbd, 0xbf, 0x97, 0x7e, 0x59, 0x2c, 0xb2,
];

const LOOPBACK_TEST_KEY_DER: &[u8] = &[
    0x30, 0x81, 0x87, 0x02, 0x01, 0x00, 0x30, 0x13, 0x06, 0x07, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02,
    0x01, 0x06, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07, 0x04, 0x6d, 0x30, 0x6b, 0x02,
    0x01, 0x01, 0x04, 0x20, 0xe3, 0xa8, 0x43, 0xd9, 0x32, 0xd6, 0x34, 0x91, 0xc2, 0x74, 0xbe, 0x4d,
    0x49, 0x30, 0x1d, 0xcc, 0xac, 0x74, 0x11, 0x39, 0xa0, 0x57, 0x64, 0x5f, 0x9c, 0x58, 0x63, 0x15,
    0x06, 0x3a, 0x64, 0x99, 0xa1, 0x44, 0x03, 0x42, 0x00, 0x04, 0x32, 0x6e, 0x10, 0x5f, 0x78, 0x38,
    0xe8, 0xce, 0xb1, 0xd6, 0x69, 0x7a, 0x62, 0x73, 0xda, 0x72, 0x71, 0x3d, 0x6f, 0x6c, 0x5f, 0x93,
    0x8e, 0xe5, 0xd5, 0xb7, 0xf4, 0xcd, 0xac, 0xdb, 0xfb, 0xff, 0x2a, 0xc5, 0xfc, 0x22, 0x32, 0x2f,
    0xe4, 0x64, 0x4f, 0xfe, 0x30, 0x5e, 0xd6, 0xd7, 0x0c, 0x8b, 0xe2, 0x27, 0xd8, 0x38, 0xd3, 0x99,
    0x7f, 0xca, 0xa2, 0xa3, 0xa2, 0xfe, 0x5b, 0x38, 0x48, 0x39,
];

fn loopback_test_pin() -> CertSha256Pin {
    let digest = ring::digest::digest(&ring::digest::SHA256, LOOPBACK_TEST_CERT_DER);
    let mut sha256 = [0u8; 32];
    sha256.copy_from_slice(digest.as_ref());
    CertSha256Pin(sha256)
}

/// Returns `(cert_der, key_der, sha256_pin)` for the built-in localhost (`127.0.0.1`) self-test
/// fixture. Strictly for local loopback tests — NEVER deploy in production.
#[must_use]
pub fn loopback_test_credentials() -> (Vec<u8>, Vec<u8>, CertSha256Pin) {
    (
        LOOPBACK_TEST_CERT_DER.to_vec(),
        LOOPBACK_TEST_KEY_DER.to_vec(),
        loopback_test_pin(),
    )
}

/// Runs a live localhost UDP QUIC TLS 1.3 verification & benchmark:
/// 1. Starts `QuicServerAdapter` on `127.0.0.1:0` (`ALPN patina-1`, TLS 1.3 only, 0-RTT disabled).
/// 2. Proves a wrong SHA-256 certificate pin fails closed.
/// 3. Connects `QuicClientAdapter` with the matching SHA-256 leaf pin, sends 100 encrypted RFC 9221
///    gameplay datagrams + 4 reliable control streams, and measures real encrypted per-packet cost.
pub fn run_quic_loopback_check() -> Result<QuicBenchReport, NetError> {
    let pin = loopback_test_pin();
    let mut server = QuicServerAdapter::bind(QuicServerConfig {
        bind_addr: "127.0.0.1:0".into(),
        cert_der: LOOPBACK_TEST_CERT_DER.to_vec(),
        key_der: LOOPBACK_TEST_KEY_DER.to_vec(),
        max_peers: 8,
        max_datagram_bytes: MAX_DATAGRAM_BYTES,
    })?;
    let server_addr = server.local_addr().to_string();

    // 1. Negative security proof: wrong certificate pin MUST fail closed.
    let mut bad_pin_bytes = pin.0;
    bad_pin_bytes[0] ^= 0xFF;
    let wrong_pin_rejected = QuicClientAdapter::connect(QuicClientConfig {
        server_addr: server_addr.clone(),
        server_name: "localhost".into(),
        pinned_cert_sha256: CertSha256Pin(bad_pin_bytes),
        max_datagram_bytes: MAX_DATAGRAM_BYTES,
    })
    .is_err();

    // 2. Real encrypted TLS 1.3 QUIC handshake with exact SHA-256 pin.
    let t_hs = web_time::Instant::now();
    let mut client = QuicClientAdapter::connect(QuicClientConfig {
        server_addr,
        server_name: "localhost".into(),
        pinned_cert_sha256: pin,
        max_datagram_bytes: MAX_DATAGRAM_BYTES,
    })?;
    let handshake_ms = u64::try_from(t_hs.elapsed().as_millis()).unwrap_or(0);

    // Wait briefly for server to register PeerId(1).
    let mut server_peer = None;
    let mut evs = Vec::new();
    for _ in 0..100 {
        server.poll(0, &mut evs);
        for ev in evs.drain(..) {
            if let TransportEvent::Connected { peer, .. } = ev {
                server_peer = Some(peer);
            }
        }
        if server_peer.is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    let server_peer = server_peer.ok_or_else(|| NetError::Rejected {
        code: "quic_server_accept_timeout",
        detail: "QUIC server did not observe client Connected event".into(),
    })?;

    // 3. Measure 100 encrypted QUIC RFC 9221 datagrams + 4 reliable control frames.
    const DATAGRAM_COUNT: u32 = 100;
    const RELIABLE_COUNT: u32 = 4;
    let payload = [0x5Au8; 64];

    let t_dg = web_time::Instant::now();
    for i in 0..DATAGRAM_COUNT {
        let mut p = payload;
        p[0..4].copy_from_slice(&i.to_le_bytes());
        client.send(PeerId(1), Lane::InputUnreliable, &p)?;
    }
    for i in 0..RELIABLE_COUNT {
        let msg = format!("patina-control-{i}");
        server.send(server_peer, Lane::ControlReliable, msg.as_bytes())?;
    }

    let mut dg_rx = 0u32;
    let mut rel_rx = 0u32;
    let deadline = web_time::Instant::now() + Duration::from_secs(3);
    while (dg_rx < DATAGRAM_COUNT || rel_rx < RELIABLE_COUNT) && web_time::Instant::now() < deadline
    {
        server.poll(0, &mut evs);
        for ev in evs.drain(..) {
            if let TransportEvent::Message {
                lane: Lane::InputUnreliable,
                payload,
                ..
            } = ev
                && payload.len() == 64
            {
                dg_rx = dg_rx.saturating_add(1);
            }
        }
        client.poll(0, &mut evs);
        for ev in evs.drain(..) {
            if let TransportEvent::Message {
                lane: Lane::ControlReliable,
                payload,
                ..
            } = ev
                && payload.starts_with(b"patina-control-")
            {
                rel_rx = rel_rx.saturating_add(1);
            }
        }
        if dg_rx < DATAGRAM_COUNT || rel_rx < RELIABLE_COUNT {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    let elapsed_ns = u64::try_from(t_dg.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let per_pkt_ns = elapsed_ns / u64::from(dg_rx.max(1));

    let passed = wrong_pin_rejected && dg_rx >= 95 && rel_rx == RELIABLE_COUNT;
    Ok(QuicBenchReport {
        alpn: String::from_utf8_lossy(PATINA_QUIC_ALPN).into_owned(),
        tls_version: "TLS 1.3".into(),
        zero_rtt_disabled: true,
        handshake_ms,
        datagrams_sent: DATAGRAM_COUNT,
        datagrams_received: dg_rx,
        reliable_messages_received: rel_rx,
        encrypted_datagram_ns_per_packet: per_pkt_ns,
        wrong_pin_rejected,
        passed,
    })
}

#[cfg(test)]
mod tests {
    mod transport_cost;
    use super::*;

    #[test]
    fn a_peer_close_reason_is_reported_bounded_and_printable() {
        let closed = |reason: &[u8]| {
            closed_reason(Some(&quinn::ConnectionError::ApplicationClosed(
                quinn::ApplicationClose {
                    error_code: 0u32.into(),
                    reason: bytes::Bytes::copy_from_slice(reason),
                },
            )))
        };
        assert_eq!(closed_reason(None), "QUIC connection closed");
        assert_eq!(closed(b""), "QUIC connection closed");
        assert_eq!(
            closed(b"rejected: server_full: full"),
            "QUIC connection closed: rejected: server_full: full"
        );
        assert_eq!(closed(b"a\nb\x1b[2Jc"), "QUIC connection closed: ab[2Jc");
        let long = closed(&[b'x'; 10_000]);
        assert_eq!(
            long.len(),
            "QUIC connection closed: ".len() + MAX_REPORTED_CLOSE_REASON_BYTES
        );
    }

    /// Open raw streams against a real server: a stream that declares 64 KiB and ends after its
    /// header is dropped, and a valid message on the same connection still arrives.
    #[test]
    fn truncated_reliable_stream_is_dropped_and_later_streams_deliver() {
        let (cert_der, key_der, pin) = loopback_test_credentials();
        let mut server = QuicServerAdapter::bind(QuicServerConfig {
            bind_addr: "127.0.0.1:0".into(),
            cert_der,
            key_der,
            max_peers: 2,
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
        })
        .unwrap();
        let addr = server.local_addr();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (_endpoint, _conn) = rt.block_on(async {
            let mut endpoint =
                quinn::Endpoint::client(SocketAddr::from((std::net::Ipv4Addr::LOCALHOST, 0)))
                    .unwrap();
            endpoint.set_default_client_config(pinned_client_config(pin).unwrap());
            let conn = endpoint.connect(addr, "localhost").unwrap().await.unwrap();
            let mut truncated = conn.open_uni().await.unwrap();
            let mut header = [Lane::GameplayReliable.to_wire(), 0, 0, 0, 0];
            header[1..].copy_from_slice(&65_536u32.to_le_bytes());
            truncated.write_all(&header).await.unwrap();
            truncated.finish().unwrap();
            let mut valid = conn.open_uni().await.unwrap();
            valid
                .write_all(&[Lane::GameplayReliable.to_wire(), 2, 0, 0, 0, b'o', b'k'])
                .await
                .unwrap();
            valid.finish().unwrap();
            tokio::time::sleep(Duration::from_millis(200)).await;
            (endpoint, conn)
        });
        let mut events = Vec::new();
        server.poll(0, &mut events);
        let messages: Vec<&Vec<u8>> = events
            .iter()
            .filter_map(|e| match e {
                TransportEvent::Message { payload, .. } => Some(payload),
                _ => None,
            })
            .collect();
        assert_eq!(messages, vec![&b"ok".to_vec()], "{events:?}");
    }

    fn loopback_server() -> (QuicServerAdapter, CertSha256Pin) {
        let (cert_der, key_der, pin) = loopback_test_credentials();
        let server = QuicServerAdapter::bind(QuicServerConfig {
            bind_addr: "127.0.0.1:0".into(),
            cert_der,
            key_der,
            max_peers: 4,
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
        })
        .unwrap();
        (server, pin)
    }

    async fn raw_connection(
        addr: SocketAddr,
        pin: CertSha256Pin,
    ) -> (quinn::Endpoint, quinn::Connection) {
        let mut endpoint =
            quinn::Endpoint::client(SocketAddr::from((std::net::Ipv4Addr::LOCALHOST, 0))).unwrap();
        endpoint.set_default_client_config(pinned_client_config(pin).unwrap());
        let conn = endpoint.connect(addr, "localhost").unwrap().await.unwrap();
        (endpoint, conn)
    }

    #[test]
    fn pinned_client_can_join_a_classical_only_server() {
        let (cert, key, pin) = loopback_test_credentials();
        let mut provider = tls_provider();
        Arc::make_mut(&mut provider)
            .kx_groups
            .retain(|kx| kx.name() == rustls::NamedGroup::X25519);
        let mut tls = rustls::ServerConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![cert.into()], key.try_into().unwrap())
            .unwrap();
        tls.alpn_protocols = vec![PATINA_QUIC_ALPN.to_vec()];
        let crypto = quinn::crypto::rustls::QuicServerConfig::try_from(tls).unwrap();
        let config = quinn::ServerConfig::with_crypto(Arc::new(crypto));
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let server = quinn::Endpoint::server(config, "127.0.0.1:0".parse().unwrap()).unwrap();
            let addr = server.local_addr().unwrap();
            let accept = tokio::spawn(async move {
                let conn = server.accept().await.unwrap().await.unwrap();
                (server, conn)
            });
            let (_client, conn) = raw_connection(addr, pin).await;
            let (_server, _peer) = accept.await.unwrap();
            #[cfg(feature = "test-hooks")]
            assert_eq!(
                conn.handshake_data()
                    .unwrap()
                    .downcast::<quinn::crypto::rustls::HandshakeData>()
                    .unwrap()
                    .negotiated_key_exchange_group,
                rustls::NamedGroup::X25519
            );
            conn.close(0_u32.into(), b"done");
        });
    }

    #[test]
    fn pinned_quic_prefers_hybrid_and_accepts_classical_peers() {
        use rustls::NamedGroup::{X25519, X25519MLKEM768};
        let groups: Vec<_> = tls_provider().kx_groups.iter().map(|g| g.name()).collect();
        assert_eq!(groups, [X25519MLKEM768, X25519]);
        let (server, pin) = loopback_server();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            // The single-group connections prove interoperability without
            // Quinn's optional test instrumentation. The first uses the
            // production client config, including both key shares.
            for (only, expected) in [
                (None, X25519MLKEM768),
                (Some(X25519MLKEM768), X25519MLKEM768),
                (Some(X25519), X25519),
            ] {
                let cfg = if let Some(group) = only {
                    let mut provider = tls_provider();
                    Arc::make_mut(&mut provider)
                        .kx_groups
                        .retain(|kx| kx.name() == group);
                    pinned_client_with_provider(pin, PATINA_QUIC_ALPN, provider).unwrap()
                } else {
                    pinned_client_config(pin).unwrap()
                };
                let endpoint =
                    quinn::Endpoint::client(SocketAddr::from((std::net::Ipv4Addr::LOCALHOST, 0)))
                        .unwrap();
                let conn = endpoint
                    .connect_with(cfg, server.local_addr(), "localhost")
                    .unwrap()
                    .await
                    .unwrap();
                let handshake = conn
                    .handshake_data()
                    .unwrap()
                    .downcast::<quinn::crypto::rustls::HandshakeData>()
                    .unwrap();
                assert_eq!(handshake.protocol.as_deref(), Some(PATINA_QUIC_ALPN));
                #[cfg(feature = "test-hooks")]
                assert_eq!(handshake.negotiated_key_exchange_group, expected);
                #[cfg(not(feature = "test-hooks"))]
                let _ = expected;
                conn.close(0u32.into(), b"done");
            }
        });
    }

    /// A peer flooding datagrams between polls cannot evict another peer's connection events or
    /// its own reliable messages, and a lane arriving on the wrong channel is dropped.
    #[test]
    fn datagram_floods_keep_lifecycle_and_reliable_events_and_lanes_stay_on_their_channel() {
        let (mut server, pin) = loopback_server();
        let addr = server.local_addr();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let _kept = rt.block_on(async {
            let (endpoint_a, conn_a) = raw_connection(addr, pin).await;
            let (endpoint_b, conn_b) = raw_connection(addr, pin).await;
            // Wrong channels: a reliable lane as a datagram, an unreliable lane on a stream.
            conn_b
                .send_datagram(
                    [&[Lane::ControlReliable.to_wire()][..], b"spoofed datagram"]
                        .concat()
                        .into(),
                )
                .unwrap();
            let mut wrong = conn_b.open_uni().await.unwrap();
            let body = b"spoofed stream";
            let mut frame = vec![Lane::InputUnreliable.to_wire()];
            frame.extend_from_slice(&u32::try_from(body.len()).unwrap().to_le_bytes());
            frame.extend_from_slice(body);
            wrong.write_all(&frame).await.unwrap();
            wrong.finish().unwrap();
            let mut right = conn_b.open_uni().await.unwrap();
            right
                .write_all(&[Lane::GameplayReliable.to_wire(), 2, 0, 0, 0, b'o', b'k'])
                .await
                .unwrap();
            right.finish().unwrap();
            tokio::time::sleep(Duration::from_millis(100)).await;
            conn_a.close(0u32.into(), b"bye");
            tokio::time::sleep(Duration::from_millis(100)).await;
            for i in 0..3000u16 {
                let mut datagram = vec![Lane::InputUnreliable.to_wire()];
                datagram.extend_from_slice(&i.to_le_bytes());
                while conn_b.send_datagram(datagram.clone().into()).is_err() {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
                if i % 256 == 0 {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }
            tokio::time::sleep(Duration::from_millis(300)).await;
            (endpoint_a, endpoint_b, conn_b)
        });

        let mut events = Vec::new();
        server.poll(0, &mut events);
        let connected = events
            .iter()
            .filter(|e| matches!(e, TransportEvent::Connected { .. }))
            .count();
        let disconnected = events
            .iter()
            .filter(|e| matches!(e, TransportEvent::Disconnected { .. }))
            .count();
        assert_eq!((connected, disconnected), (2, 1), "lifecycle events lost");
        let mut reliable = Vec::new();
        let mut datagrams = 0usize;
        for event in &events {
            if let TransportEvent::Message { lane, payload, .. } = event {
                assert!(
                    !payload.starts_with(b"spoofed"),
                    "{lane:?} on the wrong channel"
                );
                if lane.is_reliable() {
                    reliable.push(payload.clone());
                } else {
                    datagrams += 1;
                }
            }
        }
        assert_eq!(reliable, vec![b"ok".to_vec()]);
        assert!(datagrams <= MAX_INBOUND_DATAGRAMS, "{datagrams}");
        assert!(datagrams > 0);
        assert_eq!(
            u64::try_from(datagrams).unwrap() + server.stats().packets_dropped_stale,
            3000,
            "every flood datagram is either queued or counted as dropped"
        );
    }

    /// A peer sending reliable messages faster than `poll` drains them is held back by flow
    /// control: at most its byte budget waits in the queue, and every message still arrives, once
    /// and in order.
    #[test]
    fn reliable_floods_wait_for_poll_instead_of_growing_or_dropping() {
        let (mut server, pin) = loopback_server();
        let addr = server.local_addr();
        let count = 32u32;
        let writer = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(async {
                let (_endpoint, conn) = raw_connection(addr, pin).await;
                let mut stream = conn.open_uni().await.unwrap();
                for i in 0..count {
                    let mut frame = vec![Lane::GameplayReliable.to_wire()];
                    frame.extend_from_slice(&(60u32 * 1024).to_le_bytes());
                    let mut body = vec![0u8; 60 * 1024];
                    body[..4].copy_from_slice(&i.to_le_bytes());
                    frame.extend_from_slice(&body);
                    stream.write_all(&frame).await.unwrap();
                }
                stream.finish().unwrap();
                // Hold the connection until the server has read everything.
                let _ = tokio::time::timeout(Duration::from_secs(10), stream.stopped()).await;
            });
        });

        std::thread::sleep(Duration::from_millis(400));
        let mut events = Vec::new();
        server.poll(0, &mut events);
        let waiting: usize = events
            .iter()
            .map(|e| match e {
                TransportEvent::Message { payload, .. } => payload.len(),
                _ => 0,
            })
            .sum();
        assert!(
            waiting <= MAX_PENDING_RELIABLE_BYTES_PER_PEER,
            "{waiting} bytes waited for one peer"
        );

        let mut received = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            for event in events.drain(..) {
                if let TransportEvent::Message { payload, .. } = event {
                    received.push(u32::from_le_bytes(payload[..4].try_into().unwrap()));
                }
            }
            if received.len() >= usize::try_from(count).unwrap() || Instant::now() > deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
            server.poll(0, &mut events);
        }
        assert_eq!(received, (0..count).collect::<Vec<u32>>());
        writer.join().unwrap();
    }

    /// The built-in pin is the certificate's SHA-256, as `engine_core` computes it.
    #[test]
    fn loopback_test_pin_is_the_certificate_digest() {
        assert_eq!(
            loopback_test_pin(),
            CertSha256Pin::from_hex(&sha256_hex(LOOPBACK_TEST_CERT_DER)).unwrap()
        );
    }

    /// Far more reliable messages than the per-peer stream limit, sent at once, all arrive in the
    /// order they were sent, in both directions: each lane is one long-lived stream.
    /// `connect_nonblocking` returns at once and reports the handshake from `poll`. A client
    /// dropped or disconnected mid-handshake stops at once instead of waiting out the timeout.
    #[test]
    fn a_nonblocking_client_reports_its_handshake_and_stops_when_dropped() {
        let silent = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let config = |addr: String| QuicClientConfig {
            server_addr: addr,
            server_name: "localhost".into(),
            pinned_cert_sha256: loopback_test_credentials().2,
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
        };
        let started = std::time::Instant::now();
        let client = QuicClientAdapter::connect_nonblocking(config(
            silent.local_addr().unwrap().to_string(),
        ))
        .unwrap();
        assert!(started.elapsed() < Duration::from_millis(500));
        std::thread::sleep(Duration::from_millis(200));
        let dropping = std::time::Instant::now();
        drop(client);
        assert!(
            dropping.elapsed() < Duration::from_secs(1),
            "drop waited {:?}",
            dropping.elapsed()
        );

        let mut client = QuicClientAdapter::connect_nonblocking(config(
            silent.local_addr().unwrap().to_string(),
        ))
        .unwrap();
        assert!(
            client
                .send(PeerId(1), Lane::ControlReliable, b"early")
                .is_err()
        );
        client.disconnect(PeerId(1), "gave up");
        let mut events = Vec::new();
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while events.is_empty() {
            assert!(std::time::Instant::now() < deadline, "no disconnect");
            client.poll(0, &mut events);
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            matches!(&events[..], [TransportEvent::Disconnected { reason, .. }] if reason.contains("gave up")),
            "{events:?}"
        );

        let (cert_der, key_der, _) = loopback_test_credentials();
        let mut server = QuicServerAdapter::bind(QuicServerConfig {
            bind_addr: "127.0.0.1:0".into(),
            cert_der,
            key_der,
            max_peers: 2,
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
        })
        .unwrap();
        let mut client =
            QuicClientAdapter::connect_nonblocking(config(server.local_addr().to_string()))
                .unwrap();
        let mut events = Vec::new();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while events.is_empty() {
            assert!(std::time::Instant::now() < deadline, "never connected");
            let mut ignored = Vec::new();
            server.poll(0, &mut ignored);
            client.poll(0, &mut events);
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            matches!(&events[..], [TransportEvent::Connected { .. }]),
            "{events:?}"
        );
        client
            .send(PeerId(1), Lane::ControlReliable, b"hello")
            .unwrap();
    }

    /// A datagram burst that fills the send queue cannot crowd out reliable messages: the
    /// datagrams past the queue's share are refused, and every reliable send still succeeds.
    #[test]
    fn a_datagram_burst_leaves_room_for_reliable_messages() {
        let (cert_der, key_der, pin) = loopback_test_credentials();
        let mut server = QuicServerAdapter::bind(QuicServerConfig {
            bind_addr: "127.0.0.1:0".into(),
            cert_der,
            key_der,
            max_peers: 2,
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
        })
        .unwrap();
        let mut client = QuicClientAdapter::connect(QuicClientConfig {
            server_addr: server.local_addr().to_string(),
            server_name: "localhost".into(),
            pinned_cert_sha256: pin,
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
        })
        .unwrap();
        let mut server_events = Vec::new();
        poll_until(&mut server, &mut server_events, |e| {
            e.iter()
                .any(|e| matches!(e, TransportEvent::Connected { .. }))
        });
        let Some(TransportEvent::Connected { peer, .. }) = server_events.first().cloned() else {
            panic!("no peer: {server_events:?}");
        };
        let mut refused = 0;
        for i in 0..5_000u32 {
            if server
                .send(peer, Lane::StateUnreliable, &i.to_le_bytes())
                .is_err()
            {
                refused += 1;
            }
        }
        assert!(refused > 0, "the burst never filled the queue");
        for i in 0..64u32 {
            server
                .send(peer, Lane::GameplayReliable, &i.to_le_bytes())
                .unwrap_or_else(|e| panic!("reliable send {i} refused: {e}"));
        }
        let mut client_events = Vec::new();
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let reliable = |events: &[TransportEvent]| {
            events
                .iter()
                .filter(|e| {
                    matches!(e, TransportEvent::Message { lane, .. } if *lane == Lane::GameplayReliable)
                })
                .count()
        };
        while reliable(&client_events) < 64 {
            assert!(
                std::time::Instant::now() < deadline,
                "reliable messages lost"
            );
            client.poll(0, &mut client_events);
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Only a deliberate close waits for the WebTransport session's reason; a timed-out or reset
    /// connection is reported at once.
    #[test]
    fn only_a_deliberate_close_waits_for_the_session_reason() {
        let app = quinn::ConnectionError::ApplicationClosed(quinn::ApplicationClose {
            error_code: 0u32.into(),
            reason: bytes::Bytes::from_static(b"bye"),
        });
        assert!(session_may_say_why(Some(&app)));
        assert!(session_may_say_why(Some(
            &quinn::ConnectionError::LocallyClosed
        )));
        assert!(!session_may_say_why(Some(
            &quinn::ConnectionError::TimedOut
        )));
        assert!(!session_may_say_why(Some(&quinn::ConnectionError::Reset)));
        assert!(!session_may_say_why(None));
    }

    /// A disconnect is never lost to a full command queue: it closes the peer at once and the
    /// slot is free for the next player.
    #[cfg(feature = "test-hooks")]
    #[test]
    fn a_disconnect_behind_a_full_command_queue_still_closes_the_peer() {
        let (cert_der, key_der, pin) = loopback_test_credentials();
        let mut server = QuicServerAdapter::bind(QuicServerConfig {
            bind_addr: "127.0.0.1:0".into(),
            cert_der,
            key_der,
            max_peers: 1,
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
        })
        .unwrap();
        let config = QuicClientConfig {
            server_addr: server.local_addr().to_string(),
            server_name: "localhost".into(),
            pinned_cert_sha256: pin,
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
        };
        let mut client = QuicClientAdapter::connect(config.clone()).unwrap();
        let mut server_events = Vec::new();
        poll_until(&mut server, &mut server_events, |e| {
            e.iter()
                .any(|e| matches!(e, TransportEvent::Connected { .. }))
        });
        let Some(TransportEvent::Connected { peer, .. }) = server_events.first().cloned() else {
            panic!("no peer: {server_events:?}");
        };
        server_events.clear();

        let resume = server.pause_io();
        let mut queued = 0;
        while server.send(peer, Lane::GameplayReliable, b"queued").is_ok() {
            queued += 1;
        }
        // Reliable messages leave room for disconnects; fill that room too.
        for _ in 0..RESERVED_CONTROL_CMDS {
            server.open_stalled_stream(PeerId(u64::MAX));
        }
        assert!(queued > 0);
        server.disconnect(peer, "kicked while busy");
        let mut events = Vec::new();
        server.poll(0, &mut events);
        assert!(
            events.iter().any(|e| matches!(
                e,
                TransportEvent::Disconnected { peer: p, reason } if *p == peer && reason == "kicked while busy"
            )),
            "{events:?}"
        );
        drop(resume);

        // The client sees its connection close, and the one slot takes a new player.
        let mut client_events = Vec::new();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !client_events
            .iter()
            .any(|e| matches!(e, TransportEvent::Disconnected { .. }))
        {
            assert!(std::time::Instant::now() < deadline, "{client_events:?}");
            client.poll(0, &mut client_events);
            std::thread::sleep(Duration::from_millis(5));
        }
        let _second = QuicClientAdapter::connect(config).unwrap();
        poll_until(&mut server, &mut events, |e| {
            e.iter()
                .any(|e| matches!(e, TransportEvent::Connected { peer: p, .. } if *p != peer))
        });
        assert!(
            events
                .iter()
                .any(|e| matches!(e, TransportEvent::Connected { peer: p, .. } if *p != peer)),
            "the freed slot took no new player: {events:?}"
        );
        // The disconnect is reported once, not again when the I/O thread catches up.
        let reports = events
            .iter()
            .filter(|e| matches!(e, TransportEvent::Disconnected { peer: p, .. } if *p == peer))
            .count();
        assert_eq!(reports, 1, "{events:?}");
    }

    /// A reliable message that was waiting for queue room when its peer disconnected is
    /// dropped, not delivered after the `Disconnected`: a `MultiTransportAdapter` would map such
    /// a message to a new peer that never goes away.
    #[test]
    fn no_reliable_message_follows_a_peers_disconnect() {
        use crate::multi_transport::MultiTransportAdapter;
        use crate::ws_adapter::WsServerAdapter;
        let (cert_der, key_der, pin) = loopback_test_credentials();
        let server = QuicServerAdapter::bind(QuicServerConfig {
            bind_addr: "127.0.0.1:0".into(),
            cert_der,
            key_der,
            max_peers: 2,
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
        })
        .unwrap();
        let addr = server.local_addr().to_string();
        let mut multi: MultiTransportAdapter<QuicServerAdapter, WsServerAdapter> =
            MultiTransportAdapter::new(server, None);
        let mut client = QuicClientAdapter::connect(QuicClientConfig {
            server_addr: addr,
            server_name: "localhost".into(),
            pinned_cert_sha256: pin,
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
        })
        .unwrap();
        let mut events = Vec::new();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !events
            .iter()
            .any(|e| matches!(e, TransportEvent::Connected { .. }))
        {
            assert!(std::time::Instant::now() < deadline, "no connection");
            multi.poll(0, &mut events);
            std::thread::sleep(Duration::from_millis(5));
        }
        // More than the 256 KiB a peer may have queued, so the last messages wait for room.
        let big = vec![7u8; 60 * 1024];
        for _ in 0..6 {
            client
                .send(PeerId(1), Lane::GameplayReliable, &big)
                .unwrap();
        }
        std::thread::sleep(Duration::from_millis(500));
        client.disconnect(PeerId(1), "leaving");
        std::thread::sleep(Duration::from_millis(500));
        for _ in 0..10 {
            multi.poll(0, &mut events);
            std::thread::sleep(Duration::from_millis(20));
        }
        let disconnect_at = events
            .iter()
            .position(|e| matches!(e, TransportEvent::Disconnected { .. }))
            .expect("the server saw the disconnect");
        let late: Vec<_> = events[disconnect_at..]
            .iter()
            .filter(|e| matches!(e, TransportEvent::Message { .. }))
            .collect();
        assert!(
            late.is_empty(),
            "{} messages after Disconnected",
            late.len()
        );
        assert_eq!(multi.primary_peer_count(), 0);
    }

    #[test]
    fn reliable_messages_beyond_the_stream_limit_all_arrive_in_order() {
        let (cert_der, key_der, pin) = loopback_test_credentials();
        let mut server = QuicServerAdapter::bind(QuicServerConfig {
            bind_addr: "127.0.0.1:0".into(),
            cert_der,
            key_der,
            max_peers: 2,
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
        })
        .unwrap();
        let mut client = QuicClientAdapter::connect(QuicClientConfig {
            server_addr: server.local_addr().to_string(),
            server_name: "localhost".into(),
            pinned_cert_sha256: pin,
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
        })
        .unwrap();
        let mut server_events = Vec::new();
        poll_until(&mut server, &mut server_events, |e| {
            e.iter()
                .any(|e| matches!(e, TransportEvent::Connected { .. }))
        });
        let Some(TransportEvent::Connected { peer, .. }) = server_events.first().cloned() else {
            panic!("no peer: {server_events:?}");
        };
        let count = MAX_CONCURRENT_UNI_STREAMS_PER_PEER * 8;
        for i in 0..count {
            client
                .send(PeerId(1), Lane::GameplayReliable, &i.to_le_bytes())
                .unwrap();
            server
                .send(peer, Lane::GameplayReliable, &i.to_le_bytes())
                .unwrap();
        }
        let messages = |events: &[TransportEvent]| -> Vec<u32> {
            events
                .iter()
                .filter_map(|e| match e {
                    TransportEvent::Message { payload, .. } => {
                        Some(u32::from_le_bytes(payload[..].try_into().unwrap()))
                    }
                    _ => None,
                })
                .collect()
        };
        let mut client_events = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        let all = usize::try_from(count).unwrap();
        while Instant::now() < deadline
            && (messages(&server_events).len() < all || messages(&client_events).len() < all)
        {
            server.poll(0, &mut server_events);
            client.poll(0, &mut client_events);
            std::thread::sleep(Duration::from_millis(5));
        }
        let sent: Vec<u32> = (0..count).collect();
        assert_eq!(messages(&server_events), sent);
        assert_eq!(messages(&client_events), sent);
    }

    use crate::webtransport_server::WebTransportServerConfig;
    use std::time::Instant;
    use web_transport_proto::VarInt;

    fn webtransport_server(max_peers: u32) -> (QuicServerAdapter, CertSha256Pin) {
        let cert = crate::dev_cert::generate_browser_dev_certificate(3600).unwrap();
        let server = QuicServerAdapter::bind_with_webtransport(
            QuicServerConfig {
                bind_addr: "127.0.0.1:0".into(),
                cert_der: cert.cert_der,
                key_der: cert.key_pkcs8_der,
                max_peers,
                max_datagram_bytes: MAX_DATAGRAM_BYTES,
            },
            Some(WebTransportServerConfig {
                path: "/patina".into(),
                allowed_origins: vec!["https://game.example".into()],
            }),
        )
        .unwrap();
        (server, cert.pin)
    }

    /// What a browser does: HTTP/3 SETTINGS, then an extended CONNECT.
    async fn open_browser_session(
        addr: SocketAddr,
        pin: CertSha256Pin,
        path: &str,
        origin: &str,
    ) -> (
        quinn::Endpoint,
        quinn::Connection,
        quinn::SendStream,
        quinn::SendStream,
        u16,
    ) {
        let session = crate::webtransport_server::open_client_session(addr, pin, path, origin)
            .await
            .unwrap();
        (
            session.endpoint,
            session.conn,
            session.control,
            session.connect_send,
            session.status,
        )
    }

    fn poll_until(
        server: &mut QuicServerAdapter,
        events: &mut Vec<TransportEvent>,
        done: impl Fn(&[TransportEvent]) -> bool,
    ) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !done(events) && Instant::now() < deadline {
            server.poll(0, events);
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Chromium opens its QPACK streams lazily, so a WebTransport stream it opens later makes
    /// QUIC open them implicitly, empty. The server must leave them be: stopping one is a
    /// connection error to Chromium, which dropped every session 5 s after its first reliable
    /// message.
    #[test]
    fn empty_implicitly_opened_streams_do_not_end_a_webtransport_session() {
        let (mut server, pin) = webtransport_server(4);
        let addr = server.local_addr();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (_endpoint, conn, _control, _connect_send, status) = rt.block_on(open_browser_session(
            addr,
            pin,
            "/patina",
            "https://game.example",
        ));
        assert_eq!(status, 200);
        let session = 0u64;
        let message = |text: &[u8]| {
            let mut frame = vec![Lane::ControlReliable.to_wire()];
            frame.extend_from_slice(&u32::try_from(text.len()).unwrap().to_le_bytes());
            frame.extend_from_slice(text);
            frame
        };
        let (mut qpack, mut lane) = rt.block_on(async {
            // Opened, never written: like Chromium's QPACK encoder stream.
            let qpack = conn.open_uni().await.unwrap();
            let mut lane = conn.open_uni().await.unwrap();
            let mut first = crate::webtransport_server::uni_stream_header(session).unwrap();
            first.extend_from_slice(&message(b"first"));
            lane.write_all(&first).await.unwrap();
            // This runtime only sends while it runs.
            tokio::time::sleep(Duration::from_millis(100)).await;
            (qpack, lane)
        });
        let got = |text: &'static [u8]| {
            move |e: &[TransportEvent]| {
                e.iter().any(
                    |e| matches!(e, TransportEvent::Message { payload, .. } if payload == text),
                )
            }
        };
        let mut events = Vec::new();
        poll_until(&mut server, &mut events, got(b"first"));
        assert!(got(b"first")(&events), "{events:?}");

        // Past the old 5 s classification deadline, the empty stream and the session both live.
        rt.block_on(async {
            tokio::time::sleep(Duration::from_millis(5_500)).await;
            // The QPACK encoder stream type, sent late.
            qpack.write_all(&[0x02]).await.unwrap();
            lane.write_all(&message(b"second")).await.unwrap();
            tokio::time::sleep(Duration::from_millis(200)).await;
            qpack
                .write_all(&[0x00])
                .await
                .expect("the server stopped the empty stream");
            assert!(conn.close_reason().is_none(), "{:?}", conn.close_reason());
        });
        poll_until(&mut server, &mut events, got(b"second"));
        assert!(got(b"second")(&events), "{events:?}");
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, TransportEvent::Disconnected { .. })),
            "{events:?}"
        );
    }

    /// A peer that stops a reliable lane's stream can never receive that lane again, so the
    /// server closes it, through the WebTransport session close, instead of reporting every
    /// later send as sent.
    #[test]
    fn a_stopped_reliable_lane_stream_closes_the_peer() {
        let (mut server, pin) = webtransport_server(4);
        let addr = server.local_addr();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (_endpoint, conn, _control, _connect_send, status) = rt.block_on(open_browser_session(
            addr,
            pin,
            "/patina",
            "https://game.example",
        ));
        assert_eq!(status, 200);
        let mut events = Vec::new();
        poll_until(&mut server, &mut events, |e| {
            e.iter()
                .any(|e| matches!(e, TransportEvent::Connected { .. }))
        });
        let Some(TransportEvent::Connected { peer, .. }) = events.first().cloned() else {
            panic!("{events:?}");
        };
        server.send(peer, Lane::ControlReliable, b"first").unwrap();
        let close = rt.block_on(async {
            loop {
                let mut recv = tokio::time::timeout(Duration::from_secs(5), conn.accept_uni())
                    .await
                    .unwrap()
                    .unwrap();
                if VarInt::read(&mut recv).await.unwrap().into_inner()
                    == crate::webtransport_server::STREAM_WEBTRANSPORT_UNI
                {
                    recv.stop(quinn::VarInt::from_u32(0)).unwrap();
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
            server.send(peer, Lane::ControlReliable, b"second").unwrap();
            tokio::time::timeout(Duration::from_secs(5), conn.closed())
                .await
                .expect("the server kept a peer whose lane stream it cannot write")
        });
        match close {
            quinn::ConnectionError::ApplicationClosed(close) => {
                // The session watcher's close: the browser heard the reason in a capsule first.
                assert_eq!(close.error_code, quinn::VarInt::from_u32(0x100));
                assert_eq!(&close.reason[..], RELIABLE_LANE_FAILED_REASON.as_bytes());
            }
            other => panic!("{other:?}"),
        }
        let mut events = Vec::new();
        poll_until(&mut server, &mut events, |e| {
            e.iter()
                .any(|e| matches!(e, TransportEvent::Disconnected { .. }))
        });
        assert!(
            events
                .iter()
                .any(|e| matches!(e, TransportEvent::Disconnected { peer: p, .. } if *p == peer)),
            "{events:?}"
        );
    }

    /// A second HTTP/3 control stream is a connection error (RFC 9114 section 6.2.1); the
    /// server closes the connection instead of draining any number of them.
    #[test]
    fn a_duplicate_http3_control_stream_closes_the_connection() {
        let (mut server, pin) = webtransport_server(4);
        let addr = server.local_addr();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        // The session already opened one control stream.
        let (_endpoint, conn, _control, _connect_send, status) = rt.block_on(open_browser_session(
            addr,
            pin,
            "/patina",
            "https://game.example",
        ));
        assert_eq!(status, 200);
        let reason = rt.block_on(async {
            let mut second = conn.open_uni().await.unwrap();
            second.write_all(&[0x00]).await.unwrap();
            tokio::time::timeout(Duration::from_secs(5), conn.closed())
                .await
                .expect("the server kept the connection")
        });
        match reason {
            quinn::ConnectionError::ApplicationClosed(close) => {
                assert_eq!(close.error_code, quinn::VarInt::from_u32(0x103));
            }
            other => panic!("{other:?}"),
        }
        let mut events = Vec::new();
        poll_until(&mut server, &mut events, |e| {
            e.iter()
                .any(|e| matches!(e, TransportEvent::Disconnected { .. }))
        });
        assert!(
            events
                .iter()
                .any(|e| matches!(e, TransportEvent::Disconnected { .. })),
            "{events:?}"
        );
    }

    /// An HTTP/3 control or QPACK stream may carry only so much; past the cap the connection is
    /// closed with `H3_EXCESSIVE_LOAD` instead of read for free.
    #[test]
    fn a_flooded_qpack_stream_closes_the_connection() {
        let (mut server, pin) = webtransport_server(4);
        let addr = server.local_addr();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (_endpoint, conn, _control, _connect_send, status) = rt.block_on(open_browser_session(
            addr,
            pin,
            "/patina",
            "https://game.example",
        ));
        assert_eq!(status, 200);
        let reason = rt.block_on(async {
            let mut encoder = conn.open_uni().await.unwrap();
            // Stream type 0x02, QPACK encoder, then twice the cap.
            encoder.write_all(&[0x02]).await.unwrap();
            let chunk = vec![0u8; 64 * 1024];
            let cap = crate::webtransport_server::MAX_H3_CONTROL_STREAM_BYTES;
            let mut sent = 0u64;
            while sent <= 2 * cap {
                if encoder.write_all(&chunk).await.is_err() {
                    break;
                }
                sent += 64 * 1024;
            }
            tokio::time::timeout(Duration::from_secs(5), conn.closed())
                .await
                .expect("the server kept the connection")
        });
        match reason {
            quinn::ConnectionError::ApplicationClosed(close) => {
                assert_eq!(close.error_code, quinn::VarInt::from_u32(0x107));
            }
            other => panic!("{other:?}"),
        }
        let mut events = Vec::new();
        poll_until(&mut server, &mut events, |e| {
            e.iter()
                .any(|e| matches!(e, TransportEvent::Disconnected { .. }))
        });
    }

    /// A browser-style client opens a WebTransport session on the shared endpoint, both lane
    /// kinds work in both directions, and closing the session disconnects the peer.
    #[test]
    fn webtransport_session_carries_both_lane_kinds_and_ends_with_the_session() {
        let (mut server, pin) = webtransport_server(4);
        let addr = server.local_addr();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (endpoint, conn, control, mut connect_send, status) = rt.block_on(
            open_browser_session(addr, pin, "/patina", "https://game.example"),
        );
        assert_eq!(status, 200);
        let session = 0u64; // the client's first bidirectional stream
        rt.block_on(async {
            conn.send_datagram(
                [&[0u8][..], &[Lane::InputUnreliable.to_wire()], b"dg-up"]
                    .concat()
                    .into(),
            )
            .unwrap();
            let mut uni = conn.open_uni().await.unwrap();
            let mut header = crate::webtransport_server::uni_stream_header(session).unwrap();
            header.extend_from_slice(&[Lane::ControlReliable.to_wire(), 9, 0, 0, 0]);
            uni.write_all(&header).await.unwrap();
            uni.write_all(b"stream-up").await.unwrap();
            uni.finish().unwrap();
            tokio::time::sleep(Duration::from_millis(50)).await;
        });

        let mut events = Vec::new();
        poll_until(&mut server, &mut events, |e| {
            e.iter()
                .filter(|e| matches!(e, TransportEvent::Message { .. }))
                .count()
                == 2
        });
        let Some(TransportEvent::Connected { peer, remote_label }) = events.first().cloned() else {
            panic!("expected Connected first: {events:?}");
        };
        assert!(
            remote_label.contains("webtransport /patina origin https://game.example"),
            "{remote_label}"
        );
        let mut got: Vec<(Lane, Vec<u8>)> = events
            .iter()
            .filter_map(|e| match e {
                TransportEvent::Message { lane, payload, .. } => Some((*lane, payload.clone())),
                _ => None,
            })
            .collect();
        got.sort_by_key(|(lane, _)| lane.to_wire());
        assert_eq!(
            got,
            vec![
                (Lane::ControlReliable, b"stream-up".to_vec()),
                (Lane::InputUnreliable, b"dg-up".to_vec()),
            ]
        );

        server
            .send(peer, Lane::StateUnreliable, b"dg-down")
            .unwrap();
        server
            .send(peer, Lane::GameplayReliable, b"stream-down")
            .unwrap();
        let (datagram, stream) = rt.block_on(async {
            let datagram = tokio::time::timeout(Duration::from_secs(5), conn.read_datagram())
                .await
                .unwrap()
                .unwrap();
            // Skip the server's HTTP/3 control stream; take its WebTransport stream.
            loop {
                let mut recv = tokio::time::timeout(Duration::from_secs(5), conn.accept_uni())
                    .await
                    .unwrap()
                    .unwrap();
                if VarInt::read(&mut recv).await.unwrap().into_inner()
                    != crate::webtransport_server::STREAM_WEBTRANSPORT_UNI
                {
                    continue;
                }
                assert_eq!(VarInt::read(&mut recv).await.unwrap().into_inner(), session);
                // The lane's stream stays open for later messages; read one frame.
                let mut frame = vec![0u8; 5 + b"stream-down".len()];
                recv.read_exact(&mut frame).await.unwrap();
                break (datagram, frame);
            }
        });
        assert_eq!(
            &datagram[..],
            [&[0u8][..], &[Lane::StateUnreliable.to_wire()], b"dg-down"].concat()
        );
        assert_eq!(
            stream,
            [
                &[Lane::GameplayReliable.to_wire(), 11, 0, 0, 0][..],
                b"stream-down"
            ]
            .concat()
        );

        // Ending the CONNECT stream ends the session and the peer.
        connect_send.finish().unwrap();
        // The client's runtime only sends while it is driven.
        rt.block_on(async { tokio::time::sleep(Duration::from_millis(100)).await });
        let mut events = Vec::new();
        poll_until(&mut server, &mut events, |e| {
            e.iter()
                .any(|e| matches!(e, TransportEvent::Disconnected { .. }))
        });
        assert!(
            events
                .iter()
                .any(|e| matches!(e, TransportEvent::Disconnected { peer: p, .. } if *p == peer)),
            "{events:?}"
        );
        assert!(server.send(peer, Lane::StateUnreliable, b"late").is_err());
        drop((control, conn, endpoint));
    }

    /// A WebTransport peer can send and receive far more reliable messages than the per-peer
    /// stream limit, and each lane keeps its order.
    #[test]
    fn webtransport_reliable_bursts_beyond_the_stream_limit_all_arrive() {
        let (mut server, pin) = webtransport_server(2);
        let addr = server.local_addr();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (_endpoint, conn, _control, _connect_send, status) = rt.block_on(open_browser_session(
            addr,
            pin,
            "/patina",
            "https://game.example",
        ));
        assert_eq!(status, 200);
        let count = MAX_CONCURRENT_UNI_STREAMS_PER_PEER * 8;
        let mut events = Vec::new();
        poll_until(&mut server, &mut events, |e| {
            e.iter()
                .any(|e| matches!(e, TransportEvent::Connected { .. }))
        });
        let Some(TransportEvent::Connected { peer, .. }) = events.first().cloned() else {
            panic!("no peer: {events:?}");
        };
        for i in 0..count {
            server
                .send(peer, Lane::GameplayReliable, &i.to_le_bytes())
                .unwrap();
        }
        // Like a browser, also keep the two QPACK streams open.
        let _qpack = rt.block_on(async {
            let mut encoder = conn.open_uni().await.unwrap();
            encoder.write_all(&[0x02]).await.unwrap();
            let mut decoder = conn.open_uni().await.unwrap();
            decoder.write_all(&[0x03]).await.unwrap();
            (encoder, decoder)
        });
        // Like a browser, send every message on the lane's one stream.
        rt.block_on(async {
            let mut uni = conn.open_uni().await.unwrap();
            let mut stream = crate::webtransport_server::uni_stream_header(0)
                .unwrap()
                .to_vec();
            for i in 0..count {
                stream.extend_from_slice(&[Lane::GameplayReliable.to_wire(), 4, 0, 0, 0]);
                stream.extend_from_slice(&i.to_le_bytes());
            }
            uni.write_all(&stream).await.unwrap();
        });
        // The server's messages arrive in order on its one stream for the lane.
        let received_down: Vec<u32> = rt.block_on(async {
            loop {
                let mut recv = tokio::time::timeout(Duration::from_secs(5), conn.accept_uni())
                    .await
                    .unwrap()
                    .unwrap();
                if VarInt::read(&mut recv).await.unwrap().into_inner()
                    != crate::webtransport_server::STREAM_WEBTRANSPORT_UNI
                {
                    continue;
                }
                assert_eq!(VarInt::read(&mut recv).await.unwrap().into_inner(), 0);
                let mut frames = vec![0u8; 9 * count as usize];
                recv.read_exact(&mut frames).await.unwrap();
                break frames
                    .chunks(9)
                    .map(|f| u32::from_le_bytes([f[5], f[6], f[7], f[8]]))
                    .collect();
            }
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        let messages = |events: &[TransportEvent]| -> Vec<u32> {
            events
                .iter()
                .filter_map(|e| match e {
                    TransportEvent::Message { payload, .. } => {
                        Some(u32::from_le_bytes(payload[..4].try_into().unwrap()))
                    }
                    _ => None,
                })
                .collect()
        };
        while Instant::now() < deadline && messages(&events).len() < count as usize {
            server.poll(0, &mut events);
            rt.block_on(async { tokio::time::sleep(Duration::from_millis(5)).await });
        }
        let in_order: Vec<u32> = (0..count).collect();
        assert_eq!(messages(&events), in_order);
        assert_eq!(received_down, in_order);
    }

    /// Wrong paths and origins are refused with HTTP status codes, free their peer slot, and
    /// never become peers; native `patina-1` clients still connect to the same socket.
    #[test]
    fn webtransport_refuses_unknown_paths_and_origins_and_keeps_native_clients() {
        let (mut server, pin) = webtransport_server(1);
        let addr = server.local_addr();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        for (path, origin, expected) in [
            ("/elsewhere", "https://game.example", 404),
            ("/patina", "https://evil.example", 403),
        ] {
            let (_endpoint, _conn, _control, _send, status) =
                rt.block_on(open_browser_session(addr, pin, path, origin));
            assert_eq!(status, expected, "{path} {origin}");
            // Acknowledge the refusal so the server closes the connection and frees its slot.
            rt.block_on(async { tokio::time::sleep(Duration::from_millis(100)).await });
        }
        // Two `Origin` headers are refused, even when both are allowed.
        let duplicated = rt
            .block_on(
                crate::webtransport_server::open_client_session_with_origins(
                    addr,
                    pin,
                    "/patina",
                    &["https://game.example", "https://game.example"],
                ),
            )
            .unwrap();
        assert_eq!(duplicated.status, 403);
        drop(duplicated);
        rt.block_on(async { tokio::time::sleep(Duration::from_millis(100)).await });
        let mut events = Vec::new();
        server.poll(0, &mut events);
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, TransportEvent::Connected { .. })),
            "{events:?}"
        );

        // Refusals freed the only slot, so a native client is admitted on the same port.
        let mut client = QuicClientAdapter::connect(QuicClientConfig {
            server_addr: addr.to_string(),
            server_name: "localhost".into(),
            pinned_cert_sha256: pin,
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
        })
        .unwrap();
        poll_until(&mut server, &mut events, |e| {
            e.iter()
                .any(|e| matches!(e, TransportEvent::Connected { .. }))
        });
        let Some(TransportEvent::Connected { peer, remote_label }) = events
            .iter()
            .find(|e| matches!(e, TransportEvent::Connected { .. }))
            .cloned()
        else {
            panic!("native client not admitted: {events:?}");
        };
        assert!(!remote_label.contains("webtransport"));
        server
            .send(peer, Lane::GameplayReliable, b"native")
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut client_events = Vec::new();
        while Instant::now() < deadline
            && !client_events
                .iter()
                .any(|e| matches!(e, TransportEvent::Message { .. }))
        {
            client.poll(0, &mut client_events);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            client_events.iter().any(|e| matches!(
                e,
                TransportEvent::Message { payload, .. } if payload == b"native"
            )),
            "{client_events:?}"
        );
    }
}
