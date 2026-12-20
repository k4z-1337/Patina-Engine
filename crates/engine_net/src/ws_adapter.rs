//! Adapts Patina's cross-platform [`WsClient`] and [`LoopbackTransport`](crate::LoopbackTransport) to the versioned public
//! [`TransportAdapter`] trait with lane framing, strict payload caps, and honest degraded-TCP
//! stale-snapshot shedding.
#![forbid(unsafe_code)]

use crate::traits::{
    Lane, MAX_DATAGRAM_BYTES, MAX_RELIABLE_MESSAGE_BYTES, NetError, PeerId, TransportAdapter,
    TransportEvent, TransportSecurity, TransportStats,
};
use crate::{NetEvent, Transport, WsClient, WsConfig, WsError};

/// Framed WebSocket fallback adapter implementing [`TransportAdapter`].
///
/// Prepends a 1-byte [`Lane`] tag to each binary frame, marks `stats.degraded = true`, declares
/// [`TransportSecurity::DegradedEncrypted`] for `wss://` (or [`TransportSecurity::Unencrypted`]
/// for explicit local `ws://` test endpoints), and drops stale unreliable frames when the outbound
/// queue nears capacity so reliable control traffic stays responsive.
pub struct WsFallbackAdapter {
    peer: PeerId,
    url: String,
    client: WsClient,
    max_queue: usize,
    stats: TransportStats,
    reconnecting_attempt: Option<u32>,
    /// `client.dropped_inbound()` already counted in `stats`.
    dropped_inbound_seen: u64,
    /// `client.dropped_outbound()` (frames, bytes) already moved from `packets_sent` to
    /// `packets_dropped_stale`.
    dropped_outbound_seen: (u64, u64),
}

impl WsFallbackAdapter {
    #[must_use]
    pub fn connect(peer: PeerId, mut config: WsConfig) -> Self {
        let max_queue = config.max_send_queue.max(4);
        config.max_send_queue = max_queue;
        let url = config.url.clone();
        let mut client = WsClient::new();
        // Frames carry a lane byte, so a full inbound queue sheds stale unreliable ones, and
        // a backed-up send queue drops its oldest unreliable frame for a newer one.
        client.shed_unreliable_lanes();
        client.connect(config);
        Self {
            peer,
            url,
            client,
            max_queue,
            stats: TransportStats {
                degraded: true,
                ..TransportStats::default()
            },
            reconnecting_attempt: None,
            dropped_inbound_seen: 0,
            dropped_outbound_seen: (0, 0),
        }
    }

    /// Count send-queue frames the client dropped for newer ones as shed, not sent: they were
    /// counted in `packets_sent` and `bytes_sent` when queued.
    fn count_dropped_outbound(&mut self) {
        let (frames, bytes) = self.client.dropped_outbound();
        let (seen_frames, seen_bytes) = self.dropped_outbound_seen;
        let new = frames.saturating_sub(seen_frames);
        if new == 0 {
            return;
        }
        // Each frame carries one lane byte that `bytes_sent` does not count.
        let payload = bytes.saturating_sub(seen_bytes).saturating_sub(new);
        self.dropped_outbound_seen = (frames, bytes);
        self.stats.packets_sent = self.stats.packets_sent.saturating_sub(new);
        self.stats.bytes_sent = self.stats.bytes_sent.saturating_sub(payload);
        self.stats.packets_dropped_stale = self.stats.packets_dropped_stale.saturating_add(new);
    }

    #[must_use]
    pub fn is_connected(&self) -> bool {
        self.client.is_connected()
    }

    /// With `auto_reconnect`, the reconnect attempt waiting or in progress, as of the last
    /// `poll`; `None` while connected, before the first failure, or once disconnected for good.
    #[must_use]
    pub fn reconnecting_attempt(&self) -> Option<u32> {
        self.reconnecting_attempt
    }
}

/// Split a received `[lane byte][body]` frame and count it. Frames with an unknown lane or a
/// body over the lane's cap are refused and counted in `packets_dropped_invalid`, on the client
/// as on the server: a browser WebSocket has no message size limit of its own.
fn accept_frame<'a>(frame: &'a [u8], stats: &mut TransportStats) -> Option<(Lane, &'a [u8])> {
    let accepted = frame.split_first().and_then(|(&lane_byte, body)| {
        let lane = Lane::from_wire(lane_byte)?;
        let cap = if lane.is_reliable() {
            MAX_RELIABLE_MESSAGE_BYTES
        } else {
            MAX_DATAGRAM_BYTES
        };
        (body.len() <= cap).then_some((lane, body))
    });
    match accepted {
        Some((_, body)) => {
            stats.packets_received = stats.packets_received.saturating_add(1);
            stats.bytes_received = stats
                .bytes_received
                .saturating_add(u64::try_from(body.len()).unwrap_or(u64::MAX));
        }
        None => stats.packets_dropped_invalid = stats.packets_dropped_invalid.saturating_add(1),
    }
    accepted
}

impl TransportAdapter for WsFallbackAdapter {
    fn poll(&mut self, _now_ms: u64, out: &mut Vec<TransportEvent>) {
        for ev in self.client.drain_events() {
            match ev {
                NetEvent::Connected { url } => {
                    self.reconnecting_attempt = None;
                    out.push(TransportEvent::Connected {
                        peer: self.peer,
                        remote_label: url,
                    });
                }
                NetEvent::Binary(bytes) => {
                    if let Some((lane, body)) = accept_frame(&bytes, &mut self.stats) {
                        out.push(TransportEvent::Message {
                            peer: self.peer,
                            lane,
                            payload: body.to_vec(),
                        });
                    }
                }
                NetEvent::Disconnected { reason } => out.push(TransportEvent::Disconnected {
                    peer: self.peer,
                    reason,
                }),
                NetEvent::Reconnecting { attempt, .. } => {
                    self.reconnecting_attempt = Some(attempt);
                }
                NetEvent::Error(_) => {}
            }
        }
        let dropped = self.client.dropped_inbound();
        self.stats.packets_dropped_stale = self
            .stats
            .packets_dropped_stale
            .saturating_add(dropped.saturating_sub(self.dropped_inbound_seen));
        self.dropped_inbound_seen = dropped;
    }

    fn send(&mut self, peer: PeerId, lane: Lane, payload: &[u8]) -> Result<(), NetError> {
        if peer != self.peer {
            return Err(NetError::Disconnected { peer });
        }
        let cap = if lane.is_reliable() {
            MAX_RELIABLE_MESSAGE_BYTES
        } else {
            MAX_DATAGRAM_BYTES
        };
        if payload.len() > cap {
            return Err(NetError::PayloadTooLarge {
                lane,
                size: payload.len(),
                cap,
            });
        }
        // Degraded TCP/WebSocket policy: when the send queue backs up, the client drops its
        // oldest unreliable frame for this one, keeping head-of-line delay bounded and the
        // freshest state in line.
        let mut framed = Vec::with_capacity(1 + payload.len());
        framed.push(lane.to_wire());
        framed.extend_from_slice(payload);
        let sent = self.client.send(framed);
        if sent.is_ok() {
            self.stats.packets_sent = self.stats.packets_sent.saturating_add(1);
            self.stats.bytes_sent = self
                .stats
                .bytes_sent
                .saturating_add(u64::try_from(payload.len()).unwrap_or(u64::MAX));
        }
        self.count_dropped_outbound();
        match sent {
            Ok(()) => Ok(()),
            // A queue full of reliable frames: an unreliable one is shed as a lost datagram.
            Err(WsError::SendQueueFull { .. }) if !lane.is_reliable() => {
                self.stats.packets_dropped_stale =
                    self.stats.packets_dropped_stale.saturating_add(1);
                Ok(())
            }
            Err(WsError::SendQueueFull { .. }) => Err(NetError::QueueFull {
                lane,
                capacity: self.max_queue,
            }),
            Err(WsError::Disconnected) => Err(NetError::Disconnected { peer }),
            Err(WsError::PayloadTooLarge { size, cap }) => {
                Err(NetError::PayloadTooLarge { lane, size, cap })
            }
        }
    }

    fn disconnect(&mut self, peer: PeerId, _reason: &str) {
        if peer == self.peer {
            self.client.disconnect();
        }
    }

    fn security(&self) -> TransportSecurity {
        if self.url.starts_with("wss://") {
            TransportSecurity::DegradedEncrypted {
                protocol: "wss/tls".into(),
                reason: "WebSocket over TCP suffers head-of-line blocking on loss".into(),
            }
        } else {
            TransportSecurity::Unencrypted {
                reason: "Plaintext ws:// is allowed only for local loopback tests".into(),
            }
        }
    }

    fn stats(&self) -> TransportStats {
        self.stats.clone()
    }
}

/// Configuration for the native non-blocking degraded WebSocket fallback server
/// ([`WsServerAdapter`]).
#[cfg(not(target_family = "wasm"))]
#[derive(Clone, Debug)]
pub struct WsServerConfig {
    /// Local TCP bind address (e.g. `"127.0.0.1:0"`). Non-loopback binds are refused unless
    /// `allow_non_loopback` is explicitly set (for deployments behind a TLS `wss://` proxy).
    pub bind_addr: String,
    /// Maximum concurrent fallback peers allowed.
    pub max_peers: u32,
    /// Must be `true` to bind a non-loopback address (explicit operator opt-in).
    pub allow_non_loopback: bool,
    /// Declares whether a reverse proxy terminates TLS 1.3 (`wss://`) in front of this socket.
    pub behind_tls_proxy: bool,
    /// Page origins whose browsers may connect (exact `Origin` header match, e.g.
    /// `https://game.example`); `*` allows any origin and is for local development only. Browsers
    /// always send `Origin`, so with an empty list every browser is refused with `403`.
    pub allowed_origins: Vec<String>,
    /// Refuse upgrades without an `Origin` header too. Native clients send none, so leave this
    /// off unless only browsers connect.
    pub require_origin: bool,
}

#[cfg(not(target_family = "wasm"))]
impl Default for WsServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:0".into(),
            max_peers: 32,
            allow_non_loopback: false,
            behind_tls_proxy: false,
            allowed_origins: Vec::new(),
            require_origin: false,
        }
    }
}

/// The upgrade's `Origin` check, against cross-site WebSocket hijacking: a page on another site
/// must not reach the game server with the player's browser.
#[cfg(not(target_family = "wasm"))]
struct OriginCheck {
    allowed_origins: std::sync::Arc<[String]>,
    require_origin: bool,
}

#[cfg(not(target_family = "wasm"))]
impl OriginCheck {
    fn allows(&self, origin: Option<&[u8]>) -> bool {
        match origin {
            None => !self.require_origin,
            Some(origin) => self
                .allowed_origins
                .iter()
                .any(|allowed| allowed == "*" || allowed.as_bytes() == origin),
        }
    }
}

#[cfg(not(target_family = "wasm"))]
impl tungstenite::handshake::server::Callback for OriginCheck {
    fn on_request(
        self,
        request: &tungstenite::handshake::server::Request,
        response: tungstenite::handshake::server::Response,
    ) -> Result<
        tungstenite::handshake::server::Response,
        tungstenite::handshake::server::ErrorResponse,
    > {
        // A request with two `Origin` headers is refused: which one counts is ambiguous.
        let mut origins = request.headers().get_all("origin").iter();
        let origin = origins.next().map(|v| v.as_bytes());
        if origins.next().is_none() && self.allows(origin) {
            return Ok(response);
        }
        let mut refusal =
            tungstenite::handshake::server::ErrorResponse::new(Some(WS_ORIGIN_REFUSED.into()));
        *refusal.status_mut() = tungstenite::http::StatusCode::FORBIDDEN;
        Err(refusal)
    }
}

/// Send a raw WebSocket upgrade to `server`, with `Origin: origin` if given, while polling it.
/// Returns the response's HTTP status and whether the server reported a new peer. Used by the
/// loopback checks to prove the origin guard from outside.
#[cfg(all(not(target_family = "wasm"), any(test, feature = "quic")))]
pub(crate) fn probe_upgrade(
    server: &mut WsServerAdapter,
    origin: Option<&str>,
) -> Result<(u16, bool), NetError> {
    use std::io::{Read, Write};
    let fail = |detail: String| NetError::Rejected {
        code: "ws_upgrade_probe_failed",
        detail,
    };
    let addr = server.local_addr();
    let mut tcp = std::net::TcpStream::connect(addr).map_err(|e| fail(e.to_string()))?;
    let origin = origin.map_or(String::new(), |o| format!("Origin: {o}\r\n"));
    write!(
        tcp,
        "GET / HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\
         Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n{origin}\r\n"
    )
    .map_err(|e| fail(e.to_string()))?;
    tcp.set_read_timeout(Some(std::time::Duration::from_millis(5)))
        .map_err(|e| fail(e.to_string()))?;
    let mut response = Vec::new();
    let mut events = Vec::new();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !response.windows(4).any(|w| w == b"\r\n\r\n") {
        if std::time::Instant::now() > deadline || response.len() > 4096 {
            return Err(fail("no HTTP response to the upgrade within 5 s".into()));
        }
        server.poll(0, &mut events);
        let mut buf = [0u8; 512];
        if let Ok(n) = tcp.read(&mut buf) {
            response.extend_from_slice(&buf[..n]);
        }
    }
    server.poll(0, &mut events);
    // "HTTP/1.1 403 Forbidden"
    let status = String::from_utf8_lossy(&response)
        .split(' ')
        .nth(1)
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| fail("malformed HTTP status line".into()))?;
    let connected = events
        .iter()
        .any(|e| matches!(e, TransportEvent::Connected { .. }));
    Ok((status, connected))
}

/// Body of the `403` a refused origin gets.
#[cfg(not(target_family = "wasm"))]
const WS_ORIGIN_REFUSED: &str = "websocket origin not allowed";

/// Native non-blocking degraded WebSocket fallback server implementing [`TransportAdapter`].
///
/// Uses Patina's 1-byte [`Lane`] binary frame prefix (matching [`WsFallbackAdapter`] and browser
/// WebSocket fallback probes), caps message/frame sizes inside `tungstenite` before allocation,
/// bounds in-flight handshakes, never blocks the 60 Hz tick loop, and sheds stale unreliable frames
/// on TCP backpressure (`stats.degraded == true`).
#[cfg(not(target_family = "wasm"))]
type PendingWsHandshake = tungstenite::handshake::MidHandshake<
    tungstenite::ServerHandshake<std::net::TcpStream, OriginCheck>,
>;

/// A TCP client that has not completed its WebSocket upgrade by then is dropped, so silent
/// sockets cannot hold every handshake slot.
#[cfg(not(target_family = "wasm"))]
const WS_HANDSHAKE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

#[cfg(not(target_family = "wasm"))]
pub struct WsServerAdapter {
    listener: std::net::TcpListener,
    local_addr: std::net::SocketAddr,
    max_peers: usize,
    behind_tls_proxy: bool,
    allowed_origins: std::sync::Arc<[String]>,
    require_origin: bool,
    /// Upgrades refused because of their `Origin` header.
    refused_origins: u64,
    next_peer_id: u64,
    /// In-flight upgrades with their accept time; see `WS_HANDSHAKE_TIMEOUT`.
    pending_handshakes: Vec<(std::time::Instant, PendingWsHandshake)>,
    handshake_timeout: std::time::Duration,
    peers: std::collections::BTreeMap<PeerId, WsPeer>,
    /// Sockets this server closed, kept until their close frame is flushed or `WS_CLOSE_LINGER`
    /// passes.
    closing: Vec<(
        std::time::Instant,
        tungstenite::WebSocket<std::net::TcpStream>,
    )>,
    /// Disconnects this server initiated, reported on the next `poll`.
    local_events: Vec<TransportEvent>,
    stats: TransportStats,
}

/// One connected fallback peer.
#[cfg(not(target_family = "wasm"))]
struct WsPeer {
    ws: tungstenite::WebSocket<std::net::TcpStream>,
    /// The last flush could not finish: the peer is not reading fast enough. Unreliable frames
    /// are shed instead of queued behind the backlog, as a lost datagram would be.
    backlogged: bool,
}

/// Bytes a WebSocket may hold unsent, per connection: four maximum-size reliable messages with
/// their frame headers. A reliable send past it returns `QueueFull` without queuing anything.
pub const MAX_WS_WRITE_BUFFER_BYTES: usize = 4 * (MAX_RELIABLE_MESSAGE_BYTES + 16);

/// The largest payload a client frame can carry within [`MAX_WS_WRITE_BUFFER_BYTES`]: a masked
/// client frame adds at most 14 header bytes (2, an 8-byte length and a 4-byte mask).
/// `WsClient::send_binary` refuses anything larger, which could never be written.
pub const MAX_WS_SEND_PAYLOAD_BYTES: usize = MAX_WS_WRITE_BUFFER_BYTES - 14;

/// The protocol limits every Patina WebSocket uses, server and native client: messages no larger
/// than a reliable lane message plus its lane byte, and a bounded write buffer that is written
/// to the socket at once rather than batched.
#[cfg(not(target_family = "wasm"))]
#[must_use]
pub(crate) fn bounded_ws_config() -> tungstenite::protocol::WebSocketConfig {
    let max_bytes = MAX_RELIABLE_MESSAGE_BYTES + 1;
    let mut cfg = tungstenite::protocol::WebSocketConfig::default();
    cfg.max_message_size = Some(max_bytes);
    cfg.max_frame_size = Some(max_bytes);
    cfg.write_buffer_size = 0;
    cfg.max_write_buffer_size = MAX_WS_WRITE_BUFFER_BYTES;
    cfg
}

/// Whether a WebSocket error only means the socket would block.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn ws_would_block(error: &tungstenite::Error) -> bool {
    matches!(error, tungstenite::Error::Io(e) if e.kind() == std::io::ErrorKind::WouldBlock)
}

/// Unsent bytes the kernel may hold for one WebSocket peer before a write would block, so a
/// stalled connection pushes back on the server within this much data instead of letting the
/// kernel's autotuned send buffer (megabytes on Linux) absorb seconds of states that would all be
/// delivered stale after the stall. Once a write would block the peer is backlogged and its
/// unreliable frames are shed; reliable frames wait in the bounded write buffer as before.
/// Linux and Android enforce it with `TCP_NOTSENT_LOWAT` (unsent bytes only, so throughput on a
/// healthy connection is unaffected); other platforms cap `SO_SNDBUF`, which also counts bytes
/// in flight.
pub const MAX_WS_UNSENT_KERNEL_BYTES: u32 = 16 * 1024;

/// Applies [`MAX_WS_UNSENT_KERNEL_BYTES`] to an accepted socket. A platform that refuses the
/// option keeps its default buffering: the connection still works, it only sheds later.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn bound_unsent_bytes(stream: &std::net::TcpStream) -> std::io::Result<()> {
    let socket = socket2::SockRef::from(stream);
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        socket.set_tcp_notsent_lowat(MAX_WS_UNSENT_KERNEL_BYTES)
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        // u32 -> usize: usize is at least 32 bits on every native target this builds for.
        let bytes = usize::try_from(MAX_WS_UNSENT_KERNEL_BYTES).unwrap_or(usize::MAX);
        socket.set_send_buffer_size(bytes)
    }
}

/// The longest the native WebSocket client waits for its socket before it looks at its queue
/// again: a frame queued meanwhile, or a disconnect, waits no longer than this.
#[cfg(not(target_family = "wasm"))]
pub(crate) const WS_CLIENT_IDLE_WAIT: std::time::Duration = std::time::Duration::from_millis(2);

/// Blocks until `stream` is readable, or also writable when `writable` is set, or `timeout`
/// passes. A backlogged client waits for both, so it refills the socket as soon as the kernel
/// frees space instead of after a fixed sleep, and still reads the server meanwhile. Errors and
/// hang-ups wake it too; the next read reports them. A wait the platform refuses sleeps for
/// `timeout` instead, so the caller can never spin. On Windows an idle wait (not `writable`)
/// sleeps for `timeout`.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn wait_for_socket(
    stream: &std::net::TcpStream,
    writable: bool,
    timeout: std::time::Duration,
) {
    // WSAPoll's timeout is likely to follow the system timer tick, about 15.6 ms by default
    // (not measured here), while `sleep` keeps its 2 ms. An idle Windows client therefore
    // sleeps as before, so a newly queued frame still waits at most `timeout`.
    #[cfg(windows)]
    if !writable {
        std::thread::sleep(timeout);
        return;
    }
    use rustix::event::{PollFd, PollFlags, Timespec, poll};
    let flags = if writable {
        PollFlags::IN | PollFlags::OUT
    } else {
        PollFlags::IN
    };
    let mut fds = [PollFd::new(stream, flags)];
    let waited = Timespec::try_from(timeout)
        .ok()
        .map(|limit| poll(&mut fds, Some(&limit)));
    if !matches!(waited, Some(Ok(_))) {
        std::thread::sleep(timeout);
    }
}

/// How long a closed socket may take to flush its close frame.
#[cfg(not(target_family = "wasm"))]
const WS_CLOSE_LINGER: std::time::Duration = std::time::Duration::from_secs(1);
/// A WebSocket close frame carries at most 123 bytes of reason after its code.
#[cfg(not(target_family = "wasm"))]
const MAX_WS_CLOSE_REASON_BYTES: usize = 123;

#[cfg(not(target_family = "wasm"))]
impl WsServerAdapter {
    /// Binds a non-blocking WebSocket fallback listener with fail-closed loopback protection.
    pub fn bind(config: WsServerConfig) -> Result<Self, NetError> {
        let addr: std::net::SocketAddr =
            config.bind_addr.parse().map_err(|e| NetError::Rejected {
                code: "invalid_ws_bind_addr",
                detail: format!("invalid ws bind address: {e}"),
            })?;
        if !addr.ip().is_loopback() && !config.allow_non_loopback {
            return Err(NetError::UnencryptedRefused {
                reason:
                    "refusing non-loopback plaintext ws:// bind without allow_non_loopback opt-in"
                        .into(),
            });
        }
        let listener = std::net::TcpListener::bind(addr).map_err(|e| NetError::Rejected {
            code: "ws_bind_failed",
            detail: format!("ws bind failed: {e}"),
        })?;
        Self::from_listener(listener, config)
    }

    fn from_listener(
        listener: std::net::TcpListener,
        config: WsServerConfig,
    ) -> Result<Self, NetError> {
        listener
            .set_nonblocking(true)
            .map_err(|e| NetError::Rejected {
                code: "ws_nonblocking_failed",
                detail: format!("ws set_nonblocking failed: {e}"),
            })?;
        let local_addr = listener.local_addr().map_err(|e| NetError::Rejected {
            code: "ws_local_addr_failed",
            detail: format!("ws local_addr failed: {e}"),
        })?;
        Ok(Self {
            listener,
            local_addr,
            max_peers: usize::try_from(config.max_peers.max(1)).unwrap_or(32),
            behind_tls_proxy: config.behind_tls_proxy,
            allowed_origins: config.allowed_origins.into(),
            require_origin: config.require_origin,
            refused_origins: 0,
            next_peer_id: 1,
            pending_handshakes: Vec::new(),
            handshake_timeout: WS_HANDSHAKE_TIMEOUT,
            peers: std::collections::BTreeMap::new(),
            closing: Vec::new(),
            local_events: Vec::new(),
            stats: TransportStats {
                degraded: true,
                ..TransportStats::default()
            },
        })
    }

    /// Returns the actual bound TCP socket address.
    #[must_use]
    pub fn local_addr(&self) -> std::net::SocketAddr {
        self.local_addr
    }

    /// WebSocket upgrades refused because of their `Origin` header (each got `403`).
    #[must_use]
    pub fn refused_origins(&self) -> u64 {
        self.refused_origins
    }

    fn count_refusal(&mut self, error: &tungstenite::Error) {
        if let tungstenite::Error::Http(response) = error
            && response.status() == tungstenite::http::StatusCode::FORBIDDEN
        {
            self.refused_origins = self.refused_origins.saturating_add(1);
        }
    }

    fn register_peer(
        &mut self,
        ws: tungstenite::WebSocket<std::net::TcpStream>,
        out: &mut Vec<TransportEvent>,
    ) {
        if self.peers.len() >= self.max_peers {
            return;
        }
        let remote_label = ws
            .get_ref()
            .peer_addr()
            .map_or_else(|_| "ws-peer".into(), |a| a.to_string());
        let peer = PeerId(self.next_peer_id);
        self.next_peer_id = self.next_peer_id.saturating_add(1);
        self.peers.insert(
            peer,
            WsPeer {
                ws,
                backlogged: false,
            },
        );
        out.push(TransportEvent::Connected { peer, remote_label });
    }
}

#[cfg(not(target_family = "wasm"))]
impl TransportAdapter for WsServerAdapter {
    fn poll(&mut self, _now_ms: u64, out: &mut Vec<TransportEvent>) {
        out.append(&mut self.local_events);
        let now = std::time::Instant::now();
        self.closing.retain_mut(|(since, ws)| match ws.flush() {
            Err(tungstenite::Error::Io(ref e)) if e.kind() == std::io::ErrorKind::WouldBlock => {
                now.duration_since(*since) < WS_CLOSE_LINGER
            }
            _ => false,
        });
        // 1. Accept new TCP connections up to a bounded in-flight handshake cap.
        let max_pending = self.max_peers.saturating_mul(2).max(4);
        let ws_cfg = bounded_ws_config();
        while self.peers.len() + self.pending_handshakes.len() < max_pending {
            match self.listener.accept() {
                Ok((stream, _)) => {
                    let _ = stream.set_nodelay(true);
                    let _ = stream.set_nonblocking(true);
                    if let Err(e) = bound_unsent_bytes(&stream) {
                        log::warn!("websocket peer keeps default send buffering: {e}");
                    }
                    let check = OriginCheck {
                        allowed_origins: std::sync::Arc::clone(&self.allowed_origins),
                        require_origin: self.require_origin,
                    };
                    match tungstenite::accept_hdr_with_config(stream, check, Some(ws_cfg)) {
                        Ok(ws) => self.register_peer(ws, out),
                        Err(tungstenite::HandshakeError::Interrupted(mid)) => {
                            self.pending_handshakes
                                .push((std::time::Instant::now(), mid));
                        }
                        Err(tungstenite::HandshakeError::Failure(error)) => {
                            self.count_refusal(&error);
                        }
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }

        // 2. Advance in-flight WebSocket handshakes without blocking.
        let mut remaining = Vec::with_capacity(self.pending_handshakes.len());
        let pending = std::mem::take(&mut self.pending_handshakes);
        for (started, mid) in pending {
            match mid.handshake() {
                Ok(ws) => self.register_peer(ws, out),
                Err(tungstenite::HandshakeError::Interrupted(next))
                    if started.elapsed() < self.handshake_timeout =>
                {
                    remaining.push((started, next));
                }
                Err(tungstenite::HandshakeError::Failure(error)) => self.count_refusal(&error),
                // Timed out: dropping the handshake closes its socket.
                Err(tungstenite::HandshakeError::Interrupted(_)) => {}
            }
        }
        self.pending_handshakes = remaining;

        // 3. Drain non-blocking binary frames from all connected peers in deterministic PeerId order.
        let mut disconnected = Vec::new();
        for (&peer, slot) in &mut self.peers {
            // Keep writing a backlog the socket refused earlier, even on ticks with no sends.
            if slot.backlogged {
                match slot.ws.flush() {
                    Ok(()) => slot.backlogged = false,
                    Err(ref e) if ws_would_block(e) => {}
                    Err(e) => {
                        disconnected.push((peer, format!("websocket io error: {e}")));
                        continue;
                    }
                }
            }
            let ws = &mut slot.ws;
            const READ_BUDGET: u32 = 64;
            let start = out.len();
            let mut newest_state = None;
            for read in 1..=READ_BUDGET {
                match ws.read() {
                    Ok(tungstenite::Message::Binary(bytes)) => {
                        if let Some((lane, body)) = accept_frame(&bytes, &mut self.stats) {
                            if lane == Lane::StateUnreliable {
                                newest_state = Some(out.len());
                            }
                            out.push(TransportEvent::Message {
                                peer,
                                lane,
                                payload: body.to_vec(),
                            });
                        }
                    }
                    Ok(tungstenite::Message::Ping(_) | tungstenite::Message::Pong(_)) => {}
                    Ok(tungstenite::Message::Close(_)) => {
                        disconnected.push((peer, "peer closed websocket".to_owned()));
                        break;
                    }
                    Ok(tungstenite::Message::Text(_) | tungstenite::Message::Frame(_)) => {}
                    Err(tungstenite::Error::Io(ref err))
                        if err.kind() == std::io::ErrorKind::WouldBlock =>
                    {
                        break;
                    }
                    Err(err) => {
                        disconnected.push((peer, format!("websocket io error: {err}")));
                        break;
                    }
                }
                // Exhausting this peer's read budget signals congestion. Keep the
                // newest snapshot in its original order relative to other lanes.
                // accept_frame already counted the valid frames and bytes received.
                if read == READ_BUDGET
                    && let Some(last) = newest_state
                {
                    for _ in out.extract_if(start..last, |event| {
                        matches!(
                            event,
                            TransportEvent::Message {
                                lane: Lane::StateUnreliable,
                                ..
                            }
                        )
                    }) {
                        self.stats.packets_dropped_stale =
                            self.stats.packets_dropped_stale.saturating_add(1);
                    }
                }
            }
        }

        for (peer, reason) in disconnected {
            self.peers.remove(&peer);
            out.push(TransportEvent::Disconnected { peer, reason });
        }
    }

    fn send(&mut self, peer: PeerId, lane: Lane, payload: &[u8]) -> Result<(), NetError> {
        let cap = if lane.is_reliable() {
            MAX_RELIABLE_MESSAGE_BYTES
        } else {
            MAX_DATAGRAM_BYTES
        };
        if payload.len() > cap {
            return Err(NetError::PayloadTooLarge {
                lane,
                size: payload.len(),
                cap,
            });
        }
        let Some(slot) = self.peers.get_mut(&peer) else {
            return Err(NetError::Disconnected { peer });
        };
        // A backlog may have drained since the last poll: try it before shedding a state.
        if slot.backlogged {
            match slot.ws.flush() {
                Ok(()) => slot.backlogged = false,
                Err(ref e) if ws_would_block(e) => {}
                Err(e) => {
                    self.peers.remove(&peer);
                    self.local_events.push(TransportEvent::Disconnected {
                        peer,
                        reason: format!("websocket io error: {e}"),
                    });
                    return Err(NetError::Disconnected { peer });
                }
            }
        }
        if !lane.is_reliable() && slot.backlogged {
            self.stats.packets_dropped_stale = self.stats.packets_dropped_stale.saturating_add(1);
            return Ok(());
        }
        let mut framed = Vec::with_capacity(1 + payload.len());
        framed.push(lane.to_wire());
        framed.extend_from_slice(payload);
        // `write` queues the frame unless the buffer is full; a would-block error after that
        // still means queued. Only `WriteBufferFull` leaves the frame unsent, so a caller may
        // retry a `QueueFull` without sending it twice.
        let written = match slot.ws.write(tungstenite::Message::Binary(framed.into())) {
            Ok(()) => Ok(()),
            Err(ref e) if ws_would_block(e) => Ok(()),
            Err(tungstenite::Error::WriteBufferFull(_)) => {
                slot.backlogged = true;
                if lane.is_reliable() {
                    return Err(NetError::QueueFull {
                        lane,
                        capacity: MAX_WS_WRITE_BUFFER_BYTES,
                    });
                }
                self.stats.packets_dropped_stale =
                    self.stats.packets_dropped_stale.saturating_add(1);
                return Ok(());
            }
            Err(e) => Err(e),
        };
        let result = written.and_then(|()| match slot.ws.flush() {
            Ok(()) => {
                slot.backlogged = false;
                Ok(())
            }
            Err(ref e) if ws_would_block(e) => {
                slot.backlogged = true;
                Ok(())
            }
            Err(e) => Err(e),
        });
        match result {
            Ok(()) => {
                self.stats.packets_sent = self.stats.packets_sent.saturating_add(1);
                self.stats.bytes_sent = self
                    .stats
                    .bytes_sent
                    .saturating_add(u64::try_from(payload.len()).unwrap_or(u64::MAX));
                Ok(())
            }
            Err(e) => {
                self.peers.remove(&peer);
                self.local_events.push(TransportEvent::Disconnected {
                    peer,
                    reason: format!("websocket io error: {e}"),
                });
                Err(NetError::Disconnected { peer })
            }
        }
    }

    fn disconnect(&mut self, peer: PeerId, reason: &str) {
        if let Some(WsPeer { mut ws, .. }) = self.peers.remove(&peer) {
            let mut end = reason.len().min(MAX_WS_CLOSE_REASON_BYTES);
            while !reason.is_char_boundary(end) {
                end -= 1;
            }
            let frame = tungstenite::protocol::CloseFrame {
                code: tungstenite::protocol::frame::coding::CloseCode::Normal,
                reason: reason[..end].to_owned().into(),
            };
            match ws.close(Some(frame)) {
                Err(tungstenite::Error::Io(ref e))
                    if e.kind() == std::io::ErrorKind::WouldBlock =>
                {
                    self.closing.push((std::time::Instant::now(), ws));
                }
                _ => {}
            }
            self.local_events.push(TransportEvent::Disconnected {
                peer,
                reason: reason.to_owned(),
            });
        }
    }

    fn security(&self) -> TransportSecurity {
        if self.behind_tls_proxy {
            TransportSecurity::DegradedEncrypted {
                protocol: "wss/tls-proxy".into(),
                reason: "WebSocket over TCP suffers head-of-line blocking on loss".into(),
            }
        } else {
            TransportSecurity::Unencrypted {
                reason: "Loopback ws:// fallback; terminate TLS 1.3 via reverse proxy for internet"
                    .into(),
            }
        }
    }

    fn stats(&self) -> TransportStats {
        self.stats.clone()
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    /// A WebSocket client whose server is not reading yet holds its sends, and under that
    /// backlog drops the oldest state for each newer one: the newest states are the ones left
    /// to send, every datagram is counted once as sent or shed, and reliable frames all stay.
    #[test]
    fn a_backed_up_client_sends_its_newest_states_and_counts_the_stale_ones_shed() {
        let mut client = WsFallbackAdapter::connect(
            PeerId(1),
            WsConfig {
                // Nothing listens here, so every frame stays queued.
                url: "ws://127.0.0.1:9/".into(),
                max_send_queue: 16,
                auto_reconnect: true,
                initial_backoff_ms: 60_000,
                max_backoff_ms: 60_000,
            },
        );
        client
            .send(PeerId(1), Lane::ControlReliable, b"hello")
            .unwrap();
        for i in 0..100u8 {
            client.send(PeerId(1), Lane::StateUnreliable, &[i]).unwrap();
        }
        let stats = client.stats();
        assert_eq!(stats.packets_sent + stats.packets_dropped_stale, 101);
        // Eight states (half the queue) wait to be sent, and they are the newest.
        assert_eq!(stats.packets_dropped_stale, 92);
        assert_eq!(stats.bytes_sent, 5 + 8);
        let queued = crate::lock_or_recover(&client.client.shared)
            .outbound
            .clone();
        let states: Vec<u8> = queued.iter().skip(1).map(|f| f[1]).collect();
        assert_eq!(states, (92..100).collect::<Vec<u8>>());
        assert_eq!(
            queued[0],
            [&[Lane::ControlReliable.to_wire()][..], b"hello"].concat()
        );
    }

    /// Silent TCP sockets that never send an upgrade are dropped after the handshake timeout, so
    /// a real WebSocket client can still connect.
    #[test]
    fn silent_sockets_time_out_and_free_handshake_slots() {
        let mut server = WsServerAdapter::bind(WsServerConfig {
            bind_addr: "127.0.0.1:0".into(),
            max_peers: 1,
            allow_non_loopback: false,
            behind_tls_proxy: false,
            ..WsServerConfig::default()
        })
        .unwrap();
        server.handshake_timeout = std::time::Duration::from_millis(100);
        let addr = server.local_addr();
        let mut events = Vec::new();
        // max_pending is 4 for max_peers 1; fill every slot with a silent socket.
        let silent: Vec<_> = (0..4)
            .map(|_| std::net::TcpStream::connect(addr).unwrap())
            .collect();
        std::thread::sleep(std::time::Duration::from_millis(20));
        server.poll(0, &mut events);
        assert_eq!(server.pending_handshakes.len(), 4);
        std::thread::sleep(std::time::Duration::from_millis(150));
        server.poll(0, &mut events);
        assert!(server.pending_handshakes.is_empty());

        let url = format!("ws://{addr}/");
        let client = std::thread::spawn(move || tungstenite::connect(url).map(|_| ()));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !events
            .iter()
            .any(|e| matches!(e, TransportEvent::Connected { .. }))
        {
            assert!(std::time::Instant::now() < deadline, "{events:?}");
            server.poll(0, &mut events);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(client.join().unwrap().is_ok());
        drop(silent);
    }

    /// A peer that stops reading must not grow the server's memory without bound. Reliable sends
    /// past the bounded buffer are refused without being queued, so a retry arrives exactly
    /// once; unreliable sends behind the backlog are shed; and once the peer reads again, `poll`
    /// drains the backlog in order.
    #[test]
    fn slow_reader_bounds_the_write_buffer_and_never_duplicates_a_retry() {
        let mut server = WsServerAdapter::bind(WsServerConfig {
            bind_addr: "127.0.0.1:0".into(),
            max_peers: 1,
            allow_non_loopback: false,
            behind_tls_proxy: false,
            ..WsServerConfig::default()
        })
        .unwrap();
        let url = format!("ws://{}/", server.local_addr());
        let connecting = std::thread::spawn(move || tungstenite::connect(url).unwrap().0);
        let mut events = Vec::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !events
            .iter()
            .any(|e| matches!(e, TransportEvent::Connected { .. }))
        {
            assert!(std::time::Instant::now() < deadline);
            server.poll(0, &mut events);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let mut client = connecting.join().unwrap();
        let peer = PeerId(1);

        // The client is not reading. Send numbered 60 KiB reliable messages until refused.
        let message = |n: u32| {
            let mut m = vec![0u8; 60 * 1024];
            m[..4].copy_from_slice(&n.to_le_bytes());
            m
        };
        let mut accepted = 0u32;
        let refused = loop {
            assert!(accepted < 4096, "never pushed back");
            match server.send(peer, Lane::ControlReliable, &message(accepted)) {
                Ok(()) => accepted += 1,
                Err(NetError::QueueFull { .. }) => break accepted,
                Err(e) => panic!("{e}"),
            }
        };
        let dropped_before = server.stats().packets_dropped_stale;
        server
            .send(peer, Lane::StateUnreliable, b"stale snapshot")
            .unwrap();
        assert_eq!(server.stats().packets_dropped_stale, dropped_before + 1);

        // The client reads again; `poll` drains the backlog, then the refused message is retried.
        if let tungstenite::stream::MaybeTlsStream::Plain(tcp) = client.get_mut() {
            tcp.set_nonblocking(true).unwrap();
        }
        let mut received = Vec::new();
        let mut retried = false;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while received.len() < usize::try_from(refused + 1).unwrap() {
            assert!(
                std::time::Instant::now() < deadline,
                "got {}",
                received.len()
            );
            server.poll(0, &mut events);
            if !retried && !server.peers[&peer].backlogged {
                server
                    .send(peer, Lane::ControlReliable, &message(refused))
                    .unwrap();
                retried = true;
            }
            match client.read() {
                Ok(tungstenite::Message::Binary(bytes)) => {
                    assert_eq!(
                        bytes[0],
                        Lane::ControlReliable.to_wire(),
                        "stale frame sent"
                    );
                    received.push(u32::from_le_bytes(bytes[1..5].try_into().unwrap()));
                }
                Ok(_) => {}
                Err(ref e) if ws_would_block(e) => {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Err(e) => panic!("{e}"),
            }
        }
        // Nothing more is on the wire: no duplicate of the retried message.
        for _ in 0..50 {
            server.poll(0, &mut events);
            match client.read() {
                Ok(tungstenite::Message::Binary(bytes)) => panic!("extra frame {:?}", &bytes[..5]),
                Ok(_) => {}
                Err(ref e) if ws_would_block(e) => {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Err(e) => panic!("{e}"),
            }
        }
        assert_eq!(received, (0..=refused).collect::<Vec<u32>>());
    }

    /// A peer whose connection stalls (here: it stops reading) must not have the kernel's send
    /// buffer absorb seconds of states that all arrive stale afterwards. The server holds at
    /// most `MAX_WS_UNSENT_KERNEL_BYTES` unsent, then sheds states; every state is counted once
    /// as sent or shed, a reliable message sent during the stall still arrives once, and the
    /// first state sent after the peer catches up is delivered, not shed.
    #[test]
    fn a_stalled_peer_sheds_states_instead_of_receiving_the_backlog_stale() {
        let mut server = WsServerAdapter::bind(WsServerConfig {
            bind_addr: "127.0.0.1:0".into(),
            max_peers: 1,
            allow_non_loopback: false,
            behind_tls_proxy: false,
            ..WsServerConfig::default()
        })
        .unwrap();
        let url = format!("ws://{}/", server.local_addr());
        let connecting = std::thread::spawn(move || tungstenite::connect(url).unwrap().0);
        let mut events = Vec::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !events
            .iter()
            .any(|e| matches!(e, TransportEvent::Connected { .. }))
        {
            assert!(std::time::Instant::now() < deadline);
            server.poll(0, &mut events);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let mut client = connecting.join().unwrap();
        let peer = PeerId(1);
        // A 15 s stall at 60 Hz with 1200-byte states: about 1 MiB, which the kernel used to
        // take in full.
        const STALL_TICKS: u32 = 900;
        let state = |n: u32| {
            let mut m = vec![0u8; 1200];
            m[..4].copy_from_slice(&n.to_le_bytes());
            m
        };
        for n in 0..STALL_TICKS {
            server.send(peer, Lane::StateUnreliable, &state(n)).unwrap();
            if n == STALL_TICKS / 2 {
                server
                    .send(peer, Lane::ControlReliable, b"reliable")
                    .unwrap();
            }
            server.poll(0, &mut events);
        }
        let stats = server.stats();
        assert_eq!(
            stats.packets_sent + stats.packets_dropped_stale,
            u64::from(STALL_TICKS) + 1
        );
        assert!(stats.packets_dropped_stale > 0, "nothing shed: {stats:?}");

        // The peer catches up. The server is not polled, so the first send after it must
        // notice the drained backlog itself.
        if let tungstenite::stream::MaybeTlsStream::Plain(tcp) = client.get_mut() {
            tcp.set_nonblocking(true).unwrap();
        }
        let mut states = Vec::new();
        let mut reliable = 0;
        let read_all =
            |client: &mut tungstenite::WebSocket<_>, states: &mut Vec<u32>, reliable: &mut u32| {
                let mut idle = 0;
                while idle < 100 {
                    match client.read() {
                        Ok(tungstenite::Message::Binary(b)) => {
                            idle = 0;
                            if b[0] == Lane::ControlReliable.to_wire() {
                                assert_eq!(&b[1..], b"reliable");
                                *reliable += 1;
                            } else {
                                states.push(u32::from_le_bytes(b[1..5].try_into().unwrap()));
                            }
                        }
                        Ok(_) => {}
                        Err(ref e) if ws_would_block(e) => {
                            idle += 1;
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                        Err(e) => panic!("{e}"),
                    }
                }
            };
        read_all(&mut client, &mut states, &mut reliable);
        let fresh = STALL_TICKS + 1000;
        server
            .send(peer, Lane::StateUnreliable, &state(fresh))
            .unwrap();
        read_all(&mut client, &mut states, &mut reliable);
        assert_eq!(states.last(), Some(&fresh), "the fresh state was shed");
        assert_eq!(reliable, 1);
        // Every state counted as sent arrived, in order, and they are a bounded few: what the
        // capped kernel buffers held when the stall began, not the whole stall.
        let stats = server.stats();
        assert_eq!(stats.packets_sent, u64::try_from(states.len()).unwrap() + 1);
        assert!(states.windows(2).all(|w| w[0] < w[1]), "{states:?}");
        assert!(
            states.len() < usize::try_from(STALL_TICKS / 4).unwrap(),
            "{} stale states delivered",
            states.len()
        );
    }

    /// When the server stops reading, the native client's socket buffer fills and its send
    /// queue pushes back on the caller; the connection stays up, and every accepted message
    /// arrives once, in order, when the server reads again.
    fn upgrade(server: &mut WsServerAdapter, origin: Option<&str>) -> (String, bool) {
        let (status, connected) = probe_upgrade(server, origin).unwrap();
        (format!("HTTP/1.1 {status}"), connected)
    }

    fn origin_server(allowed_origins: &[&str], require_origin: bool) -> WsServerAdapter {
        WsServerAdapter::bind(WsServerConfig {
            allowed_origins: allowed_origins.iter().map(|o| (*o).to_owned()).collect(),
            require_origin,
            ..WsServerConfig::default()
        })
        .unwrap()
    }

    /// A page from another site cannot reach the server with a player's browser.
    #[test]
    fn rejects_disallowed_origin_with_403() {
        let mut server = origin_server(&["https://game.example"], false);
        let (status, connected) = upgrade(&mut server, Some("https://evil.example"));
        assert!(status.starts_with("HTTP/1.1 403"), "{status}");
        assert!(!connected);
        let (status, connected) = upgrade(&mut server, Some("https://game.example"));
        assert!(status.starts_with("HTTP/1.1 101"), "{status}");
        assert!(connected);
        assert_eq!(server.refused_origins(), 1);
    }

    /// A request carrying two `Origin` headers is refused, even when both are allowed.
    #[test]
    fn rejects_a_duplicated_origin_header() {
        let mut server = origin_server(&["https://game.example"], false);
        let (status, connected) = upgrade(
            &mut server,
            Some("https://game.example\r\nOrigin: https://game.example"),
        );
        assert!(status.starts_with("HTTP/1.1 403"), "{status}");
        assert!(!connected);
        assert_eq!(server.refused_origins(), 1);
    }

    /// With no allowed origins every browser is refused; native clients, which send no
    /// `Origin`, still connect.
    #[test]
    fn rejects_any_origin_when_allowlist_is_empty() {
        let mut server = origin_server(&[], false);
        for origin in ["https://anything.example", "null"] {
            let (status, connected) = upgrade(&mut server, Some(origin));
            assert!(status.starts_with("HTTP/1.1 403"), "{origin}: {status}");
            assert!(!connected);
        }
        let (status, connected) = upgrade(&mut server, None);
        assert!(status.starts_with("HTTP/1.1 101"), "{status}");
        assert!(connected);
        assert_eq!(server.refused_origins(), 2);
    }

    #[test]
    fn rejects_missing_origin_when_require_origin_is_true() {
        let mut server = origin_server(&["https://game.example"], true);
        let (status, connected) = upgrade(&mut server, None);
        assert!(status.starts_with("HTTP/1.1 403"), "{status}");
        assert!(!connected);
        let (status, connected) = upgrade(&mut server, Some("https://game.example"));
        assert!(status.starts_with("HTTP/1.1 101"), "{status}");
        assert!(connected);
    }

    /// The client refuses what the server's own poll refuses: an unreliable frame over the
    /// datagram cap and an unknown lane. Both are counted; the valid frame after them arrives.
    #[test]
    fn fallback_client_refuses_and_counts_invalid_frames() {
        use crate::WsConfig;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut ws = tungstenite::accept(stream).unwrap();
            let oversized = [
                &[Lane::StateUnreliable.to_wire()][..],
                &vec![7u8; MAX_DATAGRAM_BYTES + 1],
            ]
            .concat();
            for frame in [
                oversized,
                vec![0xEE, 1, 2, 3],
                vec![Lane::StateUnreliable.to_wire(), 9],
            ] {
                ws.send(tungstenite::Message::Binary(frame.into())).unwrap();
            }
            // Hold the socket open until the client has read everything.
            let _ = ws.read();
        });
        let mut client = WsFallbackAdapter::connect(
            PeerId(1),
            WsConfig {
                url: format!("ws://{addr}/"),
                auto_reconnect: false,
                ..WsConfig::default()
            },
        );
        let mut events = Vec::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !events
            .iter()
            .any(|e| matches!(e, TransportEvent::Message { .. }))
        {
            assert!(std::time::Instant::now() < deadline, "{events:?}");
            client.poll(0, &mut events);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let messages: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                TransportEvent::Message { lane, payload, .. } => Some((*lane, payload.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(messages, vec![(Lane::StateUnreliable, vec![9])]);
        assert_eq!(client.stats().packets_dropped_invalid, 2);
        assert_eq!(client.stats().packets_received, 1);
        client.disconnect(PeerId(1), "done");
        server.join().unwrap();
    }

    /// A connected loopback pair whose first socket, like the native client's, is non-blocking
    /// with its unsent bytes bounded. The second has a small receive window.
    fn socket_pair() -> (std::net::TcpStream, std::net::TcpStream) {
        let socket =
            socket2::Socket::new(socket2::Domain::IPV4, socket2::Type::STREAM, None).unwrap();
        let _ = socket.set_recv_buffer_size(4 * 1024);
        let any: std::net::SocketAddr = "127.0.0.1:0".parse().unwrap();
        socket.bind(&any.into()).unwrap();
        socket.listen(1).unwrap();
        let listener: std::net::TcpListener = socket.into();
        let client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        client.set_nonblocking(true).unwrap();
        let _ = bound_unsent_bytes(&client);
        (client, server)
    }

    /// Writes to the non-blocking `client` until the kernel takes no more even after a pause,
    /// as when the server stops reading. A first refusal can mean only that bytes in flight
    /// are not yet acknowledged (where the send buffer counts them, as on macOS and Windows),
    /// so this fills again after each pause until the server's window is closed. Returns the
    /// bytes written.
    fn fill_until_blocked(client: &mut std::net::TcpStream) -> u64 {
        use std::io::Write;
        let chunk = vec![7u8; 64 * 1024];
        let mut written = 0u64;
        loop {
            loop {
                assert!(written < 1 << 30, "the socket never pushed back");
                match client.write(&chunk) {
                    Ok(n) => written += u64::try_from(n).unwrap(),
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(e) => panic!("{e}"),
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
            match client.write(&chunk) {
                Ok(n) => written += u64::try_from(n).unwrap(),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return written,
                Err(e) => panic!("{e}"),
            }
        }
    }

    /// The client's wait replaces a fixed 2 ms sleep. With nothing to read and no room to write
    /// it blocks for its bound rather than spinning; it wakes as soon as the server drains the
    /// socket, long before a bound that a fixed sleep would always serve in full.
    #[test]
    fn a_backlogged_client_waits_for_room_to_write_not_for_a_fixed_time() {
        use std::io::{Read, Write};
        use std::time::{Duration, Instant};
        let (mut client, mut server) = socket_pair();
        let written = fill_until_blocked(&mut client);

        let started = Instant::now();
        wait_for_socket(&client, true, Duration::from_millis(100));
        let blocked = started.elapsed();
        assert!(blocked >= Duration::from_millis(50), "spun: {blocked:?}");

        let drain = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            let mut buf = vec![0u8; 64 * 1024];
            let mut read = 0u64;
            while read < written {
                read += u64::try_from(server.read(&mut buf).unwrap()).unwrap();
            }
            server
        });
        let started = Instant::now();
        wait_for_socket(&client, true, Duration::from_secs(30));
        let woke = started.elapsed();
        assert!(
            woke < Duration::from_secs(10),
            "waited out the bound: {woke:?}"
        );
        assert!(client.write(&[1]).is_ok(), "woke without room to write");
        drop(drain.join().unwrap());
    }

    /// Reads never starve: a client waiting for room to write wakes when the server sends, and
    /// an idle client, which waits only to read, wakes for that too.
    #[test]
    fn a_waiting_client_wakes_to_read_whether_backlogged_or_idle() {
        use std::io::Write;
        use std::time::{Duration, Instant};
        // An idle wait on Windows sleeps for its bound (see `wait_for_socket`).
        let cases: &[bool] = if cfg!(windows) {
            &[true]
        } else {
            &[true, false]
        };
        for &backlogged in cases {
            let (mut client, mut server) = socket_pair();
            if backlogged {
                fill_until_blocked(&mut client);
            } else {
                // Idle: room to write, nothing to read. Writability alone must not wake it.
                let started = Instant::now();
                wait_for_socket(&client, false, Duration::from_millis(100));
                let blocked = started.elapsed();
                assert!(blocked >= Duration::from_millis(50), "spun: {blocked:?}");
            }
            let send = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                server.write_all(b"state").unwrap();
                server
            });
            let started = Instant::now();
            wait_for_socket(&client, backlogged, Duration::from_secs(30));
            let woke = started.elapsed();
            assert!(
                woke < Duration::from_secs(10),
                "backlogged {backlogged}: waited out the bound: {woke:?}"
            );
            let mut buf = [0u8; 5];
            assert_eq!(
                client.peek(&mut buf).unwrap(),
                5,
                "woke with nothing to read"
            );
            drop(send.join().unwrap());
        }
    }

    /// Both ends' kernel buffers on the one fallback connection, as `getsockopt` reports them,
    /// for a failure message: which side held the bytes differs by platform.
    fn socket_buffers(server: &WsServerAdapter, client: &WsFallbackAdapter) -> String {
        let server_side: Vec<_> = server
            .peers
            .values()
            .map(|peer| crate::SocketBuffers::of(peer.ws.get_ref()))
            .collect();
        format!(
            "client socket {:?}, server socket {:?}",
            client.client.socket_buffers(),
            server_side
        )
    }

    #[test]
    fn fallback_client_pushes_back_on_a_slow_server_without_disconnecting() {
        use crate::WsConfig;
        let mut server = WsServerAdapter::bind(WsServerConfig {
            bind_addr: "127.0.0.1:0".into(),
            max_peers: 1,
            allow_non_loopback: false,
            behind_tls_proxy: false,
            ..WsServerConfig::default()
        })
        .unwrap();
        let mut client = WsFallbackAdapter::connect(
            PeerId(1),
            WsConfig {
                url: format!("ws://{}/", server.local_addr()),
                auto_reconnect: false,
                ..WsConfig::default()
            },
        );
        let mut server_events = Vec::new();
        let mut client_events = Vec::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !client.is_connected() {
            assert!(std::time::Instant::now() < deadline);
            server.poll(0, &mut server_events);
            client.poll(0, &mut client_events);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }

        // The server stops polling, so nothing reads its socket.
        let message = |n: u32| {
            let mut m = vec![0u8; 60 * 1024];
            m[..4].copy_from_slice(&n.to_le_bytes());
            m
        };
        let mut accepted = 0u32;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            // 1024 x 60 KiB is far past the socket, write buffer and 256-message queue.
            assert!(
                accepted < 1024 && std::time::Instant::now() < deadline,
                "never pushed back"
            );
            match client.send(PeerId(1), Lane::ControlReliable, &message(accepted)) {
                Ok(()) => accepted += 1,
                Err(NetError::QueueFull { .. }) => {
                    // Give the worker time to fill the socket, then confirm it is still full.
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    if client
                        .send(PeerId(1), Lane::ControlReliable, &message(accepted))
                        .is_ok()
                    {
                        accepted += 1;
                        continue;
                    }
                    break;
                }
                Err(e) => panic!("{e}"),
            }
        }

        let stalled = socket_buffers(&server, &client);
        let mut received = Vec::new();
        let started = std::time::Instant::now();
        let deadline = started + std::time::Duration::from_secs(10);
        while received.len() < usize::try_from(accepted).unwrap() {
            assert!(
                std::time::Instant::now() < deadline,
                "got {} of {accepted} 60 KiB messages in {:?}; while stalled {stalled}; now {}",
                received.len(),
                started.elapsed(),
                socket_buffers(&server, &client),
            );
            server.poll(0, &mut server_events);
            for event in server_events.drain(..) {
                match event {
                    TransportEvent::Message { payload, .. } => {
                        received.push(u32::from_le_bytes(payload[..4].try_into().unwrap()));
                    }
                    TransportEvent::Disconnected { reason, .. } => panic!("{reason}"),
                    TransportEvent::Connected { .. } => {}
                }
            }
            client.poll(0, &mut client_events);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(received, (0..accepted).collect::<Vec<u32>>());
        assert!(client.is_connected());
        assert!(
            !client_events
                .iter()
                .any(|e| matches!(e, TransportEvent::Disconnected { .. })),
            "{client_events:?}"
        );
    }

    /// Preload real masked frames so packet timing cannot split a full read batch.
    #[test]
    fn only_a_full_peer_drain_sheds_superseded_states_in_place() {
        use tungstenite::{Message, WebSocket, protocol::Role};

        let mut server = WsServerAdapter::bind(WsServerConfig::default()).unwrap();
        let mut events = Vec::new();
        let mut clients = Vec::new();
        let mut expected = Vec::new();
        for (peer, count) in [(PeerId(1), 63u8), (PeerId(2), 66)] {
            let mut encoder =
                WebSocket::from_raw_socket(std::io::Cursor::new(Vec::new()), Role::Client, None);
            for i in 0..count {
                let lane = match i {
                    1 | 60 => Lane::InputUnreliable,
                    2 | 59 => Lane::ControlReliable,
                    3 | 62 => Lane::GameplayReliable,
                    63 => {
                        encoder.send(Message::Binary(vec![0xff].into())).unwrap();
                        continue;
                    }
                    _ => Lane::StateUnreliable,
                };
                encoder
                    .send(Message::Binary(vec![lane.to_wire(), i].into()))
                    .unwrap();
                // Peer one drains below the limit. Peer two ends its full batch
                // with a valid snapshot at 61, gameplay at 62 and an invalid frame.
                if peer == PeerId(1) || lane != Lane::StateUnreliable || i >= 61 {
                    expected.push(TransportEvent::Message {
                        peer,
                        lane,
                        payload: vec![i],
                    });
                }
            }
            let (stream, client) = socket_pair();
            clients.push(client);
            let ws = WebSocket::from_partially_read(
                stream,
                encoder.into_inner().into_inner(),
                Role::Server,
                Some(bounded_ws_config()),
            );
            server.register_peer(ws, &mut events);
        }
        events.clear();
        let prior = TransportEvent::Message {
            peer: PeerId(2),
            lane: Lane::StateUnreliable,
            payload: vec![99],
        };
        events.push(prior.clone());
        expected.insert(0, prior);
        server.poll(0, &mut events);
        assert_eq!(events, expected[..expected.len() - 2]);
        assert_eq!(server.stats().packets_dropped_stale, 56);
        assert_eq!(server.stats().packets_dropped_invalid, 1);
        server.poll(1, &mut events);
        assert_eq!(events, expected);
        let stats = server.stats();
        assert_eq!(stats.packets_received, 128);
        assert_eq!(stats.bytes_received, 128);
        assert_eq!(stats.packets_dropped_stale, 56);
    }

    /// The client side of a stalled connection (here: the server stops reading). The native
    /// client's socket holds at most `MAX_WS_UNSENT_KERNEL_BYTES` unsent and the worker stops
    /// handing it frames while it would block, so states wait in the send queue, whose lane
    /// shedding keeps the newest. A full server read batch also sheds superseded
    /// snapshots. Every state is accounted for, the newest arrives, a reliable
    /// message sent during the stall arrives once, and delivery stays bounded.
    #[test]
    fn a_native_client_sheds_states_while_its_server_is_stalled() {
        check_stalled_server(WsServerAdapter::bind(stall_config()).unwrap());
    }

    /// Start with a large receive buffer before the TCP handshake. A sender can keep
    /// writing to an unread socket while the receiver acknowledges the queued data.
    #[test]
    fn a_large_listener_buffer_cannot_hide_a_stalled_server() {
        let config = stall_config();
        let listener = std::net::TcpListener::bind(&config.bind_addr).unwrap();
        let socket = socket2::SockRef::from(&listener);
        // Linux reports twice the request. Match the 408,192 bytes observed on
        // macOS where possible, without assuming the OS grants a particular size.
        const LARGE_BUFFER: usize = 408_192;
        socket.set_recv_buffer_size(LARGE_BUFFER / 2).unwrap();
        if socket.recv_buffer_size().unwrap() < LARGE_BUFFER {
            socket.set_recv_buffer_size(LARGE_BUFFER).unwrap();
        }
        check_stalled_server(WsServerAdapter::from_listener(listener, config).unwrap());
    }

    fn stall_config() -> WsServerConfig {
        WsServerConfig {
            bind_addr: "127.0.0.1:0".into(),
            max_peers: 1,
            allow_non_loopback: false,
            behind_tls_proxy: false,
            ..WsServerConfig::default()
        }
    }

    fn check_stalled_server(mut server: WsServerAdapter) {
        use crate::WsConfig;
        let mut client = WsFallbackAdapter::connect(
            PeerId(1),
            WsConfig {
                url: format!("ws://{}/", server.local_addr()),
                auto_reconnect: false,
                ..WsConfig::default()
            },
        );
        let mut server_events = Vec::new();
        let mut client_events = Vec::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !client.is_connected() {
            assert!(std::time::Instant::now() < deadline);
            server.poll(0, &mut server_events);
            client.poll(0, &mut client_events);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        server_events.clear();

        // The server stops polling. 1200 states of 1200 bytes (about 1.4 MiB), paced so the
        // worker keeps handing frames to the socket while it takes them.
        const STALL_TICKS: u32 = 1200;
        for n in 0..STALL_TICKS {
            let mut state = vec![0u8; 1200];
            state[..4].copy_from_slice(&n.to_le_bytes());
            client
                .send(PeerId(1), Lane::StateUnreliable, &state)
                .unwrap();
            if n == STALL_TICKS / 2 {
                client
                    .send(PeerId(1), Lane::ControlReliable, b"reliable")
                    .unwrap();
            }
            client.poll(0, &mut client_events);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let stats = client.stats();
        assert_eq!(
            stats.packets_sent + stats.packets_dropped_stale,
            u64::from(STALL_TICKS) + 1
        );
        assert!(stats.packets_dropped_stale > 0, "nothing shed: {stats:?}");
        let stalled = socket_buffers(&server, &client);
        // The drained total includes frames still eligible for shedding here.
        let queued_states = crate::lock_or_recover(&client.client.shared)
            .outbound
            .iter()
            .filter(|frame| frame.first() == Some(&Lane::StateUnreliable.to_wire()))
            .count();

        // The server reads again.
        let mut states = Vec::new();
        let mut reliable = 0;
        let mut idle = 0;
        // TCP can go quiet during retransmission. On Linux the forced large
        // window took up to 1.86 s to deliver the last state. Allow two such
        // intervals plus the original quiet check for duplicates, bounded
        // from resumption even if more frames keep arriving.
        let resumed = std::time::Instant::now();
        while states.last() != Some(&(STALL_TICKS - 1)) || idle < 300 {
            assert!(
                resumed.elapsed() < std::time::Duration::from_secs(5),
                "drain incomplete after {:?}, last {:?}, {reliable} reliable, {stalled}, now {}",
                resumed.elapsed(),
                states.last(),
                socket_buffers(&server, &client),
            );
            server.poll(0, &mut server_events);
            let before = states.len() + reliable;
            for event in server_events.drain(..) {
                match event {
                    TransportEvent::Message { lane, payload, .. } => {
                        if lane == Lane::ControlReliable {
                            assert_eq!(payload, b"reliable");
                            reliable += 1;
                        } else {
                            states.push(u32::from_le_bytes(payload[..4].try_into().unwrap()));
                        }
                    }
                    TransportEvent::Disconnected { reason, .. } => panic!("{reason}"),
                    TransportEvent::Connected { .. } => {}
                }
            }
            client.poll(0, &mut client_events);
            idle = if states.len() + reliable == before {
                idle + 1
            } else {
                0
            };
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(
            reliable,
            1,
            "{} states delivered, {queued_states} queued while stalled, {stalled}, now {}",
            states.len(),
            socket_buffers(&server, &client),
        );
        assert_eq!(
            states.last(),
            Some(&(STALL_TICKS - 1)),
            "the newest state was shed"
        );
        assert!(states.windows(2).all(|w| w[0] < w[1]), "{states:?}");
        assert_eq!(client.stats().packets_sent, server.stats().packets_received);
        assert_eq!(
            client.stats().packets_sent,
            u64::try_from(states.len()).unwrap() + server.stats().packets_dropped_stale + 1
        );
        assert!(
            states.len() < usize::try_from(STALL_TICKS / 3).unwrap(),
            "{} stale states delivered ({} bytes of state), {queued_states} queued while stalled, {stalled}, now {}",
            states.len(),
            states.len() * 1200,
            socket_buffers(&server, &client),
        );
        assert!(client.is_connected());
    }

    /// Dropping a connected client without `disconnect` stops its worker thread, which closes
    /// the socket; the server sees the peer leave.
    #[test]
    fn dropping_the_fallback_client_closes_its_connection() {
        use crate::WsConfig;
        let mut server = WsServerAdapter::bind(WsServerConfig {
            bind_addr: "127.0.0.1:0".into(),
            max_peers: 1,
            allow_non_loopback: false,
            behind_tls_proxy: false,
            ..WsServerConfig::default()
        })
        .unwrap();
        let mut client = WsFallbackAdapter::connect(
            PeerId(1),
            WsConfig {
                url: format!("ws://{}/", server.local_addr()),
                auto_reconnect: true,
                ..WsConfig::default()
            },
        );
        let mut events = Vec::new();
        let mut client_events = Vec::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !client.is_connected() {
            assert!(std::time::Instant::now() < deadline);
            server.poll(0, &mut events);
            client.poll(0, &mut client_events);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        drop(client);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !events
            .iter()
            .any(|e| matches!(e, TransportEvent::Disconnected { .. }))
        {
            assert!(
                std::time::Instant::now() < deadline,
                "the dropped client is still connected: {events:?}"
            );
            server.poll(0, &mut events);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// Without `auto_reconnect`, a client whose upgrade is refused reports a disconnect and
    /// refuses sends, as the browser client does.
    #[test]
    fn a_refused_fallback_client_reports_the_disconnect_and_refuses_sends() {
        use crate::WsConfig;
        let server = WsServerAdapter::bind(WsServerConfig {
            bind_addr: "127.0.0.1:0".into(),
            max_peers: 1,
            allow_non_loopback: false,
            behind_tls_proxy: false,
            require_origin: true,
            ..WsServerConfig::default()
        })
        .unwrap();
        let mut client = WsFallbackAdapter::connect(
            PeerId(1),
            WsConfig {
                url: format!("ws://{}/", server.local_addr()),
                auto_reconnect: false,
                ..WsConfig::default()
            },
        );
        let mut server = server;
        let mut events = Vec::new();
        let mut server_events = Vec::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !events
            .iter()
            .any(|e| matches!(e, TransportEvent::Disconnected { .. }))
        {
            assert!(
                std::time::Instant::now() < deadline,
                "no disconnect: {events:?}"
            );
            server.poll(0, &mut server_events);
            client.poll(0, &mut events);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let Some(TransportEvent::Disconnected { reason, .. }) = events
            .iter()
            .find(|e| matches!(e, TransportEvent::Disconnected { .. }))
        else {
            unreachable!()
        };
        assert!(reason.contains("failed to open"), "{reason}");
        assert!(matches!(
            client.send(PeerId(1), Lane::GameplayReliable, b"x"),
            Err(NetError::Disconnected { .. })
        ));
    }

    /// A fallback client that is not polled sheds the server's unreliable messages and stays
    /// connected; when reliable messages overflow its queue it disconnects with the reason
    /// rather than lose them.
    #[test]
    fn an_unpolled_fallback_client_sheds_datagrams_and_disconnects_on_reliable_overflow() {
        use crate::WsConfig;
        let mut server = WsServerAdapter::bind(WsServerConfig {
            bind_addr: "127.0.0.1:0".into(),
            max_peers: 1,
            allow_non_loopback: false,
            behind_tls_proxy: false,
            ..WsServerConfig::default()
        })
        .unwrap();
        let mut client = WsFallbackAdapter::connect(
            PeerId(1),
            WsConfig {
                url: format!("ws://{}/", server.local_addr()),
                auto_reconnect: false,
                ..WsConfig::default()
            },
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut server_events = Vec::new();
        let mut client_events = Vec::new();
        let peer = loop {
            assert!(std::time::Instant::now() < deadline, "no connection");
            server.poll(0, &mut server_events);
            client.poll(0, &mut client_events);
            if let Some(TransportEvent::Connected { peer, .. }) = server_events.first() {
                break *peer;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        };
        // Send `count` messages, waiting out the server's bounded write buffer, without
        // polling the client.
        let mut send_all = |server: &mut WsServerAdapter, lane: Lane, len: usize, count: u32| {
            for i in 0..count {
                let payload = vec![u8::try_from(i % 251).unwrap(); len];
                loop {
                    assert!(std::time::Instant::now() < deadline, "send {i} never fit");
                    match server.send(peer, lane, &payload) {
                        Ok(()) => break,
                        Err(NetError::QueueFull { .. }) => {
                            server.poll(0, &mut server_events);
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
            Ok(())
        };
        // Paced, so the server's own backlog shedding leaves well over the client's 4096 to
        // arrive.
        for _ in 0..60 {
            if let Err(e) = send_all(&mut server, Lane::StateUnreliable, 8, 100) {
                let mut seen = Vec::new();
                client.poll(0, &mut seen);
                let kinds: Vec<String> = seen
                    .iter()
                    .filter(|e| !matches!(e, TransportEvent::Message { .. }))
                    .map(|e| format!("{e:?}"))
                    .collect();
                panic!("{e}: client saw {kinds:?}, {} messages", seen.len());
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let arrived = 6_000 - server.stats().packets_dropped_stale;
        assert!(arrived > 4_200, "only {arrived} datagrams left the server");
        std::thread::sleep(std::time::Duration::from_millis(300));
        client_events.clear();
        client.poll(0, &mut client_events);
        let datagrams = client_events
            .iter()
            .filter(|e| matches!(e, TransportEvent::Message { .. }))
            .count();
        assert!(
            datagrams <= crate::MAX_WS_INBOUND_EVENTS && datagrams > 0,
            "{datagrams}"
        );
        assert!(client.stats().packets_dropped_stale > 0);
        assert!(client.is_connected());

        // 80 messages of 60 KiB are more than the 4 MiB the client holds.
        let _ = send_all(&mut server, Lane::GameplayReliable, 60 * 1024, 80);
        std::thread::sleep(std::time::Duration::from_millis(300));
        client_events.clear();
        while !client_events
            .iter()
            .any(|e| matches!(e, TransportEvent::Disconnected { .. }))
        {
            assert!(std::time::Instant::now() < deadline, "no disconnect");
            client.poll(0, &mut client_events);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let reason = client_events
            .iter()
            .find_map(|e| match e {
                TransportEvent::Disconnected { reason, .. } => Some(reason.clone()),
                _ => None,
            })
            .unwrap();
        assert!(reason.contains("inbound queue overflow"), "{reason}");
        let delivered = client_events
            .iter()
            .filter(|e| matches!(e, TransportEvent::Message { .. }))
            .count();
        assert!(delivered < 80, "{delivered}");
    }

    /// With `auto_reconnect`, a client the server drops reports the disconnect, reports its
    /// reconnect attempt, connects again as a new server peer, and still stops on drop.
    #[test]
    fn fallback_client_reconnects_after_the_server_drops_it_and_stops_on_drop() {
        use crate::WsConfig;
        let mut server = WsServerAdapter::bind(WsServerConfig {
            bind_addr: "127.0.0.1:0".into(),
            max_peers: 2,
            allow_non_loopback: false,
            behind_tls_proxy: false,
            ..WsServerConfig::default()
        })
        .unwrap();
        let mut client = WsFallbackAdapter::connect(
            PeerId(1),
            WsConfig {
                url: format!("ws://{}/", server.local_addr()),
                auto_reconnect: true,
                initial_backoff_ms: 50,
                max_backoff_ms: 200,
                ..WsConfig::default()
            },
        );
        let mut server_events = Vec::new();
        let mut client_events = Vec::new();
        let pump = |server: &mut WsServerAdapter,
                    client: &mut WsFallbackAdapter,
                    server_events: &mut Vec<TransportEvent>,
                    client_events: &mut Vec<TransportEvent>,
                    until: &dyn Fn(&[TransportEvent], &[TransportEvent]) -> bool,
                    what: &str| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !until(server_events, client_events) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "{what}: server {server_events:?} client {client_events:?}"
                );
                server.poll(0, server_events);
                client.poll(0, client_events);
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        };
        let connects = |events: &[TransportEvent]| {
            events
                .iter()
                .filter_map(|e| match e {
                    TransportEvent::Connected { peer, .. } => Some(*peer),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        pump(
            &mut server,
            &mut client,
            &mut server_events,
            &mut client_events,
            &|s, c| !connects(s).is_empty() && !connects(c).is_empty(),
            "first connection",
        );
        let first = connects(&server_events)[0];
        server.disconnect(first, "dropped by the test");
        pump(
            &mut server,
            &mut client,
            &mut server_events,
            &mut client_events,
            &|s, c| connects(s).len() == 2 && connects(c).len() == 2,
            "reconnection",
        );
        let second = connects(&server_events)[1];
        assert_ne!(first, second, "a reconnect is a new server peer");
        let client_disconnects: Vec<_> = client_events
            .iter()
            .filter(|e| matches!(e, TransportEvent::Disconnected { .. }))
            .collect();
        assert_eq!(client_disconnects.len(), 1, "{client_events:?}");
        assert_eq!(client.reconnecting_attempt(), None, "connected again");
        assert!(client.is_connected());
        // The reconnected session carries messages.
        client
            .send(PeerId(1), Lane::GameplayReliable, b"again")
            .unwrap();
        pump(
            &mut server,
            &mut client,
            &mut server_events,
            &mut client_events,
            &|s, _| {
                s.iter().any(|e| {
                    matches!(e, TransportEvent::Message { peer, payload, .. }
                        if *peer == second && payload == b"again")
                })
            },
            "a message on the new session",
        );
        drop(client);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !server_events
            .iter()
            .any(|e| matches!(e, TransportEvent::Disconnected { peer, .. } if *peer == second))
        {
            assert!(
                std::time::Instant::now() < deadline,
                "the dropped client is still connected: {server_events:?}"
            );
            server.poll(0, &mut server_events);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        // Nothing reconnects after the drop.
        std::thread::sleep(std::time::Duration::from_millis(400));
        server.poll(0, &mut server_events);
        assert_eq!(connects(&server_events).len(), 2, "{server_events:?}");
    }

    /// The fallback client sends a burst to a server that never speaks first, reports its own
    /// disconnect exactly once, and refuses sends afterwards.
    #[test]
    fn fallback_client_flushes_bursts_and_reports_local_disconnect_once() {
        use crate::WsConfig;
        let mut server = WsServerAdapter::bind(WsServerConfig {
            bind_addr: "127.0.0.1:0".into(),
            max_peers: 2,
            allow_non_loopback: false,
            behind_tls_proxy: false,
            ..WsServerConfig::default()
        })
        .unwrap();
        let mut client = WsFallbackAdapter::connect(
            PeerId(1),
            WsConfig {
                url: format!("ws://{}/", server.local_addr()),
                auto_reconnect: false,
                ..WsConfig::default()
            },
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut client_events = Vec::new();
        let mut server_events = Vec::new();
        while std::time::Instant::now() < deadline
            && !client_events
                .iter()
                .any(|e| matches!(e, TransportEvent::Connected { .. }))
        {
            server.poll(0, &mut server_events);
            client.poll(0, &mut client_events);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(client.is_connected());

        let started = std::time::Instant::now();
        for i in 0..128u8 {
            client.send(PeerId(1), Lane::ControlReliable, &[i]).unwrap();
        }
        let mut received = Vec::new();
        while received.len() < 128 && started.elapsed() < std::time::Duration::from_secs(5) {
            server.poll(0, &mut server_events);
            for event in server_events.drain(..) {
                if let TransportEvent::Message { payload, .. } = event {
                    received.push(payload[0]);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(received, (0..128).collect::<Vec<u8>>());
        // The old client sent one frame per 2 ms poll, over 256 ms for this burst.
        assert!(
            started.elapsed() < std::time::Duration::from_millis(200),
            "{:?}",
            started.elapsed()
        );

        client.disconnect(PeerId(1), "done");
        client.disconnect(PeerId(1), "done again");
        client_events.clear();
        client.poll(0, &mut client_events);
        let disconnects = client_events
            .iter()
            .filter(|e| matches!(e, TransportEvent::Disconnected { .. }))
            .count();
        assert_eq!(disconnects, 1, "{client_events:?}");
        assert!(
            client
                .send(PeerId(1), Lane::ControlReliable, b"late")
                .is_err()
        );
    }
}
