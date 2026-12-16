#![forbid(unsafe_code)]
//! Game-agnostic Patina networking foundation (`engine_net`):
//! - Versioned public traits (`traits`: `TransportAdapter`, `SimulationMode`, `NetCodec`, `Authenticator`)
//! - Bounded zero-panic bitpacking codec (`bitstream`: `BitWriter`, `BitReader`)
//! - Deterministic token-bucket rate limiters & sliding replay windows (`limits`)
//! - Exact-match versioned session handshake & single-use rotated resume tokens (`session`)
//! - Seeded adverse-network simulator (`sim_transport`) & conformance test kit (`conformance`)
//! - One-line game-named presets (`presets`: `Net::single()`, `coop()`, `fps()`, `rollback()`, `rts()`, `turn_based()`, `mmo()`, `custom()`)
//! - Cross-platform binary WebSocket fallback (`WsClient`) and in-process `LoopbackTransport`.

/// Lock a mutex, recovering the data if a panicking holder poisoned it. Queues and peer maps
/// guarded this way stay structurally valid across a panic, so serving them beats propagating it.
pub(crate) fn lock_or_recover<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub mod bitstream;
pub mod conformance;
pub mod dedicated;
#[cfg(all(feature = "quic", not(target_family = "wasm")))]
pub mod dev_cert;
pub mod ecs_bridge;
#[cfg(all(feature = "quic", not(target_family = "wasm")))]
pub mod fallback_check;
pub mod fallback_client;
pub mod hardening;
pub mod limits;
pub mod listen_server;
pub mod memory_transport;
pub mod modes;
pub mod multi_transport;
pub mod play_x2;
pub mod presets;
#[cfg(all(feature = "quic", not(target_family = "wasm")))]
pub mod quic_adapter;
pub mod replay_evidence;
pub mod replication;
pub mod schema_manifest;
pub mod session;
pub mod session_client;
pub mod sim_hook;
pub mod sim_transport;
pub mod traits;
pub mod webtransport_adapter;
#[cfg(all(feature = "quic", not(target_family = "wasm")))]
pub mod webtransport_server;
pub mod ws_adapter;

pub use bitstream::{BitReader, BitWriter, bits_required};
pub use conformance::{ConformanceReport, run_conformance_profile};
pub use dedicated::{
    DedicatedServerHost, DedicatedServerReport, JournalStatus, PeerMetricsRow,
    ServerMetricsSnapshot, run_dedicated_server_smoke,
};
pub use ecs_bridge::{
    NetReplicationPlugin, NetReplicationResource, NetReplicationTransport, RemoteSession,
    Replicated, apply_client_replication_to_ecs, step_ecs_replication_system,
    sync_ecs_to_server_replication,
};
#[cfg(all(feature = "quic", not(target_family = "wasm")))]
pub use fallback_check::{FallbackSessionCheckReport, run_fallback_session_check};
pub use fallback_client::{DEFAULT_PRIMARY_CONNECT_DEADLINE_MS, FallbackClient};
pub use hardening::{
    BotSoakReport, DeploymentPreflightReport, FuzzCheckReport, HardeningReport, PreflightCheck,
    check_deployment_preflight, run_bot_soak_check, run_hardening_check, run_parser_fuzz_check,
};
pub use limits::{PeerRateLimiter, PeerRatePolicy, ReplayWindow, TokenBucket};
pub use listen_server::{
    ListenServer, ListenServerPlugin, ListenServerReport, ListenTransport, run_listen_server_check,
};
pub use memory_transport::{MAX_MEMORY_QUEUE, MemoryClientEnd, MemoryServerEnd, memory_pair};
pub use modes::{
    DEFAULT_MAX_REWIND_MS, DesyncReport, LockstepCommand, LockstepSession, MAX_COMMANDS_PER_TURN,
    MAX_PENDING_HANDOFFS, MAX_REWIND_SNAPSHOTS, MAX_ROLLBACK_FRAMES, MAX_ROLLBACK_HISTORY,
    ModesReport, RewindBuffer, RewindHitResult, RollbackSession, ShardHandoffToken, ShardId,
    ShardLoadState, ShardOwnership, ShardRouter, run_modes_check, state_checksum,
};
pub use multi_transport::{MultiTransportAdapter, TransportSlot};
pub use play_x2::{INVITE_PREFIX, PinnedInviteCode, PlayX2Report, run_play_x2_session};
pub use presets::{
    HostingKind, Net, NetPresetConfig, NetWarning, PRESET_CARDS, PresetCard, SimModeKind,
    TransportKind, WarningSeverity,
};
#[cfg(all(feature = "quic", not(target_family = "wasm")))]
pub use quic_adapter::{
    PATINA_QUIC_ALPN, QuicBenchReport, QuicClientAdapter, QuicClientConfig, QuicServerAdapter,
    QuicServerConfig, loopback_test_credentials, run_quic_loopback_check,
};
pub use replay_evidence::{
    IntegrityHook, IntegritySessionEvent, IntegrityVerdict, MAX_INTEGRITY_PAYLOAD_BYTES,
    MAX_REPLAY_BUNDLE_BYTES, MAX_REPLAY_EVENT_BYTES, MAX_REPLAY_FRAME_EVENT_BYTES,
    MAX_REPLAY_INPUT_BYTES, MAX_REPLAY_TICKS, MOVE2D_REPLAY_FORMAT_VERSION, NetReplayFrame,
    NetReplayJournal, NoOpIntegrityHook, REPLAY_JOURNAL_FORMAT_VERSION, ReplayBisectResult,
    ReplayEvent, ReplayEvidenceReport, ReplayJoin, ReplayJournalHeader, ReplayLeave,
    ReplayPeerBinding, ReplayReviewIntegrityHook, TickNetTelemetry, run_replay_evidence_check,
    verify_and_bisect_replay, verify_and_bisect_replay_with,
};
pub use replication::{
    AnomalyEvent, InterestScope, InterpolatedPose2d, MAX_BASELINE_HISTORY,
    MAX_ENTITIES_PER_SNAPSHOT, MAX_INTERP_BUFFER, MAX_PENDING_INPUTS, MoveInput2d, ReplicatedId,
    ReplicatedState2d, ReplicationClient, ReplicationReport, ReplicationServer, SnapshotDelta,
    SnapshotInterpolator2d, integrate_step_q64, run_replication_check,
};
pub use schema_manifest::{
    DecodedEntityRow, DecodedPacketRow, SCHEMA_MANIFEST_VERSION, SchemaComponentSpec,
    SchemaFieldSpec, SchemaManifest, inspect_input_packet, inspect_snapshot_packet,
};
pub use session::{
    AssignRefusal, ClientInboundOutcome, ClientSession, ClockSync, DEFAULT_HANDSHAKE_TIMEOUT_MS,
    RejectCode, ServerInboundOutcome, ServerPolicy, ServerSessionManager, SessionMessage,
    SessionState,
};
pub use session_client::{SessionClient, SessionEvent, SessionTarget};
pub use sim_hook::{
    BUILTIN_MOVE2D_SIM_ID, BuiltInMoveSim, DedicatedSimHook, LEGACY_MOVE2D_SIM_ID,
    MAX_CHECKPOINT_BYTES, MAX_SIM_ID_BYTES, SimInputOutcome, valid_sim_id,
};
pub use sim_transport::{LinkCondition, NetProfile, SimulatedEndpoint, SimulatedLink};
pub use traits::{
    AllowAllLocalAuth, AuthRefusal, Authenticator, AuthorityModel, CodecLimits, ConnectionFacts,
    Lane, MAX_AUTH_TICKET_BYTES, MAX_DATAGRAM_BYTES, MAX_RELIABLE_MESSAGE_BYTES, NET_API_VERSION,
    NetCodec, NetError, PeerId, PlayerId, SimulationMode, TransportAdapter, TransportEvent,
    TransportSecurity, TransportStats,
};
pub use webtransport_adapter::{CertSha256Pin, WebTransportAdapter, WebTransportConfig};
#[cfg(all(feature = "quic", not(target_family = "wasm")))]
pub use webtransport_server::{
    WebTransportCheckReport, WebTransportServerConfig, run_webtransport_loopback_check,
};
pub use ws_adapter::WsFallbackAdapter;
#[cfg(not(target_family = "wasm"))]
pub use ws_adapter::{WsServerAdapter, WsServerConfig};

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use engine_core::{App, Plugin, Stage};
use thiserror::Error;

/// Configuration for `WsClient` connection and reconnection behaviour.
#[derive(Debug, Clone)]
pub struct WsConfig {
    /// Target WebSocket URL (`ws://...` or `wss://...`).
    pub url: String,
    /// Maximum outbound messages buffered before `WsError::SendQueueFull` back-pressure triggers.
    pub max_send_queue: usize,
    /// Automatically reconnect when the socket drops unexpectedly.
    pub auto_reconnect: bool,
    /// Initial reconnect backoff in milliseconds (doubles up to `max_backoff_ms`).
    pub initial_backoff_ms: u64,
    /// Maximum reconnect backoff ceiling in milliseconds.
    pub max_backoff_ms: u64,
}

impl Default for WsConfig {
    fn default() -> Self {
        Self {
            url: "ws://127.0.0.1:4000/ws".to_owned(),
            max_send_queue: 256,
            auto_reconnect: true,
            initial_backoff_ms: 250,
            max_backoff_ms: 8_000,
        }
    }
}

/// Errors returned by `WsClient` operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WsError {
    /// Outbound send queue reached `max_send_queue` capacity (caller should apply back-pressure).
    #[error("WebSocket outbound send queue full ({capacity} messages)")]
    SendQueueFull {
        /// Configured queue limit.
        capacity: usize,
    },
    /// Client has not been connected yet or was explicitly closed.
    #[error("WebSocket client is disconnected")]
    Disconnected,
    /// A frame larger than the socket's bounded write buffer, which could never be sent.
    /// Nothing was queued.
    #[error("WebSocket frame of {size} bytes exceeds the {cap}-byte send limit")]
    PayloadTooLarge {
        /// Bytes in the refused payload.
        size: usize,
        /// [`ws_adapter::MAX_WS_SEND_PAYLOAD_BYTES`].
        cap: usize,
    },
}

/// Transport lifecycle and payload events emitted into `Events<NetEvent>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NetEvent {
    /// WebSocket handshake succeeded.
    Connected {
        /// Connected endpoint URL.
        url: String,
    },
    /// Binary message received from peer.
    Binary(Vec<u8>),
    /// Connection closed cleanly or dropped.
    Disconnected {
        /// Reason string if provided.
        reason: String,
    },
    /// Auto-reconnect scheduled with exponential backoff.
    Reconnecting {
        /// 1-based reconnect attempt number.
        attempt: u32,
        /// Scheduled backoff delay in milliseconds.
        delay_ms: u64,
    },
    /// Transport error diagnostic.
    Error(String),
}

/// Computes exponential backoff in milliseconds (`initial * 2^(attempt-1)` clamped to `max`).
#[inline]
pub fn compute_backoff_ms(attempt: u32, initial_ms: u64, max_ms: u64) -> u64 {
    let shift = attempt.saturating_sub(1).min(20);
    initial_ms
        .saturating_mul(1u64 << shift)
        .min(max_ms.max(initial_ms))
}

/// Received events held before `drain_events`; see [`MAX_WS_INBOUND_BYTES`] for what happens
/// past it.
pub const MAX_WS_INBOUND_EVENTS: usize = 4096;
/// Bytes of received messages held before `drain_events`. Past this or
/// [`MAX_WS_INBOUND_EVENTS`], a message on a Patina unreliable lane is dropped and counted (for a
/// [`ws_adapter::WsFallbackAdapter`]); any other message ends the connection, since a WebSocket
/// promises delivery and silently losing it would break that.
pub const MAX_WS_INBOUND_BYTES: usize = 64 * MAX_RELIABLE_MESSAGE_BYTES;
/// Largest message a client accepts: a reliable lane message plus its lane byte. A larger one
/// ends the connection, as the native client's protocol limit does.
pub const MAX_WS_MESSAGE_BYTES: usize = MAX_RELIABLE_MESSAGE_BYTES + 1;

/// Bytes a browser WebSocket may hold unsent (its `bufferedAmount`) before the client stops
/// handing it frames: the native write buffer's size, four maximum-size reliable messages with
/// their frame headers. The browser itself sets no limit.
// The browser reads `bufferedAmount` as a u32; 4 × (64 KiB + 16) is far below it.
pub const MAX_BROWSER_WS_BUFFERED_BYTES: u64 = 4 * (64 * 1024 + 16);

#[derive(Default)]
struct SharedQueues {
    outbound: VecDeque<Vec<u8>>,
    /// Unreliable-lane frames dropped from `outbound` for a newer one (with
    /// `shed_unreliable_lanes`), and their bytes.
    dropped_outbound: u64,
    dropped_outbound_bytes: u64,
    inbound: VecDeque<NetEvent>,
    /// Bytes of `NetEvent::Binary` messages in `inbound`.
    inbound_bytes: usize,
    connected: bool,
    closing: bool,
    dropped_inbound: u64,
    /// Messages start with a Patina lane byte, so unreliable ones may be shed when full.
    shed_unreliable_lanes: bool,
    /// Why the current connection must end; set when a message could not be kept.
    // WASI has no WebSocket backend, so only the native and browser workers admit messages.
    #[cfg_attr(
        all(target_family = "wasm", not(target_os = "unknown")),
        allow(dead_code)
    )]
    fatal: Option<String>,
    /// The native worker's socket buffers, read once the connection opens. Test diagnostics.
    #[cfg(all(test, not(target_family = "wasm")))]
    socket_buffers: Option<SocketBuffers>,
}

/// The kernel buffer sizes a socket reports through `getsockopt`, in bytes: what the platform
/// applied, which Linux doubles from the request and macOS may grow on its own. Test
/// diagnostics only, so a failure names the buffers the platform actually used.
#[cfg(all(test, not(target_family = "wasm")))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SocketBuffers {
    pub(crate) send: Option<u64>,
    pub(crate) recv: Option<u64>,
}

#[cfg(all(test, not(target_family = "wasm")))]
impl SocketBuffers {
    pub(crate) fn of(stream: &std::net::TcpStream) -> Self {
        let socket = socket2::SockRef::from(stream);
        let bytes = |size: std::io::Result<usize>| size.ok().and_then(|b| u64::try_from(b).ok());
        Self {
            send: bytes(socket.send_buffer_size()),
            recv: bytes(socket.recv_buffer_size()),
        }
    }
}

/// What [`SharedQueues::push_binary`] did with a message.
// WASI has no WebSocket backend, so only the native and browser workers admit messages.
#[cfg_attr(
    all(target_family = "wasm", not(target_os = "unknown")),
    allow(dead_code)
)]
#[derive(Debug, PartialEq, Eq)]
enum Admitted {
    Queued,
    /// Dropped and counted: an unreliable-lane message with the queue full, or anything after
    /// the connection was doomed.
    Shed,
    /// The connection must end, for the reason now in `fatal`.
    Fatal,
}

impl SharedQueues {
    /// Queue a lifecycle event. These are never refused.
    fn push_inbound(&mut self, event: NetEvent) {
        self.inbound.push_back(event);
    }

    /// Queue a received message within [`MAX_WS_INBOUND_EVENTS`] and [`MAX_WS_INBOUND_BYTES`].
    // WASI has no WebSocket backend, so only the native and browser workers admit messages.
    #[cfg_attr(
        all(target_family = "wasm", not(target_os = "unknown")),
        allow(dead_code)
    )]
    fn push_binary(&mut self, message: Vec<u8>) -> Admitted {
        if self.fatal.is_some() {
            return Admitted::Shed;
        }
        if message.len() > MAX_WS_MESSAGE_BYTES {
            self.fatal = Some(format!(
                "websocket message of {} bytes exceeds the {MAX_WS_MESSAGE_BYTES}-byte limit",
                message.len()
            ));
            return Admitted::Fatal;
        }
        let full = self.inbound.len() >= MAX_WS_INBOUND_EVENTS
            || self.inbound_bytes.saturating_add(message.len()) > MAX_WS_INBOUND_BYTES;
        if !full {
            self.inbound_bytes += message.len();
            self.inbound.push_back(NetEvent::Binary(message));
            return Admitted::Queued;
        }
        let unreliable = self.shed_unreliable_lanes
            && message
                .first()
                .and_then(|&code| Lane::from_wire(code))
                .is_some_and(|lane| !lane.is_reliable());
        if unreliable {
            self.dropped_inbound = self.dropped_inbound.saturating_add(1);
            return Admitted::Shed;
        }
        self.fatal = Some(format!(
            "inbound queue overflow: more than {MAX_WS_INBOUND_EVENTS} messages or \
             {MAX_WS_INBOUND_BYTES} bytes waiting for poll"
        ));
        Admitted::Fatal
    }

    /// Queue `frame` to send, within `max_queue` frames. With `shed_unreliable_lanes`, at most
    /// half the queue holds unreliable-lane frames: past that the oldest one is dropped (and
    /// counted) for the new one, so a congested connection sends the newest state instead of a
    /// backlog of stale ones. Reliable frames are never dropped; a full queue refuses them.
    fn queue_outbound(&mut self, frame: Vec<u8>, max_queue: usize) -> Result<(), WsError> {
        let max_queue = max_queue.max(1);
        let unreliable = |f: &Vec<u8>| {
            f.first()
                .and_then(|&code| Lane::from_wire(code))
                .is_some_and(|lane| !lane.is_reliable())
        };
        if self.shed_unreliable_lanes && unreliable(&frame) {
            let cap = (max_queue / 2).max(1);
            if self.outbound.iter().filter(|f| unreliable(f)).count() >= cap
                && let Some(stale) = self
                    .outbound
                    .iter()
                    .position(unreliable)
                    .and_then(|i| self.outbound.remove(i))
            {
                self.dropped_outbound = self.dropped_outbound.saturating_add(1);
                self.dropped_outbound_bytes = self
                    .dropped_outbound_bytes
                    .saturating_add(u64::try_from(stale.len()).unwrap_or(u64::MAX));
            }
        }
        if self.outbound.len() >= max_queue {
            return Err(WsError::SendQueueFull {
                capacity: max_queue,
            });
        }
        self.outbound.push_back(frame);
        Ok(())
    }

    /// A new connection starts with nothing doomed.
    // WASI has no WebSocket backend, so only the native and browser workers admit messages.
    #[cfg_attr(
        all(target_family = "wasm", not(target_os = "unknown")),
        allow(dead_code)
    )]
    fn on_open(&mut self) {
        self.fatal = None;
    }
}

/// Cross-platform binary WebSocket client stored in `Resources`.
pub struct WsClient {
    config: Option<WsConfig>,
    shared: Arc<Mutex<SharedQueues>>,
    /// Applied to every connection; see [`Self::shed_unreliable_lanes`].
    shed_unreliable_lanes: bool,
    /// The browser socket of the current connection (browser Wasm only).
    #[cfg(all(target_family = "wasm", target_os = "unknown"))]
    web_socket: Option<u64>,
}

impl Default for WsClient {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for WsClient {
    /// Stop the native worker thread (and its reconnects) or close the browser socket.
    fn drop(&mut self) {
        self.disconnect();
    }
}

impl WsClient {
    /// Creates an idle `WsClient` (call `connect` when ready to dial a server).
    pub fn new() -> Self {
        Self {
            config: None,
            shared: Arc::new(Mutex::new(SharedQueues::default())),
            shed_unreliable_lanes: false,
            #[cfg(all(target_family = "wasm", target_os = "unknown"))]
            web_socket: None,
        }
    }

    /// Initiates a non-blocking WebSocket connection using `config`.
    pub fn connect(&mut self, config: WsConfig) {
        self.disconnect();
        let shared = Arc::new(Mutex::new(SharedQueues {
            shed_unreliable_lanes: self.shed_unreliable_lanes,
            ..SharedQueues::default()
        }));
        self.shared = Arc::clone(&shared);
        self.config = Some(config.clone());

        #[cfg(not(target_family = "wasm"))]
        spawn_native_ws_worker(config, shared);

        #[cfg(all(target_family = "wasm", target_os = "unknown"))]
        {
            self.web_socket = Some(web_ws::open(&config, shared));
        }

        #[cfg(all(target_family = "wasm", not(target_os = "unknown")))]
        {
            let _ = (config, shared);
        }
    }

    /// Queues a raw binary frame for transmission, returning `Err(WsError::SendQueueFull)` on back-pressure.
    pub fn send_binary(&self, payload: impl Into<Vec<u8>>) -> Result<(), WsError> {
        let payload = payload.into();
        // Refused before queueing: such a frame would wait at the front of the queue forever.
        if payload.len() > ws_adapter::MAX_WS_SEND_PAYLOAD_BYTES {
            return Err(WsError::PayloadTooLarge {
                size: payload.len(),
                cap: ws_adapter::MAX_WS_SEND_PAYLOAD_BYTES,
            });
        }
        let Some(cfg) = &self.config else {
            return Err(WsError::Disconnected);
        };
        let mut guard = lock_or_recover(&self.shared);
        if guard.closing {
            return Err(WsError::Disconnected);
        }
        guard.queue_outbound(payload, cfg.max_send_queue)?;
        // The browser socket is driven by events, so send now rather than wait for one.
        #[cfg(all(target_family = "wasm", target_os = "unknown"))]
        if guard.connected
            && let Some(id) = self.web_socket
        {
            web_ws::flush(id, &mut guard);
        }
        Ok(())
    }

    /// Unreliable-lane messages dropped because the inbound queue was full (only with
    /// [`Self::shed_unreliable_lanes`]).
    pub fn dropped_inbound(&self) -> u64 {
        lock_or_recover(&self.shared).dropped_inbound
    }

    /// The current connection's socket buffers, once open (native tests only).
    #[cfg(all(test, not(target_family = "wasm")))]
    pub(crate) fn socket_buffers(&self) -> Option<SocketBuffers> {
        lock_or_recover(&self.shared).socket_buffers
    }

    /// Unreliable-lane frames dropped from the send queue for a newer one, and their bytes
    /// (only with [`Self::shed_unreliable_lanes`]).
    pub fn dropped_outbound(&self) -> (u64, u64) {
        let g = lock_or_recover(&self.shared);
        (g.dropped_outbound, g.dropped_outbound_bytes)
    }

    /// Current number of buffered outbound messages awaiting socket flush.
    pub fn queued_outbound_len(&self) -> usize {
        lock_or_recover(&self.shared).outbound.len()
    }

    /// Returns `true` if the underlying WebSocket handshake is currently open.
    pub fn is_connected(&self) -> bool {
        lock_or_recover(&self.shared).connected
    }

    /// Cleanly closes any active connection and stops auto-reconnect. The first call after
    /// `connect` reports `NetEvent::Disconnected`.
    pub fn disconnect(&mut self) {
        let mut guard = lock_or_recover(&self.shared);
        let was_open = self.config.is_some() && !guard.closing;
        guard.closing = true;
        guard.connected = false;
        guard.outbound.clear();
        if was_open {
            guard.push_inbound(NetEvent::Disconnected {
                reason: "disconnected locally".into(),
            });
        }
        #[cfg(all(target_family = "wasm", target_os = "unknown"))]
        if let Some(id) = self.web_socket.take() {
            web_ws::close(id);
        }
    }

    /// Drains newly received `NetEvent`s into the caller or `Events<NetEvent>`.
    pub fn drain_events(&self) -> Vec<NetEvent> {
        let mut guard = lock_or_recover(&self.shared);
        // A browser socket says nothing when its send buffer drains, so frames held back for
        // it go out as the caller polls.
        #[cfg(all(target_family = "wasm", target_os = "unknown"))]
        if guard.connected
            && let Some(id) = self.web_socket
        {
            web_ws::flush(id, &mut guard);
        }
        guard.inbound_bytes = 0;
        guard.inbound.drain(..).collect()
    }

    /// Messages start with a Patina lane byte: when the inbound queue is full, drop those on
    /// unreliable lanes (counted in [`Self::dropped_inbound`]) instead of ending the connection,
    /// and keep at most half the send queue for unreliable ones, dropping the oldest for a newer
    /// one (counted in [`Self::dropped_outbound`]). Applies to this connection and later ones.
    pub fn shed_unreliable_lanes(&mut self) {
        self.shed_unreliable_lanes = true;
        lock_or_recover(&self.shared).shed_unreliable_lanes = true;
    }
}

#[cfg(not(target_family = "wasm"))]
fn spawn_native_ws_worker(config: WsConfig, shared: Arc<Mutex<SharedQueues>>) {
    use std::time::Duration;
    use tungstenite::Message;
    use tungstenite::stream::MaybeTlsStream;

    std::thread::spawn(move || {
        let mut attempt: u32 = 0;

        loop {
            if lock_or_recover(&shared).closing {
                return;
            }

            match tungstenite::client::connect_with_config(
                config.url.as_str(),
                Some(ws_adapter::bounded_ws_config()),
                3,
            ) {
                Ok((mut socket, _response)) => {
                    attempt = 0;
                    if let MaybeTlsStream::Plain(tcp) = socket.get_mut() {
                        let _ = tcp.set_nonblocking(true);
                        if let Err(e) = ws_adapter::bound_unsent_bytes(tcp) {
                            log::warn!("websocket client keeps default send buffering: {e}");
                        }
                        #[cfg(test)]
                        {
                            lock_or_recover(&shared).socket_buffers = Some(SocketBuffers::of(tcp));
                        }
                    }
                    // The socket would not take everything last time: frames wait in `outbound`,
                    // where lane shedding keeps the newest states, rather than in the socket.
                    let mut backlogged = false;
                    {
                        let mut g = lock_or_recover(&shared);
                        if g.closing {
                            let _ = socket.close(None);
                            return;
                        }
                        g.connected = true;
                        g.on_open();
                        g.push_inbound(NetEvent::Connected {
                            url: config.url.clone(),
                        });
                    }

                    let closed_reason = 'session: loop {
                        // Checked on every pass, so a client backlogged against a server that
                        // stopped reading still stops when disconnected or dropped.
                        if lock_or_recover(&shared).closing {
                            let _ = socket.close(None);
                            let _ = socket.flush();
                            return;
                        }
                        if backlogged {
                            match socket.flush() {
                                Ok(()) => backlogged = false,
                                Err(ref e) if ws_adapter::ws_would_block(e) => {}
                                Err(e) => break e.to_string(),
                            }
                        }
                        // Hand queued frames to the socket until it would block, then read
                        // whatever has arrived. Frames it cannot take yet stay in `outbound`,
                        // whose cap pushes back on the caller as `SendQueueFull`.
                        while !backlogged {
                            let next = {
                                let mut g = lock_or_recover(&shared);
                                if g.closing {
                                    let _ = socket.close(None);
                                    let _ = socket.flush();
                                    return;
                                }
                                g.outbound.pop_front()
                            };
                            let Some(bytes) = next else { break };
                            match socket.write(Message::Binary(bytes.into())) {
                                Ok(()) => {}
                                // A would-block write still queued the frame for the next flush;
                                // the rest wait in `outbound`.
                                Err(ref e) if ws_adapter::ws_would_block(e) => backlogged = true,
                                Err(tungstenite::Error::WriteBufferFull(message)) => {
                                    // Not queued: put it back at the front, in order.
                                    // tungstenite returns a data frame as `Frame` today; take
                                    // `Binary` too, so no version can make it vanish.
                                    let unsent = match *message {
                                        Message::Frame(frame) => {
                                            Some(frame.into_payload().to_vec())
                                        }
                                        Message::Binary(bytes) => Some(bytes.to_vec()),
                                        _ => None,
                                    };
                                    if let Some(bytes) = unsent {
                                        lock_or_recover(&shared).outbound.push_front(bytes);
                                    }
                                    backlogged = true;
                                }
                                Err(e) => break 'session e.to_string(),
                            }
                        }
                        match socket.flush() {
                            Ok(()) => backlogged = false,
                            Err(ref e) if ws_adapter::ws_would_block(e) => backlogged = true,
                            Err(e) => break e.to_string(),
                        }

                        match socket.read() {
                            Ok(Message::Binary(b)) => {
                                let mut g = lock_or_recover(&shared);
                                if g.push_binary(b.to_vec()) == Admitted::Fatal {
                                    let reason = g.fatal.clone().unwrap_or_default();
                                    drop(g);
                                    let _ = socket.close(None);
                                    let _ = socket.flush();
                                    break reason;
                                }
                            }
                            Ok(Message::Close(frame)) => {
                                break frame
                                    .map(|f| f.reason.to_string())
                                    .unwrap_or_else(|| "peer closed".into());
                            }
                            Ok(_) => {}
                            Err(tungstenite::Error::Io(ref io_err))
                                if io_err.kind() == std::io::ErrorKind::WouldBlock =>
                            {
                                // Nothing to read. A backlogged socket is waited on until it
                                // can take more or has something to read, never for a fixed
                                // time, so throughput does not depend on the size of the
                                // kernel's send buffer. An idle one waits only to read, at most
                                // `WS_CLIENT_IDLE_WAIT`, so newly queued frames go out soon.
                                // Frames queued while this loop read are sent at once.
                                let wait = ws_adapter::WS_CLIENT_IDLE_WAIT;
                                let MaybeTlsStream::Plain(tcp) = socket.get_ref() else {
                                    std::thread::sleep(wait);
                                    continue;
                                };
                                if backlogged {
                                    ws_adapter::wait_for_socket(tcp, true, wait);
                                } else if lock_or_recover(&shared).outbound.is_empty() {
                                    ws_adapter::wait_for_socket(tcp, false, wait);
                                }
                            }
                            Err(e) => {
                                break e.to_string();
                            }
                        }
                    };

                    let mut g = lock_or_recover(&shared);
                    g.connected = false;
                    if g.closing {
                        return;
                    }
                    // Frames queued for the session that ended must not reach the next one.
                    g.outbound.clear();
                    g.push_inbound(NetEvent::Disconnected {
                        reason: closed_reason,
                    });
                }
                Err(e) => {
                    let mut g = lock_or_recover(&shared);
                    g.connected = false;
                    if config.auto_reconnect {
                        g.push_inbound(NetEvent::Error(e.to_string()));
                    } else if !g.closing {
                        // As in the browser: without a reconnect this client is finished, so
                        // say so and refuse further sends instead of queueing them forever.
                        g.closing = true;
                        g.outbound.clear();
                        g.push_inbound(NetEvent::Disconnected {
                            reason: format!("websocket failed to open: {e}"),
                        });
                    }
                }
            }

            if !config.auto_reconnect || lock_or_recover(&shared).closing {
                return;
            }
            attempt = attempt.saturating_add(1);
            let delay_ms =
                compute_backoff_ms(attempt, config.initial_backoff_ms, config.max_backoff_ms);
            lock_or_recover(&shared).push_inbound(NetEvent::Reconnecting { attempt, delay_ms });
            std::thread::sleep(Duration::from_millis(delay_ms));
        }
    });
}

/// Browser WebSockets still open in this page. A socket and its event handlers are released
/// when it closes or its `WsClient` disconnects or is dropped.
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
#[must_use]
pub fn open_browser_websockets() -> usize {
    web_ws::open_sockets()
}

/// Browser WebSocket glue. Sockets live in a thread-local table keyed by a plain ID, so
/// `WsClient` stays `Send + Sync`. One ID serves a client for its whole life: with
/// `auto_reconnect`, a closed socket is replaced after `compute_backoff_ms`, as on native.
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
mod web_ws {
    use super::{
        Admitted, MAX_BROWSER_WS_BUFFERED_BYTES, MAX_WS_MESSAGE_BYTES, NetEvent, SharedQueues,
        WsConfig, compute_backoff_ms, lock_or_recover,
    };
    use std::cell::{Cell, RefCell};
    use std::collections::BTreeMap;
    use std::rc::Rc;
    use std::sync::{Arc, Mutex};
    use wasm_bindgen::closure::Closure;
    use wasm_bindgen::{JsCast, JsValue};

    /// A browser socket and the event handlers it calls, released together.
    struct OpenSocket {
        ws: web_sys::WebSocket,
        _on_open: Closure<dyn FnMut(web_sys::Event)>,
        _on_message: Closure<dyn FnMut(web_sys::MessageEvent)>,
        _on_error: Closure<dyn FnMut(web_sys::Event)>,
        _on_close: Closure<dyn FnMut(web_sys::CloseEvent)>,
    }

    impl OpenSocket {
        /// Detach the handlers, so the browser stops calling them before they are freed.
        fn detach(&self) {
            self.ws.set_onopen(None);
            self.ws.set_onmessage(None);
            self.ws.set_onerror(None);
            self.ws.set_onclose(None);
        }
    }

    /// A reconnect waiting for its backoff: the browser timer and the callback it will run.
    struct PendingReconnect {
        timer: JsValue,
        _callback: Closure<dyn FnMut()>,
    }

    thread_local! {
        static SOCKETS: RefCell<BTreeMap<u64, OpenSocket>> =
            const { RefCell::new(BTreeMap::new()) };
        static RECONNECTS: RefCell<BTreeMap<u64, PendingReconnect>> =
            const { RefCell::new(BTreeMap::new()) };
        static NEXT_ID: Cell<u64> = const { Cell::new(1) };
    }

    /// Browser sockets and pending reconnect timers still held in this page (for leak checks).
    pub(super) fn open_sockets() -> usize {
        SOCKETS.with(|map| map.borrow().len()) + RECONNECTS.with(|map| map.borrow().len())
    }

    fn global_call(method: &str, args: &[&JsValue]) -> Option<JsValue> {
        let global = js_sys::global();
        let function = js_sys::Reflect::get(&global, &JsValue::from_str(method))
            .ok()?
            .dyn_into::<js_sys::Function>()
            .ok()?;
        let list = js_sys::Array::new();
        for arg in args {
            list.push(arg);
        }
        js_sys::Reflect::apply(&function, &global, &list).ok()
    }

    /// Open `config.url` for a new client and return the client's ID.
    pub(super) fn open(config: &WsConfig, shared: Arc<Mutex<SharedQueues>>) -> u64 {
        let id = NEXT_ID.with(|next| {
            let id = next.get();
            next.set(id.saturating_add(1));
            id
        });
        dial(id, Rc::new(config.clone()), shared, Rc::new(Cell::new(0)));
        id
    }

    /// One connection attempt for client `id`; `attempt` counts failures since the last success.
    fn dial(
        id: u64,
        config: Rc<WsConfig>,
        shared: Arc<Mutex<SharedQueues>>,
        attempt: Rc<Cell<u32>>,
    ) {
        if lock_or_recover(&shared).closing {
            return;
        }
        let ws = match web_sys::WebSocket::new(&config.url) {
            Ok(ws) => ws,
            Err(err) => {
                lock_or_recover(&shared).push_inbound(NetEvent::Error(format!(
                    "Failed to construct WebSocket: {err:?}"
                )));
                if config.auto_reconnect {
                    schedule_reconnect(id, config, shared, attempt);
                } else {
                    let mut g = lock_or_recover(&shared);
                    g.closing = true;
                    g.push_inbound(NetEvent::Disconnected {
                        reason: format!("websocket could not be created: {err:?}"),
                    });
                }
                return;
            }
        };
        ws.set_binary_type(web_sys::BinaryType::Arraybuffer);

        let shared_open = Arc::clone(&shared);
        let attempt_open = Rc::clone(&attempt);
        let url = config.url.clone();
        let on_open = Closure::<dyn FnMut(web_sys::Event)>::new(move |_e: web_sys::Event| {
            let mut g = lock_or_recover(&shared_open);
            if g.closing {
                return;
            }
            attempt_open.set(0);
            g.connected = true;
            g.on_open();
            g.push_inbound(NetEvent::Connected { url: url.clone() });
            flush(id, &mut g);
        });
        ws.set_onopen(Some(on_open.as_ref().unchecked_ref()));

        let shared_msg = Arc::clone(&shared);
        let ws_msg = ws.clone();
        let on_msg =
            Closure::<dyn FnMut(web_sys::MessageEvent)>::new(move |e: web_sys::MessageEvent| {
                let Ok(buffer) = e.data().dyn_into::<js_sys::ArrayBuffer>() else {
                    return;
                };
                let mut g = lock_or_recover(&shared_msg);
                // Check the size before copying into Wasm memory: the browser sets no limit.
                let len = usize::try_from(buffer.byte_length()).unwrap_or(usize::MAX);
                let admitted = if len > MAX_WS_MESSAGE_BYTES {
                    if g.fatal.is_none() {
                        g.fatal = Some(format!(
                            "websocket message of {len} bytes exceeds the \
                             {MAX_WS_MESSAGE_BYTES}-byte limit"
                        ));
                    }
                    Admitted::Fatal
                } else if g.fatal.is_some() {
                    Admitted::Shed
                } else {
                    g.push_binary(js_sys::Uint8Array::new(&buffer).to_vec())
                };
                drop(g);
                if admitted == Admitted::Fatal {
                    // `onclose` reports the reason in `fatal`. Close reasons are capped at
                    // 123 bytes, so the socket gets a short one.
                    let _ = ws_msg.close_with_code_and_reason(4000, "patina: message refused");
                }
            });
        ws.set_onmessage(Some(on_msg.as_ref().unchecked_ref()));

        let shared_error = Arc::clone(&shared);
        let on_error = Closure::<dyn FnMut(web_sys::Event)>::new(move |_e: web_sys::Event| {
            lock_or_recover(&shared_error).push_inbound(NetEvent::Error("WebSocket error".into()));
        });
        ws.set_onerror(Some(on_error.as_ref().unchecked_ref()));

        let shared_close = Arc::clone(&shared);
        let on_close =
            Closure::<dyn FnMut(web_sys::CloseEvent)>::new(move |e: web_sys::CloseEvent| {
                // This handler is one of the closures being released, so free them after it
                // returns.
                if let Some(socket) = SOCKETS.with(|map| map.borrow_mut().remove(&id)) {
                    socket.detach();
                    wasm_bindgen_futures::spawn_local(async move { drop(socket) });
                }
                let mut g = lock_or_recover(&shared_close);
                if g.closing {
                    g.connected = false;
                    return;
                }
                let was_connected = g.connected;
                g.connected = false;
                // Browsers hide why an upgrade failed (a refused origin's 403 included), and
                // most closes carry no reason; say at least whether the socket ever opened.
                let reason = match (e.reason(), was_connected) {
                    _ if g.fatal.is_some() => g.fatal.clone().unwrap_or_default(),
                    (reason, _) if !reason.is_empty() => reason,
                    (_, true) => format!("websocket closed (code {})", e.code()),
                    (_, false) => format!(
                        "websocket failed to open (code {}): the server refused the upgrade or \
                         could not be reached",
                        e.code()
                    ),
                };
                if !config.auto_reconnect {
                    g.closing = true;
                    g.push_inbound(NetEvent::Disconnected { reason });
                    return;
                }
                if was_connected {
                    // Frames queued for the session that ended must not reach the next one.
                    g.outbound.clear();
                    g.push_inbound(NetEvent::Disconnected { reason });
                } else {
                    g.push_inbound(NetEvent::Error(reason));
                }
                drop(g);
                schedule_reconnect(
                    id,
                    Rc::clone(&config),
                    Arc::clone(&shared_close),
                    Rc::clone(&attempt),
                );
            });
        ws.set_onclose(Some(on_close.as_ref().unchecked_ref()));
        SOCKETS.with(|map| {
            map.borrow_mut().insert(
                id,
                OpenSocket {
                    ws,
                    _on_open: on_open,
                    _on_message: on_msg,
                    _on_error: on_error,
                    _on_close: on_close,
                },
            )
        });
    }

    /// Report the next attempt and dial again after its backoff.
    fn schedule_reconnect(
        id: u64,
        config: Rc<WsConfig>,
        shared: Arc<Mutex<SharedQueues>>,
        attempt: Rc<Cell<u32>>,
    ) {
        attempt.set(attempt.get().saturating_add(1));
        let delay_ms = compute_backoff_ms(
            attempt.get(),
            config.initial_backoff_ms,
            config.max_backoff_ms,
        );
        lock_or_recover(&shared).push_inbound(NetEvent::Reconnecting {
            attempt: attempt.get(),
            delay_ms,
        });
        let callback = Closure::<dyn FnMut()>::new(move || {
            // This callback is the pending reconnect being released; free it after it returns.
            if let Some(pending) = RECONNECTS.with(|map| map.borrow_mut().remove(&id)) {
                wasm_bindgen_futures::spawn_local(async move { drop(pending) });
            }
            dial(
                id,
                Rc::clone(&config),
                Arc::clone(&shared),
                Rc::clone(&attempt),
            );
        });
        // Backoffs are capped by the config; a delay past i32::MAX ms waits the longest a
        // browser timer can.
        let delay = JsValue::from(i32::try_from(delay_ms).unwrap_or(i32::MAX));
        let Some(timer) = global_call("setTimeout", &[callback.as_ref(), &delay]) else {
            return;
        };
        RECONNECTS.with(|map| {
            map.borrow_mut().insert(
                id,
                PendingReconnect {
                    timer,
                    _callback: callback,
                },
            )
        });
    }

    /// Hand queued frames to the open browser socket while it holds less than
    /// [`MAX_BROWSER_WS_BUFFERED_BYTES`] unsent. The rest wait in `outbound`, where a full queue
    /// pushes back on the caller and stale unreliable frames are dropped for newer ones.
    pub(super) fn flush(id: u64, queues: &mut SharedQueues) {
        SOCKETS.with(|map| {
            let map = map.borrow();
            let Some(OpenSocket { ws, .. }) = map.get(&id) else {
                return;
            };
            // `send` throws only while the socket is still connecting; the frame then stays
            // queued for the next flush.
            while let Some(frame) = queues.outbound.front() {
                if u64::from(ws.buffered_amount()) >= MAX_BROWSER_WS_BUFFERED_BYTES {
                    break;
                }
                if ws.send_with_u8_array(frame).is_err() {
                    break;
                }
                queues.outbound.pop_front();
            }
        });
    }

    /// Close client `id`'s socket and cancel a pending reconnect.
    pub(super) fn close(id: u64) {
        if let Some(socket) = SOCKETS.with(|map| map.borrow_mut().remove(&id)) {
            socket.detach();
            let _ = socket.ws.close();
        }
        if let Some(pending) = RECONNECTS.with(|map| map.borrow_mut().remove(&id)) {
            let _ = global_call("clearTimeout", &[&pending.timer]);
        }
    }
}

/// Unified binary message transport trait implemented identically by `LoopbackTransport`
/// (in-process authoritative server channel) and `WsClient` (WebSocket transport).
pub trait Transport: Send + Sync {
    /// Queues a raw binary payload for transmission, returning `Err(WsError::SendQueueFull)` on back-pressure.
    fn send(&self, payload: Vec<u8>) -> Result<(), WsError>;
    /// Drains all newly arrived `NetEvent`s since the previous poll.
    fn poll_events(&self) -> Vec<NetEvent>;
    /// Returns `true` while the transport link is active.
    fn is_connected(&self) -> bool;
}

impl Transport for WsClient {
    fn send(&self, payload: Vec<u8>) -> Result<(), WsError> {
        self.send_binary(payload)
    }

    fn poll_events(&self) -> Vec<NetEvent> {
        self.drain_events()
    }

    fn is_connected(&self) -> bool {
        WsClient::is_connected(self)
    }
}

struct LoopbackHalf {
    inbox: VecDeque<NetEvent>,
    max_queue: usize,
    connected: bool,
}

/// Zero-overhead in-process bidirectional binary transport matching `WsClient`'s exact `Transport` API.
///
/// Allows an authoritative server (`keepkin-server`) to run in-process for Slice 1, single-player,
/// or deterministic tests (`@codex`), and swap to `WsClient` without changing a single line of client/server logic.
#[derive(Clone)]
pub struct LoopbackTransport {
    mine: Arc<Mutex<LoopbackHalf>>,
    peer: Arc<Mutex<LoopbackHalf>>,
}

impl LoopbackTransport {
    /// Creates a connected `(client_end, server_end)` loopback transport pair with `max_queue` capacity per direction.
    pub fn pair(max_queue: usize) -> (Self, Self) {
        let cap = max_queue.max(1);
        let a = Arc::new(Mutex::new(LoopbackHalf {
            inbox: VecDeque::from([NetEvent::Connected {
                url: "loopback://client".into(),
            }]),
            max_queue: cap,
            connected: true,
        }));
        let b = Arc::new(Mutex::new(LoopbackHalf {
            inbox: VecDeque::from([NetEvent::Connected {
                url: "loopback://server".into(),
            }]),
            max_queue: cap,
            connected: true,
        }));

        (
            Self {
                mine: Arc::clone(&a),
                peer: Arc::clone(&b),
            },
            Self { mine: b, peer: a },
        )
    }

    /// Cleanly disconnects both ends of the loopback channel.
    pub fn close(&self, reason: impl Into<String>) {
        let reason = reason.into();
        {
            let mut m = lock_or_recover(&self.mine);
            m.connected = false;
        }
        let mut p = lock_or_recover(&self.peer);
        if p.connected {
            p.connected = false;
            p.inbox.push_back(NetEvent::Disconnected { reason });
        }
    }
}

impl Transport for LoopbackTransport {
    fn send(&self, payload: Vec<u8>) -> Result<(), WsError> {
        let mut peer = lock_or_recover(&self.peer);
        if !peer.connected {
            return Err(WsError::Disconnected);
        }
        let binary_count = peer
            .inbox
            .iter()
            .filter(|e| matches!(e, NetEvent::Binary(_)))
            .count();
        if binary_count >= peer.max_queue {
            return Err(WsError::SendQueueFull {
                capacity: peer.max_queue,
            });
        }
        peer.inbox.push_back(NetEvent::Binary(payload));
        Ok(())
    }

    fn poll_events(&self) -> Vec<NetEvent> {
        lock_or_recover(&self.mine).inbox.drain(..).collect()
    }

    fn is_connected(&self) -> bool {
        lock_or_recover(&self.mine).connected
    }
}

/// Plugin registering `WsClient` and pumping `NetEvent`s into `Events<NetEvent>` every `PreUpdate`.
#[derive(Debug, Default)]
pub struct NetPlugin;

impl Plugin for NetPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(WsClient::new());
        app.add_event::<NetEvent>();
        app.add_system(Stage::PreUpdate, |_world, res| {
            let drained = res
                .get::<WsClient>()
                .map(WsClient::drain_events)
                .unwrap_or_default();
            for ev in drained {
                res.send_event(ev);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_backed_up_send_queue_drops_its_oldest_unreliable_frame_for_a_newer_one() {
        let state = Lane::StateUnreliable.to_wire();
        let ctrl = Lane::ControlReliable.to_wire();
        let mut q = SharedQueues {
            shed_unreliable_lanes: true,
            ..SharedQueues::default()
        };
        q.queue_outbound(vec![ctrl, 0], 8).unwrap();
        for i in 1..=10 {
            q.queue_outbound(vec![state, i], 8).unwrap();
        }
        // Half of the 8-frame queue holds the four newest states; the reliable frame stays.
        let queued: Vec<Vec<u8>> = q.outbound.iter().cloned().collect();
        assert_eq!(
            queued,
            [
                vec![ctrl, 0],
                vec![state, 7],
                vec![state, 8],
                vec![state, 9],
                vec![state, 10]
            ]
        );
        assert_eq!((q.dropped_outbound, q.dropped_outbound_bytes), (6, 12));
        // Reliable frames are never dropped: a full queue refuses them.
        for i in 1..=3 {
            q.queue_outbound(vec![ctrl, i], 8).unwrap();
        }
        assert_eq!(
            q.queue_outbound(vec![ctrl, 4], 8),
            Err(WsError::SendQueueFull { capacity: 8 })
        );
        assert_eq!(q.outbound.len(), 8);

        // Without lane shedding every frame queues alike until the queue is full.
        let mut plain = SharedQueues::default();
        for i in 0..8 {
            plain.queue_outbound(vec![state, i], 8).unwrap();
        }
        assert!(plain.queue_outbound(vec![state, 8], 8).is_err());
        assert_eq!(plain.dropped_outbound, 0);
    }

    fn frame(lane: u8, len: usize) -> Vec<u8> {
        let mut frame = vec![0; len];
        frame[0] = lane;
        frame
    }

    /// Past the byte cap, a fallback client sheds unreliable-lane messages and keeps the
    /// connection; a reliable one it cannot keep dooms the connection instead of vanishing.
    #[test]
    fn a_full_inbound_queue_sheds_unreliable_lanes_and_never_drops_reliable_ones() {
        let mut q = SharedQueues {
            shed_unreliable_lanes: true,
            ..SharedQueues::default()
        };
        let big = MAX_RELIABLE_MESSAGE_BYTES + 1;
        for _ in 0..MAX_WS_INBOUND_BYTES / big {
            assert_eq!(q.push_binary(frame(1, big)), Admitted::Queued);
        }
        assert_eq!(q.push_binary(frame(2, big)), Admitted::Shed);
        assert_eq!(q.dropped_inbound, 1);
        assert!(q.fatal.is_none());
        assert_eq!(q.push_binary(frame(1, big)), Admitted::Fatal);
        assert!(
            q.fatal
                .as_deref()
                .unwrap()
                .contains("inbound queue overflow")
        );
        // Nothing more is queued for a doomed connection, and a new one starts clean.
        assert_eq!(q.push_binary(frame(2, 8)), Admitted::Shed);
        let queued = q.inbound.len();
        q.on_open();
        q.inbound.clear();
        q.inbound_bytes = 0;
        assert_eq!(q.push_binary(frame(1, big)), Admitted::Queued);
        assert_eq!(queued, MAX_WS_INBOUND_BYTES / big);
    }

    /// The message count is capped too, and a plain `WsClient`, whose messages need not carry a
    /// lane byte, never sheds: a full queue ends its connection.
    #[test]
    fn a_plain_client_never_sheds_and_the_message_count_is_capped() {
        let mut q = SharedQueues::default();
        for _ in 0..MAX_WS_INBOUND_EVENTS {
            assert_eq!(q.push_binary(frame(2, 4)), Admitted::Queued);
        }
        assert_eq!(q.push_binary(frame(2, 4)), Admitted::Fatal);
        assert_eq!(q.dropped_inbound, 0);
    }

    #[test]
    fn an_oversized_message_dooms_the_connection() {
        let mut q = SharedQueues::default();
        assert_eq!(
            q.push_binary(frame(1, MAX_WS_MESSAGE_BYTES + 1)),
            Admitted::Fatal
        );
        assert!(q.fatal.as_deref().unwrap().contains("exceeds"));
        assert!(q.inbound.is_empty());
    }

    #[test]
    fn exponential_backoff_clamps_to_ceiling() {
        assert_eq!(compute_backoff_ms(1, 250, 4000), 250);
        assert_eq!(compute_backoff_ms(2, 250, 4000), 500);
        assert_eq!(compute_backoff_ms(3, 250, 4000), 1000);
        assert_eq!(compute_backoff_ms(10, 250, 4000), 4000);
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn websocket_echo_roundtrip_and_backpressure() {
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                .unwrap();
            let mut ws = tungstenite::accept(stream).unwrap();
            // Read both frames before answering: on Windows, closing a socket with unread data
            // resets the connection, and the client can lose the echo already sent.
            let first = ws.read().unwrap();
            let _second = ws.read().unwrap();
            ws.send(first).unwrap();
            // Close only after the client does (or the read timeout passes).
            while ws.read().is_ok() {}
        });

        let mut client = WsClient::new();
        client.connect(WsConfig {
            url: format!("ws://{addr}"),
            max_send_queue: 2,
            auto_reconnect: false,
            ..WsConfig::default()
        });

        // Back-pressure test before drain:
        client.send_binary(vec![1, 2, 3, 4]).unwrap();
        client.send_binary(vec![5, 6]).unwrap();
        assert!(matches!(
            client.send_binary(vec![7]),
            Err(WsError::SendQueueFull { capacity: 2 })
        ));

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        let mut echoed = None;
        while std::time::Instant::now() < deadline {
            for ev in client.drain_events() {
                if let NetEvent::Binary(b) = ev {
                    echoed = Some(b);
                    break;
                }
            }
            if echoed.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        assert_eq!(echoed, Some(vec![1, 2, 3, 4]));
        client.disconnect();
        let _ = server.join();
    }

    #[test]
    fn a_frame_too_large_for_the_write_buffer_is_refused_before_it_is_queued() {
        let client = WsClient::new();
        let cap = ws_adapter::MAX_WS_SEND_PAYLOAD_BYTES;
        assert_eq!(
            client.send_binary(vec![0u8; cap + 1]),
            Err(WsError::PayloadTooLarge { size: cap + 1, cap })
        );
        // At the limit the frame passes the size check (and is refused only as unconnected).
        assert_eq!(
            client.send_binary(vec![0u8; cap]),
            Err(WsError::Disconnected)
        );
    }

    /// A worker whose socket cannot take more, because the server stopped reading, used to
    /// look at `closing` only when it could write again, so `disconnect` and drop left its
    /// thread and socket running for as long as the server stalled.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_client_backlogged_against_a_stalled_server_stops_when_disconnected() {
        use std::time::{Duration, Instant};
        let socket =
            socket2::Socket::new(socket2::Domain::IPV4, socket2::Type::STREAM, None).unwrap();
        // A small receive window, so the stalled server fills up quickly.
        let _ = socket.set_recv_buffer_size(4 * 1024);
        let any: std::net::SocketAddr = "127.0.0.1:0".parse().unwrap();
        socket.bind(&any.into()).unwrap();
        socket.listen(1).unwrap();
        let listener: std::net::TcpListener = socket.into();
        let addr = listener.local_addr().unwrap();
        // Completes the handshake, then never reads again.
        let server = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            tungstenite::accept(stream).unwrap()
        });

        let mut client = WsClient::new();
        client.connect(WsConfig {
            url: format!("ws://{addr}"),
            auto_reconnect: false,
            ..WsConfig::default()
        });
        let stalled = server.join().unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !client.is_connected() {
            assert!(Instant::now() < deadline, "never connected");
            std::thread::sleep(Duration::from_millis(2));
        }
        // Send until the queue has stayed full for half a second: the worker is then stuck on
        // a socket that takes nothing.
        let started = Instant::now();
        let mut full_since: Option<Instant> = None;
        loop {
            assert!(
                started.elapsed() < Duration::from_secs(20),
                "never backlogged"
            );
            match client.send_binary(vec![0u8; 60 * 1024]) {
                Ok(()) => full_since = None,
                Err(WsError::SendQueueFull { .. }) => {
                    if full_since.get_or_insert_with(Instant::now).elapsed()
                        > Duration::from_millis(500)
                    {
                        break;
                    }
                }
                Err(e) => panic!("{e}"),
            }
            std::thread::sleep(Duration::from_millis(1));
        }

        let shared = Arc::clone(&client.shared);
        client.disconnect();
        drop(client);
        let deadline = Instant::now() + Duration::from_secs(5);
        while Arc::strong_count(&shared) > 1 {
            assert!(
                Instant::now() < deadline,
                "the backlogged worker kept running after disconnect"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(stalled);
    }
}
