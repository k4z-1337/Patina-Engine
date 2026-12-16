//! Versioned public networking traits (`NET_API_VERSION = 1`).
//!
//! Built-in presets and transports use these exact public traits with zero private shortcuts, so
//! third-party transports (Steam Datagram Relay, custom QUIC/WebTransport, platform relays),
//! simulation modes, codecs, and authenticators plug in cleanly without forking Patina.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Version of the public `engine_net` trait & framing boundary.
pub const NET_API_VERSION: u16 = 1;

/// Default maximum serialized application ticket length (4 KiB, per networking plan §3.3).
pub const MAX_AUTH_TICKET_BYTES: usize = 4096;

/// Default maximum single datagram payload (conservative IPv6/QUIC safe MTU payload).
pub const MAX_DATAGRAM_BYTES: usize = 1200;

/// Default maximum single reliable message payload (64 KiB).
pub const MAX_RELIABLE_MESSAGE_BYTES: usize = 64 * 1024;

/// Stable server-assigned or local peer handle (fixed-width `u64`, never a pointer).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct PeerId(pub u64);

/// Game-assigned opaque player identifier returned by an [`Authenticator`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct PlayerId(pub u64);

/// Logical message lanes shared across QUIC, WebTransport, WebSocket fallback, and In-Process.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Lane {
    /// Ordered, reliable session control & handshake lane.
    ControlReliable,
    /// Ordered, reliable gameplay events / RPC requests (rate-limited).
    GameplayReliable,
    /// Unreliable, newest-wins replicated state snapshots. TCP/WS senders drop stale ones before
    /// send, and a WebSocket server that fills a peer's whole read batch keeps only its newest.
    StateUnreliable,
    /// Unreliable, redundant client input frames.
    InputUnreliable,
}

impl Lane {
    #[must_use]
    pub const fn is_reliable(self) -> bool {
        matches!(self, Self::ControlReliable | Self::GameplayReliable)
    }

    #[must_use]
    pub const fn to_wire(self) -> u8 {
        match self {
            Self::ControlReliable => 0,
            Self::GameplayReliable => 1,
            Self::StateUnreliable => 2,
            Self::InputUnreliable => 3,
        }
    }

    #[must_use]
    pub const fn from_wire(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::ControlReliable),
            1 => Some(Self::GameplayReliable),
            2 => Some(Self::StateUnreliable),
            3 => Some(Self::InputUnreliable),
            _ => None,
        }
    }
}

/// Security posture declared by every [`TransportAdapter`].
///
/// Unencrypted non-loopback transports surface loud warnings in Studio, server logs, and MCP
/// status, and require explicit `allow_unencrypted_transport` opt-in in release configs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TransportSecurity {
    /// Same-process in-memory channel (offline single-player or deterministic tests).
    InProcess,
    /// Primary encrypted and authenticated wire transport (e.g. native QUIC / browser WebTransport TLS 1.3).
    EncryptedAuthenticated {
        protocol: String,
        cipher_note: String,
    },
    /// Encrypted transport with explicit performance degradation (e.g. `wss://` TCP head-of-line blocking).
    DegradedEncrypted { protocol: String, reason: String },
    /// Plaintext / unauthenticated wire transport (loud warning; blocked by default in release).
    Unencrypted { reason: String },
}

impl TransportSecurity {
    #[must_use]
    pub const fn is_encrypted_or_in_process(&self) -> bool {
        matches!(
            self,
            Self::InProcess | Self::EncryptedAuthenticated { .. } | Self::DegradedEncrypted { .. }
        )
    }

    #[must_use]
    pub const fn is_degraded(&self) -> bool {
        matches!(self, Self::DegradedEncrypted { .. })
    }
}

/// Structured errors returned by networking adapters, codecs, and session machines.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum NetError {
    #[error("peer {peer:?} is disconnected")]
    Disconnected { peer: PeerId },
    #[error("outbound queue full on lane {lane:?} (capacity {capacity})")]
    QueueFull { lane: Lane, capacity: usize },
    #[error("payload of {size} bytes exceeds lane {lane:?} cap ({cap} bytes)")]
    PayloadTooLarge { lane: Lane, size: usize, cap: usize },
    #[error("rate limit exceeded for peer {peer:?}: {reason}")]
    RateLimited { peer: PeerId, reason: &'static str },
    #[error("unencrypted transport refused: {reason}")]
    UnencryptedRefused { reason: String },
    #[error("malformed packet: {reason}")]
    Malformed { reason: String },
    #[error("rejected ({code}): {detail}")]
    Rejected { code: &'static str, detail: String },
}

/// Inbound transport events produced by [`TransportAdapter::poll`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransportEvent {
    Connected {
        peer: PeerId,
        remote_label: String,
    },
    Message {
        peer: PeerId,
        lane: Lane,
        payload: Vec<u8>,
    },
    Disconnected {
        peer: PeerId,
        reason: String,
    },
}

/// Fixed-width transport counters for performance/budget verification and Studio/MCP diagnostics.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransportStats {
    pub packets_sent: u64,
    pub packets_received: u64,
    pub bytes_sent: u64,
    pub bytes_received: u64,
    pub packets_dropped_simulated: u64,
    pub packets_dropped_stale: u64,
    pub packets_dropped_rate_limit: u64,
    /// Received frames refused because their lane byte is unknown or they exceed the lane's
    /// size cap.
    #[serde(default)]
    pub packets_dropped_invalid: u64,
    pub packets_duplicated_simulated: u64,
    pub packets_reordered_simulated: u64,
    pub degraded: bool,
}

/// Coarse-boundary transport trait implemented identically by In-Process, simulated adverse
/// links, degraded WebSocket fallback, future native QUIC / browser WebTransport, and custom
/// third-party transports.
pub trait TransportAdapter: Send + Sync {
    /// Advances transport queues to deterministic millisecond clock `now_ms` and appends ready events.
    fn poll(&mut self, now_ms: u64, out: &mut Vec<TransportEvent>);
    /// Queues a borrowed payload slice on `lane` for `peer` under engine-enforced caps.
    fn send(&mut self, peer: PeerId, lane: Lane, payload: &[u8]) -> Result<(), NetError>;
    /// Cleanly disconnects `peer`.
    fn disconnect(&mut self, peer: PeerId, reason: &str);
    /// Declares this transport's encryption and authentication posture.
    fn security(&self) -> TransportSecurity;
    /// The posture of one peer's connection. Session checks use this, so an adapter whose peers
    /// can arrive over different paths (see [`crate::MultiTransportAdapter`]) must override it.
    /// Defaults to [`Self::security`].
    fn peer_security(&self, _peer: PeerId) -> TransportSecurity {
        self.security()
    }
    /// Returns cumulative fixed-width transport telemetry counters.
    fn stats(&self) -> TransportStats;
}

/// A boxed adapter is an adapter, so a host can combine boxed transports (for example in a
/// [`crate::MultiTransportAdapter`]).
impl<T: TransportAdapter + ?Sized> TransportAdapter for Box<T> {
    fn poll(&mut self, now_ms: u64, out: &mut Vec<TransportEvent>) {
        (**self).poll(now_ms, out);
    }
    fn send(&mut self, peer: PeerId, lane: Lane, payload: &[u8]) -> Result<(), NetError> {
        (**self).send(peer, lane, payload)
    }
    fn disconnect(&mut self, peer: PeerId, reason: &str) {
        (**self).disconnect(peer, reason);
    }
    fn security(&self) -> TransportSecurity {
        (**self).security()
    }
    fn peer_security(&self, peer: PeerId) -> TransportSecurity {
        (**self).peer_security(peer)
    }
    fn stats(&self) -> TransportStats {
        (**self).stats()
    }
}

/// Engine-enforced caps passed into every [`NetCodec`] so custom codecs cannot widen bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodecLimits {
    pub max_packet_bytes: usize,
    pub max_items_per_packet: u32,
}

impl Default for CodecLimits {
    fn default() -> Self {
        Self {
            max_packet_bytes: MAX_DATAGRAM_BYTES,
            max_items_per_packet: 256,
        }
    }
}

/// Public bounded codec trait for custom or generated gameplay message encoding.
pub trait NetCodec<T>: Send + Sync {
    /// Deterministic 64-bit schema fingerprint checked in the authenticated handshake.
    fn schema_hash(&self) -> u64;
    /// Encodes `value` into `out` without exceeding `limits.max_packet_bytes`.
    fn encode(&self, value: &T, limits: CodecLimits, out: &mut Vec<u8>) -> Result<(), NetError>;
    /// Decodes `bytes` strictly within `limits` without panicking on untrusted input.
    fn decode(&self, bytes: &[u8], limits: CodecLimits) -> Result<T, NetError>;
}

/// Facts supplied to a game-owned [`Authenticator`] during handshake verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConnectionFacts {
    pub peer: PeerId,
    pub remote_label: String,
    pub protocol_version: u16,
    pub schema_hash: u64,
    pub content_hash: u64,
    pub security: TransportSecurity,
}

/// Structured refusal returned by a game-owned [`Authenticator`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthRefusal {
    pub code: &'static str,
    pub message: String,
}

/// Game-owned identity and admission hook. Patina carries bounded opaque tickets and never
/// parses account credentials or operates an engine account system.
pub trait Authenticator: Send + Sync {
    fn verify(&mut self, ticket: &[u8], facts: &ConnectionFacts) -> Result<PlayerId, AuthRefusal>;
}

/// Simple built-in authenticator for offline single-player and local LAN development.
#[derive(Default)]
pub struct AllowAllLocalAuth {
    next_player: u64,
}

impl Authenticator for AllowAllLocalAuth {
    fn verify(
        &mut self,
        _ticket: &[u8],
        _facts: &ConnectionFacts,
    ) -> Result<PlayerId, AuthRefusal> {
        self.next_player = self.next_player.saturating_add(1);
        Ok(PlayerId(self.next_player))
    }
}

/// Authority model for a [`SimulationMode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthorityModel {
    /// Server (or local in-process server) owns simulation truth; clients send inputs only.
    ServerAuthoritative,
    /// Deterministic peers simulate all state from exchanged inputs/commands (checksum verified).
    DeterministicPeer,
}

/// Coarse-boundary simulation mode strategy trait (authoritative co-op/FPS/MMO/turn-based,
/// rollback, lockstep, or game-provided custom modes).
pub trait SimulationMode: Send + Sync {
    fn name(&self) -> &'static str;
    fn authority(&self) -> AuthorityModel;
    fn tick_rate_hz(&self) -> u16;
    fn snapshot_rate_hz(&self) -> u16;
    /// Validates and records a client input tick payload on the authority.
    fn accept_input(&mut self, player: PlayerId, tick: u64, payload: &[u8])
    -> Result<(), NetError>;
    /// Advances one fixed simulation step and emits `(target_peer, lane, payload)` batches.
    fn step_tick(&mut self, tick: u64, out: &mut Vec<(PeerId, Lane, Vec<u8>)>);
}
