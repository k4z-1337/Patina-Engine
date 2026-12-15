//! Exact-match versioned session handshake, single-use resume tokens, and clock synchronization.
//!
//! All control and gameplay packets are bitpacked through [`BitWriter`] / [`BitReader`] with strict
//! caps, replay-window deduplication, and zero reliance on plaintext trust.
#![forbid(unsafe_code)]

use crate::bitstream::{BitReader, BitWriter};
use crate::limits::{PeerRateLimiter, PeerRatePolicy, ReplayWindow};
use crate::replication::ReplicatedId;
use crate::traits::{
    Authenticator, ConnectionFacts, Lane, MAX_AUTH_TICKET_BYTES, MAX_DATAGRAM_BYTES,
    MAX_RELIABLE_MESSAGE_BYTES, NET_API_VERSION, NetError, PeerId, PlayerId, TransportSecurity,
};
use engine_core::digest::sha256_bytes;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Result of processing one inbound server packet: outbound replies + optional accepted input.
pub type ServerInboundOutcome = (
    Vec<(Lane, SessionMessage)>,
    Option<(PlayerId, u64, Vec<u8>)>,
);

/// Result of processing one inbound client packet: optional reply + optional accepted state delta.
pub type ClientInboundOutcome = (Option<(Lane, SessionMessage)>, Option<(u64, Vec<u8>)>);

/// Maximum UTF-8 reason text carried in a handshake reject packet.
pub const MAX_REJECT_REASON_BYTES: u16 = 128;

/// Handshake and session lifecycle state machine (per networking plan §3.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionState {
    Closed,
    TransportConnecting,
    HelloSent,
    Authenticating,
    Synchronizing,
    Active,
    Closing,
    Failed,
}

/// Wire message tags inside the Patina session protocol.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionMessage {
    ClientHello {
        protocol_version: u16,
        min_version: u16,
        schema_hash: u64,
        content_hash: u64,
        mode_id: u8,
        max_datagram_bytes: u16,
        client_nonce: [u8; 16],
    },
    ServerHello {
        chosen_version: u16,
        schema_hash: u64,
        content_hash: u64,
        tick_rate_hz: u16,
        snapshot_rate_hz: u16,
        server_tick: u64,
        server_nonce: [u8; 16],
        require_auth: bool,
    },
    Reject {
        code: RejectCode,
        detail: String,
    },
    AuthTicket {
        is_resume: bool,
        /// Opaque game ticket (when `!is_resume`) or single-use 16-byte resume secret (when `is_resume`).
        payload: Vec<u8>,
    },
    Welcome {
        session_id: u64,
        player_id: PlayerId,
        server_tick: u64,
        replication_epoch: u32,
        /// Fresh single-use 128-bit resume secret (stored only as a SHA-256 hash on the server).
        resume_secret: [u8; 16],
        /// The replicated entity this player controls, if the game gives it one.
        controlled_entity: Option<ReplicatedId>,
    },
    ClockPing {
        seq: u32,
        client_time_ms: u64,
    },
    ClockPong {
        seq: u32,
        client_time_ms: u64,
        server_tick: u64,
        server_time_ms: u64,
    },
    InputFrame {
        seq: u32,
        tick: u64,
        payload: Vec<u8>,
    },
    StateDelta {
        seq: u32,
        epoch: u32,
        tick: u64,
        payload: Vec<u8>,
    },
}

/// Stable machine-readable rejection reason codes for agents, Studio, and players.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RejectCode {
    UpdateRequired,
    SchemaMismatch,
    ContentMismatch,
    UnsupportedMode,
    ServerFull,
    AuthRefused,
    ResumeInvalid,
    UnencryptedRefused,
}

impl RejectCode {
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::UpdateRequired => 0,
            Self::SchemaMismatch => 1,
            Self::ContentMismatch => 2,
            Self::UnsupportedMode => 3,
            Self::ServerFull => 4,
            Self::AuthRefused => 5,
            Self::ResumeInvalid => 6,
            Self::UnencryptedRefused => 7,
        }
    }

    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::UpdateRequired),
            1 => Some(Self::SchemaMismatch),
            2 => Some(Self::ContentMismatch),
            3 => Some(Self::UnsupportedMode),
            4 => Some(Self::ServerFull),
            5 => Some(Self::AuthRefused),
            6 => Some(Self::ResumeInvalid),
            7 => Some(Self::UnencryptedRefused),
            _ => None,
        }
    }

    /// The code [`as_str`](Self::as_str) names, if any.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        (0..=7)
            .filter_map(Self::from_u8)
            .find(|code| code.as_str() == name)
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UpdateRequired => "update_required",
            Self::SchemaMismatch => "schema_mismatch",
            Self::ContentMismatch => "content_mismatch",
            Self::UnsupportedMode => "unsupported_mode",
            Self::ServerFull => "server_full",
            Self::AuthRefused => "auth_refused",
            Self::ResumeInvalid => "resume_invalid",
            Self::UnencryptedRefused => "unencrypted_refused",
        }
    }
}

impl SessionMessage {
    /// Encodes a session message into compact bitpacked bytes under strict size bounds.
    pub fn encode(&self) -> Result<Vec<u8>, NetError> {
        let mut w = BitWriter::with_max_bytes(MAX_RELIABLE_MESSAGE_BYTES);
        match self {
            Self::ClientHello {
                protocol_version,
                min_version,
                schema_hash,
                content_hash,
                mode_id,
                max_datagram_bytes,
                client_nonce,
            } => {
                w.write_ranged_u32(0, 0, 8)?;
                w.write_u16(*protocol_version)?;
                w.write_u16(*min_version)?;
                w.write_u64(*schema_hash)?;
                w.write_u64(*content_hash)?;
                w.write_u8(*mode_id)?;
                w.write_u16(*max_datagram_bytes)?;
                for &b in client_nonce {
                    w.write_u8(b)?;
                }
            }
            Self::ServerHello {
                chosen_version,
                schema_hash,
                content_hash,
                tick_rate_hz,
                snapshot_rate_hz,
                server_tick,
                server_nonce,
                require_auth,
            } => {
                w.write_ranged_u32(1, 0, 8)?;
                w.write_u16(*chosen_version)?;
                w.write_u64(*schema_hash)?;
                w.write_u64(*content_hash)?;
                w.write_u16(*tick_rate_hz)?;
                w.write_u16(*snapshot_rate_hz)?;
                w.write_u64(*server_tick)?;
                for &b in server_nonce {
                    w.write_u8(b)?;
                }
                w.write_bool(*require_auth)?;
            }
            Self::Reject { code, detail } => {
                w.write_ranged_u32(2, 0, 8)?;
                w.write_ranged_u32(u32::from(code.to_u8()), 0, 7)?;
                let trimmed = detail.as_bytes();
                let take = trimmed.len().min(usize::from(MAX_REJECT_REASON_BYTES));
                w.write_bytes_capped(&trimmed[..take], MAX_REJECT_REASON_BYTES)?;
            }
            Self::AuthTicket { is_resume, payload } => {
                w.write_ranged_u32(3, 0, 8)?;
                w.write_bool(*is_resume)?;
                let cap = u16::try_from(MAX_AUTH_TICKET_BYTES).unwrap_or(4096);
                w.write_bytes_capped(payload, cap)?;
            }
            Self::Welcome {
                session_id,
                player_id,
                server_tick,
                replication_epoch,
                resume_secret,
                controlled_entity,
            } => {
                w.write_ranged_u32(4, 0, 8)?;
                w.write_u64(*session_id)?;
                w.write_u64(player_id.0)?;
                w.write_u64(*server_tick)?;
                w.write_u32(*replication_epoch)?;
                for &b in resume_secret {
                    w.write_u8(b)?;
                }
                w.write_bool(controlled_entity.is_some())?;
                if let Some(entity) = controlled_entity {
                    w.write_u32(entity.0)?;
                }
            }
            Self::ClockPing {
                seq,
                client_time_ms,
            } => {
                w.write_ranged_u32(5, 0, 8)?;
                w.write_u32(*seq)?;
                w.write_u64(*client_time_ms)?;
            }
            Self::ClockPong {
                seq,
                client_time_ms,
                server_tick,
                server_time_ms,
            } => {
                w.write_ranged_u32(6, 0, 8)?;
                w.write_u32(*seq)?;
                w.write_u64(*client_time_ms)?;
                w.write_u64(*server_tick)?;
                w.write_u64(*server_time_ms)?;
            }
            Self::InputFrame { seq, tick, payload } => {
                w.write_ranged_u32(7, 0, 8)?;
                w.write_u32(*seq)?;
                w.write_u64(*tick)?;
                let cap = u16::try_from(MAX_DATAGRAM_BYTES).unwrap_or(1200);
                w.write_bytes_capped(payload, cap)?;
            }
            Self::StateDelta {
                seq,
                epoch,
                tick,
                payload,
            } => {
                w.write_ranged_u32(8, 0, 8)?;
                w.write_u32(*seq)?;
                w.write_u32(*epoch)?;
                w.write_u64(*tick)?;
                let cap = u16::try_from(MAX_DATAGRAM_BYTES).unwrap_or(1200);
                w.write_bytes_capped(payload, cap)?;
            }
        }
        Ok(w.finish())
    }

    /// Decodes untrusted bytes without panicking or allocating beyond declared caps.
    pub fn decode(bytes: &[u8]) -> Result<Self, NetError> {
        if bytes.len() > MAX_RELIABLE_MESSAGE_BYTES {
            return Err(NetError::Malformed {
                reason: "session message exceeds 64 KiB cap".into(),
            });
        }
        let mut r = BitReader::new(bytes);
        let tag = r.read_ranged_u32(0, 8)?;
        let msg = match tag {
            0 => {
                let protocol_version = r.read_u16()?;
                let min_version = r.read_u16()?;
                let schema_hash = r.read_u64()?;
                let content_hash = r.read_u64()?;
                let mode_id = r.read_u8()?;
                let max_datagram_bytes = r.read_u16()?;
                let mut client_nonce = [0u8; 16];
                for b in &mut client_nonce {
                    *b = r.read_u8()?;
                }
                Self::ClientHello {
                    protocol_version,
                    min_version,
                    schema_hash,
                    content_hash,
                    mode_id,
                    max_datagram_bytes,
                    client_nonce,
                }
            }
            1 => {
                let chosen_version = r.read_u16()?;
                let schema_hash = r.read_u64()?;
                let content_hash = r.read_u64()?;
                let tick_rate_hz = r.read_u16()?;
                let snapshot_rate_hz = r.read_u16()?;
                let server_tick = r.read_u64()?;
                let mut server_nonce = [0u8; 16];
                for b in &mut server_nonce {
                    *b = r.read_u8()?;
                }
                let require_auth = r.read_bool()?;
                Self::ServerHello {
                    chosen_version,
                    schema_hash,
                    content_hash,
                    tick_rate_hz,
                    snapshot_rate_hz,
                    server_tick,
                    server_nonce,
                    require_auth,
                }
            }
            2 => {
                let code_u8 = r.read_ranged_u32(0, 7)? as u8;
                let code = RejectCode::from_u8(code_u8).ok_or_else(|| NetError::Malformed {
                    reason: "invalid reject code".into(),
                })?;
                let raw = r.read_bytes_capped(MAX_REJECT_REASON_BYTES)?;
                let detail = String::from_utf8(raw).map_err(|_| NetError::Malformed {
                    reason: "reject reason must be valid UTF-8".into(),
                })?;
                Self::Reject { code, detail }
            }
            3 => {
                let is_resume = r.read_bool()?;
                let cap = u16::try_from(MAX_AUTH_TICKET_BYTES).unwrap_or(4096);
                let payload = r.read_bytes_capped(cap)?;
                Self::AuthTicket { is_resume, payload }
            }
            4 => {
                let session_id = r.read_u64()?;
                let player_id = PlayerId(r.read_u64()?);
                let server_tick = r.read_u64()?;
                let replication_epoch = r.read_u32()?;
                let mut resume_secret = [0u8; 16];
                for b in &mut resume_secret {
                    *b = r.read_u8()?;
                }
                let controlled_entity = if r.read_bool()? {
                    Some(ReplicatedId(r.read_u32()?))
                } else {
                    None
                };
                Self::Welcome {
                    session_id,
                    player_id,
                    server_tick,
                    replication_epoch,
                    resume_secret,
                    controlled_entity,
                }
            }
            5 => Self::ClockPing {
                seq: r.read_u32()?,
                client_time_ms: r.read_u64()?,
            },
            6 => Self::ClockPong {
                seq: r.read_u32()?,
                client_time_ms: r.read_u64()?,
                server_tick: r.read_u64()?,
                server_time_ms: r.read_u64()?,
            },
            7 => {
                let seq = r.read_u32()?;
                let tick = r.read_u64()?;
                let cap = u16::try_from(MAX_DATAGRAM_BYTES).unwrap_or(1200);
                let payload = r.read_bytes_capped(cap)?;
                Self::InputFrame { seq, tick, payload }
            }
            8 => {
                let seq = r.read_u32()?;
                let epoch = r.read_u32()?;
                let tick = r.read_u64()?;
                let cap = u16::try_from(MAX_DATAGRAM_BYTES).unwrap_or(1200);
                let payload = r.read_bytes_capped(cap)?;
                Self::StateDelta {
                    seq,
                    epoch,
                    tick,
                    payload,
                }
            }
            _ => {
                return Err(NetError::Malformed {
                    reason: format!("unknown session message tag {tag}"),
                });
            }
        };
        r.finish_exact()?;
        Ok(msg)
    }
}

/// Deterministic median-filtered RTT & server clock offset estimator.
#[derive(Clone, Debug, Default)]
pub struct ClockSync {
    rtt_samples_ms: Vec<u64>,
    offset_samples_ms: Vec<i64>,
}

impl ClockSync {
    const WINDOW: usize = 7;

    pub fn record_pong(&mut self, client_send_ms: u64, client_recv_ms: u64, server_time_ms: u64) {
        let rtt = client_recv_ms.saturating_sub(client_send_ms);
        let half = rtt / 2;
        let est_server_now = server_time_ms.saturating_add(half);
        let offset = est_server_now as i64 - client_recv_ms as i64;
        if self.rtt_samples_ms.len() >= Self::WINDOW {
            self.rtt_samples_ms.remove(0);
            self.offset_samples_ms.remove(0);
        }
        self.rtt_samples_ms.push(rtt);
        self.offset_samples_ms.push(offset);
    }

    #[must_use]
    pub fn median_rtt_ms(&self) -> Option<u64> {
        if self.rtt_samples_ms.is_empty() {
            return None;
        }
        let mut sorted = self.rtt_samples_ms.clone();
        sorted.sort_unstable();
        Some(sorted[sorted.len() / 2])
    }

    #[must_use]
    pub fn median_offset_ms(&self) -> Option<i64> {
        if self.offset_samples_ms.is_empty() {
            return None;
        }
        let mut sorted = self.offset_samples_ms.clone();
        sorted.sort_unstable();
        Some(sorted[sorted.len() / 2])
    }
}

/// Server policy configuring exact-match handshake checks, limits, and resume expiry.
#[derive(Clone, Debug)]
pub struct ServerPolicy {
    pub protocol_version: u16,
    pub min_protocol_version: u16,
    pub schema_hash: u64,
    pub content_hash: u64,
    pub mode_id: u8,
    pub tick_rate_hz: u16,
    pub snapshot_rate_hz: u16,
    pub max_players: u32,
    pub allow_unencrypted: bool,
    /// Time to resume after the server observes a disconnect. Zero disables resume.
    pub resume_ttl_ms: u64,
    pub rate_policy: PeerRatePolicy,
    /// How long a connected peer may take to finish the handshake before
    /// [`ServerSessionManager::expire_stalled_handshakes`] returns it. Without a limit, idle
    /// connections could hold every transport slot and lock players out.
    pub handshake_timeout_ms: u64,
}

/// [`ServerPolicy::handshake_timeout_ms`] by default.
pub const DEFAULT_HANDSHAKE_TIMEOUT_MS: u64 = 5_000;

impl Default for ServerPolicy {
    fn default() -> Self {
        Self {
            protocol_version: NET_API_VERSION,
            min_protocol_version: NET_API_VERSION,
            schema_hash: 0x5041_5449_4E41_0001,
            content_hash: 1,
            mode_id: 1,
            tick_rate_hz: 60,
            snapshot_rate_hz: 20,
            max_players: 8,
            allow_unencrypted: false,
            resume_ttl_ms: 120_000,
            rate_policy: PeerRatePolicy::default(),
            handshake_timeout_ms: DEFAULT_HANDSHAKE_TIMEOUT_MS,
        }
    }
}

/// Bound disconnected sessions independently of the active player limit.
const MAX_PENDING_RESUMES: usize = 4096;

#[derive(Clone, Debug)]
struct ResumeRecord {
    session_id: u64,
    player_id: PlayerId,
    replication_epoch: u32,
    expires_ms: u64,
}

#[derive(Clone, Debug)]
struct ServerPeerSlot {
    state: SessionState,
    remote_label: String,
    player_id: Option<PlayerId>,
    session_id: Option<u64>,
    replication_epoch: u32,
    resume_hash: Option<[u8; 32]>,
    last_message_ms: u64,
    input_replay: ReplayWindow,
    /// When the peer connected; `None` until the first handshake sweep sees it, for peers
    /// added without a time ([`ServerSessionManager::on_connected`]).
    connected_at_ms: Option<u64>,
}

/// Why the game refused to place an authenticated player; sent to the client as a `Reject`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssignRefusal {
    pub code: RejectCode,
    pub detail: String,
}

/// Deterministic sans-I/O server session manager enforcing exact handshake, auth hooks, single-use
/// rotated resume tokens, replay windows, and rate limits.
pub struct ServerSessionManager {
    policy: ServerPolicy,
    peers: BTreeMap<PeerId, ServerPeerSlot>,
    resume_hashes: BTreeMap<[u8; 32], ResumeRecord>,
    limiter: PeerRateLimiter,
    next_session_id: u64,
    nonce_counter: u64,
    /// Mixed into every nonce and resume secret, so they cannot be predicted from the counter,
    /// session ids and clock that clients see. See [`Self::with_secret_key`].
    secret_key: [u8; 32],
    pub server_tick: u64,
    pub dropped_pre_active: u64,
    pub dropped_replays: u64,
    pub dropped_rate_limited: u64,
    pub dropped_malformed: u64,
    /// Disconnects denied a resume record because all pending slots were live.
    pub resume_capacity_drops: u64,
    /// Peers returned by [`Self::expire_stalled_handshakes`].
    pub handshake_timeouts: u64,
}

impl ServerSessionManager {
    fn set_state(&mut self, peer: PeerId, state: SessionState) {
        if let Some(entry) = self.peers.get_mut(&peer) {
            entry.state = state;
        }
    }

    /// A manager whose secrets are keyed by `secret_key`. A server reachable over a real
    /// network must pass 32 random bytes: with [`Self::new`]'s fixed all-zero key, resume
    /// secrets follow from values clients can observe, and a client could take over another
    /// player's session. `DedicatedServerHost` does this for you.
    #[must_use]
    pub fn with_secret_key(policy: ServerPolicy, secret_key: [u8; 32]) -> Self {
        let mut manager = Self::new(policy);
        manager.secret_key = secret_key;
        manager
    }

    #[cfg(all(test, not(target_family = "wasm")))]
    pub(crate) fn secret_key(&self) -> [u8; 32] {
        self.secret_key
    }

    /// A manager with a fixed all-zero secret key: deterministic, for simulations and tests.
    /// Use [`Self::with_secret_key`] for a reachable server.
    #[must_use]
    pub fn new(policy: ServerPolicy) -> Self {
        let cap = usize::try_from(policy.max_players)
            .unwrap_or(64)
            .saturating_mul(4)
            .max(16);
        let limiter = PeerRateLimiter::new(policy.rate_policy, cap);
        Self {
            policy,
            peers: BTreeMap::new(),
            resume_hashes: BTreeMap::new(),
            limiter,
            next_session_id: 1,
            nonce_counter: 1,
            secret_key: [0; 32],
            server_tick: 0,
            dropped_pre_active: 0,
            dropped_replays: 0,
            dropped_rate_limited: 0,
            dropped_malformed: 0,
            resume_capacity_drops: 0,
            handshake_timeouts: 0,
        }
    }

    #[must_use]
    pub fn peer_state(&self, peer: PeerId) -> SessionState {
        self.peers
            .get(&peer)
            .map_or(SessionState::Closed, |p| p.state)
    }

    #[must_use]
    pub fn active_players(&self) -> usize {
        self.peers
            .values()
            .filter(|p| p.state == SessionState::Active)
            .count()
    }

    pub fn on_connected(&mut self, peer: PeerId, remote_label: String) {
        self.insert_peer(peer, remote_label, None);
    }

    /// Like [`Self::on_connected`], noting that the peer connected at `now_ms`, from which its
    /// handshake deadline runs.
    pub fn on_connected_at(&mut self, peer: PeerId, remote_label: String, now_ms: u64) {
        self.insert_peer(peer, remote_label, Some(now_ms));
    }

    /// Remove and return the peers that have not finished the handshake within
    /// `policy.handshake_timeout_ms` of connecting. The caller disconnects them. A peer added
    /// without a time starts its deadline at the first call that sees it.
    pub fn expire_stalled_handshakes(&mut self, now_ms: u64) -> Vec<PeerId> {
        let timeout = self.policy.handshake_timeout_ms;
        let mut expired = Vec::new();
        for (peer, slot) in &mut self.peers {
            if slot.state == SessionState::Active {
                continue;
            }
            let since = *slot.connected_at_ms.get_or_insert(now_ms);
            if now_ms.saturating_sub(since) >= timeout {
                expired.push(*peer);
            }
        }
        for peer in &expired {
            self.on_disconnected(*peer);
        }
        self.handshake_timeouts = self
            .handshake_timeouts
            .saturating_add(u64::try_from(expired.len()).unwrap_or(u64::MAX));
        expired
    }

    fn insert_peer(&mut self, peer: PeerId, remote_label: String, connected_at_ms: Option<u64>) {
        self.peers.insert(
            peer,
            ServerPeerSlot {
                state: SessionState::TransportConnecting,
                remote_label,
                player_id: None,
                session_id: None,
                replication_epoch: 0,
                resume_hash: None,
                last_message_ms: 0,
                input_replay: ReplayWindow::new(),
                connected_at_ms,
            },
        );
    }

    /// The player an `Active` peer authenticated as.
    #[must_use]
    pub fn peer_player(&self, peer: PeerId) -> Option<PlayerId> {
        self.peers.get(&peer).and_then(|p| p.player_id)
    }

    /// The replication epoch an `Active` peer was welcomed with; snapshots must carry it.
    #[must_use]
    pub fn peer_epoch(&self, peer: PeerId) -> Option<u32> {
        self.peers
            .get(&peer)
            .filter(|p| p.state == SessionState::Active)
            .map(|p| p.replication_epoch)
    }

    /// Without a disconnect timestamp, count the window from the peer's last message.
    /// Prefer [`Self::on_disconnected_at`] when the transport supplies a clock.
    pub fn on_disconnected(&mut self, peer: PeerId) {
        let now_ms = self.peers.get(&peer).map_or(0, |slot| slot.last_message_ms);
        self.on_disconnected_at(peer, now_ms);
    }

    /// Only a disconnected player can resume. Keep the digest on the active peer
    /// until now so a long match cannot consume the player's reconnect window.
    pub fn on_disconnected_at(&mut self, peer: PeerId, now_ms: u64) {
        self.limiter.remove_peer(peer);
        let Some(slot) = self.peers.remove(&peer) else {
            return;
        };
        let (Some(digest), Some(session_id), Some(player_id)) =
            (slot.resume_hash, slot.session_id, slot.player_id)
        else {
            return;
        };
        if self.resume_hashes.len() >= MAX_PENDING_RESUMES {
            self.resume_hashes.retain(|_, rec| rec.expires_ms > now_ms);
        }
        if self.policy.resume_ttl_ms == 0 {
            return;
        }
        if self.resume_hashes.len() >= MAX_PENDING_RESUMES {
            self.resume_capacity_drops = self.resume_capacity_drops.saturating_add(1);
            return;
        }
        self.resume_hashes.insert(
            digest,
            ResumeRecord {
                session_id,
                player_id,
                replication_epoch: slot.replication_epoch,
                expires_ms: now_ms.saturating_add(self.policy.resume_ttl_ms),
            },
        );
    }

    /// A server refusal must not grant a reconnect window.
    pub(crate) fn forget_peer(&mut self, peer: PeerId) {
        self.peers.remove(&peer);
        self.limiter.remove_peer(peer);
    }

    fn next_secret(&mut self, seed_a: u64, seed_b: u64) -> [u8; 16] {
        self.nonce_counter = self.nonce_counter.wrapping_add(1);
        let mut message = [0u8; 24];
        message[0..8].copy_from_slice(&self.nonce_counter.to_le_bytes());
        message[8..16].copy_from_slice(&seed_a.to_le_bytes());
        message[16..24].copy_from_slice(&seed_b.to_le_bytes());
        let mac = engine_core::digest::hmac_sha256(&self.secret_key, &message);
        let mut out = [0u8; 16];
        out.copy_from_slice(&mac[..16]);
        out
    }

    /// Processes one inbound transport message for `peer`, emitting replies or accepted inputs.
    /// Welcomed players control no entity; see [`Self::on_message_assigning`].
    ///
    /// # Errors
    /// Never in practice: malformed, replayed and rate-limited packets are counted and dropped.
    pub fn on_message(
        &mut self,
        peer: PeerId,
        lane: Lane,
        bytes: &[u8],
        now_ms: u64,
        security: &TransportSecurity,
        auth: &mut dyn Authenticator,
    ) -> Result<ServerInboundOutcome, NetError> {
        self.on_message_assigning(peer, lane, bytes, now_ms, security, auth, &mut |_, _| {
            Ok(None)
        })
    }

    /// Like [`Self::on_message`], but once a player authenticates, `assign` places them in the
    /// game and returns the entity they control, which `Welcome` carries. If `assign` refuses,
    /// the peer gets a `Reject` with its code, no resume secret is issued, and a resume secret
    /// that was presented stays valid.
    ///
    /// # Errors
    /// Never in practice: malformed, replayed and rate-limited packets are counted and dropped.
    #[allow(
        clippy::too_many_arguments,
        reason = "on_message's arguments plus the game's placement callback"
    )]
    pub fn on_message_assigning(
        &mut self,
        peer: PeerId,
        lane: Lane,
        bytes: &[u8],
        now_ms: u64,
        security: &TransportSecurity,
        auth: &mut dyn Authenticator,
        assign: &mut dyn FnMut(PeerId, PlayerId) -> Result<Option<ReplicatedId>, AssignRefusal>,
    ) -> Result<ServerInboundOutcome, NetError> {
        if self
            .limiter
            .check_inbound(peer, lane, bytes.len(), now_ms)
            .is_err()
        {
            self.dropped_rate_limited += 1;
            return Ok((Vec::new(), None));
        }

        let msg = match SessionMessage::decode(bytes) {
            Ok(m) => m,
            Err(_) => {
                self.dropped_malformed += 1;
                return Ok((Vec::new(), None));
            }
        };

        let Some(slot) = self.peers.get_mut(&peer) else {
            return Ok((Vec::new(), None));
        };

        slot.last_message_ms = now_ms;
        let mut replies = Vec::new();
        let mut accepted_input = None;

        match msg {
            SessionMessage::ClientHello {
                protocol_version,
                min_version,
                schema_hash,
                content_hash,
                mode_id,
                ..
            } => {
                if lane != Lane::ControlReliable || slot.state != SessionState::TransportConnecting
                {
                    self.dropped_malformed += 1;
                    return Ok((Vec::new(), None));
                }
                if !security.is_encrypted_or_in_process() && !self.policy.allow_unencrypted {
                    self.set_state(peer, SessionState::Failed);
                    replies.push((
                        Lane::ControlReliable,
                        SessionMessage::Reject {
                            code: RejectCode::UnencryptedRefused,
                            detail: "Encrypted transport required".into(),
                        },
                    ));
                    return Ok((replies, None));
                }
                if protocol_version < self.policy.min_protocol_version
                    || self.policy.protocol_version < min_version
                {
                    self.set_state(peer, SessionState::Failed);
                    replies.push((
                        Lane::ControlReliable,
                        SessionMessage::Reject {
                            code: RejectCode::UpdateRequired,
                            detail: format!(
                                "Protocol version mismatch (server {}, client {}..={})",
                                self.policy.protocol_version, min_version, protocol_version
                            ),
                        },
                    ));
                    return Ok((replies, None));
                }
                if schema_hash != self.policy.schema_hash {
                    self.set_state(peer, SessionState::Failed);
                    replies.push((
                        Lane::ControlReliable,
                        SessionMessage::Reject {
                            code: RejectCode::SchemaMismatch,
                            detail: "Replicated schema hash mismatch".into(),
                        },
                    ));
                    return Ok((replies, None));
                }
                if content_hash != self.policy.content_hash {
                    self.set_state(peer, SessionState::Failed);
                    replies.push((
                        Lane::ControlReliable,
                        SessionMessage::Reject {
                            code: RejectCode::ContentMismatch,
                            detail: "Content hash mismatch".into(),
                        },
                    ));
                    return Ok((replies, None));
                }
                if mode_id != self.policy.mode_id {
                    self.set_state(peer, SessionState::Failed);
                    replies.push((
                        Lane::ControlReliable,
                        SessionMessage::Reject {
                            code: RejectCode::UnsupportedMode,
                            detail: "Simulation mode mismatch".into(),
                        },
                    ));
                    return Ok((replies, None));
                }
                if self.active_players() >= usize::try_from(self.policy.max_players).unwrap_or(0) {
                    self.set_state(peer, SessionState::Failed);
                    replies.push((
                        Lane::ControlReliable,
                        SessionMessage::Reject {
                            code: RejectCode::ServerFull,
                            detail: "Server reached max player cap".into(),
                        },
                    ));
                    return Ok((replies, None));
                }
                let server_nonce = self.next_secret(peer.0, now_ms);
                self.set_state(peer, SessionState::Authenticating);
                replies.push((
                    Lane::ControlReliable,
                    SessionMessage::ServerHello {
                        chosen_version: self.policy.protocol_version.min(protocol_version),
                        schema_hash: self.policy.schema_hash,
                        content_hash: self.policy.content_hash,
                        tick_rate_hz: self.policy.tick_rate_hz,
                        snapshot_rate_hz: self.policy.snapshot_rate_hz,
                        server_tick: self.server_tick,
                        server_nonce,
                        require_auth: true,
                    },
                ));
            }
            SessionMessage::AuthTicket { is_resume, payload } => {
                if lane != Lane::ControlReliable || slot.state != SessionState::Authenticating {
                    self.dropped_malformed += 1;
                    return Ok((Vec::new(), None));
                }
                self.resume_hashes.retain(|_, rec| rec.expires_ms > now_ms);
                let mut consumed_resume = None;
                let (session_id, player_id, epoch) = if is_resume {
                    let digest = sha256_bytes(&payload);
                    let Some(rec) = self.resume_hashes.remove(&digest) else {
                        self.set_state(peer, SessionState::Failed);
                        replies.push((
                            Lane::ControlReliable,
                            SessionMessage::Reject {
                                code: RejectCode::ResumeInvalid,
                                detail: "Invalid or expired resume token".into(),
                            },
                        ));
                        return Ok((replies, None));
                    };
                    let resumed = (
                        rec.session_id,
                        rec.player_id,
                        rec.replication_epoch.saturating_add(1),
                    );
                    consumed_resume = Some((digest, rec));
                    resumed
                } else {
                    let facts = ConnectionFacts {
                        peer,
                        remote_label: slot.remote_label.clone(),
                        protocol_version: self.policy.protocol_version,
                        schema_hash: self.policy.schema_hash,
                        content_hash: self.policy.content_hash,
                        security: security.clone(),
                    };
                    match auth.verify(&payload, &facts) {
                        Ok(pid) => {
                            let sid = self.next_session_id;
                            self.next_session_id = self.next_session_id.saturating_add(1);
                            (sid, pid, 1)
                        }
                        Err(refusal) => {
                            self.set_state(peer, SessionState::Failed);
                            replies.push((
                                Lane::ControlReliable,
                                SessionMessage::Reject {
                                    code: RejectCode::AuthRefused,
                                    detail: refusal.message,
                                },
                            ));
                            return Ok((replies, None));
                        }
                    }
                };
                let controlled_entity = match assign(peer, player_id) {
                    Ok(entity) => entity,
                    Err(refusal) => {
                        if let Some((digest, rec)) = consumed_resume {
                            self.resume_hashes.insert(digest, rec);
                        }
                        self.set_state(peer, SessionState::Failed);
                        replies.push((
                            Lane::ControlReliable,
                            SessionMessage::Reject {
                                code: refusal.code,
                                detail: refusal.detail,
                            },
                        ));
                        return Ok((replies, None));
                    }
                };
                // Issue a fresh single-use 128-bit resume secret and store only its SHA-256 hash.
                let new_secret = self.next_secret(session_id, now_ms);
                // `slot` came from this map above, so the peer is present; stay fallible anyway.
                let Some(entry) = self.peers.get_mut(&peer) else {
                    return Ok((Vec::new(), None));
                };
                entry.state = SessionState::Active;
                entry.player_id = Some(player_id);
                entry.session_id = Some(session_id);
                entry.resume_hash = Some(sha256_bytes(&new_secret));
                entry.replication_epoch = epoch;
                replies.push((
                    Lane::ControlReliable,
                    SessionMessage::Welcome {
                        session_id,
                        player_id,
                        server_tick: self.server_tick,
                        replication_epoch: epoch,
                        resume_secret: new_secret,
                        controlled_entity,
                    },
                ));
            }
            SessionMessage::ClockPing {
                seq,
                client_time_ms,
            } if lane == Lane::ControlReliable => {
                if !matches!(
                    slot.state,
                    SessionState::Synchronizing | SessionState::Active
                ) {
                    self.dropped_pre_active += 1;
                    return Ok((Vec::new(), None));
                }
                replies.push((
                    Lane::ControlReliable,
                    SessionMessage::ClockPong {
                        seq,
                        client_time_ms,
                        server_tick: self.server_tick,
                        server_time_ms: now_ms,
                    },
                ));
            }
            // Inputs travel unreliably and are shed under congestion; on a reliable lane they
            // would take the peer's reliable buffer instead.
            SessionMessage::InputFrame { seq, tick, payload } if lane == Lane::InputUnreliable => {
                if slot.state != SessionState::Active {
                    self.dropped_pre_active += 1;
                    return Ok((Vec::new(), None));
                }
                // `slot` came from this map above, so the peer is present; stay fallible anyway.
                let Some(entry) = self.peers.get_mut(&peer) else {
                    return Ok((Vec::new(), None));
                };
                if !entry.input_replay.accept(seq) {
                    self.dropped_replays += 1;
                    return Ok((Vec::new(), None));
                }
                if let Some(pid) = entry.player_id {
                    accepted_input = Some((pid, tick, payload));
                }
            }
            _ => {
                self.dropped_malformed += 1;
            }
        }

        Ok((replies, accepted_input))
    }
}

/// Deterministic sans-I/O client session handshake & clock sync state machine.
pub struct ClientSession {
    pub state: SessionState,
    pub min_version: u16,
    pub schema_hash: u64,
    pub content_hash: u64,
    pub mode_id: u8,
    pub player_id: Option<PlayerId>,
    /// The entity the server said this player controls, from `Welcome`.
    pub controlled_entity: Option<ReplicatedId>,
    pub session_id: Option<u64>,
    pub replication_epoch: u32,
    pub resume_secret: Option<[u8; 16]>,
    pub last_reject: Option<(RejectCode, String)>,
    pub clock: ClockSync,
    pub state_replay: ReplayWindow,
    pub dropped_replays: u64,
    /// Messages that arrived on a lane their kind never uses (a `Reject` as a datagram, say),
    /// and were dropped.
    pub dropped_wrong_lane: u64,
    auth_ticket: Vec<u8>,
    use_resume: bool,
    next_input_seq: u32,
}

impl ClientSession {
    #[must_use]
    pub fn new(schema_hash: u64, content_hash: u64, mode_id: u8, auth_ticket: Vec<u8>) -> Self {
        Self {
            state: SessionState::Closed,
            min_version: NET_API_VERSION,
            schema_hash,
            content_hash,
            mode_id,
            player_id: None,
            controlled_entity: None,
            session_id: None,
            replication_epoch: 0,
            resume_secret: None,
            last_reject: None,
            clock: ClockSync::default(),
            state_replay: ReplayWindow::new(),
            dropped_replays: 0,
            dropped_wrong_lane: 0,
            auth_ticket,
            use_resume: false,
            next_input_seq: 1,
        }
    }

    /// Configures the next handshake attempt to present the rotated single-use resume secret.
    pub fn prepare_resume(&mut self, secret: [u8; 16]) {
        self.resume_secret = Some(secret);
        self.use_resume = true;
        self.state = SessionState::Closed;
        self.last_reject = None;
    }

    /// Starts the handshake by returning the initial `ClientHello` message.
    pub fn begin_handshake(&mut self, client_nonce: [u8; 16]) -> SessionMessage {
        self.state = SessionState::HelloSent;
        SessionMessage::ClientHello {
            protocol_version: NET_API_VERSION,
            min_version: self.min_version,
            schema_hash: self.schema_hash,
            content_hash: self.content_hash,
            mode_id: self.mode_id,
            max_datagram_bytes: u16::try_from(MAX_DATAGRAM_BYTES).unwrap_or(1200),
            client_nonce,
        }
    }

    /// Builds a sequenced `InputFrame` once `Active`.
    pub fn make_input_frame(&mut self, tick: u64, payload: Vec<u8>) -> Option<SessionMessage> {
        if self.state != SessionState::Active {
            return None;
        }
        let seq = self.next_input_seq;
        self.next_input_seq = self.next_input_seq.wrapping_add(1);
        Some(SessionMessage::InputFrame { seq, tick, payload })
    }

    /// Like [`Self::on_message`], for a message that arrived on `lane`. A message on a lane its
    /// kind never uses (a `Welcome` as a datagram, a `StateDelta` on a reliable stream) is
    /// ignored, as the server ignores such messages from clients.
    pub fn on_lane_message(
        &mut self,
        lane: Lane,
        bytes: &[u8],
        now_ms: u64,
    ) -> Result<ClientInboundOutcome, NetError> {
        let msg = SessionMessage::decode(bytes)?;
        let expected = match msg {
            SessionMessage::StateDelta { .. } => Lane::StateUnreliable,
            _ => Lane::ControlReliable,
        };
        if lane != expected {
            self.dropped_wrong_lane += 1;
            return Ok((None, None));
        }
        self.on_decoded_message(msg, now_ms)
    }

    /// Processes an inbound message from the server, returning optional reply or accepted state
    /// delta. Does not check the lane; a client on a real transport uses
    /// [`Self::on_lane_message`].
    pub fn on_message(
        &mut self,
        bytes: &[u8],
        now_ms: u64,
    ) -> Result<ClientInboundOutcome, NetError> {
        let msg = SessionMessage::decode(bytes)?;
        self.on_decoded_message(msg, now_ms)
    }

    fn on_decoded_message(
        &mut self,
        msg: SessionMessage,
        now_ms: u64,
    ) -> Result<ClientInboundOutcome, NetError> {
        // A closed or failed session keeps its last state, and the reason it ended.
        if matches!(self.state, SessionState::Closed | SessionState::Failed) {
            return Ok((None, None));
        }
        match msg {
            SessionMessage::ServerHello {
                chosen_version,
                schema_hash,
                content_hash,
                ..
            } => {
                if self.state != SessionState::HelloSent {
                    return Ok((None, None));
                }
                if chosen_version < self.min_version
                    || schema_hash != self.schema_hash
                    || content_hash != self.content_hash
                {
                    self.state = SessionState::Failed;
                    return Err(NetError::Rejected {
                        code: "downgrade_or_mismatch",
                        detail: "ServerHello violated version floor or schema hash".into(),
                    });
                }
                self.state = SessionState::Authenticating;
                let ticket = if self.use_resume
                    && let Some(sec) = self.resume_secret
                {
                    SessionMessage::AuthTicket {
                        is_resume: true,
                        payload: sec.to_vec(),
                    }
                } else {
                    SessionMessage::AuthTicket {
                        is_resume: false,
                        payload: self.auth_ticket.clone(),
                    }
                };
                Ok((Some((Lane::ControlReliable, ticket)), None))
            }
            SessionMessage::Welcome {
                session_id,
                player_id,
                replication_epoch,
                resume_secret,
                controlled_entity,
                ..
            } => {
                if self.state != SessionState::Authenticating {
                    return Ok((None, None));
                }
                self.session_id = Some(session_id);
                self.player_id = Some(player_id);
                self.controlled_entity = controlled_entity;
                self.replication_epoch = replication_epoch;
                self.resume_secret = Some(resume_secret);
                self.use_resume = false;
                // A new session numbers its snapshots and inputs from 1 again; the previous
                // session's sequence numbers would make every new snapshot look stale.
                self.state_replay = ReplayWindow::new();
                self.next_input_seq = 1;
                self.state = SessionState::Active;
                Ok((
                    Some((
                        Lane::ControlReliable,
                        SessionMessage::ClockPing {
                            seq: 1,
                            client_time_ms: now_ms,
                        },
                    )),
                    None,
                ))
            }
            SessionMessage::Reject { code, detail } => {
                self.state = SessionState::Failed;
                self.last_reject = Some((code, detail));
                Ok((None, None))
            }
            SessionMessage::ClockPong {
                client_time_ms,
                server_time_ms,
                ..
            } => {
                self.clock
                    .record_pong(client_time_ms, now_ms, server_time_ms);
                Ok((None, None))
            }
            SessionMessage::StateDelta {
                seq,
                epoch,
                tick,
                payload,
            } => {
                if self.state != SessionState::Active || epoch != self.replication_epoch {
                    return Ok((None, None));
                }
                if !self.state_replay.accept(seq) {
                    self.dropped_replays += 1;
                    return Ok((None, None));
                }
                Ok((None, Some((tick, payload))))
            }
            _ => Ok((None, None)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::AllowAllLocalAuth;

    type Assign<'a> =
        &'a mut dyn FnMut(PeerId, PlayerId) -> Result<Option<ReplicatedId>, AssignRefusal>;

    /// Run a client handshake against `server` in-process until the client stops replying.
    fn handshake(
        server: &mut ServerSessionManager,
        client: &mut ClientSession,
        peer: PeerId,
        assign: Assign<'_>,
    ) {
        let mut auth = AllowAllLocalAuth::default();
        server.on_connected(peer, "test".into());
        let mut outbound = vec![client.begin_handshake([7; 16])];
        while let Some(msg) = outbound.pop() {
            let bytes = msg.encode().unwrap();
            let (replies, _) = server
                .on_message_assigning(
                    peer,
                    Lane::ControlReliable,
                    &bytes,
                    1_000,
                    &TransportSecurity::InProcess,
                    &mut auth,
                    assign,
                )
                .unwrap();
            for (_, reply) in replies {
                if let (Some((_, next)), _) =
                    client.on_message(&reply.encode().unwrap(), 1_000).unwrap()
                    && !matches!(next, SessionMessage::ClockPing { .. })
                {
                    outbound.push(next);
                }
            }
        }
    }

    fn client() -> ClientSession {
        let policy = ServerPolicy::default();
        ClientSession::new(
            policy.schema_hash,
            policy.content_hash,
            policy.mode_id,
            b"t".to_vec(),
        )
    }

    #[test]
    fn reject_code_names_match_their_serialized_form() {
        for v in 0..=7u8 {
            let code = RejectCode::from_u8(v).unwrap();
            assert_eq!(
                serde_json::to_value(code).unwrap(),
                serde_json::Value::from(code.as_str())
            );
        }
    }

    #[test]
    fn welcome_round_trips_with_and_without_a_controlled_entity() {
        for controlled_entity in [None, Some(ReplicatedId(0)), Some(ReplicatedId(u32::MAX))] {
            let welcome = SessionMessage::Welcome {
                session_id: 3,
                player_id: PlayerId(9),
                server_tick: 77,
                replication_epoch: 2,
                resume_secret: [5; 16],
                controlled_entity,
            };
            let bytes = welcome.encode().unwrap();
            assert_eq!(SessionMessage::decode(&bytes).unwrap(), welcome);
        }
    }

    /// Each message kind is accepted only on its own lane. On the server, a `ClockPing` sent as a
    /// datagram would draw a reliable `ClockPong`, and an `InputFrame` on a reliable lane would
    /// take the reliable buffer. On the client, session control arrives reliably and snapshots
    /// unreliably.
    #[test]
    fn session_messages_are_accepted_only_on_their_lanes() {
        let mut server = ServerSessionManager::new(ServerPolicy::default());
        let mut client = client();
        handshake(&mut server, &mut client, PeerId(4), &mut |_, _| Ok(None));
        let mut auth = AllowAllLocalAuth::default();
        let mut send = |server: &mut ServerSessionManager, lane: Lane, msg: &SessionMessage| {
            server
                .on_message(
                    PeerId(4),
                    lane,
                    &msg.encode().unwrap(),
                    1_000,
                    &TransportSecurity::InProcess,
                    &mut auth,
                )
                .unwrap()
        };
        let ping = SessionMessage::ClockPing {
            seq: 9,
            client_time_ms: 5,
        };
        let input = SessionMessage::InputFrame {
            seq: 1,
            tick: 1,
            payload: vec![1],
        };
        let malformed = server.dropped_malformed;
        let (replies, accepted) = send(&mut server, Lane::InputUnreliable, &ping);
        assert!(replies.is_empty() && accepted.is_none());
        let (replies, accepted) = send(&mut server, Lane::ControlReliable, &input);
        assert!(replies.is_empty() && accepted.is_none());
        assert_eq!(server.dropped_malformed, malformed + 2);
        // On their own lanes both still work.
        let (replies, _) = send(&mut server, Lane::ControlReliable, &ping);
        assert_eq!(replies.len(), 1);
        let (_, accepted) = send(&mut server, Lane::InputUnreliable, &input);
        assert!(accepted.is_some());

        let delta = SessionMessage::StateDelta {
            seq: 1,
            epoch: client.replication_epoch,
            tick: 1,
            payload: vec![1],
        }
        .encode()
        .unwrap();
        let (_, state) = client
            .on_lane_message(Lane::GameplayReliable, &delta, 1_000)
            .unwrap();
        assert!(state.is_none(), "a snapshot on a reliable lane was taken");
        assert_eq!(client.dropped_wrong_lane, 1);
        let reject = SessionMessage::Reject {
            code: RejectCode::ServerFull,
            detail: "spoofed".into(),
        }
        .encode()
        .unwrap();
        client
            .on_lane_message(Lane::StateUnreliable, &reject, 1_000)
            .unwrap();
        assert_eq!(
            client.state,
            SessionState::Active,
            "a datagram Reject ended the session"
        );
        assert_eq!(client.dropped_wrong_lane, 2);
        let (_, state) = client
            .on_lane_message(Lane::StateUnreliable, &delta, 1_000)
            .unwrap();
        assert!(state.is_some());
    }

    /// A failed session keeps the reason it ended: a later `Reject` does not replace it.
    #[test]
    fn a_failed_client_session_keeps_its_first_reject() {
        let mut client = ClientSession::new(1, 2, 0, b"ticket".to_vec());
        let _ = client.begin_handshake([0; 16]);
        let reject = |code, detail: &str| {
            SessionMessage::Reject {
                code,
                detail: detail.into(),
            }
            .encode()
            .unwrap()
        };
        client
            .on_lane_message(
                Lane::ControlReliable,
                &reject(RejectCode::ServerFull, "full"),
                0,
            )
            .unwrap();
        client
            .on_lane_message(
                Lane::ControlReliable,
                &reject(RejectCode::AuthRefused, "late"),
                0,
            )
            .unwrap();
        assert_eq!(client.state, SessionState::Failed);
        assert_eq!(
            client.last_reject,
            Some((RejectCode::ServerFull, "full".into()))
        );
    }

    /// A resumed session starts its snapshot sequence again at 1; the client must accept it
    /// rather than drop everything below the previous session's high-water mark.
    #[test]
    fn a_resumed_session_accepts_snapshots_numbered_from_one_again() {
        let mut server = ServerSessionManager::new(ServerPolicy::default());
        let mut client = client();
        handshake(&mut server, &mut client, PeerId(4), &mut |_, _| Ok(None));
        let epoch = client.replication_epoch;
        let delta = |seq: u32, epoch: u32| {
            SessionMessage::StateDelta {
                seq,
                epoch,
                tick: u64::from(seq),
                payload: vec![1],
            }
            .encode()
            .unwrap()
        };
        for seq in 1..=200 {
            let (_, state) = client.on_message(&delta(seq, epoch), 1_000).unwrap();
            assert!(state.is_some(), "snapshot {seq} dropped");
        }

        server.on_disconnected(PeerId(4));
        let secret = client.resume_secret.unwrap();
        client.prepare_resume(secret);
        handshake(&mut server, &mut client, PeerId(5), &mut |_, _| Ok(None));
        assert_eq!(client.state, SessionState::Active);
        let epoch = client.replication_epoch;
        for seq in 1..=5 {
            let (_, state) = client.on_message(&delta(seq, epoch), 1_000).unwrap();
            assert!(
                state.is_some(),
                "snapshot {seq} of the resumed session dropped"
            );
        }
        assert_eq!(client.dropped_replays, 0);
    }

    /// Resume secrets depend on the server's secret key, not only on the counter, session id
    /// and clock a client can see: two servers that differ only in key issue different secrets,
    /// and a secret from one does not resume on the other.
    #[test]
    fn resume_secrets_depend_on_the_server_secret_key() {
        let mut issued = Vec::new();
        let mut servers = Vec::new();
        for key in [[1u8; 32], [2u8; 32]] {
            let mut server = ServerSessionManager::with_secret_key(ServerPolicy::default(), key);
            let mut client = client();
            handshake(&mut server, &mut client, PeerId(4), &mut |_, _| Ok(None));
            assert_eq!(client.state, SessionState::Active);
            issued.push(client.resume_secret.unwrap());
            server.on_disconnected(PeerId(4));
            servers.push(server);
        }
        assert!(issued[0] != issued[1]);

        // Present the first server's secret to the second.
        let mut thief = client();
        thief.prepare_resume(issued[0]);
        let mut auth = AllowAllLocalAuth::default();
        let server = &mut servers[1];
        server.on_connected(PeerId(9), "thief".into());
        let mut outbound = vec![thief.begin_handshake([8; 16])];
        while let Some(msg) = outbound.pop() {
            let (replies, _) = server
                .on_message_assigning(
                    PeerId(9),
                    Lane::ControlReliable,
                    &msg.encode().unwrap(),
                    1_000,
                    &TransportSecurity::InProcess,
                    &mut auth,
                    &mut |_, _| Ok(None),
                )
                .unwrap();
            for (_, reply) in replies {
                if let (Some((_, next)), _) =
                    thief.on_message(&reply.encode().unwrap(), 1_000).unwrap()
                    && !matches!(next, SessionMessage::ClockPing { .. })
                {
                    outbound.push(next);
                }
            }
        }
        assert_ne!(
            thief.state,
            SessionState::Active,
            "a foreign secret resumed"
        );
    }

    #[test]
    fn welcome_carries_the_entity_the_game_assigns() {
        let mut server = ServerSessionManager::new(ServerPolicy::default());
        let mut client = client();
        handshake(&mut server, &mut client, PeerId(4), &mut |peer, player| {
            assert_eq!((peer, player), (PeerId(4), PlayerId(1)));
            Ok(Some(ReplicatedId(41)))
        });
        assert_eq!(client.state, SessionState::Active);
        assert_eq!(client.controlled_entity, Some(ReplicatedId(41)));
        assert_eq!(server.peer_player(PeerId(4)), Some(PlayerId(1)));
        assert_eq!(server.peer_epoch(PeerId(4)), Some(1));
    }

    #[test]
    fn refused_placement_rejects_and_keeps_the_resume_secret_valid() {
        let mut server = ServerSessionManager::new(ServerPolicy::default());
        let mut first = client();
        handshake(&mut server, &mut first, PeerId(1), &mut |_, _| {
            Ok(Some(ReplicatedId(1)))
        });
        let secret = first.resume_secret.unwrap();
        server.on_disconnected(PeerId(1));

        // The game refuses the resumed player; the client is told why and nothing goes Active.
        let mut refused = client();
        refused.prepare_resume(secret);
        handshake(&mut server, &mut refused, PeerId(2), &mut |_, _| {
            Err(AssignRefusal {
                code: RejectCode::ServerFull,
                detail: "no room".into(),
            })
        });
        assert_eq!(refused.state, SessionState::Failed);
        assert_eq!(
            refused.last_reject,
            Some((RejectCode::ServerFull, "no room".into()))
        );
        assert_eq!(server.peer_state(PeerId(2)), SessionState::Failed);
        assert_eq!(server.peer_epoch(PeerId(2)), None);

        // The same secret still resumes the same player, one epoch later.
        let mut resumed = client();
        resumed.prepare_resume(secret);
        handshake(&mut server, &mut resumed, PeerId(3), &mut |_, player| {
            Ok(Some(ReplicatedId(u32::try_from(player.0).unwrap())))
        });
        assert_eq!(resumed.state, SessionState::Active);
        assert_eq!(resumed.player_id, Some(PlayerId(1)));
        assert_eq!(resumed.controlled_entity, Some(ReplicatedId(1)));
        assert_eq!(resumed.replication_epoch, 2);
    }
}
