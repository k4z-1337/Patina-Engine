//! Transport-agnostic headless dedicated authoritative server host and open Prometheus / JSON
//! metrics export (`#![forbid(unsafe_code)]`, pointer-width clean).
//!
//! Composes Patina's `ServerSessionManager`, a [`DedicatedSimHook`] game simulation,
//! `PeerRateLimiter`, `IntegrityHook`, and `NetReplayJournal` behind any [`TransportAdapter`] (native QUIC TLS 1.3, WebSocket fallback,
//! in-process simulator, or third-party transport) and exports scrapeable read-only metrics with
//! zero Patina-run telemetry or phone-home.
#![forbid(unsafe_code)]

use crate::limits::{PeerRateLimiter, PeerRatePolicy};
use crate::modes::ShardLoadState;
use crate::presets::NetPresetConfig;
use crate::replay_evidence::{
    IntegrityHook, IntegritySessionEvent, IntegrityVerdict, MAX_REPLAY_FRAME_EVENT_BYTES,
    NetReplayFrame, NetReplayJournal, ReplayEvent, ReplayJournalHeader, ReplayReviewIntegrityHook,
    TickNetTelemetry, verify_and_bisect_replay,
};
use crate::replication::{
    AnomalyEvent, MoveInput2d, ReplicatedId, ReplicationServer, SnapshotDelta,
};
use crate::session::{
    AssignRefusal, RejectCode, ServerPolicy, ServerSessionManager, SessionMessage, SessionState,
};
use crate::session_client::{SessionClient, SessionEvent, SessionTarget};
use crate::sim_hook::{BuiltInMoveSim, DedicatedSimHook, SimInputOutcome, encode_b64};
use crate::sim_transport::NetProfile;
use crate::traits::{
    AllowAllLocalAuth, Authenticator, Lane, NetError, PeerId, PlayerId, TransportAdapter,
    TransportEvent,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};

const MAX_TICK_SAMPLES: usize = 256;

/// Read-only per-peer operational stats row (no secrets, tickets, or raw payload dumps).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerMetricsRow {
    pub peer_id: u64,
    pub player_id: u64,
    pub entity_id: u32,
    pub packets_in: u64,
    pub bytes_in: u64,
    pub packets_out: u64,
    pub bytes_out: u64,
    pub anomalies: u32,
}

/// Coverage of completed server ticks. These counters stay outside replay
/// files and checksums. Normal rolling retention never counts as a gap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct JournalStatus {
    /// No events will be recorded until a complete checkpoint succeeds.
    pub paused: bool,
    pub event_overflows: u64,
    pub checkpoint_failures: u64,
    pub missed_ticks: u64,
    pub gaps: u64,
    pub last_gap_start: Option<u64>,
    pub last_gap_end: Option<u64>,
    /// Inclusive bounds of the current segment, if it has any frames.
    pub first_tick: Option<u64>,
    pub last_tick: Option<u64>,
    /// At most one earlier nonempty segment is retained for collection.
    pub previous_first_tick: Option<u64>,
    pub previous_last_tick: Option<u64>,
    pub displaced_segments: u64,
}

impl JournalStatus {
    fn miss(&mut self, tick: u64) {
        if self.last_gap_end.and_then(|n| n.checked_add(1)) != Some(tick) {
            self.gaps = self.gaps.saturating_add(1);
            self.last_gap_start = Some(tick);
        }
        self.last_gap_end = Some(tick);
        self.missed_ticks = self.missed_ticks.saturating_add(1);
    }
}

/// Scrapeable read-only server operational metrics snapshot (JSON + OpenMetrics/Prometheus text).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerMetricsSnapshot {
    pub server_name: String,
    pub transport_protocol: String,
    pub degraded: bool,
    pub active_peers: u32,
    pub max_peers: u32,
    pub ticks_completed: u64,
    pub tick_p50_us: u64,
    pub tick_p95_us: u64,
    pub tick_p99_us: u64,
    pub total_packets_in: u64,
    pub total_packets_out: u64,
    pub total_bytes_in: u64,
    pub total_bytes_out: u64,
    pub rate_limited_packets: u64,
    pub anomalies_recorded: u64,
    /// Disconnects denied a pending resume slot after pruning expired records.
    #[serde(default)]
    pub resume_capacity_drops: u64,
    #[serde(default)]
    pub journal: JournalStatus,
    pub shedding_state: ShardLoadState,
    pub per_peer: Vec<PeerMetricsRow>,
}

impl ServerMetricsSnapshot {
    /// Renders metrics in standard Prometheus / OpenMetrics text exposition format (no phone-home).
    #[must_use]
    pub fn to_prometheus_text(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::with_capacity(1024);
        let _ = writeln!(
            out,
            "# HELP patina_net_active_peers Currently connected authoritative server peers"
        );
        let _ = writeln!(out, "# TYPE patina_net_active_peers gauge");
        let _ = writeln!(out, "patina_net_active_peers {}", self.active_peers);
        let _ = writeln!(
            out,
            "# HELP patina_net_ticks_total Authoritative simulation ticks completed"
        );
        let _ = writeln!(out, "# TYPE patina_net_ticks_total counter");
        let _ = writeln!(out, "patina_net_ticks_total {}", self.ticks_completed);
        let _ = writeln!(
            out,
            "# HELP patina_net_tick_us Server authoritative tick duration percentiles in microseconds"
        );
        let _ = writeln!(out, "# TYPE patina_net_tick_us gauge");
        let _ = writeln!(
            out,
            "patina_net_tick_us{{quantile=\"0.50\"}} {}",
            self.tick_p50_us
        );
        let _ = writeln!(
            out,
            "patina_net_tick_us{{quantile=\"0.95\"}} {}",
            self.tick_p95_us
        );
        let _ = writeln!(
            out,
            "patina_net_tick_us{{quantile=\"0.99\"}} {}",
            self.tick_p99_us
        );
        let _ = writeln!(
            out,
            "# HELP patina_net_bytes_in_total Total validated inbound bytes"
        );
        let _ = writeln!(out, "# TYPE patina_net_bytes_in_total counter");
        let _ = writeln!(out, "patina_net_bytes_in_total {}", self.total_bytes_in);
        let _ = writeln!(
            out,
            "# HELP patina_net_bytes_out_total Total replicated outbound bytes"
        );
        let _ = writeln!(out, "# TYPE patina_net_bytes_out_total counter");
        let _ = writeln!(out, "patina_net_bytes_out_total {}", self.total_bytes_out);
        let _ = writeln!(
            out,
            "# HELP patina_net_rate_limited_packets_total Packets shed by per-peer token buckets"
        );
        let _ = writeln!(out, "# TYPE patina_net_rate_limited_packets_total counter");
        let _ = writeln!(
            out,
            "patina_net_rate_limited_packets_total {}",
            self.rate_limited_packets
        );
        let _ = writeln!(
            out,
            "# HELP patina_net_anomalies_total Server validation anomalies recorded"
        );
        let _ = writeln!(out, "# TYPE patina_net_anomalies_total counter");
        let _ = writeln!(
            out,
            "patina_net_anomalies_total {}",
            self.anomalies_recorded
        );
        let _ = writeln!(
            out,
            "# HELP patina_net_resume_capacity_drops_total Disconnects without a resume slot because all pending records were live"
        );
        let _ = writeln!(out, "# TYPE patina_net_resume_capacity_drops_total counter");
        let _ = writeln!(
            out,
            "patina_net_resume_capacity_drops_total {}",
            self.resume_capacity_drops
        );
        for (name, kind, value) in [
            ("paused", "gauge", u64::from(self.journal.paused)),
            ("missed_ticks_total", "counter", self.journal.missed_ticks),
            ("gaps_total", "counter", self.journal.gaps),
            (
                "event_overflows_total",
                "counter",
                self.journal.event_overflows,
            ),
            (
                "checkpoint_failures_total",
                "counter",
                self.journal.checkpoint_failures,
            ),
            (
                "displaced_segments_total",
                "counter",
                self.journal.displaced_segments,
            ),
            ("first_tick", "gauge", self.journal.first_tick.unwrap_or(0)),
            ("last_tick", "gauge", self.journal.last_tick.unwrap_or(0)),
        ] {
            let _ = writeln!(out, "# TYPE patina_net_journal_{name} {kind}");
            let _ = writeln!(out, "patina_net_journal_{name} {value}");
        }
        out
    }
}

#[derive(Clone, Debug)]
struct ConnectedPeerSlot {
    player: PlayerId,
    entity: Option<ReplicatedId>,
    /// Sequence number of the next state delta sent to this peer.
    next_state_seq: u32,
    packets_in: u64,
    bytes_in: u64,
    packets_out: u64,
    bytes_out: u64,
    anomalies: u32,
}

/// An accepted input waiting for its tick.
struct PendingInput {
    peer: PeerId,
    input_tick: u64,
    payload: Vec<u8>,
    /// Order of arrival, the last tie-breaker when sorting.
    arrival: u64,
}

/// The session policy a [`DedicatedServerHost`] enforces for `preset`. Clients need its
/// [`SessionTarget`] to connect.
#[must_use]
pub fn dedicated_session_policy(preset: &NetPresetConfig) -> ServerPolicy {
    ServerPolicy {
        schema_hash: preset.schema_hash,
        tick_rate_hz: preset.sim_tick_hz,
        snapshot_rate_hz: preset.snapshot_hz,
        max_players: preset.max_players.max(1),
        allow_unencrypted: preset.allow_unencrypted_transport,
        ..ServerPolicy::default()
    }
}

/// Reusable headless authoritative server host driving any [`TransportAdapter`] and any
/// [`DedicatedSimHook`] game simulation ([`BuiltInMoveSim`] by default).
///
/// A connected peer becomes a player only after the session handshake: exact version, schema,
/// content and mode match, encrypted transport unless the preset allows plaintext, and the
/// game's [`Authenticator`]. The simulation then places the player, `Welcome` names the entity
/// it controls, and inputs are accepted only in sequence after that. Snapshots go out as
/// `StateDelta` messages stamped with the session's replication epoch.
///
/// A version 3 or 4 [`NetReplayJournal`] records a contiguous window of ticks.
/// Consult [`Self::journal_status`] for any gaps and [`Self::journal_for_export`]
/// before exporting a current replay.
pub struct DedicatedServerHost<S: DedicatedSimHook = BuiltInMoveSim> {
    pub name: String,
    pub preset: NetPresetConfig,
    pub sessions: ServerSessionManager,
    pub limiter: PeerRateLimiter,
    pub integrity: ReplayReviewIntegrityHook,
    pub journal: NetReplayJournal,
    pub tick: u64,
    pub rate_limited_packets: u64,
    sim: S,
    peers: BTreeMap<PeerId, ConnectedPeerSlot>,
    policy: ServerPolicy,
    authenticator: Box<dyn Authenticator>,
    /// Inputs accepted while admitting peers before tick 1, applied on the next `step`.
    deferred_inputs: Vec<PendingInput>,
    arrivals: u64,
    tick_us_ring: VecDeque<u64>,
    inbound_scratch: Vec<TransportEvent>,
    /// What the simulation was given since the last recorded frame, and their journal cost.
    pending_events: Vec<ReplayEvent>,
    pending_event_bytes: usize,
    /// The tick whose frame records what happens now: the current tick inside `step` before
    /// its frame is recorded, the next one otherwise.
    recording_tick: u64,
    anomalies_total: u64,
    journal_restarts: u64,
    previous_journal: Option<NetReplayJournal>,
    coverage: JournalStatus,
    retry_after_edit: bool,
    /// A failed capture pauses recording until the next successful checkpoint.
    journal_error: Option<String>,
    /// Set when the host has no safe session key: every connection is then refused with this.
    refusing: Option<String>,
}

/// Wasm hosts cannot accept remote connections, so they keep the deterministic session key.
#[cfg(target_family = "wasm")]
#[allow(clippy::unnecessary_wraps)] // matches the native signature
fn session_secret_key() -> Result<[u8; 32], String> {
    Ok([0; 32])
}

/// 32 bytes of OS randomness for the session manager's secret key.
#[cfg(not(target_family = "wasm"))]
fn session_secret_key() -> Result<[u8; 32], String> {
    let mut key = [0u8; 32];
    getrandom::getrandom(&mut key).map_err(|e| {
        format!("server refuses players: no OS randomness for session secrets ({e})")
    })?;
    Ok(key)
}

impl DedicatedServerHost<BuiltInMoveSim> {
    #[must_use]
    /// A host for `preset` running the built-in 2D movement simulation. On native targets its
    /// session secrets are keyed with 32 bytes of OS randomness, so resume secrets cannot be
    /// guessed.
    ///
    /// If the OS has no randomness to give, the host fails closed: it refuses every connection,
    /// and [`Self::refusal_reason`] says why. A server binary should check that before it binds.
    pub fn new(name: impl Into<String>, preset: NetPresetConfig) -> Self {
        let sim = BuiltInMoveSim::new(preset.view_radius, preset.max_visible_entities as usize);
        Self::with_sim(name, preset, sim)
    }

    /// The built-in simulation's replication server.
    #[must_use]
    pub fn replication(&self) -> &ReplicationServer {
        self.sim.replication()
    }
}

impl<S: DedicatedSimHook> DedicatedServerHost<S> {
    /// A host for `preset` running the game's simulation `sim`; see [`DedicatedServerHost::new`].
    #[must_use]
    pub fn with_sim(name: impl Into<String>, preset: NetPresetConfig, sim: S) -> Self {
        Self::with_key_source(name, preset, sim, session_secret_key())
    }

    fn with_key_source(
        name: impl Into<String>,
        preset: NetPresetConfig,
        sim: S,
        key: Result<[u8; 32], String>,
    ) -> Self {
        let (key, refusing) = match key {
            Ok(key) => (key, None),
            Err(why) => {
                log::error!("{why}");
                ([0; 32], Some(why))
            }
        };
        let max_peers = usize::try_from(preset.max_players.max(1)).unwrap_or(16);
        let limiter = PeerRateLimiter::new(PeerRatePolicy::default(), max_peers.max(16));
        let policy = dedicated_session_policy(&preset);
        // The journal names the session clients joined, as the ready line does.
        let header = ReplayJournalHeader {
            protocol_version: policy.protocol_version,
            schema_hash: policy.schema_hash,
            content_hash: policy.content_hash,
            seed: 0x2026_1211,
            impairment_profile: NetProfile::Lan,
            max_frames: 2048,
        };
        let (journal, journal_error) = match sim
            .capture_checkpoint()
            .and_then(|start| NetReplayJournal::for_sim(header, sim.sim_id(), &start))
        {
            Ok(journal) => (journal, None),
            Err(e) => {
                let why = format!("replay journal paused at startup: {e}");
                log::warn!("Initial replay checkpoint failed");
                (
                    NetReplayJournal::new(header, Vec::new(), Vec::new()),
                    Some(why),
                )
            }
        };
        Self {
            name: name.into(),
            sessions: ServerSessionManager::with_secret_key(policy.clone(), key),
            policy,
            authenticator: Box::new(AllowAllLocalAuth::default()),
            preset,
            limiter,
            integrity: ReplayReviewIntegrityHook::new(3, 8),
            journal,
            tick: 0,
            rate_limited_packets: 0,
            sim,
            peers: BTreeMap::new(),
            deferred_inputs: Vec::new(),
            arrivals: 0,
            tick_us_ring: VecDeque::with_capacity(MAX_TICK_SAMPLES),
            inbound_scratch: Vec::new(),
            pending_events: Vec::new(),
            pending_event_bytes: 0,
            recording_tick: 1,
            anomalies_total: 0,
            journal_restarts: 0,
            previous_journal: None,
            coverage: JournalStatus {
                checkpoint_failures: u64::from(journal_error.is_some()),
                ..JournalStatus::default()
            },
            retry_after_edit: false,
            journal_error,
            refusing,
        }
    }

    /// Why the host refuses every connection, if it does: it had no OS randomness to key its
    /// session secrets with.
    #[must_use]
    pub fn refusal_reason(&self) -> Option<&str> {
        self.refusing.as_deref()
    }

    /// Use `authenticator` to admit players. The default, [`AllowAllLocalAuth`], admits every
    /// ticket and is for local development only.
    #[must_use]
    pub fn with_authenticator(mut self, authenticator: Box<dyn Authenticator>) -> Self {
        self.authenticator = authenticator;
        self
    }

    /// What clients must present in `ClientHello` to join this host.
    #[must_use]
    pub fn session_target(&self) -> SessionTarget {
        SessionTarget::from(&self.policy)
    }

    /// The game simulation.
    #[must_use]
    pub fn sim(&self) -> &S {
        &self.sim
    }

    /// Change the simulation outside of inputs, such as spawning a world entity or taking over
    /// a player crossing from another shard. Record a patch against the state at
    /// this exact event when smaller, otherwise a full restore. A game must
    /// reproduce the same checkpoint bytes when replay reaches this event.
    /// Neither capture is needed if this frame will already restart the journal.
    pub fn edit_sim(&mut self, edit: impl FnOnce(&mut S)) {
        if self.journal_error.is_some() || self.pending_event_bytes > MAX_REPLAY_FRAME_EVENT_BYTES {
            edit(&mut self.sim);
            self.retry_after_edit = self.journal_error.is_some();
            return;
        }
        // A missing base still permits a complete restore, as in version 3.
        let before = self.sim.capture_checkpoint().ok();
        edit(&mut self.sim);
        match self.sim.capture_checkpoint().and_then(|after| {
            ReplayEvent::world_edit(
                &self.journal.sim_id,
                before.as_deref(),
                &after,
                MAX_REPLAY_FRAME_EVENT_BYTES - self.pending_event_bytes,
            )
        }) {
            Ok((first, second)) => {
                self.record_event(first);
                if let Some(event) = second {
                    self.record_event(event);
                }
            }
            Err(e) => self.pause_journal(&e),
        }
    }

    /// The current checkpoint failure, cleared on recovery. Keep custom
    /// simulation errors local. Operational metrics contain only counts and ticks.
    #[must_use]
    pub fn journal_error(&self) -> Option<&str> {
        self.journal_error.as_deref()
    }

    /// Successful restarts following an oversized tick or a capture failure.
    #[must_use]
    pub fn journal_restarts(&self) -> u64 {
        self.journal_restarts
    }

    /// Coverage of the active window and any uncollected previous segment.
    #[must_use]
    pub fn journal_status(&self) -> JournalStatus {
        let old = self.previous_journal.as_ref();
        JournalStatus {
            paused: self.journal_error.is_some(),
            first_tick: self.journal.frames.front().map(|f| f.tick),
            last_tick: self.journal.frames.back().map(|f| f.tick),
            previous_first_tick: old.and_then(|j| j.frames.front()).map(|f| f.tick),
            previous_last_tick: old.and_then(|j| j.frames.back()).map(|f| f.tick),
            ..self.coverage
        }
    }

    /// Collect the last nonempty window closed by a gap. This is independently
    /// replayable. It cannot be concatenated with the current journal.
    pub fn take_previous_journal(&mut self) -> Option<NetReplayJournal> {
        self.previous_journal.take()
    }

    /// Latest contiguous window, which must include the last completed tick.
    ///
    /// # Errors
    /// Refuses an empty, paused or stale recording before a caller overwrites a replay.
    pub fn journal_for_export(&self) -> Result<&NetReplayJournal, NetError> {
        if self.journal_error.is_some()
            || self.journal.frames.back().map(|f| f.tick) != Some(self.tick)
        {
            return Err(NetError::Rejected {
                code: "replay_not_current",
                detail: format!(
                    "No current replay at tick {}. Check journal coverage and retry after a checkpoint and a recorded tick.",
                    self.tick
                ),
            });
        }
        Ok(&self.journal)
    }

    fn pause_journal(&mut self, error: &NetError) {
        self.coverage.checkpoint_failures = self.coverage.checkpoint_failures.saturating_add(1);
        if self.journal_error.is_none() {
            let why = format!(
                "replay journal paused at tick {}: {error}",
                self.recording_tick
            );
            log::warn!("Replay checkpoint failed at tick {}", self.recording_tick);
            self.journal_error = Some(why);
        }
    }

    fn resume_journal(&mut self) -> Result<(), NetError> {
        let bytes = self.sim.capture_checkpoint()?;
        let next = NetReplayJournal::for_sim(
            ReplayJournalHeader {
                protocol_version: self.journal.protocol_version,
                schema_hash: self.journal.schema_hash,
                content_hash: self.journal.content_hash,
                seed: self.journal.seed,
                impairment_profile: self.journal.impairment_profile,
                max_frames: self.journal.max_frames,
            },
            self.sim.sim_id(),
            &bytes,
        )?;
        let mut old = std::mem::replace(&mut self.journal, next);
        if !old.frames.is_empty() {
            old.finish_recording();
            if self.previous_journal.replace(old).is_some() {
                self.coverage.displaced_segments =
                    self.coverage.displaced_segments.saturating_add(1);
            }
        }
        self.journal_error = None;
        self.journal_restarts = self.journal_restarts.saturating_add(1);
        Ok(())
    }

    fn record_event(&mut self, event: ReplayEvent) {
        if self.journal_error.is_none() {
            self.pending_event_bytes = self.pending_event_bytes.saturating_add(event.cost());
            if self.pending_event_bytes <= MAX_REPLAY_FRAME_EVENT_BYTES {
                self.pending_events.push(event);
            }
        }
    }

    /// Whether `player` fits: the server has room and the player is not already connected.
    fn check_room(
        peers: &BTreeMap<PeerId, ConnectedPeerSlot>,
        cap: usize,
        player: PlayerId,
    ) -> Result<(), AssignRefusal> {
        if peers.len() >= cap {
            return Err(AssignRefusal {
                code: RejectCode::ServerFull,
                detail: format!("the server holds at most {cap} players"),
            });
        }
        if peers.values().any(|slot| slot.player == player) {
            return Err(AssignRefusal {
                code: RejectCode::AuthRefused,
                detail: format!("player {} is already connected", player.0),
            });
        }
        Ok(())
    }

    /// Track a player the simulation placed, and record the join.
    fn register_player(&mut self, peer: PeerId, player: PlayerId, entity: Option<ReplicatedId>) {
        self.record_event(ReplayEvent::Join {
            peer,
            player,
            entity,
        });
        let _ = self
            .integrity
            .on_event(&IntegritySessionEvent::SessionStarted { player, peer });
        self.peers.insert(
            peer,
            ConnectedPeerSlot {
                player,
                entity,
                next_state_seq: 1,
                packets_in: 0,
                bytes_in: 0,
                packets_out: 0,
                bytes_out: 0,
                anomalies: 0,
            },
        );
    }

    /// Supply a timestamp only for a transport disconnect. A refusal revokes
    /// the peer first, so the later `Disconnected` cannot grant a resume.
    fn cleanup_peer(&mut self, peer: PeerId, disconnected_at_ms: Option<u64>) {
        if let Some(slot) = self.peers.remove(&peer) {
            self.sim.remove(peer, self.recording_tick);
            self.record_event(ReplayEvent::Leave { peer });
            let _ = self
                .integrity
                .on_event(&IntegritySessionEvent::SessionEnded {
                    player: slot.player,
                    peer,
                });
        }
        self.limiter.remove_peer(peer);
        if let Some(now_ms) = disconnected_at_ms {
            self.sessions.on_disconnected_at(peer, now_ms);
        } else {
            self.sessions.forget_peer(peer);
        }
    }

    /// Number of players that completed the handshake.
    #[must_use]
    pub fn peer_count(&self) -> usize {
        self.peers.len()
    }

    /// Transport peers of the players that completed the handshake, in ID order.
    #[must_use]
    pub fn peer_ids(&self) -> Vec<PeerId> {
        self.peers.keys().copied().collect()
    }

    /// Polls `transport` and runs handshakes before tick 1, without advancing the simulation or
    /// recording empty pre-match frames into `self.journal`. Inputs accepted meanwhile are
    /// applied on the first tick.
    pub fn accept_pending_connections(
        &mut self,
        transport: &mut dyn TransportAdapter,
        now_ms: u64,
    ) {
        self.inbound_scratch.clear();
        transport.poll(now_ms, &mut self.inbound_scratch);
        let events = std::mem::take(&mut self.inbound_scratch);
        let mut inputs = std::mem::take(&mut self.deferred_inputs);
        let _ = self.handle_events(transport, events, now_ms, &mut inputs);
        self.deferred_inputs = inputs;
    }

    /// Run transport events through rate limits and the session layer. Accepted inputs are
    /// appended to `inputs`; returns the bytes received.
    fn handle_events(
        &mut self,
        transport: &mut dyn TransportAdapter,
        events: Vec<TransportEvent>,
        now_ms: u64,
        inputs: &mut Vec<PendingInput>,
    ) -> u32 {
        let mut bytes_in = 0u32;
        for event in events {
            match event {
                TransportEvent::Connected { peer, remote_label } => {
                    if let Some(why) = &self.refusing {
                        transport.disconnect(peer, why);
                        continue;
                    }
                    self.sessions.on_connected_at(peer, remote_label, now_ms);
                }
                TransportEvent::Disconnected { peer, .. } => self.cleanup_peer(peer, Some(now_ms)),
                TransportEvent::Message {
                    peer,
                    lane,
                    payload,
                } => {
                    if self
                        .limiter
                        .check_inbound(peer, lane, payload.len(), now_ms)
                        .is_err()
                    {
                        self.rate_limited_packets = self.rate_limited_packets.saturating_add(1);
                        continue;
                    }
                    bytes_in =
                        bytes_in.saturating_add(u32::try_from(payload.len()).unwrap_or(u32::MAX));
                    if let Some(slot) = self.peers.get_mut(&peer) {
                        slot.packets_in = slot.packets_in.saturating_add(1);
                        slot.bytes_in = slot
                            .bytes_in
                            .saturating_add(u64::try_from(payload.len()).unwrap_or(u64::MAX));
                    }
                    if let Some((input_tick, payload)) =
                        self.on_session_message(transport, peer, lane, &payload, now_ms)
                    {
                        let arrival = self.arrivals;
                        self.arrivals = self.arrivals.wrapping_add(1);
                        inputs.push(PendingInput {
                            peer,
                            input_tick,
                            payload,
                            arrival,
                        });
                    }
                }
            }
        }
        // A connection that never finishes the handshake would hold a transport slot forever.
        for peer in self.sessions.expire_stalled_handshakes(now_ms) {
            transport.disconnect(peer, "session handshake timed out");
            self.cleanup_peer(peer, None);
        }
        bytes_in
    }

    /// One message through the session layer: answer the handshake, admit the player when it
    /// completes, refuse it when it fails, and return an accepted input's tick and payload.
    fn on_session_message(
        &mut self,
        transport: &mut dyn TransportAdapter,
        peer: PeerId,
        lane: Lane,
        payload: &[u8],
        now_ms: u64,
    ) -> Option<(u64, Vec<u8>)> {
        let security = transport.peer_security(peer);
        let cap = usize::try_from(self.policy.max_players).unwrap_or(usize::MAX);
        let tick = self.recording_tick;
        let mut placed = None;
        let outcome = {
            let Self {
                sessions,
                authenticator,
                peers,
                sim,
                ..
            } = self;
            sessions.on_message_assigning(
                peer,
                lane,
                payload,
                now_ms,
                &security,
                authenticator.as_mut(),
                &mut |peer, player| {
                    Self::check_room(peers, cap, player)?;
                    let entity = sim.admit(peer, player, tick)?;
                    placed = Some((peer, player, entity));
                    Ok(entity)
                },
            )
        };
        // The session layer counts and drops bad packets instead of failing.
        let (replies, accepted) = outcome.ok()?;
        if let Some((peer, player, entity)) = placed {
            self.register_player(peer, player, entity);
        }
        let mut refusal = None;
        for (reply_lane, reply) in &replies {
            if let SessionMessage::Reject { code, detail } = reply {
                refusal = Some(format!("rejected: {}: {detail}", code.as_str()));
            }
            if let Ok(bytes) = reply.encode() {
                let _ = transport.send(peer, *reply_lane, &bytes);
            }
        }
        if self.sessions.peer_state(peer) == SessionState::Failed {
            // Some transports drop unsent data on close, so the reason repeats the Reject.
            let reason = refusal.unwrap_or_else(|| "rejected".into());
            transport.disconnect(peer, &reason);
            self.cleanup_peer(peer, None);
            return None;
        }
        let (_player, input_tick, input) = accepted?;
        Some((input_tick, input))
    }

    /// Advances one authoritative server tick over `transport` at millisecond clock `now_ms`.
    pub fn step(&mut self, transport: &mut dyn TransportAdapter, now_ms: u64) {
        let t0 = web_time::Instant::now();
        self.tick = self.tick.saturating_add(1);
        self.recording_tick = self.tick;
        self.sessions.server_tick = self.tick;

        self.inbound_scratch.clear();
        transport.poll(now_ms, &mut self.inbound_scratch);
        let events = std::mem::take(&mut self.inbound_scratch);
        let mut inputs = std::mem::take(&mut self.deferred_inputs);
        let tick_bytes_in = self.handle_events(transport, events, now_ms, &mut inputs);

        // Apply in a fixed order, which the journal records: by peer, then the client's input
        // tick, then arrival. Arrival order varies with UDP reordering; replay must not.
        inputs.sort_by_key(|i| (i.peer, i.input_tick, i.arrival));
        let mut anomalies = Vec::new();
        for input in inputs {
            if !self.peers.contains_key(&input.peer) {
                continue;
            }
            let outcome = self.sim.apply_input(
                input.peer,
                input.input_tick,
                &input.payload,
                self.tick,
                &mut anomalies,
            );
            if outcome == SimInputOutcome::Applied {
                self.record_event(ReplayEvent::Input {
                    peer: input.peer,
                    input_tick: input.input_tick,
                    payload: encode_b64(&input.payload),
                });
            }
        }
        // A player the integrity hook refuses over its inputs leaves before the tick steps,
        // and the journal records the leave there.
        let mut new_anomalies = u32::try_from(anomalies.len()).unwrap_or(u32::MAX);
        for (peer, reason) in self.judge(std::mem::take(&mut anomalies)) {
            transport.disconnect(peer, &reason);
            self.cleanup_peer(peer, None);
        }
        self.sim.step_tick(self.tick, &mut anomalies);
        let checksum = self.sim.state_checksum(self.tick);
        // One refused over the step's own anomalies leaves at the start of the next tick.
        new_anomalies =
            new_anomalies.saturating_add(u32::try_from(anomalies.len()).unwrap_or(u32::MAX));
        let refuse_peers = self.judge(anomalies);

        // Send each remaining player its state.
        let mut tick_bytes_out = 0u32;
        let peer_ids: Vec<PeerId> = self.peers.keys().copied().collect();
        for peer in peer_ids {
            if refuse_peers.iter().any(|(p, _)| *p == peer) {
                continue;
            }
            let (Some(epoch), Some(slot)) =
                (self.sessions.peer_epoch(peer), self.peers.get_mut(&peer))
            else {
                continue;
            };
            let seq = slot.next_state_seq;
            slot.next_state_seq = seq.wrapping_add(1);
            if let Some(snapshot) = self.sim.snapshot_for(peer, self.tick)
                && let Ok(wire) = (SessionMessage::StateDelta {
                    seq,
                    epoch,
                    tick: self.tick,
                    payload: snapshot,
                })
                .encode()
                && transport.send(peer, Lane::StateUnreliable, &wire).is_ok()
            {
                let wlen = u64::try_from(wire.len()).unwrap_or(u64::MAX);
                tick_bytes_out =
                    tick_bytes_out.saturating_add(u32::try_from(wire.len()).unwrap_or(u32::MAX));
                if let Some(slot) = self.peers.get_mut(&peer) {
                    slot.packets_out = slot.packets_out.saturating_add(1);
                    slot.bytes_out = slot.bytes_out.saturating_add(wlen);
                }
            }
        }

        self.record_frame(
            checksum,
            TickNetTelemetry {
                bytes_in: tick_bytes_in,
                bytes_out: tick_bytes_out,
                reconciliations: 0,
                anomalies: new_anomalies,
                median_rtt_ms: 0,
            },
        );
        // Removals from here on belong to the next tick's frame.
        self.recording_tick = self.tick.saturating_add(1);
        for (peer, reason) in refuse_peers {
            transport.disconnect(peer, &reason);
            self.cleanup_peer(peer, None);
        }

        let us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        if self.tick_us_ring.len() >= MAX_TICK_SAMPLES {
            self.tick_us_ring.pop_front();
        }
        self.tick_us_ring.push_back(us);
    }

    /// Count each anomaly against its player and pass it to the integrity hook. Returns the
    /// players the hook refuses, each once.
    fn judge(&mut self, anomalies: Vec<AnomalyEvent>) -> Vec<(PeerId, String)> {
        self.anomalies_total = self
            .anomalies_total
            .saturating_add(u64::try_from(anomalies.len()).unwrap_or(u64::MAX));
        let mut refuse: Vec<(PeerId, String)> = Vec::new();
        for anomaly in anomalies {
            if let Some((&peer, slot)) = self
                .peers
                .iter_mut()
                .find(|(_, s)| s.player == anomaly.player)
            {
                slot.anomalies = slot.anomalies.saturating_add(1);
                if let IntegrityVerdict::RefuseSession { reason, .. } = self
                    .integrity
                    .on_event(&IntegritySessionEvent::ServerAnomaly { anomaly })
                    && !refuse.iter().any(|(p, _)| *p == peer)
                {
                    refuse.push((peer, reason));
                }
            }
        }
        refuse
    }

    /// Record this tick's events and checksum. A tick over [`MAX_REPLAY_FRAME_EVENT_BYTES`]
    /// restarts the journal from the state after it instead.
    fn record_frame(&mut self, checksum: String, telemetry: TickNetTelemetry) {
        let events = std::mem::take(&mut self.pending_events);
        let cost = std::mem::take(&mut self.pending_event_bytes);
        let edited = std::mem::take(&mut self.retry_after_edit);
        let overflow = cost > MAX_REPLAY_FRAME_EVENT_BYTES;
        if overflow || self.journal_error.is_some() {
            self.coverage.miss(self.tick);
            if overflow {
                self.coverage.event_overflows = self.coverage.event_overflows.saturating_add(1);
                log::warn!("Replay frame over budget at tick {}", self.tick);
            }
            // One attempt at a tick boundary. A successful capture describes
            // the state AFTER this tick, so the next frame starts at tick + 1.
            if (overflow
                || edited
                || (self.coverage.checkpoint_failures != 0
                    && self.tick.is_multiple_of(self.journal.checkpoint_stride())))
                && let Err(error) = self.resume_journal()
            {
                self.pause_journal(&error);
            }
            return;
        }
        let checkpoint = if self.journal.wants_checkpoint(self.tick) {
            match self.sim.capture_checkpoint().and_then(|bytes| {
                crate::replay_evidence::check_checkpoint_len(bytes.len())?;
                Ok(bytes)
            }) {
                Ok(bytes) => Some(bytes),
                Err(error) => {
                    self.coverage.miss(self.tick);
                    self.pause_journal(&error);
                    return;
                }
            }
        } else {
            None
        };
        self.journal.record_sim_frame(
            NetReplayFrame {
                tick: self.tick,
                inputs: Vec::new(),
                server_checksum: checksum,
                telemetry,
                joins: Vec::new(),
                leaves: Vec::new(),
                events,
            },
            checkpoint,
        );
    }

    /// Builds a read-only operational metrics snapshot for Prometheus/JSON scraping & MCP.
    #[must_use]
    pub fn metrics_snapshot(&self, transport: &dyn TransportAdapter) -> ServerMetricsSnapshot {
        let mut sorted: Vec<u64> = self.tick_us_ring.iter().copied().collect();
        sorted.sort_unstable();
        let pct = |num: usize, den: usize| -> u64 {
            if sorted.is_empty() {
                0
            } else {
                sorted[((sorted.len() - 1) * num) / den]
            }
        };
        let sec = transport.security();
        let transport_protocol = match &sec {
            crate::traits::TransportSecurity::InProcess => "In-Process".into(),
            crate::traits::TransportSecurity::EncryptedAuthenticated { protocol, .. } => {
                protocol.clone()
            }
            crate::traits::TransportSecurity::DegradedEncrypted { protocol, .. } => {
                protocol.clone()
            }
            crate::traits::TransportSecurity::Unencrypted { reason } => {
                format!("Unencrypted ({reason})")
            }
        };
        let mut total_packets_in = 0u64;
        let mut total_packets_out = 0u64;
        let mut total_bytes_in = 0u64;
        let mut total_bytes_out = 0u64;
        let mut per_peer = Vec::with_capacity(self.peers.len());
        for (&peer, slot) in &self.peers {
            total_packets_in = total_packets_in.saturating_add(slot.packets_in);
            total_packets_out = total_packets_out.saturating_add(slot.packets_out);
            total_bytes_in = total_bytes_in.saturating_add(slot.bytes_in);
            total_bytes_out = total_bytes_out.saturating_add(slot.bytes_out);
            per_peer.push(PeerMetricsRow {
                peer_id: peer.0,
                player_id: slot.player.0,
                entity_id: slot.entity.map_or(0, |e| e.0),
                packets_in: slot.packets_in,
                bytes_in: slot.bytes_in,
                packets_out: slot.packets_out,
                bytes_out: slot.bytes_out,
                anomalies: slot.anomalies,
            });
        }
        let active_peers = u32::try_from(self.peers.len()).unwrap_or(u32::MAX);
        let max_peers = self.preset.max_players.max(1);
        let shedding_state = if active_peers >= max_peers {
            ShardLoadState::RefusingJoins
        } else if active_peers.saturating_mul(10) >= max_peers.saturating_mul(8) {
            ShardLoadState::ReducedSnapshotRate
        } else {
            ShardLoadState::Normal
        };
        ServerMetricsSnapshot {
            server_name: self.name.clone(),
            transport_protocol,
            degraded: sec.is_degraded() || transport.stats().degraded,
            active_peers,
            max_peers,
            ticks_completed: self.tick,
            tick_p50_us: pct(50, 100),
            tick_p95_us: pct(95, 100),
            tick_p99_us: pct(99, 100),
            total_packets_in,
            total_packets_out,
            total_bytes_in,
            total_bytes_out,
            rate_limited_packets: self.rate_limited_packets,
            anomalies_recorded: self.anomalies_total,
            resume_capacity_drops: self.sessions.resume_capacity_drops,
            journal: self.journal_status(),
            shedding_state,
            per_peer,
        }
    }
}

/// Count and drain the snapshots among a session client's events.
fn count_snapshots(events: &mut Vec<SessionEvent>) -> u32 {
    let count = events
        .drain(..)
        .filter(|e| matches!(e, SessionEvent::State { payload, .. } if SnapshotDelta::decode(payload).is_ok()))
        .count();
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// Summary report from [`run_dedicated_server_smoke`] for Studio, MCP, and CI verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DedicatedServerReport {
    pub metrics: ServerMetricsSnapshot,
    pub prometheus_text: String,
    pub replay_verified: bool,
    pub client_snapshots_received: u32,
    pub passed: bool,
}

/// Boots a live [`DedicatedServerHost`] (over encrypted native QUIC TLS 1.3 when `quic` is
/// enabled, or LAN simulator on Wasm), drives 12 authoritative ticks with connected client traffic,
/// exports JSON + Prometheus metrics, and verifies the recorded replay journal.
pub fn run_dedicated_server_smoke(
    preset: &NetPresetConfig,
) -> Result<DedicatedServerReport, NetError> {
    #[cfg(all(feature = "quic", not(target_family = "wasm")))]
    {
        run_dedicated_quic_smoke(preset)
    }
    #[cfg(not(all(feature = "quic", not(target_family = "wasm"))))]
    {
        run_dedicated_sim_smoke(preset)
    }
}

#[cfg(all(feature = "quic", not(target_family = "wasm")))]
fn run_dedicated_quic_smoke(preset: &NetPresetConfig) -> Result<DedicatedServerReport, NetError> {
    use crate::quic_adapter::{
        QuicClientAdapter, QuicClientConfig, QuicServerAdapter, QuicServerConfig,
        loopback_test_credentials,
    };
    use crate::traits::MAX_DATAGRAM_BYTES;
    use std::time::Duration;

    let (cert_der, key_der, pin) = loopback_test_credentials();
    let mut transport = QuicServerAdapter::bind(QuicServerConfig {
        bind_addr: "127.0.0.1:0".into(),
        cert_der,
        key_der,
        max_peers: preset.max_players.max(4),
        max_datagram_bytes: MAX_DATAGRAM_BYTES,
    })?;
    let mut client = QuicClientAdapter::connect(QuicClientConfig {
        server_addr: transport.local_addr().to_string(),
        server_name: "localhost".into(),
        pinned_cert_sha256: pin,
        max_datagram_bytes: MAX_DATAGRAM_BYTES,
    })?;

    let mut host = DedicatedServerHost::new("patina-dedicated-local", preset.clone());
    let mut session = SessionClient::new(host.session_target(), b"local-dev".to_vec(), [0x5A; 16]);
    let mut client_evs = Vec::new();
    // Finish the handshake before tick 1, so the player is in the replay's starting roster.
    for _ in 0..500 {
        host.accept_pending_connections(&mut transport, 0);
        session.poll(&mut client, 0, &mut client_evs);
        if host.peer_count() >= 1 && session.is_active() {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    client_evs.clear();

    let mut client_snaps = 0u32;
    for step_idx in 1..=12u64 {
        let inp = MoveInput2d {
            tick: step_idx,
            axis_x: 127,
            axis_y: 0,
            actions: 0,
        };
        let _ = session.send_input(&mut client, step_idx, inp.encode()?);
        std::thread::sleep(Duration::from_millis(2));
        host.step(&mut transport, step_idx * 16);
        session.poll(&mut client, step_idx * 16, &mut client_evs);
        client_snaps = client_snaps.saturating_add(count_snapshots(&mut client_evs));
    }

    let metrics = host.metrics_snapshot(&transport);
    let prometheus_text = metrics.to_prometheus_text();
    let replay_res = verify_and_bisect_replay(&host.journal);
    let replay_verified = replay_res.verified
        && host.journal_for_export().is_ok()
        && metrics.journal.missed_ticks == 0
        && replay_res.ticks_verified == host.tick;
    let passed = metrics.active_peers >= 1
        && client_snaps >= 1
        && replay_verified
        && prometheus_text.contains("patina_net_tick_us{quantile=\"0.99\"}");
    Ok(DedicatedServerReport {
        metrics,
        prometheus_text,
        replay_verified,
        client_snapshots_received: client_snaps,
        passed,
    })
}

#[cfg(not(all(feature = "quic", not(target_family = "wasm"))))]
fn run_dedicated_sim_smoke(preset: &NetPresetConfig) -> Result<DedicatedServerReport, NetError> {
    use crate::sim_transport::SimulatedLink;

    let mut link = SimulatedLink::pair(NetProfile::Lan, 0xDED1);
    let mut host = DedicatedServerHost::new("patina-dedicated-sim", preset.clone());
    let mut session = SessionClient::new(host.session_target(), b"local-dev".to_vec(), [0x5A; 16]);
    let mut client_evs = Vec::new();
    // Finish the handshake before tick 1, so the player is in the replay's starting roster.
    let mut now = 0u64;
    for _ in 0..64 {
        link.pump(now);
        session.poll(&mut link.client, now, &mut client_evs);
        link.pump(now);
        host.accept_pending_connections(&mut link.server, now);
        if host.peer_count() >= 1 && session.is_active() {
            break;
        }
        now += 4;
    }
    client_evs.clear();

    let mut client_snaps = 0u32;
    for step_idx in 1..=12u64 {
        let now = now + step_idx * 16;
        let inp = MoveInput2d {
            tick: step_idx,
            axis_x: 127,
            axis_y: 0,
            actions: 0,
        };
        let _ = session.send_input(&mut link.client, step_idx, inp.encode()?);
        link.pump(now);
        host.step(&mut link.server, now);
        link.pump(now + 8);
        session.poll(&mut link.client, now + 8, &mut client_evs);
        client_snaps = client_snaps.saturating_add(count_snapshots(&mut client_evs));
    }

    let metrics = host.metrics_snapshot(&link.server);
    let prometheus_text = metrics.to_prometheus_text();
    let replay_res = verify_and_bisect_replay(&host.journal);
    let replay_verified = replay_res.verified
        && host.journal_for_export().is_ok()
        && metrics.journal.missed_ticks == 0
        && replay_res.ticks_verified == host.tick;
    let passed = metrics.active_peers >= 1
        && client_snaps >= 1
        && replay_verified
        && prometheus_text.contains("patina_net_tick_us{quantile=\"0.99\"}");
    Ok(DedicatedServerReport {
        metrics,
        prometheus_text,
        replay_verified,
        client_snapshots_received: client_snaps,
        passed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each native host keys its session secrets with its own OS randomness.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn dedicated_hosts_key_session_secrets_with_os_randomness() {
        let a = DedicatedServerHost::new("a", Net::coop().dedicated());
        let b = DedicatedServerHost::new("b", Net::coop().dedicated());
        assert_ne!(a.sessions.secret_key(), [0; 32]);
        assert_ne!(a.sessions.secret_key(), b.sessions.secret_key());
    }
    use crate::presets::Net;

    #[test]
    fn dedicated_server_exports_prometheus_metrics_and_verifies_replay() {
        let rep = run_dedicated_server_smoke(&Net::coop().dedicated()).expect("dedicated smoke");
        eprintln!(
            "Dedicated server: transport={}, peers={}, ticks={}, p50/p95/p99={}/{}/{}us, snaps={}, replay_ok={}",
            rep.metrics.transport_protocol,
            rep.metrics.active_peers,
            rep.metrics.ticks_completed,
            rep.metrics.tick_p50_us,
            rep.metrics.tick_p95_us,
            rep.metrics.tick_p99_us,
            rep.client_snapshots_received,
            rep.replay_verified
        );
        assert!(rep.passed, "dedicated smoke failed: {rep:?}");
        assert!(rep.prometheus_text.contains("patina_net_active_peers 1"));
    }

    use crate::replay_evidence::verify_and_bisect_replay_with;
    use crate::replication::{InterestScope, ReplicatedState2d};
    use crate::session::{ClientSession, DEFAULT_HANDSHAKE_TIMEOUT_MS};
    use crate::traits::{AuthRefusal, ConnectionFacts, TransportSecurity, TransportStats};

    /// Hands out scripted events and records what the host sends and disconnects.
    #[derive(Default)]
    struct Scripted {
        inbound: Vec<TransportEvent>,
        sent: Vec<(PeerId, Lane, Vec<u8>)>,
        disconnected: Vec<(PeerId, String)>,
        plaintext: bool,
    }
    impl TransportAdapter for Scripted {
        fn poll(&mut self, _now_ms: u64, out: &mut Vec<TransportEvent>) {
            out.append(&mut self.inbound);
        }
        fn send(&mut self, peer: PeerId, lane: Lane, payload: &[u8]) -> Result<(), NetError> {
            self.sent.push((peer, lane, payload.to_vec()));
            Ok(())
        }
        fn disconnect(&mut self, peer: PeerId, reason: &str) {
            self.disconnected.push((peer, reason.to_owned()));
        }
        fn security(&self) -> TransportSecurity {
            if self.plaintext {
                TransportSecurity::Unencrypted {
                    reason: "test".into(),
                }
            } else {
                TransportSecurity::InProcess
            }
        }
        fn stats(&self) -> TransportStats {
            TransportStats::default()
        }
    }

    fn connected(peer: u64) -> TransportEvent {
        TransportEvent::Connected {
            peer: PeerId(peer),
            remote_label: "test".into(),
        }
    }

    fn message(peer: PeerId, lane: Lane, msg: &SessionMessage) -> TransportEvent {
        TransportEvent::Message {
            peer,
            lane,
            payload: msg.encode().unwrap(),
        }
    }

    fn move_input(tick: u64, axis_x: i8) -> Vec<u8> {
        MoveInput2d {
            tick,
            axis_x,
            axis_y: 0,
            actions: 0,
        }
        .encode()
        .unwrap()
    }

    /// A scripted client running a real `ClientSession` against the host.
    struct Player {
        peer: PeerId,
        session: ClientSession,
        /// How far into `Scripted::sent` this player has read.
        read_to: usize,
        states: u32,
    }

    impl Player {
        fn new<S: DedicatedSimHook>(host: &DedicatedServerHost<S>, peer: u64) -> Self {
            let target = host.session_target();
            Self::with_schema(peer, target.schema_hash, target)
        }

        fn with_schema(peer: u64, schema_hash: u64, target: SessionTarget) -> Self {
            Self {
                peer: PeerId(peer),
                session: ClientSession::new(
                    schema_hash,
                    target.content_hash,
                    target.mode_id,
                    b"ticket".to_vec(),
                ),
                read_to: 0,
                states: 0,
            }
        }

        fn hello(&mut self) -> Vec<TransportEvent> {
            let hello = self.session.begin_handshake([1; 16]);
            vec![
                connected(self.peer.0),
                message(self.peer, Lane::ControlReliable, &hello),
            ]
        }

        /// Read what the host sent this player since the last call; return its replies.
        fn read(&mut self, t: &Scripted) -> Vec<TransportEvent> {
            let mut replies = Vec::new();
            for (peer, _, bytes) in &t.sent[self.read_to..] {
                if *peer != self.peer {
                    continue;
                }
                if let Ok((reply, state)) = self.session.on_message(bytes, 0) {
                    if let Some((lane, msg)) = reply {
                        replies.push(message(self.peer, lane, &msg));
                    }
                    if state.is_some() {
                        self.states += 1;
                    }
                }
            }
            self.read_to = t.sent.len();
            replies
        }

        fn active(&self) -> bool {
            self.session.state == SessionState::Active
        }

        fn input(&mut self, tick: u64, axis_x: i8) -> TransportEvent {
            let frame = self
                .session
                .make_input_frame(tick, move_input(tick, axis_x))
                .expect("player is active");
            message(self.peer, Lane::InputUnreliable, &frame)
        }

        fn raw_input(&mut self, tick: u64, payload: &[u8]) -> TransportEvent {
            let frame = self
                .session
                .make_input_frame(tick, payload.to_vec())
                .expect("player is active");
            message(self.peer, Lane::InputUnreliable, &frame)
        }
    }

    /// Run handshakes before tick 1 until every player is welcomed or refused.
    fn join_before_start<S: DedicatedSimHook>(
        host: &mut DedicatedServerHost<S>,
        t: &mut Scripted,
        players: &mut [&mut Player],
    ) {
        join_at(host, t, players, 0);
    }

    fn join_at<S: DedicatedSimHook>(
        host: &mut DedicatedServerHost<S>,
        t: &mut Scripted,
        players: &mut [&mut Player],
        now_ms: u64,
    ) {
        let mut events: Vec<_> = players.iter_mut().flat_map(|p| p.hello()).collect();
        for _ in 0..4 {
            t.inbound = events;
            host.accept_pending_connections(t, now_ms);
            events = players.iter_mut().flat_map(|p| p.read(t)).collect();
        }
    }

    #[test]
    fn live_resume_cap_counts_only_dropped_disconnects() {
        let mut host = DedicatedServerHost::new("cap", Net::fps().dedicated());
        let mut t = Scripted::default();
        let mut first = Player::new(&host, 1);
        join_before_start(&mut host, &mut t, &mut [&mut first]);
        host.cleanup_peer(first.peer, Some(0));
        for id in 2..=4096 {
            t.sent.clear();
            let mut player = Player::new(&host, id);
            join_before_start(&mut host, &mut t, &mut [&mut player]);
            assert!(player.active());
            host.cleanup_peer(player.peer, Some(0));
        }
        let zero = host.metrics_snapshot(&t).to_prometheus_text();
        let mut legacy = serde_json::to_value(host.metrics_snapshot(&t)).unwrap();
        legacy
            .as_object_mut()
            .unwrap()
            .remove("resume_capacity_drops");
        let legacy: ServerMetricsSnapshot = serde_json::from_value(legacy).unwrap();
        assert_eq!(legacy, host.metrics_snapshot(&t));
        let mut extra = Player::new(&host, 4097);
        join_before_start(&mut host, &mut t, &mut [&mut extra]);
        assert!(extra.active());
        host.cleanup_peer(extra.peer, Some(1));
        host.cleanup_peer(extra.peer, Some(2)); // duplicate notification
        let snapshot = host.metrics_snapshot(&t);
        assert!(
            snapshot
                .to_prometheus_text()
                .lines()
                .any(|line| line == "patina_net_resume_capacity_drops_total 1")
        );
        assert!(
            zero.lines()
                .any(|line| line == "patina_net_resume_capacity_drops_total 0")
        );
        assert_eq!(
            serde_json::to_value(&snapshot).unwrap()["resume_capacity_drops"],
            1
        );

        // The newcomer is refused, while the oldest live record still works.
        let mut refused = Player::new(&host, 4098);
        refused
            .session
            .prepare_resume(extra.session.resume_secret.unwrap());
        join_at(&mut host, &mut t, &mut [&mut refused], 3);
        assert!(matches!(
            refused.session.last_reject,
            Some((RejectCode::ResumeInvalid, _))
        ));
        let mut resumed = Player::new(&host, 4099);
        resumed
            .session
            .prepare_resume(first.session.resume_secret.unwrap());
        join_at(&mut host, &mut t, &mut [&mut resumed], 4);
        assert!(resumed.active());
        assert_eq!(resumed.session.player_id, first.session.player_id);
        host.cleanup_peer(resumed.peer, Some(5));

        // Full at join time, but slots expire before this disconnect.
        let mut later = Player::new(&host, 4100);
        join_at(&mut host, &mut t, &mut [&mut later], 6);
        assert!(later.active());
        let deadline = host.policy.resume_ttl_ms;
        host.cleanup_peer(later.peer, Some(deadline));
        let mut retry = Player::new(&host, 4101);
        retry
            .session
            .prepare_resume(later.session.resume_secret.unwrap());
        join_at(&mut host, &mut t, &mut [&mut retry], deadline + 1);
        assert!(retry.active());
        assert_eq!(retry.session.player_id, later.session.player_id);
        assert_eq!(
            serde_json::to_value(host.metrics_snapshot(&t)).unwrap()["resume_capacity_drops"],
            1
        );
    }

    #[test]
    fn a_15s_outage_resumes_the_same_player_even_after_a_long_match() {
        // The soak's first outage came after five 10-minute profiles. Also
        // retry just before expiry to distinguish disconnect from last input.
        for (outage_ms, offline_ms) in [(5_000, 10_000), (3_000_000, 10_000), (3_000_000, 119_999)]
        {
            let mut host = DedicatedServerHost::new("resume", Net::fps().dedicated());
            let mut t = Scripted::default();
            let mut first = Player::new(&host, 1);
            join_before_start(&mut host, &mut t, &mut [&mut first]);
            let secret = first.session.resume_secret.unwrap();
            t.inbound = vec![first.input(1, 1)];
            host.step(&mut t, outage_ms);

            // QUIC's idle timeout fires 10 s into the 15 s outage. A bot
            // back 5 s after recovery has been disconnected for 10 s.
            t.inbound = vec![TransportEvent::Disconnected {
                peer: first.peer,
                reason: "idle".into(),
            }];
            let disconnected_ms = outage_ms + 10_000;
            host.step(&mut t, disconnected_ms);
            let mut resumed = Player::new(&host, 2);
            resumed.session.prepare_resume(secret);
            join_at(
                &mut host,
                &mut t,
                &mut [&mut resumed],
                disconnected_ms + offline_ms,
            );
            assert_eq!(
                resumed.session.last_reject, None,
                "outage at {outage_ms} ms"
            );
            assert!(resumed.active());
            assert_eq!(resumed.session.player_id, first.session.player_id);
            assert_eq!(resumed.session.session_id, first.session.session_id);
            assert_eq!(resumed.session.replication_epoch, 2);
            assert!(
                resumed
                    .session
                    .resume_secret
                    .is_some_and(|next| next != secret)
            );
        }
    }

    #[test]
    fn a_resume_requires_disconnect_and_expires_at_the_original_deadline() {
        let mut host = DedicatedServerHost::new("expiry", Net::fps().dedicated());
        let mut t = Scripted::default();
        let mut first = Player::new(&host, 1);
        join_before_start(&mut host, &mut t, &mut [&mut first]);
        let secret = first.session.resume_secret.unwrap();
        let mut duplicate = Player::new(&host, 2);
        duplicate.session.prepare_resume(secret);
        join_at(&mut host, &mut t, &mut [&mut duplicate], 300_000);
        assert!(matches!(
            duplicate.session.last_reject,
            Some((RejectCode::ResumeInvalid, _))
        ));
        assert_eq!(host.peer_count(), 1);

        let disconnect = || TransportEvent::Disconnected {
            peer: first.peer,
            reason: "idle".into(),
        };
        t.inbound.push(disconnect());
        host.step(&mut t, 310_000);
        let deadline = 310_000 + host.policy.resume_ttl_ms;
        // Duplicate notifications and unsuccessful handshakes cannot refresh the window.
        t.inbound.push(disconnect());
        host.step(&mut t, deadline - 2);
        let mut mismatch =
            Player::with_schema(3, host.policy.schema_hash ^ 1, host.session_target());
        mismatch.session.prepare_resume(secret);
        join_at(&mut host, &mut t, &mut [&mut mismatch], deadline - 1);
        assert!(matches!(
            mismatch.session.last_reject,
            Some((RejectCode::SchemaMismatch, _))
        ));
        let mut expired = Player::new(&host, 4);
        expired.session.prepare_resume(secret);
        join_at(&mut host, &mut t, &mut [&mut expired], deadline);
        assert!(matches!(
            expired.session.last_reject,
            Some((RejectCode::ResumeInvalid, _))
        ));
        assert_eq!(host.peer_count(), 0);
    }

    fn last_snapshot_for(t: &Scripted, peer: PeerId) -> SnapshotDelta {
        let (_, _, wire) = t
            .sent
            .iter()
            .rev()
            .find(|(p, lane, _)| *p == peer && *lane == Lane::StateUnreliable)
            .expect("snapshot sent");
        let SessionMessage::StateDelta { payload, .. } = SessionMessage::decode(wire).unwrap()
        else {
            panic!("state lane carried a non-state message");
        };
        SnapshotDelta::decode(&payload).unwrap()
    }

    fn entity_count(host: &DedicatedServerHost) -> usize {
        host.replication().entity_ids().count()
    }

    /// Inputs a version 3 frame recorded.
    fn recorded_inputs(frame: &NetReplayFrame) -> usize {
        frame
            .events
            .iter()
            .filter(|e| matches!(e, ReplayEvent::Input { .. }))
            .count()
    }

    /// The replication server keeps only its 256 most recent anomalies. Every later anomaly must
    /// still reach the integrity hook and the metrics, or a long-running server stops refusing
    /// cheaters.
    #[test]
    fn anomalies_past_the_recent_window_still_reach_the_integrity_hook() {
        let mut host = DedicatedServerHost::new("anomalies", Net::coop().dedicated());
        host.integrity = ReplayReviewIntegrityHook::new(250, 300);
        let mut t = Scripted::default();
        let (mut p1, mut p2) = (Player::new(&host, 1), Player::new(&host, 2));
        join_before_start(&mut host, &mut t, &mut [&mut p1, &mut p2]);
        let mut tick = 0;
        while host.peers.contains_key(&PeerId(2)) {
            tick += 1;
            assert!(
                tick <= 300,
                "hostile peer never refused: total {} slot {}",
                host.replication().anomalies_total,
                host.peers[&PeerId(2)].anomalies
            );
            t.inbound = vec![p2.input(tick, i8::MIN), p1.input(tick, 0)];
            host.step(&mut t, tick * 16);
        }
        assert_eq!(tick, 300, "refused at the 300th anomaly");
        assert!(t.disconnected.iter().any(|(p, _)| *p == PeerId(2)));
        assert_eq!(host.replication().anomalies_total, 300);
        assert_eq!(
            host.replication().anomalies.len(),
            crate::replication::MAX_RECENT_ANOMALIES
        );
        assert_eq!(host.replication().anomalies.back().unwrap().tick, 300);
        assert_eq!(host.metrics_snapshot(&t).anomalies_recorded, 300);
        assert_eq!(host.journal.frames.back().unwrap().telemetry.anomalies, 1);
    }

    #[test]
    fn refused_and_disconnected_peers_despawn_avatars_and_free_replication_state() {
        let mut host = DedicatedServerHost::new("cleanup", Net::coop().dedicated());
        let mut t = Scripted::default();
        let (mut p1, mut p2) = (Player::new(&host, 1), Player::new(&host, 2));
        join_before_start(&mut host, &mut t, &mut [&mut p1, &mut p2]);
        assert!(p1.active() && p2.active());
        host.step(&mut t, 0);
        let hostile = host.peers[&PeerId(2)].entity.unwrap();
        assert_eq!(host.replication().peer_count(), 2);
        assert!(
            last_snapshot_for(&t, PeerId(1))
                .upserts
                .iter()
                .any(|e| e.id == hostile)
        );

        // i8::MIN axes are anomalies; the review hook refuses the session after 8.
        let mut tick = 1;
        while host.peers.contains_key(&PeerId(2)) {
            tick += 1;
            assert!(tick < 40, "hostile peer never refused");
            t.inbound = vec![p2.input(tick, i8::MIN)];
            host.step(&mut t, tick * 16);
        }
        assert!(t.disconnected.iter().any(|(p, _)| *p == PeerId(2)));
        assert_eq!(host.replication().peer_count(), 1);
        assert!(host.replication().entity(hostile).is_none());
        // Without client acks every snapshot is full, so a despawn shows as absence.
        let snap = last_snapshot_for(&t, PeerId(1));
        assert!(
            snap.removes.contains(&hostile)
                || (snap.baseline_tick == 0 && snap.upserts.iter().all(|e| e.id != hostile)),
            "{snap:?}"
        );

        // The transport's own Disconnected for the refused peer is a no-op.
        t.inbound = vec![TransportEvent::Disconnected {
            peer: PeerId(2),
            reason: "closed".into(),
        }];
        host.step(&mut t, 1000);
        assert_eq!(host.peer_count(), 1);

        let mut kicked = Player::new(&host, 3);
        kicked
            .session
            .prepare_resume(p2.session.resume_secret.unwrap());
        join_at(&mut host, &mut t, &mut [&mut kicked], 1001);
        assert!(matches!(
            kicked.session.last_reject,
            Some((RejectCode::ResumeInvalid, _))
        ));

        t.inbound = vec![TransportEvent::Disconnected {
            peer: PeerId(1),
            reason: "closed".into(),
        }];
        host.step(&mut t, 1016);
        assert_eq!(host.replication().peer_count(), 0);
        assert_eq!(host.peer_count(), 0);
        assert_eq!(host.sessions.peer_state(PeerId(1)), SessionState::Closed);
        assert!(verify_and_bisect_replay(&host.journal).verified);
    }

    /// Connections that never finish the handshake are dropped once their deadline passes,
    /// so they cannot hold every slot; a real player then joins.
    #[test]
    fn stalled_handshakes_are_disconnected_and_free_their_slots() {
        let mut host = DedicatedServerHost::new("stalled", Net::coop().dedicated());
        let mut t = Scripted {
            inbound: vec![connected(7), connected(8)],
            ..Scripted::default()
        };
        host.accept_pending_connections(&mut t, 1_000);
        host.accept_pending_connections(&mut t, 1_000 + DEFAULT_HANDSHAKE_TIMEOUT_MS - 1);
        assert!(t.disconnected.is_empty(), "dropped before the deadline");
        host.accept_pending_connections(&mut t, 1_000 + DEFAULT_HANDSHAKE_TIMEOUT_MS);
        let mut dropped: Vec<_> = t
            .disconnected
            .iter()
            .map(|(p, r)| (p.0, r.as_str()))
            .collect();
        dropped.sort_unstable();
        assert_eq!(
            dropped,
            [
                (7, "session handshake timed out"),
                (8, "session handshake timed out")
            ]
        );
        assert_eq!(host.sessions.handshake_timeouts, 2);
        assert_eq!(host.sessions.peer_state(PeerId(7)), SessionState::Closed);

        // A player who completes the handshake in time is never expired.
        let mut p1 = Player::new(&host, 1);
        join_before_start(&mut host, &mut t, &mut [&mut p1]);
        assert!(p1.active());
        host.step(&mut t, 60_000);
        assert_eq!(host.peer_count(), 1);
        assert_eq!(t.disconnected.len(), 2);
    }

    /// Without OS randomness the host refuses every player instead of keying resume secrets
    /// with something guessable.
    #[test]
    fn a_host_without_randomness_refuses_every_player() {
        let mut host = DedicatedServerHost::with_key_source(
            "no-entropy",
            Net::coop().dedicated(),
            BuiltInMoveSim::for_replay(),
            Err("no randomness".into()),
        );
        assert_eq!(host.refusal_reason(), Some("no randomness"));
        let mut t = Scripted {
            inbound: vec![connected(1)],
            ..Scripted::default()
        };
        host.accept_pending_connections(&mut t, 0);
        assert_eq!(
            t.disconnected,
            vec![(PeerId(1), "no randomness".to_owned())]
        );
        assert_eq!(host.sessions.peer_state(PeerId(1)), SessionState::Closed);
        assert_eq!(
            DedicatedServerHost::new("ok", Net::coop().dedicated()).refusal_reason(),
            None
        );
    }

    /// The replay journal records the session clients join, not placeholder hashes.
    #[test]
    fn the_replay_journal_header_names_the_session() {
        let mut preset = Net::coop().dedicated();
        preset.schema_hash = 0x5EED_0001_2345_6789;
        let host = DedicatedServerHost::new("journal", preset);
        let target = host.session_target();
        let journal = &host.journal;
        assert_eq!(journal.schema_hash, 0x5EED_0001_2345_6789);
        assert_eq!(journal.schema_hash, target.schema_hash);
        assert_eq!(journal.content_hash, target.content_hash);
        assert_eq!(journal.protocol_version, host.policy.protocol_version);
    }

    #[test]
    fn accept_pending_connections_keeps_early_inputs_for_tick_one() {
        let mut host = DedicatedServerHost::new("early", Net::coop().dedicated());
        let mut t = Scripted::default();
        let mut p1 = Player::new(&host, 1);
        join_before_start(&mut host, &mut t, &mut [&mut p1]);
        t.inbound = vec![p1.input(1, 127)];
        host.accept_pending_connections(&mut t, 0);
        let entity = host.peers[&PeerId(1)].entity.unwrap();
        let before = host.replication().entity(entity).unwrap().pos_x_q64;
        host.step(&mut t, 16);
        assert_ne!(host.replication().entity(entity).unwrap().pos_x_q64, before);
        assert_eq!(recorded_inputs(&host.journal.frames[0]), 1);
    }

    #[test]
    fn late_joiners_and_leavers_replay_and_survive_journal_eviction() {
        let mut preset = Net::coop().dedicated();
        preset.max_players = 4;
        let mut host = DedicatedServerHost::new("late", preset);
        host.journal.max_frames = 8;
        let mut t = Scripted::default();
        let mut p1 = Player::new(&host, 1);
        let mut p2 = Player::new(&host, 2);
        let mut p3 = Player::new(&host, 3);
        join_before_start(&mut host, &mut t, &mut [&mut p1]);
        host.step(&mut t, 0);
        let start = host.journal.initial_checkpoint.clone();
        for tick in 2..=30u64 {
            let mut events = vec![p1.input(tick, 90)];
            events.extend(p1.read(&t));
            match tick {
                5 => events.extend(p2.hello()),
                24 => events.extend(p3.hello()),
                21 => events.push(TransportEvent::Disconnected {
                    peer: PeerId(2),
                    reason: "left".into(),
                }),
                _ => {}
            }
            for (player, axis) in [(&mut p2, -60), (&mut p3, 40)] {
                let replies = player.read(&t);
                if tick < 21 || player.peer == PeerId(3) {
                    events.extend(replies);
                    if player.active() {
                        events.push(player.input(tick, axis));
                    }
                }
            }
            t.inbound = events;
            host.step(&mut t, tick * 16);
            let result = verify_and_bisect_replay(&host.journal);
            assert!(result.verified, "tick {tick}: {result:?}");
        }
        assert!(p3.active());
        // Eviction moved the start up to a checkpoint past peer 2's join and leave.
        assert!(
            host.journal.frames.len() <= 8,
            "{}",
            host.journal.frames.len()
        );
        assert_ne!(host.journal.initial_checkpoint, start);
        let joined = |peer: PeerId| {
            host.journal.frames.iter().any(|f| {
                f.events
                    .iter()
                    .any(|e| matches!(e, ReplayEvent::Join { peer: p, .. } if *p == peer))
            })
        };
        assert!(joined(PeerId(3)) && !joined(PeerId(2)));
        let parsed =
            NetReplayJournal::from_json_str(&host.journal.to_json_string().unwrap()).unwrap();
        assert!(verify_and_bisect_replay(&parsed).verified);
    }

    #[test]
    fn exhausted_entity_ids_refuse_the_player_instead_of_reusing_one() {
        let mut host = DedicatedServerHost::new("ids", Net::coop().dedicated());
        host.sim.exhaust_entity_ids();
        let mut t = Scripted::default();
        let mut p9 = Player::new(&host, 9);
        join_before_start(&mut host, &mut t, &mut [&mut p9]);
        assert_eq!(host.peer_count(), 0);
        assert_eq!(entity_count(&host), 0);
        assert_eq!(
            p9.session.last_reject.as_ref().map(|r| r.0),
            Some(RejectCode::ServerFull)
        );
        assert_eq!(
            t.disconnected,
            vec![(
                PeerId(9),
                "rejected: server_full: no free replicated entity ID".to_owned()
            )]
        );
    }

    #[test]
    fn inputs_before_the_handshake_are_dropped_and_spawn_nothing() {
        let mut host = DedicatedServerHost::new("early-input", Net::coop().dedicated());
        let frame = SessionMessage::InputFrame {
            seq: 1,
            tick: 1,
            payload: move_input(1, 127),
        };
        let mut t = Scripted {
            inbound: vec![
                connected(1),
                message(PeerId(1), Lane::InputUnreliable, &frame),
                // A bare movement packet, as hosts accepted before sessions were wired in.
                TransportEvent::Message {
                    peer: PeerId(1),
                    lane: Lane::InputUnreliable,
                    payload: move_input(2, 127),
                },
            ],
            ..Default::default()
        };
        host.step(&mut t, 16);
        assert_eq!(host.peer_count(), 0);
        assert_eq!(entity_count(&host), 0);
        assert!(host.sessions.dropped_pre_active >= 1);
        assert!(t.sent.is_empty(), "{:?}", t.sent);
        assert_eq!(recorded_inputs(&host.journal.frames[0]), 0);
    }

    struct RefuseAll;
    impl Authenticator for RefuseAll {
        fn verify(
            &mut self,
            _ticket: &[u8],
            _facts: &ConnectionFacts,
        ) -> Result<PlayerId, AuthRefusal> {
            Err(AuthRefusal {
                code: "banned",
                message: "ticket refused by the game".into(),
            })
        }
    }

    #[test]
    fn wrong_schema_refused_tickets_and_plaintext_are_rejected_and_disconnected() {
        let preset = Net::coop().dedicated();
        let cases = [
            ("schema", "rejected: schema_mismatch: "),
            (
                "ticket",
                "rejected: auth_refused: ticket refused by the game",
            ),
            ("plaintext", "rejected: unencrypted_refused: "),
        ];
        for (name, reason) in cases {
            let mut host = DedicatedServerHost::new(name, preset.clone());
            if name == "ticket" {
                host = host.with_authenticator(Box::new(RefuseAll));
            }
            let mut t = Scripted {
                plaintext: name == "plaintext",
                ..Default::default()
            };
            let mut player = if name == "schema" {
                Player::with_schema(1, 0xBAD, host.session_target())
            } else {
                Player::new(&host, 1)
            };
            join_before_start(&mut host, &mut t, &mut [&mut player]);
            assert_eq!(player.session.state, SessionState::Failed, "{name}");
            assert_eq!(host.peer_count(), 0, "{name}");
            assert_eq!(entity_count(&host), 0, "{name}");
            assert_eq!(t.disconnected.len(), 1, "{name}");
            assert!(
                t.disconnected[0].1.starts_with(reason),
                "{name}: {:?}",
                t.disconnected
            );
        }

        // A preset that allows plaintext admits the same peer.
        let mut open = preset;
        open.allow_unencrypted_transport = true;
        let mut host = DedicatedServerHost::new("plaintext-allowed", open);
        let mut t = Scripted {
            plaintext: true,
            ..Default::default()
        };
        let mut player = Player::new(&host, 1);
        join_before_start(&mut host, &mut t, &mut [&mut player]);
        assert!(player.active());
    }

    /// UDP can deliver a later input first. A tick's inputs are applied in a fixed order, so
    /// the same inputs give the same state however they arrived, and the journal replays.
    #[test]
    fn reordered_inputs_within_a_tick_give_the_same_state_and_replay() {
        let run = |reverse: bool| {
            let mut host = DedicatedServerHost::new("reorder", Net::coop().dedicated());
            let mut t = Scripted::default();
            let mut p1 = Player::new(&host, 1);
            join_before_start(&mut host, &mut t, &mut [&mut p1]);
            let mut inputs = vec![p1.input(1, 127), p1.input(2, -30)];
            if reverse {
                inputs.reverse();
            }
            t.inbound = inputs;
            host.step(&mut t, 16);
            assert_eq!(recorded_inputs(&host.journal.frames[0]), 2);
            let result = verify_and_bisect_replay(&host.journal);
            assert!(result.verified, "{result:?}");
            host.journal.frames[0].server_checksum.clone()
        };
        assert_eq!(run(false), run(true));
    }

    #[test]
    fn welcome_names_the_avatar_and_replayed_inputs_are_dropped() {
        let mut host = DedicatedServerHost::new("welcome", Net::coop().dedicated());
        let mut t = Scripted::default();
        let mut p1 = Player::new(&host, 1);
        join_before_start(&mut host, &mut t, &mut [&mut p1]);
        let avatar = host.peers[&PeerId(1)].entity.unwrap();
        assert_eq!(p1.session.controlled_entity, Some(avatar));

        // The same input frame twice: the session's replay window drops the copy.
        let input = p1.input(1, 127);
        t.inbound = vec![input.clone(), input];
        host.step(&mut t, 16);
        assert_eq!(host.sessions.dropped_replays, 1);
        assert_eq!(recorded_inputs(&host.journal.frames[0]), 1);

        // Snapshots arrive as StateDelta messages the client's session accepts.
        let _ = p1.read(&t);
        assert_eq!(p1.states, 1);
        assert!(
            last_snapshot_for(&t, PeerId(1))
                .upserts
                .iter()
                .any(|e| e.id == avatar)
        );
    }

    /// A game's own simulation: opaque 8-byte inputs `[op, amount, 0...]`, a PRNG stepped each
    /// tick, no controlled entity, and anomalies from inputs (`amount` 255) and from the step
    /// (after `op` 3).
    #[derive(Default)]
    struct Arena {
        rng: u64,
        players: BTreeMap<PeerId, (PlayerId, u32, bool)>,
    }

    impl DedicatedSimHook for Arena {
        fn sim_id(&self) -> &str {
            "test.counter-arena.v1"
        }
        fn admit(
            &mut self,
            peer: PeerId,
            player: PlayerId,
            _tick: u64,
        ) -> Result<Option<ReplicatedId>, AssignRefusal> {
            if self.players.len() >= 3 {
                return Err(AssignRefusal {
                    code: RejectCode::ServerFull,
                    detail: "arena full".into(),
                });
            }
            self.players.insert(peer, (player, 0, false));
            Ok(None)
        }
        fn remove(&mut self, peer: PeerId, _tick: u64) {
            self.players.remove(&peer);
        }
        fn apply_input(
            &mut self,
            peer: PeerId,
            input_tick: u64,
            payload: &[u8],
            _tick: u64,
            anomalies: &mut Vec<AnomalyEvent>,
        ) -> SimInputOutcome {
            let (Some((player, score, cheat)), [op, amount, 0, 0, 0, 0, 0, 0]) =
                (self.players.get_mut(&peer), payload)
            else {
                return SimInputOutcome::Ignored;
            };
            match op {
                1 => *score = score.wrapping_add(u32::from(*amount)),
                3 => *cheat = true,
                _ => return SimInputOutcome::Ignored,
            }
            if *amount == 255 {
                anomalies.push(AnomalyEvent {
                    player: *player,
                    tick: input_tick,
                    code: "arena_amount",
                    detail: "amount out of range".into(),
                });
            }
            SimInputOutcome::Applied
        }
        fn step_tick(&mut self, tick: u64, anomalies: &mut Vec<AnomalyEvent>) {
            self.rng ^= self.rng << 13 ^ tick;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            for (i, (player, score, cheat)) in self.players.values_mut().enumerate() {
                let shift = u32::try_from(i).unwrap() * 2;
                *score = score.wrapping_add(u32::try_from((self.rng >> shift) & 3).unwrap());
                if *cheat {
                    anomalies.push(AnomalyEvent {
                        player: *player,
                        tick,
                        code: "arena_cheat",
                        detail: "flagged by the step".into(),
                    });
                }
            }
        }
        fn snapshot_for(&mut self, peer: PeerId, _tick: u64) -> Option<Vec<u8>> {
            self.players.get(&peer).map(|p| p.1.to_le_bytes().to_vec())
        }
        fn state_checksum(&self, tick: u64) -> String {
            let mut raw = tick.to_le_bytes().to_vec();
            raw.extend_from_slice(&self.capture_checkpoint().unwrap());
            engine_core::digest::sha256_hex(&raw)
        }
        fn capture_checkpoint(&self) -> Result<Vec<u8>, NetError> {
            let mut w = self.rng.to_le_bytes().to_vec();
            for (peer, (player, score, cheat)) in &self.players {
                w.extend_from_slice(&peer.0.to_le_bytes());
                w.extend_from_slice(&player.0.to_le_bytes());
                w.extend_from_slice(&score.to_le_bytes());
                w.push(u8::from(*cheat));
            }
            Ok(w)
        }
        fn restore_checkpoint(&mut self, bytes: &[u8]) -> Result<(), NetError> {
            let bad = || NetError::Malformed {
                reason: "bad arena checkpoint".into(),
            };
            let (rng, rest) = bytes.split_first_chunk::<8>().ok_or_else(bad)?;
            if rest.len() % 21 != 0 {
                return Err(bad());
            }
            self.rng = u64::from_le_bytes(*rng);
            self.players = rest
                .chunks(21)
                .map(|c| {
                    let u64_at = |at: usize| u64::from_le_bytes(c[at..at + 8].try_into().unwrap());
                    let score = u32::from_le_bytes(c[16..20].try_into().unwrap());
                    (PeerId(u64_at(0)), (PlayerId(u64_at(8)), score, c[20] == 1))
                })
                .collect();
            Ok(())
        }
    }

    /// A game simulation runs on the host and its version 3 journal replays and bisects:
    /// opaque inputs, a mid-match join, a refusal over an input and one over the step, and
    /// eviction past `max_frames`, through a JSON round trip.
    #[test]
    fn a_game_simulation_records_a_journal_that_replays_and_bisects() {
        let mut preset = Net::coop().dedicated();
        preset.max_players = 4;
        let mut host = DedicatedServerHost::with_sim("arena", preset, Arena::default());
        host.integrity = ReplayReviewIntegrityHook::new(1, 1);
        host.journal.max_frames = 32;
        let start = host.journal.initial_checkpoint.clone();
        let mut t = Scripted::default();
        let (mut p1, mut p2, mut p3) = (
            Player::new(&host, 1),
            Player::new(&host, 2),
            Player::new(&host, 3),
        );
        join_before_start(&mut host, &mut t, &mut [&mut p1, &mut p2]);
        assert!(p1.active() && p2.active());
        assert_eq!(p1.session.controlled_entity, None);
        for tick in 1..=200u64 {
            let mut events = Vec::new();
            for p in [&mut p1, &mut p2, &mut p3] {
                events.extend(p.read(&t));
            }
            if tick == 100 {
                events.extend(p3.hello());
            }
            let small = u8::try_from(tick % 7).unwrap();
            let p2_op = if tick == 120 { 3 } else { 1 };
            let p3_amount = if tick == 150 { 255 } else { 1 };
            for (p, op, amount) in [
                (&mut p1, 1, small),
                (&mut p2, p2_op, 2),
                (&mut p3, 1, p3_amount),
            ] {
                if p.active() {
                    events.push(p.raw_input(tick, &[op, amount, 0, 0, 0, 0, 0, 0]));
                }
            }
            t.inbound = events;
            host.step(&mut t, tick * 16);
            let result =
                verify_and_bisect_replay_with(&host.journal, &mut Arena::default()).unwrap();
            assert!(result.verified, "tick {tick}: {result:?}");
        }
        let refused: Vec<u64> = t.disconnected.iter().map(|(p, _)| p.0).collect();
        assert_eq!(refused, [2, 3]);
        assert_eq!(host.peer_ids(), [PeerId(1)]);
        assert!(host.journal.frames.len() <= 32);
        assert_ne!(host.journal.initial_checkpoint, start);
        assert_eq!(host.journal_error(), None);

        let parsed =
            NetReplayJournal::from_json_str(&host.journal.to_json_string().unwrap()).unwrap();
        let clean = verify_and_bisect_replay_with(&parsed, &mut Arena::default()).unwrap();
        assert!(clean.verified, "{clean:?}");
        assert_eq!(
            clean.ticks_verified,
            u64::try_from(parsed.frames.len()).unwrap()
        );
        let mut tampered = parsed.clone();
        let frame = tampered.frames.iter_mut().find(|f| f.tick == 180).unwrap();
        frame.server_checksum = "tampered".into();
        let bisect = verify_and_bisect_replay_with(&tampered, &mut Arena::default()).unwrap();
        assert_eq!(bisect.first_divergent_tick, Some(180));
        assert!(!bisect.culprit_events.is_empty());
        assert!(matches!(
            verify_and_bisect_replay_with(&parsed, &mut BuiltInMoveSim::for_replay()),
            Err(NetError::Rejected {
                code: "sim_id_mismatch",
                ..
            })
        ));
        let without_sim = verify_and_bisect_replay(&parsed);
        assert!(!without_sim.verified && without_sim.unverifiable.is_some());
    }

    fn large_world() -> BuiltInMoveSim {
        world_until(1900)
    }

    fn world_until(end: u32) -> BuiltInMoveSim {
        let mut sim = BuiltInMoveSim::new(128.0, 64);
        for id in 100..end {
            sim.replication_mut()
                .upsert_entity(ReplicatedState2d::from_pixels(
                    ReplicatedId(id),
                    [256.0, 64.0],
                    [0.0, 0.0],
                    1,
                    0,
                    None,
                    InterestScope::SpatialPublic,
                ));
        }
        sim
    }

    #[test]
    fn repeated_large_world_edits_keep_replay_history() {
        let sim = large_world();
        let size = sim.capture_checkpoint().unwrap().len();
        assert!(size > 48_000);
        let mut host = DedicatedServerHost::with_sim("edits", Net::coop().dedicated(), sim);
        let mut t = Scripted::default();
        let mut p = Player::new(&host, 1);
        join_before_start(&mut host, &mut t, &mut [&mut p]);
        for tick in 1..=24 {
            host.edit_sim(|sim| {
                sim.replication_mut()
                    .entity_mut(ReplicatedId(1020))
                    .unwrap()
                    .pos_x_q64 += 1;
            });
            t.inbound = vec![p.input(tick, 50)];
            host.step(&mut t, tick * 16);
        }
        let json = host.journal.to_json_string().unwrap();
        let loaded = NetReplayJournal::from_json_str(&json).unwrap();
        let result = verify_and_bisect_replay(&loaded);
        eprintln!(
            "checkpoint={size} frames={} restarts={} verified_ticks={} bundle_bytes={}",
            loaded.frames.len(),
            host.journal_restarts(),
            result.ticks_verified,
            json.len()
        );
        assert_eq!(host.journal_error(), None);
        assert_eq!(host.journal_restarts(), 0);
        assert_eq!(loaded.frames.len(), 24);
        assert_eq!(loaded.format_version, 4);
        assert!(result.verified && result.ticks_verified == 24, "{result:?}");
        // This fixture admits only avatar 1. The v1 and v2 journals must match
        // byte for byte apart from their declared simulation ID.
        let mut legacy = loaded.clone();
        legacy.sim_id = crate::LEGACY_MOVE2D_SIM_ID.into();
        assert!(verify_and_bisect_replay(&legacy).verified);
        assert_eq!(
            engine_core::digest::sha256_hex(legacy.to_json_string().unwrap().as_bytes()),
            "2d4402a6d7d4f76614afb6187c0277d547f865c2a44b25e9e8511a6bbdcb5620"
        );
        assert_eq!(
            legacy.canonical_bundle_digest(),
            "76f533cc2ca6ebade8549a6f89832691ff1bfa453e5d5c3fb366f2c830a4f695"
        );
        assert_eq!(
            engine_core::digest::sha256_hex(json.as_bytes()),
            "f8a621dabc990206498f0755faf7677b0215510f88ecc18f5f751ede7a896e85"
        );
        let digest = loaded.canonical_bundle_digest();
        assert_eq!(
            digest,
            "85c0ecf1e9d27e535dd2f48076464f89f998c8925ed157fc1e46e5c849da07fb"
        );
        let mut changed = loaded.clone();
        changed.max_frames -= 1;
        assert_ne!(changed.canonical_bundle_digest(), digest);
        changed = loaded.clone();
        changed.impairment_profile = NetProfile::WifiJitter;
        assert_ne!(changed.canonical_bundle_digest(), digest);
        changed = loaded.clone();
        changed.format_version = 3;
        assert!(NetReplayJournal::from_json_str(&changed.to_json_string().unwrap()).is_err());
        changed = loaded;
        let ReplayEvent::Patch { delta } = &mut changed.frames[1].events[0] else {
            panic!("expected an edit patch")
        };
        let mut raw = crate::sim_hook::decode_b64(delta).unwrap();
        *raw.last_mut().unwrap() ^= 1;
        *delta = encode_b64(&raw);
        assert_ne!(changed.canonical_bundle_digest(), digest);
        assert!(verify_and_bisect_replay(&changed).unverifiable.is_some());
        changed.frames[1].events[0] = ReplayEvent::Patch {
            delta: "bogus".into(),
        };
        assert!(NetReplayJournal::from_json_str(&changed.to_json_string().unwrap()).is_err());
    }

    fn replace_entity(sim: &mut BuiltInMoveSim, remove: u32, add: u32) {
        let mut state = *sim.replication().entity(ReplicatedId(remove)).unwrap();
        sim.replication_mut().despawn_entity(state.id);
        state.id = ReplicatedId(add);
        sim.replication_mut().upsert_entity(state);
    }

    #[test]
    fn shifted_entities_in_one_edit_retain_history_and_player_inputs() {
        let mut host =
            DedicatedServerHost::with_sim("shift", Net::coop().dedicated(), world_until(3300));
        let mut t = Scripted::default();
        let mut p = Player::new(&host, 1);
        join_before_start(&mut host, &mut t, &mut [&mut p]);
        for tick in 1..=5 {
            if tick == 2 {
                host.edit_sim(|sim| replace_entity(sim, 100, 3300));
            } else if tick == 4 {
                host.edit_sim(|sim| replace_entity(sim, 3300, 100));
            }
            t.inbound = vec![p.input(tick, 50)];
            host.step(&mut t, tick * 16);
            assert_eq!(host.journal_error(), None);
            assert_eq!(
                host.journal_restarts(),
                0,
                "unexpected restart at tick {tick}"
            );
        }
        let json = host.journal.to_json_string().unwrap();
        let loaded = NetReplayJournal::from_json_str(&json).unwrap();
        assert_eq!(loaded.format_version, 4);
        assert_eq!(loaded.frames.len(), 5);
        for frame in [&loaded.frames[1], &loaded.frames[3]] {
            assert!(matches!(
                frame.events.as_slice(),
                [
                    ReplayEvent::Patch { .. },
                    ReplayEvent::Patch { .. },
                    ReplayEvent::Input { .. }
                ]
            ));
        }
        let result = verify_and_bisect_replay(&loaded);
        assert!(result.verified && result.ticks_verified == 5, "{result:?}");
        // Only avatar 1 joins, so v1 and v2 record the same bytes apart from the
        // simulation ID: the v1 journal keeps its original goldens.
        let mut legacy = loaded.clone();
        legacy.sim_id = crate::LEGACY_MOVE2D_SIM_ID.into();
        assert!(verify_and_bisect_replay(&legacy).verified);
        assert_eq!(
            engine_core::digest::sha256_hex(legacy.to_json_string().unwrap().as_bytes()),
            "80688a11060265189e5755e8e342efe832b93597c292fa691e2ed5d602e1b23d"
        );
        assert_eq!(
            legacy.canonical_bundle_digest(),
            "85f1cadc099f3146bbbeb8df2d277d0d2f1fd2cd26a97ce619c211955932bdda"
        );
        assert_eq!(
            engine_core::digest::sha256_hex(json.as_bytes()),
            "a7e6563cfa7ebc09d8502de82bd8c386f83e93cca8b76e5f191bb32b8b80168f"
        );
        assert_eq!(
            loaded.canonical_bundle_digest(),
            "4d8e6f6b171206acedf717ff5a80afc00ded38fa7ac280cde97cf33c591e3a29"
        );
        let mut changed = loaded;
        let ReplayEvent::Patch { delta } = &mut changed.frames[1].events[1] else {
            panic!("expected the insertion patch")
        };
        let mut bytes = crate::sim_hook::decode_b64(delta).unwrap();
        bytes[0] ^= 1;
        *delta = encode_b64(&bytes);
        assert!(verify_and_bisect_replay(&changed).unverifiable.is_some());
    }

    #[test]
    fn shifted_edit_needs_both_patches_to_fit_and_the_builtin_format() {
        let mut sim = world_until(3300);
        let before = sim.capture_checkpoint().unwrap();
        replace_entity(&mut sim, 100, 3300);
        let after = sim.capture_checkpoint().unwrap();
        assert_eq!(before.len(), after.len());
        let encode =
            |id, remaining| ReplayEvent::world_edit(id, Some(&before), &after, remaining).unwrap();
        let (first, second) = encode(sim.sim_id(), MAX_REPLAY_FRAME_EVENT_BYTES);
        let required = first.cost().checked_add(second.unwrap().cost()).unwrap();
        assert!(encode(sim.sim_id(), required).1.is_some());
        for (id, room) in [
            (sim.sim_id(), required - 1),
            ("game.custom.v1", MAX_REPLAY_FRAME_EVENT_BYTES),
        ] {
            let (event, next) = encode(id, room);
            assert!(matches!(event, ReplayEvent::Restore { .. }));
            assert!(event.cost() > room && next.is_none());
        }
    }

    /// The split never removes a player's avatar to build its midpoint: replacing the avatar
    /// itself keeps the ordinary restart, and the restarted journal still verifies.
    #[test]
    fn replacing_a_players_avatar_restarts_instead_of_splitting() {
        let mut host =
            DedicatedServerHost::with_sim("shift", Net::coop().dedicated(), world_until(3300));
        let mut t = Scripted::default();
        let mut p = Player::new(&host, 1);
        join_before_start(&mut host, &mut t, &mut [&mut p]);
        let avatar = host.sim.controlled_entity(p.peer).unwrap();
        // The avatar sorts first, so replacing it shifts every world entity.
        assert_eq!(host.sim.replication().entity_ids().next(), Some(avatar));
        for tick in 1..=5 {
            if tick == 2 {
                host.edit_sim(|sim| replace_entity(sim, avatar.0, 3300));
            }
            t.inbound = vec![p.input(tick, 50)];
            host.step(&mut t, tick * 16);
        }
        assert_eq!(host.journal_error(), None);
        assert_eq!(host.journal_restarts(), 1);
        let loaded =
            NetReplayJournal::from_json_str(&host.journal.to_json_string().unwrap()).unwrap();
        assert!(loaded.frames.iter().all(|f| {
            f.events
                .iter()
                .filter(|e| matches!(e, ReplayEvent::Patch { .. }))
                .count()
                < 2
        }));
        let result = verify_and_bisect_replay(&loaded);
        assert!(result.verified, "{result:?}");
    }

    #[test]
    fn shifted_edits_still_verify_after_checkpoint_eviction() {
        let mut host =
            DedicatedServerHost::with_sim("shift", Net::coop().dedicated(), world_until(3300));
        host.journal.max_frames = 4;
        let mut t = Scripted::default();
        for tick in 1..=10 {
            let (remove, add) = if tick % 2 == 1 {
                (100, 3300)
            } else {
                (3300, 100)
            };
            host.edit_sim(|sim| replace_entity(sim, remove, add));
            host.step(&mut t, tick * 16);
        }
        assert_eq!(host.journal_restarts(), 0);
        let loaded =
            NetReplayJournal::from_json_str(&host.journal.to_json_string().unwrap()).unwrap();
        assert_eq!(loaded.frames.front().unwrap().tick, 7);
        let result = verify_and_bisect_replay(&loaded);
        assert!(result.verified && result.ticks_verified == 4, "{result:?}");
    }

    #[test]
    fn two_edits_in_a_frame_replay_in_order_after_checkpoint_eviction() {
        let mut host =
            DedicatedServerHost::with_sim("evict", Net::coop().dedicated(), large_world());
        host.journal.max_frames = 4;
        let mut t = Scripted::default();
        for tick in 1..=10 {
            host.edit_sim(|s| s.replication_mut().despawn_entity(ReplicatedId(800)));
            host.edit_sim(|s| {
                s.replication_mut()
                    .upsert_entity(ReplicatedState2d::from_pixels(
                        ReplicatedId(800),
                        [32.0, 64.0],
                        [0.0, 0.0],
                        1,
                        0,
                        None,
                        InterestScope::SpatialPublic,
                    ))
            });
            host.step(&mut t, tick * 16);
        }
        assert_eq!(host.journal_restarts(), 0);
        let loaded =
            NetReplayJournal::from_json_str(&host.journal.to_json_string().unwrap()).unwrap();
        assert_eq!(loaded.frames.front().unwrap().tick, 7);
        assert!(loaded.frames.iter().all(|f| matches!(
            f.events.as_slice(),
            [ReplayEvent::Patch { .. }, ReplayEvent::Patch { .. }]
        )));
        let result = verify_and_bisect_replay(&loaded);
        assert!(result.verified && result.ticks_verified == 4, "{result:?}");
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    #[ignore = "measurement: cargo test --release -p engine_net --lib large_world_edit_cost -- --ignored --nocapture"]
    fn large_world_edit_cost() {
        measure_edit_cost("sparse", large_world(), |sim, _| {
            sim.replication_mut()
                .entity_mut(ReplicatedId(1020))
                .unwrap()
                .pos_x_q64 += 1;
        });
        measure_edit_cost("shift", world_until(3300), |sim, tick| {
            let (remove, add) = if tick % 2 == 1 {
                (100, 3300)
            } else {
                (3300, 100)
            };
            replace_entity(sim, remove, add);
        });
    }

    #[cfg(not(target_family = "wasm"))]
    fn measure_edit_cost(
        label: &str,
        sim: BuiltInMoveSim,
        edit: impl Fn(&mut BuiltInMoveSim, u64),
    ) {
        let mut host = DedicatedServerHost::with_sim("cost", Net::coop().dedicated(), sim);
        let mut t = Scripted::default();
        let mut samples = Vec::new();
        for tick in 1..=544 {
            let start = std::time::Instant::now();
            host.edit_sim(|sim| edit(sim, tick));
            let elapsed = start.elapsed().as_micros();
            if tick > 32 {
                samples.push(elapsed);
            }
            host.step(&mut t, tick * 16);
        }
        samples.sort_unstable();
        let pct = [50, 95, 99].map(|q| samples[(samples.len() - 1) * q / 100]);
        let events = &host.journal.frames[0].events;
        eprintln!(
            "{label} edit_sim us p50/p95/p99={pct:?} event cost={} frames={} restarts={}",
            events.iter().map(ReplayEvent::cost).sum::<usize>(),
            host.journal.frames.len(),
            host.journal_restarts()
        );
        assert_eq!(host.journal.frames.len(), 544);
        assert!(verify_and_bisect_replay(&host.journal).verified);
    }

    /// A tick that records more than [`MAX_REPLAY_FRAME_EVENT_BYTES`] restarts the journal
    /// from the state after it; play goes on and the journal still replays.
    #[test]
    fn a_tick_over_the_frame_cap_restarts_the_journal() {
        let mut host = DedicatedServerHost::new("restart", Net::coop().dedicated());
        let mut t = Scripted::default();
        let mut p1 = Player::new(&host, 1);
        join_before_start(&mut host, &mut t, &mut [&mut p1]);
        t.inbound = vec![p1.input(1, 127)];
        host.step(&mut t, 16);
        assert_eq!(host.journal.frames.len(), 1);
        // A world edit of 1,800 entities records a checkpoint of about 91 KB in base64.
        host.edit_sim(|sim| {
            for id in 100..1900u32 {
                sim.replication_mut()
                    .upsert_entity(ReplicatedState2d::from_pixels(
                        ReplicatedId(id),
                        [f32::from(u16::try_from(id).unwrap()), 8.0],
                        [0.0, 0.0],
                        1,
                        0,
                        None,
                        InterestScope::SpatialPublic,
                    ));
            }
        });
        t.inbound = vec![p1.input(2, 60)];
        host.step(&mut t, 32);
        assert_eq!(host.journal_restarts(), 1);
        assert!(host.journal.frames.is_empty());
        for tick in 3..11 {
            t.inbound = vec![p1.input(tick, -40)];
            host.step(&mut t, tick * 16);
        }
        assert_eq!(host.journal.frames.front().map(|f| f.tick), Some(3));
        let result = verify_and_bisect_replay(&host.journal);
        assert!(result.verified && result.ticks_verified == 8, "{result:?}");
        assert_eq!(host.replication().entity_ids().count(), 1801);
    }

    /// What recording a simulation journal costs a busy host: 128 players each sending an input
    /// every tick, 1,024 entities, past the 2,048-frame cap so eviction and checkpoints run,
    /// against the same host with recording off.
    #[test]
    #[ignore = "measurement: cargo test --release -p engine_net --lib v3_journal_cost -- --ignored --nocapture"]
    fn v3_journal_cost() {
        let run = |record: bool| {
            let mut preset = Net::coop().dedicated();
            preset.max_players = 128;
            let mut host = DedicatedServerHost::new("cost", preset);
            let mut t = Scripted::default();
            let mut players: Vec<Player> = (1..=128).map(|p| Player::new(&host, p)).collect();
            join_before_start(
                &mut host,
                &mut t,
                &mut players.iter_mut().collect::<Vec<_>>(),
            );
            assert_eq!(host.peer_count(), 128);
            host.edit_sim(|sim| {
                for id in 1000..1896u32 {
                    let x = f32::from(u16::try_from(id % 64).unwrap()) * 16.0;
                    sim.replication_mut()
                        .upsert_entity(ReplicatedState2d::from_pixels(
                            ReplicatedId(id),
                            [x, 64.0],
                            [0.0, 0.0],
                            1,
                            0,
                            None,
                            InterestScope::SpatialPublic,
                        ));
                }
            });
            if !record {
                // Disable recording without simulating a failed checkpoint or
                // an oversized first frame that would trigger recovery.
                host.pending_events.clear();
                host.pending_event_bytes = 0;
                host.journal_error = Some("measuring without a journal".into());
            }
            let mut ns = [Vec::new(), Vec::new()];
            for tick in 1..=4096u64 {
                t.inbound = players.iter_mut().map(|p| p.input(tick, 50)).collect();
                t.sent.clear();
                let started = std::time::Instant::now();
                host.step(&mut t, tick * 16);
                ns[usize::from(tick > 2048)].push(started.elapsed().as_nanos());
                if record && tick == 1 {
                    let first = host.journal.frames.front().expect("opening frame retained");
                    let cost = first.events.iter().map(ReplayEvent::cost).sum::<usize>();
                    eprintln!(
                        "opening event cost {cost} bytes, {} events",
                        first.events.len()
                    );
                    assert!(cost <= MAX_REPLAY_FRAME_EVENT_BYTES);
                    assert_eq!(first.tick, 1);
                    assert_eq!(
                        first
                            .events
                            .iter()
                            .filter(|e| matches!(e, ReplayEvent::Join { .. }))
                            .count(),
                        128
                    );
                    assert_eq!(recorded_inputs(first), 128);
                    assert!(matches!(first.events[128], ReplayEvent::Patch { .. }));
                    assert!(verify_and_bisect_replay(&host.journal).verified);
                }
            }
            let pct = ns.map(|mut v| {
                v.sort_unstable();
                [50, 95, 99].map(|q| v[(v.len() - 1) * q / 100] / 1000)
            });
            if record {
                assert!(verify_and_bisect_replay(&host.journal).verified);
                // The opening v4 patch now fits beside all joins and inputs.
                assert_eq!(host.journal_restarts(), 0);
                assert_eq!(host.journal_status().missed_ticks, 0);
                assert_eq!(host.journal.frames.back().map(|f| f.tick), Some(4096));
                eprintln!(
                    "128 players, {} entities, checkpoint {} B, journal JSON {} B, {} frames",
                    host.replication().entity_ids().count(),
                    host.sim().capture_checkpoint().unwrap().len(),
                    host.journal.to_json_string().unwrap().len(),
                    host.journal.frames.len()
                );
            }
            if !record {
                assert_eq!(host.journal_restarts(), 0);
                assert!(host.journal.frames.is_empty());
            }
            eprintln!(
                "record {record}: step p50/p95/p99 us before cap {:?}, after {:?}",
                pct[0], pct[1]
            );
        };
        run(false);
        run(true);
        run(false);
        run(true);
    }
}
