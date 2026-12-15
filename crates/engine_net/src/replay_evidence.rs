//! Deterministic multiplayer input-replay evidence bundles, first-divergent-tick desync
//! bisection, embedded per-tick network telemetry, and an optional game-owned integrity /
//! anti-cheat hook seam (`#![forbid(unsafe_code)]`, pointer-width clean).
//!
//! - **Replay review is Patina's wedge:** a disputed match is re-simulated deterministically from
//!   its bounded `NetReplayJournal` to verify outcomes or pinpoint the exact `first_divergent_tick`.
//! - **Privacy by construction:** journals never store auth tickets, resume secrets, raw client
//!   IPs, or private chat messages.
//! - **No engine kernel driver or ban list:** `IntegrityHook` is an optional game-owned seam
//!   defaulting to `NoOpIntegrityHook` (never bundles, downloads, or silently enables kernel software).
#![forbid(unsafe_code)]

mod patch;
use crate::modes::state_checksum;
use crate::replication::{
    AnomalyEvent, InterestScope, MoveInput2d, ReplicatedId, ReplicatedState2d, ReplicationServer,
};
use crate::sim_hook::{
    BUILTIN_MOVE2D_SIM_ID, BuiltInMoveSim, DedicatedSimHook, MAX_CHECKPOINT_BYTES, SimInputOutcome,
    decode_b64, encode_b64, valid_sim_id,
};
use crate::sim_transport::NetProfile;
use crate::traits::{NetError, PeerId, PlayerId};
use engine_core::digest::sha256_hex;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Newest format version for serialized [`NetReplayJournal`] evidence bundles.
///
/// - Version 4 adds sparse checkpoint patches. A journal starts in version 3
///   and upgrades in memory when a frame first uses a patch.
/// - Version 3 records any [`DedicatedSimHook`]: a starting checkpoint, then each frame's
///   ordered joins, opaque inputs, leaves and restores.
/// - Version 2, which [`NetReplayJournal::new`] still writes, records the built-in 2D movement
///   as structured inputs, with per-frame joins and leaves and per-peer input counters.
/// - Version 1 bundles, which have no joins or leaves, still load.
pub const REPLAY_JOURNAL_FORMAT_VERSION: u16 = 4;
const SIM_FORMAT: u16 = 3;
const PATCH_FORMAT: u16 = 4;
/// The version [`NetReplayJournal::new`] writes.
pub const MOVE2D_REPLAY_FORMAT_VERSION: u16 = 2;
const OLDEST_READABLE_REPLAY_FORMAT: u16 = 1;
/// Largest replay bundle JSON that is loaded or exported.
pub const MAX_REPLAY_BUNDLE_BYTES: usize = 32 * 1024 * 1024;
/// Recorded event bytes a simulation journal keeps across its frames. Past this, as past
/// `max_frames`, the oldest frames are dropped up to a checkpoint.
pub const MAX_REPLAY_EVENT_BYTES: usize = 16 * 1024 * 1024;
/// Largest recorded event bytes one frame may hold. A tick that records more restarts the
/// journal from the state after it; a loaded bundle with such a frame is refused.
pub const MAX_REPLAY_FRAME_EVENT_BYTES: usize = 64 * 1024;
/// Largest input payload one recorded event may hold.
pub const MAX_REPLAY_INPUT_BYTES: usize = 4096;
/// Bytes counted for an event besides its payload, roughly its JSON framing.
const REPLAY_EVENT_OVERHEAD_BYTES: usize = 64;
/// Checkpoints held in memory for evicting old frames, at most.
const MAX_CHECKPOINT_RING_BYTES: usize = 4 * 1024 * 1024;
/// Hard retention cap on ticks retained per journal (10 minutes at 60 Hz).
pub const MAX_REPLAY_TICKS: usize = 36_000;
/// Hard cap on opaque challenge/response passthrough payload for `IntegrityHook`.
pub const MAX_INTEGRITY_PAYLOAD_BYTES: usize = 4096;

/// Embedded per-tick network profiling telemetry ("the Halo lesson": makes lag reports actionable).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TickNetTelemetry {
    pub bytes_in: u32,
    pub bytes_out: u32,
    pub reconciliations: u32,
    pub anomalies: u32,
    pub median_rtt_ms: u32,
}

/// One recorded tick of canonical inputs, server state checksum, and embedded network telemetry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NetReplayFrame {
    pub tick: u64,
    /// Versions 1 and 2: canonical server-accepted inputs for this tick, sorted by
    /// `(peer_id, entity_id)`.
    #[serde(default)]
    pub inputs: Vec<(PeerId, ReplicatedId, MoveInput2d)>,
    /// Server authoritative SHA-256 `state_checksum` after applying `inputs`.
    pub server_checksum: String,
    /// Embedded network stats observed on this tick.
    pub telemetry: TickNetTelemetry,
    /// Peers admitted since the previous frame, applied before `inputs`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub joins: Vec<ReplayJoin>,
    /// Peers removed during this tick (disconnected or refused), applied after `inputs`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub leaves: Vec<ReplayLeave>,
    /// Versions 3 and 4: what the simulation was given this tick, in the order it was given, before
    /// its `step_tick`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub events: Vec<ReplayEvent>,
}

/// One thing a [`DedicatedSimHook`] was given during a tick, in a simulation journal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReplayEvent {
    /// A player was admitted and given `entity` to control.
    Join {
        peer: PeerId,
        player: PlayerId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        entity: Option<ReplicatedId>,
    },
    /// An accepted input; `payload` is base64.
    Input {
        peer: PeerId,
        input_tick: u64,
        payload: String,
    },
    /// An admitted player was removed.
    Leave { peer: PeerId },
    /// The world was changed outside of inputs; `checkpoint` (base64) is the whole state after.
    Restore { checkpoint: String },
    /// Version 4. Base64 changes to the simulation checkpoint just before this edit.
    Patch { delta: String },
}

impl ReplayEvent {
    /// Keep the original encoding when it fits. A single replacement can
    /// shift thousands of sorted records while leaving the byte length fixed.
    /// In that case each half can use v4's existing suffix alignment.
    pub(crate) fn world_edit(
        sim_id: &str,
        before: Option<&[u8]>,
        after: &[u8],
        remaining: usize,
    ) -> Result<(Self, Option<Self>), NetError> {
        check_checkpoint_len(after.len())?;
        let direct = before
            .and_then(|old| patch::encode(old, after))
            .map(|delta| Self::Patch { delta });
        let fits = match &direct {
            Some(event) => event.cost() <= remaining,
            // Base64 needs four bytes per group of three checkpoint bytes.
            None => remaining
                .checked_sub(REPLAY_EVENT_OVERHEAD_BYTES)
                .is_some_and(|room| after.len().div_ceil(3) <= room / 4),
        };
        if !fits
            && sim_id == BUILTIN_MOVE2D_SIM_ID
            && let Some(old) = before
            && old.len() == after.len()
            && let Some(mid) = BuiltInMoveSim::removal_checkpoint(old, after)
            && let Some(first) = patch::encode(old, &mid)
            && let Some(second) = patch::encode(&mid, after)
        {
            let a = Self::Patch { delta: first };
            let b = Self::Patch { delta: second };
            if a.cost()
                .checked_add(b.cost())
                .is_some_and(|total| total <= remaining)
            {
                return Ok((a, Some(b)));
            }
        }
        Ok((
            direct.unwrap_or_else(|| Self::Restore {
                checkpoint: encode_b64(after),
            }),
            None,
        ))
    }

    /// Bytes this event is charged against a frame's budget.
    #[must_use]
    pub fn cost(&self) -> usize {
        let body = match self {
            Self::Input { payload, .. } => payload.len(),
            Self::Restore { checkpoint } => checkpoint.len(),
            Self::Patch { delta } => delta.len(),
            Self::Join { .. } | Self::Leave { .. } => 0,
        };
        body.saturating_add(REPLAY_EVENT_OVERHEAD_BYTES)
    }
}

/// A peer that joined after the journal's first frame, with its spawned avatar.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayJoin {
    pub binding: ReplayPeerBinding,
    pub avatar: ReplicatedState2d,
}

/// A peer removed from the match, with the avatar despawned alongside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayLeave {
    pub peer: PeerId,
    pub entity: ReplicatedId,
}

/// Peer roster binding recorded at match start (contains no IP addresses, tickets, or secrets).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayPeerBinding {
    pub peer: PeerId,
    pub player: PlayerId,
    pub team_id: u16,
    pub controlled_entity: ReplicatedId,
    /// Server input-validation state at the journal's first frame. Zero for a fresh peer; set
    /// when old frames are evicted so replay continues from the same per-peer state.
    #[serde(default)]
    pub last_input_tick: u64,
    #[serde(default)]
    pub action_cooldown_until_tick: u64,
}

impl ReplayPeerBinding {
    #[must_use]
    pub fn new(
        peer: PeerId,
        player: PlayerId,
        team_id: u16,
        controlled_entity: ReplicatedId,
    ) -> Self {
        Self {
            peer,
            player,
            team_id,
            controlled_entity,
            last_input_tick: 0,
            action_cooldown_until_tick: 0,
        }
    }
}

/// Fixed-width metadata header recorded once at the start of a [`NetReplayJournal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayJournalHeader {
    pub protocol_version: u16,
    pub schema_hash: u64,
    pub content_hash: u64,
    pub seed: u64,
    pub impairment_profile: NetProfile,
    pub max_frames: u32,
}

/// Self-contained, bounded, privacy-redacted multiplayer replay evidence bundle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NetReplayJournal {
    pub format_version: u16,
    pub protocol_version: u16,
    pub schema_hash: u64,
    pub content_hash: u64,
    pub seed: u64,
    pub impairment_profile: NetProfile,
    pub max_frames: u32,
    /// Versions 3 and 4: the [`DedicatedSimHook::sim_id`] that recorded the journal.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sim_id: String,
    /// Versions 3 and 4: base64 checkpoint of the simulation before `frames[0]`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub initial_checkpoint: String,
    /// Versions 1 and 2: the starting roster.
    #[serde(default)]
    pub peers: Vec<ReplayPeerBinding>,
    /// Versions 1 and 2: the starting entities.
    #[serde(default)]
    pub initial_entities: Vec<ReplicatedState2d>,
    pub frames: VecDeque<NetReplayFrame>,
    #[serde(skip)]
    recorder: Recorder,
}

/// Bookkeeping for recording a simulation journal. It is not evidence, so it is never serialized
/// and two journals with the same evidence are equal whatever it holds.
#[derive(Clone, Debug, Default)]
struct Recorder {
    /// Checkpoints taken after recent frames, oldest first, so old frames can be evicted
    /// without replaying them.
    checkpoints: VecDeque<(u64, Vec<u8>)>,
    /// What the frames' events cost, by [`ReplayEvent::cost`].
    event_bytes: usize,
}

impl PartialEq for Recorder {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for Recorder {}

/// What a frame's events cost, by [`ReplayEvent::cost`].
fn frame_event_cost(frame: &NetReplayFrame) -> usize {
    frame
        .events
        .iter()
        .fold(0usize, |sum, e| sum.saturating_add(e.cost()))
}

impl NetReplayJournal {
    #[must_use]
    pub fn new(
        header: ReplayJournalHeader,
        mut peers: Vec<ReplayPeerBinding>,
        mut initial_entities: Vec<ReplicatedState2d>,
    ) -> Self {
        peers.sort_by_key(|p| (p.peer, p.player));
        initial_entities.sort_by_key(|e| e.id);
        Self {
            format_version: MOVE2D_REPLAY_FORMAT_VERSION,
            protocol_version: header.protocol_version,
            schema_hash: header.schema_hash,
            content_hash: header.content_hash,
            seed: header.seed,
            impairment_profile: header.impairment_profile,
            max_frames: header
                .max_frames
                .clamp(1, u32::try_from(MAX_REPLAY_TICKS).unwrap_or(u32::MAX)),
            sim_id: String::new(),
            initial_checkpoint: String::new(),
            peers,
            initial_entities,
            frames: VecDeque::new(),
            recorder: Recorder::default(),
        }
    }

    /// An empty version 3 journal for the simulation `sim_id`, starting from `checkpoint`.
    ///
    /// # Errors
    /// `invalid_sim_id` or `invalid_checkpoint` when either is out of bounds.
    pub fn for_sim(
        header: ReplayJournalHeader,
        sim_id: &str,
        checkpoint: &[u8],
    ) -> Result<Self, NetError> {
        if !valid_sim_id(sim_id) {
            return Err(NetError::Rejected {
                code: "invalid_sim_id",
                detail: format!("simulation ID {sim_id:?} is not 1-64 bytes of [a-z0-9._-]"),
            });
        }
        check_checkpoint_len(checkpoint.len())?;
        let mut journal = Self::new(header, Vec::new(), Vec::new());
        journal.format_version = SIM_FORMAT;
        sim_id.clone_into(&mut journal.sim_id);
        journal.initial_checkpoint = encode_b64(checkpoint);
        Ok(journal)
    }

    fn frame_cap(&self) -> usize {
        usize::try_from(self.max_frames)
            .unwrap_or(MAX_REPLAY_TICKS)
            .clamp(1, MAX_REPLAY_TICKS)
    }

    /// Ticks between the checkpoints a simulation journal keeps for eviction.
    #[must_use]
    pub fn checkpoint_stride(&self) -> u64 {
        (u64::from(self.max_frames) / 32).clamp(1, 64)
    }

    /// Whether the frames hold as much as the journal keeps: `max_frames` frames, or event
    /// bytes that one more frame could take past [`MAX_REPLAY_EVENT_BYTES`].
    fn is_full(&self) -> bool {
        self.frames.len() >= self.frame_cap()
            || self
                .recorder
                .event_bytes
                .saturating_add(MAX_REPLAY_FRAME_EVENT_BYTES)
                > MAX_REPLAY_EVENT_BYTES
    }

    /// Whether the recorder should pass a checkpoint with the frame for `tick`: every
    /// [`Self::checkpoint_stride`] ticks, and whenever the journal is full with no checkpoint to
    /// evict up to.
    #[must_use]
    pub fn wants_checkpoint(&self, tick: u64) -> bool {
        if tick.is_multiple_of(self.checkpoint_stride()) {
            return true;
        }
        let front = self.frames.front().map_or(tick, |f| f.tick);
        self.is_full() && !self.recorder.checkpoints.iter().any(|(t, _)| *t >= front)
    }

    /// Appends a simulation frame, with the simulation's checkpoint after it if
    /// [`Self::wants_checkpoint`] asked for one. Past `max_frames` frames or
    /// [`MAX_REPLAY_EVENT_BYTES`] of events, the oldest frames up to a checkpoint are dropped and
    /// that checkpoint becomes the starting state. The caller restarts the journal instead of
    /// recording a frame over [`MAX_REPLAY_FRAME_EVENT_BYTES`]; see [`Self::restart_from`].
    pub fn record_sim_frame(&mut self, frame: NetReplayFrame, checkpoint: Option<Vec<u8>>) {
        if self.format_version == SIM_FORMAT
            && frame
                .events
                .iter()
                .any(|e| matches!(e, ReplayEvent::Patch { .. }))
        {
            self.format_version = PATCH_FORMAT;
        }
        let tick = frame.tick;
        let cap = self.frame_cap();
        let rec = &mut self.recorder;
        rec.event_bytes = rec.event_bytes.saturating_add(frame_event_cost(&frame));
        self.frames.push_back(frame);
        if let Some(bytes) = checkpoint {
            rec.checkpoints.push_back((tick, bytes));
            let mut held: usize = rec.checkpoints.iter().map(|(_, b)| b.len()).sum();
            while held > MAX_CHECKPOINT_RING_BYTES && rec.checkpoints.len() > 1 {
                if let Some((_, dropped)) = rec.checkpoints.pop_front() {
                    held -= dropped.len();
                }
            }
        }
        while self.frames.len() > cap || rec.event_bytes > MAX_REPLAY_EVENT_BYTES {
            let front = self.frames.front().map_or(tick, |f| f.tick);
            while rec.checkpoints.front().is_some_and(|(t, _)| *t < front) {
                rec.checkpoints.pop_front();
            }
            // Without a checkpoint the journal runs over by at most a frame, and
            // `wants_checkpoint` asks for one with the next.
            let Some((at, bytes)) = rec.checkpoints.pop_front() else {
                break;
            };
            while let Some(old) = self.frames.pop_front_if(|f| f.tick <= at) {
                rec.event_bytes = rec.event_bytes.saturating_sub(frame_event_cost(&old));
            }
            self.initial_checkpoint = encode_b64(&bytes);
        }
    }

    // A completed segment needs no more eviction checkpoints. Keep the
    // serialized evidence untouched and release the in-memory checkpoint ring.
    pub(crate) fn finish_recording(&mut self) {
        self.recorder.checkpoints.clear();
    }

    /// Drop every frame and start again from `checkpoint`, the state after the last tick. Used
    /// when a tick records more than [`MAX_REPLAY_FRAME_EVENT_BYTES`].
    pub fn restart_from(&mut self, checkpoint: &[u8]) {
        self.frames.clear();
        self.recorder = Recorder::default();
        self.initial_checkpoint = encode_b64(checkpoint);
    }

    /// Appends one recorded tick with a fixed roster; see [`Self::record_frame_with_roster`].
    pub fn record_frame(
        &mut self,
        tick: u64,
        inputs: Vec<(PeerId, ReplicatedId, MoveInput2d)>,
        server_checksum: String,
        telemetry: TickNetTelemetry,
    ) {
        self.record_frame_with_roster(
            tick,
            Vec::new(),
            inputs,
            Vec::new(),
            server_checksum,
            telemetry,
        );
    }

    /// Appends one recorded tick, canonically sorting its roster changes and inputs. When the
    /// retention cap evicts the oldest frame, that frame is folded into the starting roster and
    /// entities, so the retained frames still replay from a matching state.
    pub fn record_frame_with_roster(
        &mut self,
        tick: u64,
        mut joins: Vec<ReplayJoin>,
        mut inputs: Vec<(PeerId, ReplicatedId, MoveInput2d)>,
        mut leaves: Vec<ReplayLeave>,
        server_checksum: String,
        telemetry: TickNetTelemetry,
    ) {
        joins.sort_by_key(|j| (j.binding.peer, j.binding.player));
        inputs.sort_by_key(|(peer, ent, inp)| (*peer, *ent, inp.tick));
        leaves.sort_by_key(|l| (l.peer, l.entity));
        let cap = usize::try_from(self.max_frames)
            .unwrap_or(MAX_REPLAY_TICKS)
            .min(MAX_REPLAY_TICKS);
        while self.frames.len() >= cap {
            if let Some(oldest) = self.frames.pop_front() {
                self.rebase_past(&oldest);
            }
        }
        self.frames.push_back(NetReplayFrame {
            tick,
            inputs,
            server_checksum,
            telemetry,
            joins,
            leaves,
            events: Vec::new(),
        });
    }

    /// Advance the starting roster and entities past an evicted frame.
    fn rebase_past(&mut self, frame: &NetReplayFrame) {
        let mut server = replay_server(&self.peers, &self.initial_entities);
        apply_replay_frame(&mut server, frame);
        let mut peers: Vec<ReplayPeerBinding> = self
            .peers
            .iter()
            .copied()
            .chain(frame.joins.iter().map(|j| j.binding))
            .filter(|b| !frame.leaves.iter().any(|l| l.peer == b.peer))
            .collect();
        for binding in &mut peers {
            if let Some((last, cooldown)) = server.peer_input_counters(binding.peer) {
                binding.last_input_tick = last;
                binding.action_cooldown_until_tick = cooldown;
            }
        }
        peers.sort_by_key(|p| (p.peer, p.player));
        self.peers = peers;
        self.initial_entities = server
            .entity_ids()
            .filter_map(|id| server.entity(id).copied())
            .collect();
    }

    /// Computes a pointer-width-clean canonical SHA-256 digest of the entire evidence bundle.
    #[must_use]
    pub fn canonical_bundle_digest(&self) -> String {
        if self.format_version >= 3 {
            return self.sim_bundle_digest();
        }
        let mut raw = Vec::with_capacity(64 + self.frames.len() * 48);
        raw.extend_from_slice(&self.format_version.to_le_bytes());
        raw.extend_from_slice(&self.protocol_version.to_le_bytes());
        raw.extend_from_slice(&self.schema_hash.to_le_bytes());
        raw.extend_from_slice(&self.content_hash.to_le_bytes());
        raw.extend_from_slice(&self.seed.to_le_bytes());
        let frame_count = u64::try_from(self.frames.len()).unwrap_or(u64::MAX);
        raw.extend_from_slice(&frame_count.to_le_bytes());
        for f in &self.frames {
            raw.extend_from_slice(&f.tick.to_le_bytes());
            raw.extend_from_slice(f.server_checksum.as_bytes());
            raw.extend_from_slice(&f.telemetry.bytes_in.to_le_bytes());
            raw.extend_from_slice(&f.telemetry.bytes_out.to_le_bytes());
            raw.extend_from_slice(&f.telemetry.anomalies.to_le_bytes());
            // Roster changes are hashed only when present, so fixed-roster digests are unchanged.
            for j in &f.joins {
                raw.extend_from_slice(b"join");
                raw.extend_from_slice(&j.binding.peer.0.to_le_bytes());
                raw.extend_from_slice(&j.binding.player.0.to_le_bytes());
                raw.extend_from_slice(&j.binding.controlled_entity.0.to_le_bytes());
            }
            for l in &f.leaves {
                raw.extend_from_slice(b"leave");
                raw.extend_from_slice(&l.peer.0.to_le_bytes());
                raw.extend_from_slice(&l.entity.0.to_le_bytes());
            }
        }
        sha256_hex(&raw)
    }

    /// Simulation digest. Version 4 also covers the profile and retention limit. Each variable-length field uses its
    /// `u32` length, all fixed-width little-endian.
    fn sim_bundle_digest(&self) -> String {
        fn bytes(raw: &mut Vec<u8>, data: &[u8]) {
            raw.extend_from_slice(&u32::try_from(data.len()).unwrap_or(u32::MAX).to_le_bytes());
            raw.extend_from_slice(data);
        }
        let mut raw = Vec::with_capacity(128 + self.frames.len() * 96);
        raw.extend_from_slice(&self.format_version.to_le_bytes());
        raw.extend_from_slice(&self.protocol_version.to_le_bytes());
        raw.extend_from_slice(&self.schema_hash.to_le_bytes());
        raw.extend_from_slice(&self.content_hash.to_le_bytes());
        raw.extend_from_slice(&self.seed.to_le_bytes());
        // Preserve the original version 3 golden, including its two header omissions.
        if self.format_version >= PATCH_FORMAT {
            raw.extend_from_slice(&self.max_frames.to_le_bytes());
            raw.push(match self.impairment_profile {
                NetProfile::InProcess => 0,
                NetProfile::Lan => 1,
                NetProfile::GoodBroadband => 2,
                NetProfile::WifiJitter => 3,
                NetProfile::BadMobile => 4,
                NetProfile::Satellite => 5,
                NetProfile::DegradedWebSocket => 6,
            });
        }
        bytes(&mut raw, self.sim_id.as_bytes());
        bytes(&mut raw, self.initial_checkpoint.as_bytes());
        let frame_count = u64::try_from(self.frames.len()).unwrap_or(u64::MAX);
        raw.extend_from_slice(&frame_count.to_le_bytes());
        for f in &self.frames {
            raw.extend_from_slice(&f.tick.to_le_bytes());
            bytes(&mut raw, f.server_checksum.as_bytes());
            for value in [
                f.telemetry.bytes_in,
                f.telemetry.bytes_out,
                f.telemetry.reconciliations,
                f.telemetry.anomalies,
                f.telemetry.median_rtt_ms,
            ] {
                raw.extend_from_slice(&value.to_le_bytes());
            }
            raw.extend_from_slice(
                &u32::try_from(f.events.len())
                    .unwrap_or(u32::MAX)
                    .to_le_bytes(),
            );
            for event in &f.events {
                match event {
                    ReplayEvent::Join {
                        peer,
                        player,
                        entity,
                    } => {
                        raw.push(1);
                        raw.extend_from_slice(&peer.0.to_le_bytes());
                        raw.extend_from_slice(&player.0.to_le_bytes());
                        raw.push(u8::from(entity.is_some()));
                        raw.extend_from_slice(&entity.map_or(0, |e| e.0).to_le_bytes());
                    }
                    ReplayEvent::Input {
                        peer,
                        input_tick,
                        payload,
                    } => {
                        raw.push(2);
                        raw.extend_from_slice(&peer.0.to_le_bytes());
                        raw.extend_from_slice(&input_tick.to_le_bytes());
                        bytes(&mut raw, payload.as_bytes());
                    }
                    ReplayEvent::Leave { peer } => {
                        raw.push(3);
                        raw.extend_from_slice(&peer.0.to_le_bytes());
                    }
                    ReplayEvent::Restore { checkpoint } => {
                        raw.push(4);
                        bytes(&mut raw, checkpoint.as_bytes());
                    }
                    ReplayEvent::Patch { delta } => {
                        raw.push(5);
                        bytes(&mut raw, delta.as_bytes());
                    }
                }
            }
        }
        sha256_hex(&raw)
    }

    /// Exports the evidence bundle to bounded JSON for offline review, CI, or MCP inspection.
    ///
    /// # Errors
    /// When serialization fails or the JSON exceeds [`MAX_REPLAY_BUNDLE_BYTES`], which
    /// [`Self::from_json_str`] would refuse.
    pub fn to_json_string(&self) -> Result<String, NetError> {
        let json = serde_json::to_string(self).map_err(|e| NetError::Malformed {
            reason: format!("failed to serialize replay journal: {e}"),
        })?;
        if json.len() > MAX_REPLAY_BUNDLE_BYTES {
            return Err(NetError::Rejected {
                code: "replay_bundle_too_large",
                detail: format!(
                    "{} bytes of JSON exceed the {MAX_REPLAY_BUNDLE_BYTES}-byte bundle cap",
                    json.len()
                ),
            });
        }
        Ok(json)
    }

    /// Parses a bounded JSON evidence bundle with strict retention & version verification.
    pub fn from_json_str(raw: &str) -> Result<Self, NetError> {
        if raw.len() > MAX_REPLAY_BUNDLE_BYTES {
            return Err(NetError::Malformed {
                reason: format!(
                    "replay evidence bundle exceeds the {MAX_REPLAY_BUNDLE_BYTES}-byte cap"
                ),
            });
        }
        let journal: Self = serde_json::from_str(raw).map_err(|e| NetError::Malformed {
            reason: format!("invalid replay evidence bundle JSON: {e}"),
        })?;
        if !(OLDEST_READABLE_REPLAY_FORMAT..=REPLAY_JOURNAL_FORMAT_VERSION)
            .contains(&journal.format_version)
        {
            return Err(NetError::Rejected {
                code: "unsupported_replay_version",
                detail: format!(
                    "unsupported replay format version {}",
                    journal.format_version
                ),
            });
        }
        if journal.frames.len() > MAX_REPLAY_TICKS {
            return Err(NetError::Malformed {
                reason: "replay journal exceeds MAX_REPLAY_TICKS retention cap".into(),
            });
        }
        journal.validate_layout()?;
        let mut journal = journal;
        journal.recorder.event_bytes = journal.frames.iter().map(frame_event_cost).sum();
        Ok(journal)
    }

    /// Legacy and simulation data never mix. Patches require version 4.
    fn validate_layout(&self) -> Result<(), NetError> {
        let bad = |reason: String| NetError::Malformed { reason };
        let legacy = !self.peers.is_empty()
            || !self.initial_entities.is_empty()
            || self
                .frames
                .iter()
                .any(|f| !f.inputs.is_empty() || !f.joins.is_empty() || !f.leaves.is_empty());
        let v3 = !self.sim_id.is_empty()
            || !self.initial_checkpoint.is_empty()
            || self.frames.iter().any(|f| !f.events.is_empty());
        if self.format_version < SIM_FORMAT {
            return if v3 {
                Err(bad(format!(
                    "a version {} bundle holds version 3 simulation data",
                    self.format_version
                )))
            } else {
                Ok(())
            };
        }
        if legacy {
            return Err(bad(
                "a simulation journal holds version 2 rosters, entities or inputs".into(),
            ));
        }
        if !valid_sim_id(&self.sim_id) {
            return Err(bad(format!(
                "simulation ID {:?} is not 1-64 bytes of [a-z0-9._-]",
                self.sim_id
            )));
        }
        check_encoded(&self.initial_checkpoint, MAX_CHECKPOINT_BYTES)?;
        let mut remaining = MAX_REPLAY_EVENT_BYTES;
        for f in &self.frames {
            let cost = frame_event_cost(f);
            remaining = remaining
                .checked_sub(cost)
                .ok_or_else(|| bad("replay exceeds the total event budget".into()))?;
            if cost > MAX_REPLAY_FRAME_EVENT_BYTES {
                return Err(bad(format!(
                    "tick {} exceeds the frame event budget",
                    f.tick
                )));
            }
            for event in &f.events {
                match event {
                    ReplayEvent::Input { payload, .. } => {
                        check_encoded(payload, MAX_REPLAY_INPUT_BYTES)?;
                    }
                    ReplayEvent::Restore { checkpoint } => {
                        check_encoded(checkpoint, MAX_CHECKPOINT_BYTES)?;
                    }
                    ReplayEvent::Patch { delta } => {
                        if self.format_version < PATCH_FORMAT {
                            return Err(bad("a checkpoint patch needs journal version 4".into()));
                        }
                        patch::decode(delta, None)?;
                    }
                    ReplayEvent::Join { .. } | ReplayEvent::Leave { .. } => {}
                }
            }
        }
        Ok(())
    }
}

// Both limits are small named constants. Reject oversized texts before decoding.
fn check_encoded(text: &str, limit: usize) -> Result<(), NetError> {
    if text.len() > limit.div_ceil(3).saturating_mul(4) || decode_b64(text)?.len() > limit {
        return Err(NetError::Malformed {
            reason: format!("replay payload exceeds {limit} bytes"),
        });
    }
    Ok(())
}

pub(crate) fn check_checkpoint_len(len: usize) -> Result<(), NetError> {
    if len > MAX_CHECKPOINT_BYTES {
        return Err(NetError::Rejected {
            code: "invalid_checkpoint",
            detail: format!("{len}-byte checkpoint exceeds the {MAX_CHECKPOINT_BYTES}-byte cap"),
        });
    }
    Ok(())
}

/// Outcome of deterministically re-simulating and bisecting a [`NetReplayJournal`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayBisectResult {
    pub ticks_verified: u64,
    pub verified: bool,
    pub first_divergent_tick: Option<u64>,
    pub expected_checksum: Option<String>,
    pub actual_checksum: Option<String>,
    pub culprit_inputs: Vec<(u64, u32, i8, i8, u8)>,
    pub telemetry_at_divergence: Option<TickNetTelemetry>,
    pub total_anomalies_recorded: u64,
    /// Versions 3 and 4: the events of the first divergent tick.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub culprit_events: Vec<ReplayEvent>,
    /// Why the journal could not be replayed at all, if it could not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unverifiable: Option<String>,
}

impl ReplayBisectResult {
    fn unverifiable(why: String) -> Self {
        Self {
            unverifiable: Some(why),
            ..Self::default()
        }
    }
}

/// Deterministically re-simulates `journal` and returns either full verification or the exact
/// `first_divergent_tick` with forensic context.
///
/// Versions 1 and 2, and versions 3 and 4 of the built-in simulation, replay here. A
/// journal of a game's own simulation needs that simulation: use
/// [`verify_and_bisect_replay_with`]; here it is reported in `unverifiable`.
#[must_use]
pub fn verify_and_bisect_replay(journal: &NetReplayJournal) -> ReplayBisectResult {
    if journal.format_version >= SIM_FORMAT {
        let Some(mut sim) = BuiltInMoveSim::for_replay_id(&journal.sim_id) else {
            return ReplayBisectResult::unverifiable(format!(
                "simulation `{}` replays only with the game's DedicatedSimHook; call \
                 verify_and_bisect_replay_with",
                journal.sim_id
            ));
        };
        return verify_and_bisect_replay_with(journal, &mut sim)
            .unwrap_or_else(|e| ReplayBisectResult::unverifiable(e.to_string()));
    }
    let mut server = replay_server(&journal.peers, &journal.initial_entities);

    let mut verified_count = 0u64;
    for frame in &journal.frames {
        apply_replay_frame(&mut server, frame);
        let states: Vec<ReplicatedState2d> = server
            .entity_ids()
            .filter_map(|id| server.entity(id).copied())
            .collect();
        let actual = state_checksum(frame.tick, &states);
        if actual != frame.server_checksum {
            let culprit_inputs = frame
                .inputs
                .iter()
                .map(|(p, e, i)| (p.0, e.0, i.axis_x, i.axis_y, i.actions))
                .collect();
            return ReplayBisectResult {
                ticks_verified: verified_count,
                verified: false,
                first_divergent_tick: Some(frame.tick),
                expected_checksum: Some(frame.server_checksum.clone()),
                actual_checksum: Some(actual),
                culprit_inputs,
                telemetry_at_divergence: Some(frame.telemetry),
                total_anomalies_recorded: server.anomalies_total,
                ..ReplayBisectResult::default()
            };
        }
        verified_count = verified_count.saturating_add(1);
    }

    ReplayBisectResult {
        ticks_verified: verified_count,
        verified: true,
        first_divergent_tick: None,
        expected_checksum: None,
        actual_checksum: None,
        culprit_inputs: Vec::new(),
        telemetry_at_divergence: None,
        total_anomalies_recorded: server.anomalies_total,
        ..ReplayBisectResult::default()
    }
}

/// Replays a version 3 or 4 journal through `sim`, a fresh instance of the simulation that recorded
/// it: restores the starting checkpoint, gives it each frame's events and `step_tick`, and
/// compares each checksum. A join that places a player differently counts as a divergence.
///
/// # Errors
/// `not_a_sim_journal` for a version 1 or 2 journal, `sim_id_mismatch` when `sim` is another
/// simulation, and the simulation's error for a checkpoint or payload it cannot read.
pub fn verify_and_bisect_replay_with<S: DedicatedSimHook + ?Sized>(
    journal: &NetReplayJournal,
    sim: &mut S,
) -> Result<ReplayBisectResult, NetError> {
    if journal.format_version < SIM_FORMAT {
        return Err(NetError::Rejected {
            code: "not_a_sim_journal",
            detail: format!(
                "a version {} journal replays with verify_and_bisect_replay",
                journal.format_version
            ),
        });
    }
    if sim.sim_id() != journal.sim_id {
        return Err(NetError::Rejected {
            code: "sim_id_mismatch",
            detail: format!(
                "the journal was recorded by `{}`, not `{}`",
                journal.sim_id,
                sim.sim_id()
            ),
        });
    }
    sim.restore_checkpoint(&decode_b64(&journal.initial_checkpoint)?)?;
    let mut anomalies = Vec::new();
    let mut anomalies_total = 0u64;
    let mut verified = 0u64;
    for frame in &journal.frames {
        let mut misplaced = None;
        for event in &frame.events {
            match event {
                ReplayEvent::Join {
                    peer,
                    player,
                    entity,
                } => {
                    let placed = sim.admit(*peer, *player, frame.tick);
                    if placed.as_ref().ok() != Some(entity) && misplaced.is_none() {
                        misplaced = Some(format!("join of peer {} placed {placed:?}", peer.0));
                    }
                }
                ReplayEvent::Input {
                    peer,
                    input_tick,
                    payload,
                } => {
                    let payload = decode_b64(payload)?;
                    sim.apply_input(*peer, *input_tick, &payload, frame.tick, &mut anomalies);
                }
                ReplayEvent::Leave { peer } => sim.remove(*peer, frame.tick),
                ReplayEvent::Restore { checkpoint } => {
                    sim.restore_checkpoint(&decode_b64(checkpoint)?)?;
                }
                ReplayEvent::Patch { delta } => {
                    if journal.format_version != PATCH_FORMAT {
                        return Err(NetError::Malformed {
                            reason: "a checkpoint patch needs journal version 4".into(),
                        });
                    }
                    let result = patch::decode(delta, Some(sim.capture_checkpoint()?))?
                        .ok_or_else(|| NetError::Malformed {
                            reason: "missing patch base".into(),
                        })?;
                    sim.restore_checkpoint(&result)?;
                }
            }
        }
        sim.step_tick(frame.tick, &mut anomalies);
        anomalies_total =
            anomalies_total.saturating_add(u64::try_from(anomalies.len()).unwrap_or(u64::MAX));
        anomalies.clear();
        let actual = sim.state_checksum(frame.tick);
        if actual != frame.server_checksum || misplaced.is_some() {
            return Ok(ReplayBisectResult {
                ticks_verified: verified,
                first_divergent_tick: Some(frame.tick),
                expected_checksum: Some(frame.server_checksum.clone()),
                actual_checksum: Some(misplaced.unwrap_or(actual)),
                telemetry_at_divergence: Some(frame.telemetry),
                total_anomalies_recorded: anomalies_total,
                culprit_events: frame.events.clone(),
                ..ReplayBisectResult::default()
            });
        }
        verified = verified.saturating_add(1);
    }
    Ok(ReplayBisectResult {
        ticks_verified: verified,
        verified: true,
        total_anomalies_recorded: anomalies_total,
        ..ReplayBisectResult::default()
    })
}

fn replay_server(peers: &[ReplayPeerBinding], entities: &[ReplicatedState2d]) -> ReplicationServer {
    let mut server = ReplicationServer::new(0.0, 256);
    for p in peers {
        server.add_peer(p.peer, p.player, p.team_id, [0.0, 0.0]);
        server.set_peer_input_counters(p.peer, p.last_input_tick, p.action_cooldown_until_tick);
    }
    for &ent in entities {
        server.upsert_entity(ent);
    }
    server
}

/// Apply one frame in the server's order: admissions, then inputs, then removals.
fn apply_replay_frame(server: &mut ReplicationServer, frame: &NetReplayFrame) {
    server.tick = frame.tick;
    for j in &frame.joins {
        let b = j.binding;
        server.add_peer(b.peer, b.player, b.team_id, [0.0, 0.0]);
        server.set_peer_input_counters(b.peer, b.last_input_tick, b.action_cooldown_until_tick);
        server.upsert_entity(j.avatar);
    }
    for &(peer, ent_id, inp) in &frame.inputs {
        let _ = server.apply_client_input(peer, ent_id, inp);
    }
    for l in &frame.leaves {
        server.despawn_entity(l.entity);
        server.remove_peer(l.peer);
    }
}

/// Decision returned by a game-owned [`IntegrityHook`] (anti-cheat / moderation integration seam).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum IntegrityVerdict {
    Allow,
    FlagForReplayReview { reason: String },
    RefuseSession { code: String, reason: String },
}

/// Lifecycle & opaque challenge/response events delivered to a game-owned [`IntegrityHook`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IntegritySessionEvent {
    SessionStarted { player: PlayerId, peer: PeerId },
    OpaqueChallengeResponse { player: PlayerId, payload: Vec<u8> },
    ServerAnomaly { anomaly: AnomalyEvent },
    SessionEnded { player: PlayerId, peer: PeerId },
}

/// Optional game-owned integrity / third-party anti-cheat seam.
///
/// Patina NEVER ships a kernel driver, account system, or global ban database. Games either keep
/// [`NoOpIntegrityHook`] or plug in server-side replay flagging or an explicit third-party vendor
/// (EAC / BattlEye / VAC) behind this bounded, synchronous trait.
pub trait IntegrityHook: Send + Sync {
    fn on_event(&mut self, event: &IntegritySessionEvent) -> IntegrityVerdict;
}

/// Safe default integrity hook that performs zero external checks and never refuses sessions.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoOpIntegrityHook;

impl IntegrityHook for NoOpIntegrityHook {
    fn on_event(&mut self, _event: &IntegritySessionEvent) -> IntegrityVerdict {
        IntegrityVerdict::Allow
    }
}

/// Pure server-side anomaly-threshold hook that flags sessions for deterministic replay review
/// first and only refuses sessions after crossing the game's configured severe threshold.
#[derive(Clone, Debug)]
pub struct ReplayReviewIntegrityHook {
    pub flag_threshold: u32,
    pub refuse_threshold: u32,
    counts: std::collections::BTreeMap<PlayerId, u32>,
}

impl ReplayReviewIntegrityHook {
    #[must_use]
    pub fn new(flag_threshold: u32, refuse_threshold: u32) -> Self {
        Self {
            flag_threshold: flag_threshold.max(1),
            refuse_threshold: refuse_threshold.max(flag_threshold.max(1)),
            counts: std::collections::BTreeMap::new(),
        }
    }
}

impl IntegrityHook for ReplayReviewIntegrityHook {
    fn on_event(&mut self, event: &IntegritySessionEvent) -> IntegrityVerdict {
        match event {
            IntegritySessionEvent::OpaqueChallengeResponse { payload, .. }
                if payload.len() > MAX_INTEGRITY_PAYLOAD_BYTES =>
            {
                IntegrityVerdict::RefuseSession {
                    code: "integrity_payload_oversized".into(),
                    reason: "Opaque integrity payload exceeded 4 KiB cap".into(),
                }
            }
            IntegritySessionEvent::ServerAnomaly { anomaly } => {
                let count = self.counts.entry(anomaly.player).or_insert(0);
                *count = count.saturating_add(1);
                if *count >= self.refuse_threshold {
                    IntegrityVerdict::RefuseSession {
                        code: "server_anomaly_threshold".into(),
                        reason: format!(
                            "Player {:?} reached {count} server validation anomalies ({})",
                            anomaly.player, anomaly.code
                        ),
                    }
                } else if *count >= self.flag_threshold {
                    IntegrityVerdict::FlagForReplayReview {
                        reason: format!(
                            "Player {:?} flagged after {count} anomalies ({})",
                            anomaly.player, anomaly.code
                        ),
                    }
                } else {
                    IntegrityVerdict::Allow
                }
            }
            IntegritySessionEvent::SessionEnded { player, .. } => {
                self.counts.remove(player);
                IntegrityVerdict::Allow
            }
            _ => IntegrityVerdict::Allow,
        }
    }
}

/// Summary report returned by [`run_replay_evidence_check`] for Studio, MCP, and CI verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayEvidenceReport {
    pub recorded_ticks: u64,
    pub clean_replay_verified: bool,
    pub tampered_first_divergent_tick: Option<u64>,
    pub bundle_json_bytes: u32,
    pub bundle_digest: String,
    pub integrity_flagged_ok: bool,
    pub integrity_refused_ok: bool,
    /// The version 3 match of the built-in simulation: joins, inputs, a world edit and a leave.
    pub sim_id: String,
    pub sim_recorded_ticks: u64,
    pub sim_replay_verified: bool,
    pub sim_tampered_first_divergent_tick: Option<u64>,
    pub sim_bundle_json_bytes: u32,
    pub sim_bundle_digest: String,
    /// Why the version 3 match could not be recorded or loaded, if it could not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sim_error: Option<String>,
    pub passed: bool,
}

/// Ticks of the version 3 match [`run_replay_evidence_check`] records.
const SIM_MATCH_TICKS: u64 = 30;

/// Records the version 3 reference match with a full restore for compatibility testing:
/// two players join at tick 1, a world entity is added outside of inputs at tick 12, and player
/// 2 leaves at tick 25.
fn record_builtin_sim_match() -> Result<NetReplayJournal, NetError> {
    let mut sim = BuiltInMoveSim::for_replay();
    let header = ReplayJournalHeader {
        protocol_version: 1,
        schema_hash: 0x5C4E_AA01,
        content_hash: 0xC077_0001,
        seed: 0x2026_1211,
        impairment_profile: NetProfile::WifiJitter,
        max_frames: 1024,
    };
    let mut journal = NetReplayJournal::for_sim(header, sim.sim_id(), &sim.capture_checkpoint()?)?;
    let mut anomalies = Vec::new();
    for tick in 1..=SIM_MATCH_TICKS {
        let mut events = Vec::new();
        if tick == 1 {
            for id in [1, 2] {
                let entity =
                    sim.admit(PeerId(id), PlayerId(id), tick)
                        .map_err(|r| NetError::Rejected {
                            code: "replay_check_admit",
                            detail: r.detail,
                        })?;
                events.push(ReplayEvent::Join {
                    peer: PeerId(id),
                    player: PlayerId(id),
                    entity,
                });
            }
        }
        if tick == 12 {
            sim.replication_mut()
                .upsert_entity(ReplicatedState2d::from_pixels(
                    ReplicatedId(100),
                    [48.0, 16.0],
                    [0.0, 0.0],
                    1,
                    0,
                    None,
                    InterestScope::Global,
                ));
            events.push(ReplayEvent::Restore {
                checkpoint: encode_b64(&sim.capture_checkpoint()?),
            });
        }
        if tick == 25 {
            sim.remove(PeerId(2), tick);
            events.push(ReplayEvent::Leave { peer: PeerId(2) });
        }
        let moves = [
            (PeerId(1), if tick <= 20 { 127 } else { 0 }, 0),
            (PeerId(2), if tick % 2 == 0 { -64 } else { 64 }, 32),
        ];
        for (peer, axis_x, axis_y) in moves {
            let payload = MoveInput2d {
                tick,
                axis_x,
                axis_y,
                actions: 0,
            }
            .encode()?;
            if sim.apply_input(peer, tick, &payload, tick, &mut anomalies)
                == SimInputOutcome::Applied
            {
                events.push(ReplayEvent::Input {
                    peer,
                    input_tick: tick,
                    payload: encode_b64(&payload),
                });
            }
        }
        sim.step_tick(tick, &mut anomalies);
        let checkpoint = if journal.wants_checkpoint(tick) {
            Some(sim.capture_checkpoint()?)
        } else {
            None
        };
        journal.record_sim_frame(
            NetReplayFrame {
                tick,
                inputs: Vec::new(),
                server_checksum: sim.state_checksum(tick),
                telemetry: TickNetTelemetry {
                    bytes_in: 36,
                    bytes_out: 68,
                    reconciliations: 0,
                    anomalies: 0,
                    median_rtt_ms: 48,
                },
                joins: Vec::new(),
                leaves: Vec::new(),
                events,
            },
            checkpoint,
        );
    }
    Ok(journal)
}

/// The version 3 half of [`run_replay_evidence_check`]: record, export, load, replay, and
/// bisect a tampered tick 18.
struct SimMatchCheck {
    json_bytes: usize,
    digest: String,
    clean: ReplayBisectResult,
    tampered: ReplayBisectResult,
}

fn check_builtin_sim_match() -> Result<SimMatchCheck, NetError> {
    let json = record_builtin_sim_match()?.to_json_string()?;
    let journal = NetReplayJournal::from_json_str(&json)?;
    let mut tampered = journal.clone();
    if let Some(frame) = tampered.frames.iter_mut().find(|f| f.tick == 18) {
        frame.server_checksum = "0000_tampered_checksum".into();
    }
    Ok(SimMatchCheck {
        json_bytes: json.len(),
        digest: journal.canonical_bundle_digest(),
        clean: verify_and_bisect_replay(&journal),
        tampered: verify_and_bisect_replay(&tampered),
    })
}

/// Records a deterministic 30-tick 2-player match into a [`NetReplayJournal`], verifies clean
/// replay + JSON roundtrip, proves tampered tick-18 bisection pinpoints `Some(18)`, and checks
/// the optional game-owned [`IntegrityHook`] seam. Does this for a version 2 journal and for the
/// version 3 reference recording of the built-in simulation.
#[must_use]
pub fn run_replay_evidence_check() -> ReplayEvidenceReport {
    let peers = vec![
        ReplayPeerBinding::new(PeerId(1), PlayerId(1), 1, ReplicatedId(1)),
        ReplayPeerBinding::new(PeerId(2), PlayerId(2), 1, ReplicatedId(2)),
    ];
    let initial = vec![
        ReplicatedState2d::from_pixels(
            ReplicatedId(1),
            [0.0, 0.0],
            [0.0, 0.0],
            100,
            0,
            Some(PlayerId(1)),
            InterestScope::SpatialPublic,
        ),
        ReplicatedState2d::from_pixels(
            ReplicatedId(2),
            [32.0, 0.0],
            [0.0, 0.0],
            100,
            0,
            Some(PlayerId(2)),
            InterestScope::SpatialPublic,
        ),
    ];

    let mut server = ReplicationServer::new(0.0, 64);
    for p in &peers {
        server.add_peer(p.peer, p.player, p.team_id, [0.0, 0.0]);
    }
    for &ent in &initial {
        server.upsert_entity(ent);
    }

    let mut journal = NetReplayJournal::new(
        ReplayJournalHeader {
            protocol_version: 1,
            schema_hash: 0x5C4E_AA01,
            content_hash: 0xC077_0001,
            seed: 0x2026_1211,
            impairment_profile: NetProfile::WifiJitter,
            max_frames: 1024,
        },
        peers,
        initial,
    );

    for tick in 1..=30u64 {
        server.tick = tick;
        let i1 = MoveInput2d {
            tick,
            axis_x: if tick <= 20 { 127 } else { 0 },
            axis_y: 0,
            actions: 0,
        };
        let i2 = MoveInput2d {
            tick,
            axis_x: if tick % 2 == 0 { -64 } else { 64 },
            axis_y: 32,
            actions: 0,
        };
        let _ = server.apply_client_input(PeerId(1), ReplicatedId(1), i1);
        let _ = server.apply_client_input(PeerId(2), ReplicatedId(2), i2);
        let states: Vec<ReplicatedState2d> = server
            .entity_ids()
            .filter_map(|id| server.entity(id).copied())
            .collect();
        let csum = state_checksum(tick, &states);
        journal.record_frame(
            tick,
            vec![
                (PeerId(1), ReplicatedId(1), i1),
                (PeerId(2), ReplicatedId(2), i2),
            ],
            csum,
            TickNetTelemetry {
                bytes_in: 36,
                bytes_out: 68,
                reconciliations: 0,
                anomalies: 0,
                median_rtt_ms: 48,
            },
        );
    }

    let bundle_json = journal.to_json_string().unwrap_or_default();
    let roundtrip = NetReplayJournal::from_json_str(&bundle_json);
    let clean_res =
        roundtrip
            .as_ref()
            .map(verify_and_bisect_replay)
            .unwrap_or(ReplayBisectResult {
                first_divergent_tick: Some(0),
                ..ReplayBisectResult::default()
            });

    // Tamper tick 18 (index 17) checksum to prove exact bisection to tick 18.
    let mut tampered = journal.clone();
    if let Some(frame) = tampered.frames.get_mut(17) {
        frame.server_checksum = "0000_tampered_checksum".into();
    }
    let tampered_res = verify_and_bisect_replay(&tampered);

    // Exercise game-owned IntegrityHook seam (flag at 1 anomaly, refuse at 2 anomalies).
    let mut hook = ReplayReviewIntegrityHook::new(1, 2);
    let ev = IntegritySessionEvent::ServerAnomaly {
        anomaly: AnomalyEvent {
            player: PlayerId(9),
            tick: 18,
            code: "unowned_entity_control",
            detail: "attempted control of another player's entity".into(),
        },
    };
    let v1 = hook.on_event(&ev);
    let v2 = hook.on_event(&ev);
    let integrity_flagged_ok = matches!(v1, IntegrityVerdict::FlagForReplayReview { .. });
    let integrity_refused_ok = matches!(v2, IntegrityVerdict::RefuseSession { .. });

    let bundle_digest = journal.canonical_bundle_digest();
    let bundle_json_bytes = u32::try_from(bundle_json.len()).unwrap_or(u32::MAX);
    let clean_replay_verified = clean_res.verified && clean_res.ticks_verified == 30;
    let sim = check_builtin_sim_match();
    let (sim_replay_verified, sim_tampered_first_divergent_tick) = match &sim {
        Ok(c) => (
            c.clean.verified && c.clean.ticks_verified == SIM_MATCH_TICKS,
            c.tampered.first_divergent_tick,
        ),
        Err(_) => (false, None),
    };
    let passed = clean_replay_verified
        && tampered_res.first_divergent_tick == Some(18)
        && integrity_flagged_ok
        && integrity_refused_ok
        && sim_replay_verified
        && sim_tampered_first_divergent_tick == Some(18);

    ReplayEvidenceReport {
        recorded_ticks: 30,
        clean_replay_verified,
        tampered_first_divergent_tick: tampered_res.first_divergent_tick,
        bundle_json_bytes,
        bundle_digest,
        integrity_flagged_ok,
        integrity_refused_ok,
        sim_id: BUILTIN_MOVE2D_SIM_ID.into(),
        sim_recorded_ticks: SIM_MATCH_TICKS,
        sim_replay_verified,
        sim_tampered_first_divergent_tick,
        sim_bundle_json_bytes: sim
            .as_ref()
            .map_or(0, |c| u32::try_from(c.json_bytes).unwrap_or(u32::MAX)),
        sim_bundle_digest: sim.as_ref().map(|c| c.digest.clone()).unwrap_or_default(),
        sim_error: sim.err().map(|e| e.to_string()),
        passed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roster_journal() -> NetReplayJournal {
        let header = ReplayJournalHeader {
            protocol_version: 1,
            schema_hash: 7,
            content_hash: 8,
            seed: 9,
            impairment_profile: NetProfile::Lan,
            max_frames: 4,
        };
        let mut journal = NetReplayJournal::new(header, Vec::new(), Vec::new());
        let avatar = ReplicatedState2d::from_pixels(
            ReplicatedId(2),
            [24.0, 0.0],
            [0.0, 0.0],
            100,
            0,
            Some(PlayerId(2)),
            InterestScope::SpatialPublic,
        );
        let join = ReplayJoin {
            binding: ReplayPeerBinding::new(PeerId(2), PlayerId(2), 1, ReplicatedId(2)),
            avatar,
        };
        let input = MoveInput2d {
            tick: 3,
            axis_x: 64,
            axis_y: 0,
            actions: 0,
        };
        journal.record_frame_with_roster(
            3,
            vec![join],
            vec![(PeerId(2), ReplicatedId(2), input)],
            vec![ReplayLeave {
                peer: PeerId(2),
                entity: ReplicatedId(2),
            }],
            "c".into(),
            TickNetTelemetry::default(),
        );
        journal
    }

    /// The serialized bytes are fixed-width data only, so this golden holds on 64-bit native and
    /// wasm32 alike (CI runs this crate's library tests on wasm32-wasip1).
    #[test]
    fn roster_journal_json_is_golden_and_digest_is_width_clean() {
        let journal = roster_journal();
        let json = journal.to_json_string().unwrap();
        assert_eq!(json, GOLDEN_ROSTER_JSON);
        assert_eq!(NetReplayJournal::from_json_str(&json).unwrap(), journal);
        assert_eq!(journal.canonical_bundle_digest(), GOLDEN_ROSTER_DIGEST);
    }

    #[test]
    fn version_one_bundles_without_roster_changes_still_load() {
        let mut json = roster_journal().to_json_string().unwrap();
        json = json.replacen("\"format_version\":2", "\"format_version\":1", 1);
        let start = json.find(",\"joins\"").unwrap();
        let end = json.find(",\"leaves\"").unwrap();
        let leaves_end = json[end..].find("}]").unwrap() + end + 2;
        json.replace_range(start..leaves_end, "");
        let journal = NetReplayJournal::from_json_str(&json).unwrap();
        assert_eq!(journal.format_version, 1);
        assert!(journal.frames[0].joins.is_empty() && journal.frames[0].leaves.is_empty());
        let newer = json.replacen("\"format_version\":1", "\"format_version\":5", 1);
        assert!(NetReplayJournal::from_json_str(&newer).is_err());
    }

    const GOLDEN_ROSTER_JSON: &str = r#"{"format_version":2,"protocol_version":1,"schema_hash":7,"content_hash":8,"seed":9,"impairment_profile":"lan","max_frames":4,"peers":[],"initial_entities":[],"frames":[{"tick":3,"inputs":[[2,2,{"tick":3,"axis_x":64,"axis_y":0,"actions":0}]],"server_checksum":"c","telemetry":{"bytes_in":0,"bytes_out":0,"reconciliations":0,"anomalies":0,"median_rtt_ms":0},"joins":[{"binding":{"peer":2,"player":2,"team_id":1,"controlled_entity":2,"last_input_tick":0,"action_cooldown_until_tick":0},"avatar":{"id":2,"pos_x_q64":1536,"pos_y_q64":0,"vel_x_q16":0,"vel_y_q16":0,"health":100,"flags":0,"owner":2,"scope":{"kind":"spatial_public"}}}],"leaves":[{"peer":2,"entity":2}]}]}"#;
    const GOLDEN_ROSTER_DIGEST: &str =
        "ba47d3ce1d883c1897de1c8d949ec1271660e3e6b6842c458adaab1c9063f11f";

    #[test]
    fn replay_evidence_roundtrip_bisects_tampered_tick_and_is_width_clean() {
        let a = run_replay_evidence_check();
        let b = run_replay_evidence_check();
        eprintln!(
            "Replay evidence: ticks={}, verified={}, tampered_tick={:?}, json={} B, digest={}",
            a.recorded_ticks,
            a.clean_replay_verified,
            a.tampered_first_divergent_tick,
            a.bundle_json_bytes,
            &a.bundle_digest[..16]
        );
        eprintln!(
            "Version 3 match: ticks={}, verified={}, tampered_tick={:?}, json={} B, digest={}",
            a.sim_recorded_ticks,
            a.sim_replay_verified,
            a.sim_tampered_first_divergent_tick,
            a.sim_bundle_json_bytes,
            &a.sim_bundle_digest[..16]
        );
        assert!(a.passed, "replay evidence failed: {a:?}");
        assert_eq!(a.bundle_digest, b.bundle_digest);
        assert_eq!(a.tampered_first_divergent_tick, Some(18));
        assert!(a.sim_replay_verified, "{a:?}");
        assert_eq!(a.sim_tampered_first_divergent_tick, Some(18));
    }

    // Recorded with aa94370 after 86 admissions and removals, before the first
    // out-of-bounds join. Replaying with today's rules must diverge on that join.
    #[test]
    fn old_high_avatar_join_replays_only_under_its_recorded_rules() {
        let raw = include_str!("../tests/data/builtin_move_v1_late_join.json");
        let mut journal = NetReplayJournal::from_json_str(raw).unwrap();
        assert_eq!(journal.to_json_string().unwrap(), raw);
        assert_eq!(
            journal.canonical_bundle_digest(),
            "ff9588c2d91e2f4eae02f6183512cf52f6d5a5b64840288f2b33eec78f5b46ab"
        );
        assert!(verify_and_bisect_replay(&journal).verified);
        journal.sim_id = BUILTIN_MOVE2D_SIM_ID.to_owned();
        assert_eq!(
            verify_and_bisect_replay(&journal).first_divergent_tick,
            Some(87)
        );
    }

    /// The version 3 match is the same bytes on 64-bit native and wasm32 (CI runs this crate's
    /// library tests on wasm32-wasip1).
    #[test]
    fn the_version_three_match_digest_is_golden() {
        let report = run_replay_evidence_check();
        assert_eq!(report.sim_error, None);
        assert_eq!(
            report.sim_bundle_digest,
            "aa4d26d5b4ae6d83268003c8e2ecffdd43a466ad5067a89d35790f8c19af27dd"
        );
        // This two-player fixture exercises the original spawn row on both versions.
        let mut legacy = record_builtin_sim_match().unwrap();
        legacy.sim_id = crate::LEGACY_MOVE2D_SIM_ID.into();
        assert!(verify_and_bisect_replay(&legacy).verified);
        assert_eq!(legacy.canonical_bundle_digest(), GOLDEN_SIM_MATCH_DIGEST);
    }

    const GOLDEN_SIM_MATCH_DIGEST: &str =
        "b427a5805858d687a16c40f5c66bf7e5699448fa1548eadddf0065bae5ed5f8e";

    /// Every frame of the match, its events in order, and its JSON round trip.
    #[test]
    fn the_version_three_match_records_what_the_simulation_was_given() {
        let journal = record_builtin_sim_match().unwrap();
        assert_eq!(journal.format_version, SIM_FORMAT);
        assert_eq!(journal.sim_id, BUILTIN_MOVE2D_SIM_ID);
        assert_eq!(journal.frames.len(), 30);
        let kinds = |tick: u64| -> Vec<&'static str> {
            journal.frames[usize::try_from(tick - 1).unwrap()]
                .events
                .iter()
                .map(|e| match e {
                    ReplayEvent::Join { .. } => "join",
                    ReplayEvent::Input { .. } => "input",
                    ReplayEvent::Leave { .. } => "leave",
                    ReplayEvent::Restore { .. } => "restore",
                    ReplayEvent::Patch { .. } => "patch",
                })
                .collect()
        };
        assert_eq!(kinds(1), ["join", "join", "input", "input"]);
        assert_eq!(kinds(12), ["restore", "input", "input"]);
        assert_eq!(kinds(25), ["leave", "input"]);
        assert_eq!(kinds(26), ["input"]);
        let json = journal.to_json_string().unwrap();
        assert_eq!(NetReplayJournal::from_json_str(&json).unwrap(), journal);
    }

    /// Without the Restore, the world entity added at tick 12 is missing from the replay, which
    /// diverges there.
    #[test]
    fn a_dropped_world_edit_diverges_at_its_tick() {
        let mut journal = record_builtin_sim_match().unwrap();
        journal.frames[11]
            .events
            .retain(|e| !matches!(e, ReplayEvent::Restore { .. }));
        let result = verify_and_bisect_replay(&journal);
        assert_eq!(result.first_divergent_tick, Some(12), "{result:?}");
        assert_eq!(result.ticks_verified, 11);
        assert_eq!(result.culprit_events.len(), 2);
    }

    /// Heavy frames are evicted by bytes before `max_frames` is reached, up to a checkpoint, so
    /// a journal of many large ticks keeps its newest frames instead of restarting every tick.
    #[test]
    fn heavy_frames_are_evicted_by_bytes() {
        let header = ReplayJournalHeader {
            protocol_version: 1,
            schema_hash: 1,
            content_hash: 1,
            seed: 1,
            impairment_profile: NetProfile::Lan,
            max_frames: 36_000,
        };
        let mut journal = NetReplayJournal::for_sim(header, "test.heavy", b"start").unwrap();
        let payload = encode_b64(&[7; MAX_REPLAY_INPUT_BYTES]);
        let frame_cost = 10 * (payload.len() + REPLAY_EVENT_OVERHEAD_BYTES);
        for tick in 1..=1000u64 {
            let events = (0..10)
                .map(|_| ReplayEvent::Input {
                    peer: PeerId(1),
                    input_tick: tick,
                    payload: payload.clone(),
                })
                .collect();
            let checkpoint = journal
                .wants_checkpoint(tick)
                .then(|| tick.to_le_bytes().to_vec());
            journal.record_sim_frame(
                NetReplayFrame {
                    tick,
                    inputs: Vec::new(),
                    server_checksum: String::new(),
                    telemetry: TickNetTelemetry::default(),
                    joins: Vec::new(),
                    leaves: Vec::new(),
                    events,
                },
                checkpoint,
            );
            let held: usize = journal.frames.iter().map(frame_event_cost).sum();
            assert_eq!(held, journal.recorder.event_bytes);
            assert!(
                held <= MAX_REPLAY_EVENT_BYTES + frame_cost,
                "tick {tick}: {held}"
            );
        }
        let most = MAX_REPLAY_EVENT_BYTES / frame_cost;
        let kept = journal.frames.len();
        assert!(
            (most / 2..=most).contains(&kept),
            "{kept} of at most {most}"
        );
        let front = journal.frames.front().unwrap().tick;
        assert_eq!(
            decode_b64(&journal.initial_checkpoint).unwrap(),
            (front - 1).to_le_bytes()
        );
        assert_eq!(journal.frames.back().unwrap().tick, 1000);
        // A loaded copy counts the same bytes.
        let parsed = NetReplayJournal::from_json_str(&journal.to_json_string().unwrap()).unwrap();
        assert_eq!(parsed.recorder.event_bytes, journal.recorder.event_bytes);
    }

    /// A join the replayed simulation places differently than the live one did is a
    /// divergence, even before the checksum differs.
    #[test]
    fn a_join_placed_differently_diverges_at_its_tick() {
        let mut journal = record_builtin_sim_match().unwrap();
        for event in &mut journal.frames[0].events {
            if let ReplayEvent::Join { peer, entity, .. } = event
                && *peer == PeerId(2)
            {
                *entity = Some(ReplicatedId(7));
            }
        }
        let result = verify_and_bisect_replay(&journal);
        assert_eq!(result.first_divergent_tick, Some(1), "{result:?}");
        assert!(
            result
                .actual_checksum
                .as_deref()
                .is_some_and(|a| a.starts_with("join of peer 2 placed")),
            "{result:?}"
        );
    }

    /// Hostile or broken version 3 bundles are refused with a structured error when loaded,
    /// before anything is replayed.
    #[test]
    fn malformed_version_three_bundles_are_refused_on_load() {
        let journal = record_builtin_sim_match().unwrap();
        let json = journal.to_json_string().unwrap();
        let big_input = encode_b64(&vec![0; MAX_REPLAY_INPUT_BYTES + 1]);
        let big_checkpoint = encode_b64(&vec![0; MAX_CHECKPOINT_BYTES + 1]);
        let max_input = encode_b64(&[0; MAX_REPLAY_INPUT_BYTES]);
        let input = |payload: &String| ReplayEvent::Input {
            peer: PeerId(1),
            input_tick: 1,
            payload: payload.clone(),
        };
        let mut cases: Vec<(&str, NetReplayJournal)> = Vec::new();
        let mut edit = |name, f: &dyn Fn(&mut NetReplayJournal)| {
            let mut j = journal.clone();
            f(&mut j);
            cases.push((name, j));
        };
        edit("bad sim id", &|j| j.sim_id = "Not A Sim!".into());
        edit("empty sim id", &|j| j.sim_id.clear());
        edit("bad base64", &|j| j.initial_checkpoint = "!!!!".into());
        edit("oversized checkpoint", &|j| {
            j.initial_checkpoint.clone_from(&big_checkpoint);
        });
        edit("oversized input", &|j| {
            j.frames[0].events.push(input(&big_input))
        });
        edit("oversized restore", &|j| {
            j.frames[0].events.push(ReplayEvent::Restore {
                checkpoint: big_checkpoint.clone(),
            });
        });
        edit("frame over budget", &|j| {
            for _ in 0..20 {
                j.frames[0].events.push(input(&max_input));
            }
        });
        edit("legacy roster mixed in", &|j| {
            j.peers.push(ReplayPeerBinding::new(
                PeerId(1),
                PlayerId(1),
                1,
                ReplicatedId(1),
            ));
        });
        edit("legacy inputs mixed in", &|j| {
            j.frames[0].inputs.push((
                PeerId(1),
                ReplicatedId(1),
                MoveInput2d {
                    tick: 1,
                    axis_x: 0,
                    axis_y: 0,
                    actions: 0,
                },
            ));
        });
        edit("version 2 with v3 data", &|j| j.format_version = 2);
        for (name, case) in cases {
            let raw = serde_json::to_string(&case).unwrap();
            assert!(
                NetReplayJournal::from_json_str(&raw).is_err(),
                "{name} was accepted"
            );
        }
        // An unknown event kind, and a bundle over the cap.
        let unknown = json.replacen("\"kind\":\"leave\"", "\"kind\":\"teleport\"", 1);
        assert_ne!(unknown, json);
        assert!(NetReplayJournal::from_json_str(&unknown).is_err());
        let padded = json.clone() + &" ".repeat(MAX_REPLAY_BUNDLE_BYTES + 1 - json.len());
        assert!(NetReplayJournal::from_json_str(&padded).is_err());
        // A checkpoint that decodes but is not a checkpoint fails the replay, not the caller.
        let mut garbage = journal.clone();
        garbage.initial_checkpoint = encode_b64(b"PTCK garbage");
        let raw = serde_json::to_string(&garbage).unwrap();
        let loaded = NetReplayJournal::from_json_str(&raw).unwrap();
        let result = verify_and_bisect_replay(&loaded);
        assert!(
            !result.verified && result.unverifiable.is_some(),
            "{result:?}"
        );
    }

    #[test]
    fn noop_integrity_hook_never_refuses_and_oversized_challenge_fails_closed() {
        let mut noop = NoOpIntegrityHook;
        let start = IntegritySessionEvent::SessionStarted {
            player: PlayerId(1),
            peer: PeerId(1),
        };
        assert_eq!(noop.on_event(&start), IntegrityVerdict::Allow);

        let mut policy = ReplayReviewIntegrityHook::new(2, 4);
        let big = IntegritySessionEvent::OpaqueChallengeResponse {
            player: PlayerId(1),
            payload: vec![0xAA; MAX_INTEGRITY_PAYLOAD_BYTES + 1],
        };
        assert!(matches!(
            policy.on_event(&big),
            IntegrityVerdict::RefuseSession { .. }
        ));
    }
}
