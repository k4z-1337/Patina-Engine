//! The game simulation a [`crate::DedicatedServerHost`] runs, and the one it runs by default.
//!
//! A game plugs its authoritative simulation into the dedicated host by implementing
//! [`DedicatedSimHook`]. The host keeps everything else: transports, rate limits, the session
//! handshake and authentication, the integrity hook, metrics and the replay journal. The sim only
//! sees admitted players and their accepted inputs, never addresses, tickets or secrets.
//!
//! The same trait replays a match: [`crate::verify_and_bisect_replay_with`] restores the journal's
//! starting checkpoint into a fresh sim and feeds it the recorded joins, inputs and leaves, so a
//! replay checks the game's own code. A sim must therefore be deterministic: the same checkpoint
//! and the same calls give the same checksums on every target.
//!
//! [`BuiltInMoveSim`] is the default: 2D avatars moved by [`MoveInput2d`], the harness the host
//! ran before games could plug in their own.
#![forbid(unsafe_code)]

use crate::modes::state_checksum;
use crate::replication::{
    AnomalyEvent, InterestScope, MoveInput2d, PeerCheckpoint, ReplicatedId, ReplicatedState2d,
    ReplicationServer,
};
use crate::session::{AssignRefusal, RejectCode};
use crate::traits::{NetError, PeerId, PlayerId};
use std::collections::BTreeMap;

/// The built-in simulation's ID in replay journals.
pub const BUILTIN_MOVE2D_SIM_ID: &str = "patina.builtin_move2d.v2";
/// Recordings made before avatar allocation respected existing entities and wire bounds.
pub const LEGACY_MOVE2D_SIM_ID: &str = "patina.builtin_move2d.v1";
/// Longest simulation ID; IDs use only `a-z`, `0-9`, `.`, `_` and `-`.
pub const MAX_SIM_ID_BYTES: usize = 64;
/// Largest checkpoint a simulation may produce.
pub const MAX_CHECKPOINT_BYTES: usize = 256 * 1024;

/// What a simulation did with one input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimInputOutcome {
    /// The input was applied (or examined and rejected in a way that may change state, such as
    /// counting an anomaly against the player). It is recorded in the replay journal.
    Applied,
    /// The input was not understood and changed nothing. It is not recorded.
    Ignored,
}

/// A deterministic authoritative game simulation driven by [`crate::DedicatedServerHost`].
///
/// Each server tick the host applies, in order: players admitted and removed while it polled,
/// the tick's inputs sorted by `(peer, input tick, arrival)`, then [`Self::step_tick`]. It then
/// reads [`Self::state_checksum`] and sends each player [`Self::snapshot_for`].
pub trait DedicatedSimHook: Send {
    /// Stable ID recorded in replay journals, such as `"mygame.arena.v3"`; see [`valid_sim_id`].
    fn sim_id(&self) -> &str;

    /// Place a player the session handshake admitted, returning the entity it controls, if any.
    /// A refusal is sent to the client as a `Reject`.
    ///
    /// # Errors
    /// The refusal, such as [`RejectCode::ServerFull`] when the game has no room.
    fn admit(
        &mut self,
        peer: PeerId,
        player: PlayerId,
        tick: u64,
    ) -> Result<Option<ReplicatedId>, AssignRefusal>;

    /// Remove an admitted player who disconnected or was refused.
    fn remove(&mut self, peer: PeerId, tick: u64);

    /// Apply one accepted input. `input_tick` is the client's tick from its `InputFrame`.
    /// Anomalies pushed to `anomalies` go to the host's integrity hook.
    fn apply_input(
        &mut self,
        peer: PeerId,
        input_tick: u64,
        payload: &[u8],
        tick: u64,
        anomalies: &mut Vec<AnomalyEvent>,
    ) -> SimInputOutcome;

    /// Advance the simulation by one fixed tick, after the tick's inputs.
    fn step_tick(&mut self, tick: u64, anomalies: &mut Vec<AnomalyEvent>);

    /// The state payload to send `peer` this tick, if any. It must not change the state that
    /// [`Self::state_checksum`] or [`Self::capture_checkpoint`] covers.
    fn snapshot_for(&mut self, peer: PeerId, tick: u64) -> Option<Vec<u8>>;

    /// Canonical, pointer-width-clean digest of the authoritative state at `tick`.
    fn state_checksum(&self, tick: u64) -> String;

    /// The whole simulation state in at most [`MAX_CHECKPOINT_BYTES`] fixed-width bytes, so a
    /// replay can start from it. It must hold nothing private, such as chat text.
    ///
    /// # Errors
    /// When the state cannot be encoded.
    fn capture_checkpoint(&self) -> Result<Vec<u8>, NetError>;

    /// Replace the whole simulation state with a checkpoint from [`Self::capture_checkpoint`].
    ///
    /// # Errors
    /// When `bytes` is not a valid checkpoint for this simulation. Untrusted bytes must fail
    /// here, never panic.
    fn restore_checkpoint(&mut self, bytes: &[u8]) -> Result<(), NetError>;
}

/// Whether `id` is a valid simulation ID: 1 to 64 bytes of `a-z`, `0-9`, `.`, `_` and `-`.
#[must_use]
pub fn valid_sim_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_SIM_ID_BYTES
        && id
            .bytes()
            .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' | b'-'))
}

/// The default simulation: each player controls one 2D avatar moved by [`MoveInput2d`] inputs,
/// validated and integrated in fixed point by [`ReplicationServer`].
pub struct BuiltInMoveSim {
    server: ReplicationServer,
    players: BTreeMap<PeerId, (PlayerId, ReplicatedId)>,
    next_entity_id: u64,
    legacy: bool,
}

impl BuiltInMoveSim {
    /// A simulation whose snapshots show each player what is within `view_radius_px` (the whole
    /// level when 0), at most `max_visible_entities` entities.
    #[must_use]
    pub fn new(view_radius_px: f32, max_visible_entities: usize) -> Self {
        Self {
            server: ReplicationServer::new(view_radius_px, max_visible_entities),
            players: BTreeMap::new(),
            next_entity_id: 1,
            legacy: false,
        }
    }

    /// Select the recorded admission rules before restoring a checkpoint. A game's
    /// own simulation ID still needs its own hook.
    #[must_use]
    pub fn for_replay_id(id: &str) -> Option<Self> {
        let legacy = match id {
            BUILTIN_MOVE2D_SIM_ID => false,
            LEGACY_MOVE2D_SIM_ID => true,
            _ => return None,
        };
        Some(Self {
            legacy,
            ..Self::for_replay()
        })
    }

    fn allocate_avatar(&self) -> Result<(ReplicatedId, [f32; 2]), AssignRefusal> {
        let full = || AssignRefusal {
            code: RejectCode::ServerFull,
            detail: "no free replicated entity ID".into(),
        };
        let mut id = u32::try_from(self.next_entity_id).map_err(|_| full())?;
        if self.legacy {
            // Preserve the exact v1 float rounding, including positions outside wire bounds.
            #[allow(clippy::cast_precision_loss)]
            let x = (id.saturating_sub(1) as f32) * 24.0;
            return Ok((ReplicatedId(id), [x, 0.0]));
        }
        while self.server.entity(ReplicatedId(id)).is_some() {
            id = id.checked_add(1).ok_or_else(full)?;
        }
        let entity = ReplicatedId(id);
        // Keep the original row through x=2040. Further admissions use 100×100
        // slots outside that row, leaving 48 px of movement inside the wire limit.
        const FIRST_GRID_ID: u32 = 87;
        if id < FIRST_GRID_ID {
            let column = u16::try_from(id.saturating_sub(1)).map_err(|_| full())?;
            return Ok((entity, [f32::from(column) * 24.0, 0.0]));
        }
        const SLOTS: u32 = 10_000;
        let start = (id - FIRST_GRID_ID) % SLOTS;
        // An earlier player may still be here after a full cycle, or may have
        // moved into a future slot. Never allocate a slot occupied by an avatar.
        let occupied: std::collections::BTreeSet<_> = self
            .players
            .values()
            .filter_map(|(_, avatar)| self.server.entity(*avatar))
            .map(|st| [st.pos_x_q64, st.pos_y_q64])
            .collect();
        for offset in 0..SLOTS {
            let slot = (start + offset) % SLOTS;
            let col = i16::try_from(slot % 100).map_err(|_| full())?;
            let row = i16::try_from(slot / 100).map_err(|_| full())?;
            let x = if col < 50 { col } else { col - 100 } * 40;
            let y = if row < 50 { row + 1 } else { row - 100 } * 40;
            if !occupied.contains(&[i32::from(x) * 64, i32::from(y) * 64]) {
                return Ok((entity, [f32::from(x), f32::from(y)]));
            }
        }
        Err(AssignRefusal {
            code: RejectCode::ServerFull,
            detail: "all built-in avatar spawn positions are occupied".into(),
        })
    }

    /// A simulation for replaying journals, which never sends snapshots.
    #[must_use]
    pub fn for_replay() -> Self {
        Self::new(0.0, 256)
    }

    /// Make the checkpoint between removal and replacement of one world entity.
    /// Only called for edits which would otherwise restart the journal. Round-trip
    /// through the built-in simulation so the midpoint is itself replayable.
    pub(crate) fn removal_checkpoint(before: &[u8], after: &[u8]) -> Option<Vec<u8>> {
        let mut old = Self::for_replay();
        let mut new = Self::for_replay();
        old.restore_checkpoint(before).ok()?;
        new.restore_checkpoint(after).ok()?;
        let removed = {
            let mut missing = old
                .server
                .entity_ids()
                .filter(|id| new.server.entity(*id).is_none());
            let id = missing.next()?;
            if missing.next().is_some() || old.players.values().any(|(_, avatar)| *avatar == id) {
                return None;
            }
            id
        };
        old.server.despawn_entity(removed);
        old.capture_checkpoint().ok()
    }

    /// The replication server holding the simulation's entities.
    #[must_use]
    pub fn replication(&self) -> &ReplicationServer {
        &self.server
    }

    /// Mutable access, for changing the world outside of inputs. On a running host use
    /// `DedicatedServerHost::edit_sim`, which records the change for replay.
    pub fn replication_mut(&mut self) -> &mut ReplicationServer {
        &mut self.server
    }

    /// Test only: use up every entity ID.
    #[cfg(test)]
    pub(crate) fn exhaust_entity_ids(&mut self) {
        self.next_entity_id = u64::from(u32::MAX) + 1;
    }

    /// The entity `peer` controls.
    #[must_use]
    pub fn controlled_entity(&self, peer: PeerId) -> Option<ReplicatedId> {
        self.players.get(&peer).map(|(_, entity)| *entity)
    }
}

impl DedicatedSimHook for BuiltInMoveSim {
    fn sim_id(&self) -> &str {
        if self.legacy {
            LEGACY_MOVE2D_SIM_ID
        } else {
            BUILTIN_MOVE2D_SIM_ID
        }
    }

    fn admit(
        &mut self,
        peer: PeerId,
        player: PlayerId,
        _tick: u64,
    ) -> Result<Option<ReplicatedId>, AssignRefusal> {
        let (entity, position) = self.allocate_avatar()?;
        self.next_entity_id = u64::from(entity.0) + 1;
        self.server.add_peer(peer, player, 1, position);
        self.server.upsert_entity(ReplicatedState2d::from_pixels(
            entity,
            position,
            [0.0, 0.0],
            100,
            0,
            Some(player),
            InterestScope::SpatialPublic,
        ));
        self.players.insert(peer, (player, entity));
        Ok(Some(entity))
    }

    fn remove(&mut self, peer: PeerId, _tick: u64) {
        if let Some((_, entity)) = self.players.remove(&peer) {
            self.server.despawn_entity(entity);
        }
        self.server.remove_peer(peer);
    }

    fn apply_input(
        &mut self,
        peer: PeerId,
        _input_tick: u64,
        payload: &[u8],
        _tick: u64,
        anomalies: &mut Vec<AnomalyEvent>,
    ) -> SimInputOutcome {
        let (Ok(input), Some(&(_, entity))) =
            (MoveInput2d::decode(payload), self.players.get(&peer))
        else {
            return SimInputOutcome::Ignored;
        };
        let before = self.server.anomalies_total;
        let _ = self.server.apply_client_input(peer, entity, input);
        anomalies.extend(self.server.anomalies_since(before).cloned());
        SimInputOutcome::Applied
    }

    fn step_tick(&mut self, tick: u64, _anomalies: &mut Vec<AnomalyEvent>) {
        // Avatars move as their inputs arrive; nothing else moves on its own.
        self.server.tick = tick;
    }

    fn snapshot_for(&mut self, peer: PeerId, tick: u64) -> Option<Vec<u8>> {
        self.server.tick = tick;
        self.server
            .build_snapshot_for_peer(peer)
            .ok()?
            .encode()
            .ok()
    }

    fn state_checksum(&self, tick: u64) -> String {
        let states: Vec<ReplicatedState2d> = self
            .server
            .entity_ids()
            .filter_map(|id| self.server.entity(id).copied())
            .collect();
        state_checksum(tick, &states)
    }

    fn capture_checkpoint(&self) -> Result<Vec<u8>, NetError> {
        let peer_count = count_u32(self.server.peer_count())?;
        let entity_count = count_u32(self.server.entity_ids().count())?;
        let capacity = checkpoint_size(u64::from(peer_count), u64::from(entity_count))?;
        let mut w = Vec::with_capacity(capacity);
        w.extend_from_slice(CHECKPOINT_MAGIC);
        w.extend_from_slice(&CHECKPOINT_VERSION.to_le_bytes());
        w.extend_from_slice(&self.next_entity_id.to_le_bytes());
        w.extend_from_slice(&peer_count.to_le_bytes());
        for p in self.server.peer_checkpoints() {
            w.extend_from_slice(&p.peer.0.to_le_bytes());
            w.extend_from_slice(&p.player.0.to_le_bytes());
            w.extend_from_slice(&p.team_id.to_le_bytes());
            w.extend_from_slice(&p.observer_pos_q64[0].to_le_bytes());
            w.extend_from_slice(&p.observer_pos_q64[1].to_le_bytes());
            w.extend_from_slice(&p.last_processed_input_tick.to_le_bytes());
            w.extend_from_slice(&p.action_cooldown_until_tick.to_le_bytes());
            let entity = self.players.get(&p.peer).map(|(_, e)| *e);
            w.push(u8::from(entity.is_some()));
            w.extend_from_slice(&entity.map_or(0, |e| e.0).to_le_bytes());
        }
        w.extend_from_slice(&entity_count.to_le_bytes());
        for state in self
            .server
            .entity_ids()
            .filter_map(|id| self.server.entity(id))
        {
            w.extend_from_slice(&state.id.0.to_le_bytes());
            w.extend_from_slice(&state.pos_x_q64.to_le_bytes());
            w.extend_from_slice(&state.pos_y_q64.to_le_bytes());
            w.extend_from_slice(&state.vel_x_q16.to_le_bytes());
            w.extend_from_slice(&state.vel_y_q16.to_le_bytes());
            w.extend_from_slice(&state.health.to_le_bytes());
            w.extend_from_slice(&state.flags.to_le_bytes());
            w.push(u8::from(state.owner.is_some()));
            w.extend_from_slice(&state.owner.map_or(0, |p| p.0).to_le_bytes());
            let (tag, value) = match state.scope {
                InterestScope::SpatialPublic => (0u8, 0u64),
                InterestScope::OwnerOnly { owner } => (1, owner.0),
                InterestScope::TeamOnly { team_id } => (2, u64::from(team_id)),
                InterestScope::Global => (3, 0),
            };
            w.push(tag);
            w.extend_from_slice(&value.to_le_bytes());
        }
        if w.len() != capacity {
            return Err(checkpoint_error(
                "checkpoint size disagrees with its counts".into(),
            ));
        }
        Ok(w)
    }

    fn restore_checkpoint(&mut self, bytes: &[u8]) -> Result<(), NetError> {
        if bytes.len() > MAX_CHECKPOINT_BYTES {
            return Err(checkpoint_error("checkpoint exceeds the size cap".into()));
        }
        let mut r = Reader { bytes, at: 0 };
        if r.take(4)? != CHECKPOINT_MAGIC {
            return Err(checkpoint_error("not a built-in move checkpoint".into()));
        }
        let version = r.u16()?;
        if version != CHECKPOINT_VERSION {
            return Err(checkpoint_error(format!(
                "checkpoint version {version}, expected {CHECKPOINT_VERSION}"
            )));
        }
        let next_entity_id = r.u64()?;
        let peer_count = r.count(usize::from(PEER_BYTES))?;
        let mut peers = Vec::with_capacity(peer_count);
        let mut players = BTreeMap::new();
        for _ in 0..peer_count {
            let checkpoint = PeerCheckpoint {
                peer: PeerId(r.u64()?),
                player: PlayerId(r.u64()?),
                team_id: r.u16()?,
                observer_pos_q64: [r.i32()?, r.i32()?],
                last_processed_input_tick: r.u64()?,
                action_cooldown_until_tick: r.u64()?,
            };
            let has_entity = r.flag()?;
            let entity = ReplicatedId(r.u32()?);
            if has_entity {
                players.insert(checkpoint.peer, (checkpoint.player, entity));
            }
            peers.push(checkpoint);
        }
        let entity_count = r.count(usize::from(ENTITY_BYTES))?;
        let mut entities = Vec::with_capacity(entity_count);
        for _ in 0..entity_count {
            let id = ReplicatedId(r.u32()?);
            let pos_x_q64 = r.i32()?;
            let pos_y_q64 = r.i32()?;
            let vel_x_q16 = r.i16()?;
            let vel_y_q16 = r.i16()?;
            let health = r.u16()?;
            let flags = r.u16()?;
            let has_owner = r.flag()?;
            let owner = r.u64()?;
            let tag = r.take(1)?[0];
            let value = r.u64()?;
            let scope = match tag {
                0 => InterestScope::SpatialPublic,
                1 => InterestScope::OwnerOnly {
                    owner: PlayerId(value),
                },
                2 => InterestScope::TeamOnly {
                    team_id: u16::try_from(value)
                        .map_err(|_| checkpoint_error("team ID out of range".into()))?,
                },
                3 => InterestScope::Global,
                other => return Err(checkpoint_error(format!("unknown interest scope {other}"))),
            };
            entities.push(ReplicatedState2d {
                id,
                pos_x_q64,
                pos_y_q64,
                vel_x_q16,
                vel_y_q16,
                health,
                flags,
                owner: has_owner.then_some(PlayerId(owner)),
                scope,
            });
        }
        if r.at != bytes.len() {
            return Err(checkpoint_error(
                "trailing bytes after the checkpoint".into(),
            ));
        }
        self.server.restore_checkpoint(&peers, &entities);
        self.players = players;
        self.next_entity_id = next_entity_id;
        Ok(())
    }
}

const CHECKPOINT_MAGIC: &[u8; 4] = b"PTCK";
const CHECKPOINT_VERSION: u16 = 1;
/// Magic, version, next entity ID and the two record counts.
const HEADER_BYTES: u64 = 4 + 2 + 8 + 4 + 4;
const PEER_BYTES: u16 = 8 + 8 + 2 + 4 + 4 + 8 + 8 + 1 + 4;
const ENTITY_BYTES: u16 = 4 + 4 + 4 + 2 + 2 + 2 + 2 + 1 + 8 + 1 + 8;

/// Check the encoded size before allocating either the peer list or the checkpoint.
fn checkpoint_size(peers: u64, entities: u64) -> Result<usize, NetError> {
    let bytes = peers
        .checked_mul(u64::from(PEER_BYTES))
        .and_then(|n| n.checked_add(HEADER_BYTES))
        .and_then(|n| n.checked_add(entities.checked_mul(u64::from(ENTITY_BYTES))?))
        .ok_or_else(|| checkpoint_error("size overflow checking checkpoint cap".into()))?;
    let cap = u64::try_from(MAX_CHECKPOINT_BYTES)
        .map_err(|_| checkpoint_error("checkpoint cap exceeds u64".into()))?;
    if bytes > cap {
        return Err(checkpoint_error(format!(
            "{bytes} bytes exceed the {cap}-byte checkpoint cap"
        )));
    }
    usize::try_from(bytes).map_err(|_| checkpoint_error("checkpoint does not fit in memory".into()))
}

fn checkpoint_error(detail: String) -> NetError {
    NetError::Rejected {
        code: "invalid_checkpoint",
        detail,
    }
}

fn count_u32(len: usize) -> Result<u32, NetError> {
    u32::try_from(len).map_err(|_| checkpoint_error("record count exceeds checkpoint cap".into()))
}

/// Bounds-checked little-endian reader over untrusted checkpoint bytes.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], NetError> {
        let end = self
            .at
            .checked_add(n)
            .filter(|end| *end <= self.bytes.len())
            .ok_or_else(|| checkpoint_error("checkpoint ends early".into()))?;
        let out = &self.bytes[self.at..end];
        self.at = end;
        Ok(out)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N], NetError> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }
    fn u16(&mut self) -> Result<u16, NetError> {
        Ok(u16::from_le_bytes(self.array()?))
    }
    fn i16(&mut self) -> Result<i16, NetError> {
        Ok(i16::from_le_bytes(self.array()?))
    }
    fn u32(&mut self) -> Result<u32, NetError> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn i32(&mut self) -> Result<i32, NetError> {
        Ok(i32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Result<u64, NetError> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    fn flag(&mut self) -> Result<bool, NetError> {
        match self.take(1)?[0] {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(checkpoint_error(format!("flag byte {other} is not 0 or 1"))),
        }
    }
    /// A `u32` item count, refused unless that many `item_bytes` items fit in what is left, so
    /// a forged count cannot reserve memory.
    fn count(&mut self, item_bytes: usize) -> Result<usize, NetError> {
        let count = usize::try_from(self.u32()?)
            .map_err(|_| checkpoint_error("count does not fit in memory".into()))?;
        let need = count
            .checked_mul(item_bytes)
            .ok_or_else(|| checkpoint_error("count overflows".into()))?;
        if need > self.bytes.len() - self.at {
            return Err(checkpoint_error(format!(
                "count {count} needs {need} bytes, {} left",
                self.bytes.len() - self.at
            )));
        }
        Ok(count)
    }
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard padded RFC 4648 base64.
pub(crate) fn encode_b64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(char::from(B64[((n >> (18 - 6 * i)) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Strict decoding of [`encode_b64`]'s output: padding required, no whitespace, and unused bits
/// zero, so each byte string has exactly one encoding.
pub(crate) fn decode_b64(text: &str) -> Result<Vec<u8>, NetError> {
    let bad = |why: &str| NetError::Malformed {
        reason: format!("invalid base64: {why}"),
    };
    let raw = text.as_bytes();
    if !raw.len().is_multiple_of(4) {
        return Err(bad("length is not a multiple of 4"));
    }
    let value = |c: u8| -> Result<u32, NetError> {
        B64.iter()
            .position(|&x| x == c)
            .and_then(|i| u32::try_from(i).ok())
            .ok_or_else(|| bad("unexpected character"))
    };
    let mut out = Vec::with_capacity(raw.len() / 4 * 3);
    let quads = raw.len() / 4;
    for (q, quad) in raw.chunks(4).enumerate() {
        let pad = quad.iter().rev().take_while(|&&c| c == b'=').count();
        if pad > 2 || (pad > 0 && q + 1 != quads) {
            return Err(bad("misplaced padding"));
        }
        let mut n = 0u32;
        for &c in &quad[..4 - pad] {
            n = (n << 6) | value(c)?;
        }
        n <<= 6 * pad;
        let [_, b0, b1, b2] = n.to_be_bytes();
        let bytes = [b0, b1, b2];
        let keep = 3 - pad;
        if bytes[keep..].iter().any(|&b| b != 0) {
            return Err(bad("non-zero padding bits"));
        }
        out.extend_from_slice(&bytes[..keep]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_rfc_4648_and_rejects_malformed_text() {
        for (raw, text) in [
            (&b""[..], ""),
            (b"f", "Zg=="),
            (b"fo", "Zm8="),
            (b"foo", "Zm9v"),
            (b"foob", "Zm9vYg=="),
            (b"fooba", "Zm9vYmE="),
            (b"foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(encode_b64(raw), text);
            assert_eq!(decode_b64(text).unwrap(), raw);
        }
        for bad in ["Zg", "Zg=", "Z===", "Zh==", "Zm9v\n", "Zg==Zg==", "Zm9!"] {
            assert!(decode_b64(bad).is_err(), "{bad:?} decoded");
        }
    }

    #[test]
    fn sim_ids_are_short_lowercase_ascii() {
        assert!(valid_sim_id(BUILTIN_MOVE2D_SIM_ID));
        assert!(valid_sim_id("my-game_2.arena"));
        for bad in ["", "../bad", "BAD", "with space", &"a".repeat(65)] {
            assert!(!valid_sim_id(bad), "{bad:?}");
        }
    }

    #[test]
    fn admission_leaves_existing_world_entities_intact() {
        let mut sim = BuiltInMoveSim::for_replay();
        let world = ReplicatedState2d::from_pixels(
            ReplicatedId(1),
            [5.0, 6.0],
            [0.0, 0.0],
            17,
            0,
            None,
            InterestScope::SpatialPublic,
        );
        sim.replication_mut().upsert_entity(world);
        let peer = PeerId(1);
        let avatar = sim.admit(peer, PlayerId(1), 1).unwrap().unwrap();
        assert_eq!(sim.replication().entity(world.id), Some(&world));
        assert_eq!(avatar, ReplicatedId(2));
        sim.remove(peer, 2);
        assert_eq!(sim.replication().entity(world.id), Some(&world));
    }

    #[test]
    fn wrapped_spawn_slots_and_final_ids_are_bounded_and_replayable() {
        let mut sim = BuiltInMoveSim::new(120.0, 32);
        let mut active = Vec::new();
        // First and last columns on either side of both axes, a full grid wrap
        // with the first avatar still active, then the final assignable ID.
        for id in [87_u32, 136, 137, 186, 4987, 5087, 10086, 10087, u32::MAX] {
            sim.next_entity_id = u64::from(id);
            let peer = PeerId(u64::from(id));
            let player = PlayerId(peer.0);
            let mut restored = BuiltInMoveSim::for_replay();
            restored
                .restore_checkpoint(&sim.capture_checkpoint().unwrap())
                .unwrap();
            let avatar = sim.admit(peer, player, 1).unwrap().unwrap();
            assert_eq!(avatar, ReplicatedId(id));
            assert_eq!(restored.admit(peer, player, 1).unwrap(), Some(avatar));
            assert_eq!(
                sim.capture_checkpoint().unwrap(),
                restored.capture_checkpoint().unwrap()
            );
            let state = *sim.replication().entity(avatar).unwrap();
            let xy = [state.pos_x_q64, state.pos_y_q64];
            assert!(xy.into_iter().all(|p| p.abs() <= 2000 * 64));
            assert_ne!(xy[1], 0);
            assert!(!active.contains(&xy));
            active.push(xy);
            let bytes = sim.snapshot_for(peer, 1).unwrap();
            let snapshot = crate::SnapshotDelta::decode(&bytes).unwrap();
            assert!(snapshot.upserts.contains(&state));
        }
        let before = sim.capture_checkpoint().unwrap();
        let refusal = sim.admit(PeerId(2), PlayerId(2), 2).unwrap_err();
        assert_eq!(refusal.code, RejectCode::ServerFull);
        assert_eq!(sim.capture_checkpoint().unwrap(), before);
    }

    fn populated() -> BuiltInMoveSim {
        let mut sim = BuiltInMoveSim::for_replay();
        let mut anomalies = Vec::new();
        for peer in 1..=3 {
            sim.admit(PeerId(peer), PlayerId(peer * 10), 1).unwrap();
        }
        let input = MoveInput2d {
            tick: 4,
            axis_x: 90,
            axis_y: -30,
            actions: 1,
        };
        sim.apply_input(PeerId(2), 4, &input.encode().unwrap(), 4, &mut anomalies);
        sim.remove(PeerId(3), 5);
        sim.replication_mut()
            .upsert_entity(ReplicatedState2d::from_pixels(
                ReplicatedId(77),
                [5.0, -9.0],
                [1.0, 0.5],
                40,
                3,
                None,
                InterestScope::TeamOnly { team_id: 4 },
            ));
        sim
    }

    /// The checkpoint bytes are fixed-width, so this golden digest holds on 64-bit native and
    /// on wasm32 (CI runs these tests under wasmtime).
    #[test]
    fn a_checkpoint_restores_the_same_state_and_its_bytes_are_golden() {
        let sim = populated();
        let bytes = sim.capture_checkpoint().unwrap();
        assert_eq!(
            engine_core::digest::sha256_hex(&bytes),
            GOLDEN_CHECKPOINT_SHA256,
            "{} bytes",
            bytes.len()
        );
        let mut restored = BuiltInMoveSim::for_replay();
        restored.restore_checkpoint(&bytes).unwrap();
        assert_eq!(restored.state_checksum(9), sim.state_checksum(9));
        assert_eq!(restored.capture_checkpoint().unwrap(), bytes);
        // The restored sim keeps validating and numbering as the original would.
        let mut a = sim;
        let mut anomalies = Vec::new();
        let stale = MoveInput2d {
            tick: 4,
            axis_x: 127,
            axis_y: 0,
            actions: 0,
        }
        .encode()
        .unwrap();
        for s in [&mut a, &mut restored] {
            s.apply_input(PeerId(2), 4, &stale, 6, &mut anomalies);
            assert_eq!(
                s.admit(PeerId(9), PlayerId(90), 6).unwrap(),
                Some(ReplicatedId(4))
            );
        }
        assert_eq!(a.state_checksum(6), restored.state_checksum(6));
    }

    const GOLDEN_CHECKPOINT_SHA256: &str =
        "e7116931d05c5508e4201dd160bc8dd6e1ed707657bdd9d375c30ac5ba9bf708";

    #[test]
    fn checkpoint_size_checks_the_exact_byte_boundary() {
        // Different mixtures of 47-byte peers and 38-byte entities straddle the cap.
        assert_eq!(checkpoint_size(25, 6867).unwrap(), MAX_CHECKPOINT_BYTES - 1);
        assert_eq!(checkpoint_size(4, 6893).unwrap(), MAX_CHECKPOINT_BYTES);
        let error = checkpoint_size(21, 6872).unwrap_err().to_string();
        assert!(error.contains("checkpoint cap"), "{error}");
    }

    #[test]
    fn checkpoint_size_rejects_large_counts_before_allocating() {
        let boundary = 1_u64 << 32;
        for count in [boundary - 1, boundary, boundary + 1] {
            for (peers, entities) in [(count, 0), (0, count)] {
                let error = checkpoint_size(peers, entities).unwrap_err().to_string();
                assert!(error.contains("checkpoint cap"), "{error}");
            }
        }
        for (peers, entities) in [
            (u64::MAX, 0),
            (0, u64::MAX),
            // Each product fits. Adding the peer and the header overflows.
            (1, u64::MAX / u64::from(ENTITY_BYTES)),
        ] {
            let error = checkpoint_size(peers, entities).unwrap_err().to_string();
            assert!(error.contains("overflow"), "{error}");
        }
    }

    #[test]
    fn forged_checkpoints_fail_without_panicking_or_reserving_memory() {
        let good = populated().capture_checkpoint().unwrap();
        let mut sim = BuiltInMoveSim::for_replay();
        for cut in 0..good.len() {
            assert!(sim.restore_checkpoint(&good[..cut]).is_err(), "cut {cut}");
        }
        let mut huge_count = good.clone();
        // The peer count follows the magic, version and next entity ID.
        huge_count[14..18].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(sim.restore_checkpoint(&huge_count).is_err());
        let mut trailing = good.clone();
        trailing.push(0);
        assert!(sim.restore_checkpoint(&trailing).is_err());
        let mut bad_flag = good;
        let first_flag = 18 + usize::from(PEER_BYTES) - 5;
        bad_flag[first_flag] = 2;
        assert!(sim.restore_checkpoint(&bad_flag).is_err());
        assert!(
            sim.restore_checkpoint(&vec![0; MAX_CHECKPOINT_BYTES + 1])
                .is_err()
        );
    }
}
