//! In-process two-player movement sandbox shared by Studio and MCP.
//! It has its own command history. No socket, wall clock or scene write is involved.
use crate::{ComponentRegistry, EditorCommand, PrefabRegistry, SceneSdkError, UndoStack};
use engine_net::{
    BuiltInMoveSim, DedicatedSimHook, MoveInput2d, PeerId, PlayerId, ReplicationClient,
    SimInputOutcome, SnapshotDelta,
};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::{Value, json};
use std::{any::Any, collections::VecDeque, sync::Arc};

pub const MAX_PAIR_COMMANDS: u16 = 16;
const MAX_TICKS: u16 = 120;
const AUDIT_LIMIT: usize = 16;
const HISTORY_LIMIT: usize = 4096;
const PEERS: [PeerId; 2] = [PeerId(1), PeerId(2)];

/// Client numbers start at one. An input stays held until the next input for that client.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", from = "CheckedOp")]
pub enum PairOp {
    Start,
    Input { client: u8, axis: [i8; 2] },
    Step { ticks: u16 },
    Stop,
    Undo,
    Redo,
}

// An internally tagged unit variant accepts stray fields. Empty struct variants
// enforce the same closed objects as the published schema.
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum CheckedOp {
    Start {},
    Input { client: u8, axis: [i8; 2] },
    Step { ticks: u16 },
    Stop {},
    Undo {},
    Redo {},
}

impl From<CheckedOp> for PairOp {
    fn from(op: CheckedOp) -> Self {
        match op {
            CheckedOp::Start {} => Self::Start,
            CheckedOp::Input { client, axis } => Self::Input { client, axis },
            CheckedOp::Step { ticks } => Self::Step { ticks },
            CheckedOp::Stop {} => Self::Stop,
            CheckedOp::Undo {} => Self::Undo,
            CheckedOp::Redo {} => Self::Redo,
        }
    }
}

/// One operation in an atomic batch. Undo and redo each occupy a batch on their own.
#[must_use]
pub fn op_schema() -> Value {
    let unit = |name: &str| {
        json!({
            "type":"object", "additionalProperties":false, "required":["op"],
            "properties":{"op":{"const":name}}
        })
    };
    json!({"oneOf":[unit("start"), {
        "type":"object", "additionalProperties":false, "required":["op","client","axis"],
        "properties":{
            "op":{"const":"input"}, "client":{"type":"integer","enum":[1,2]},
            "axis":{"type":"array","minItems":2,"maxItems":2,
                "items":{"type":"integer","minimum":-127,"maximum":127}}
        }
    }, {
        "type":"object", "additionalProperties":false, "required":["op","ticks"],
        "properties":{"op":{"const":"step"},
            "ticks":{"type":"integer","minimum":1,"maximum":MAX_TICKS}}
    }, unit("stop"), unit("undo"), unit("redo")]})
}

fn revision_string<S: Serializer>(revision: &u64, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_str(revision)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PairAudit {
    #[serde(serialize_with = "revision_string")]
    pub revision: u64,
    pub actor: String,
    pub ops: Vec<PairOp>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PairStatus {
    #[serde(serialize_with = "revision_string")]
    pub revision: u64,
    pub running: bool,
    pub tick: u64,
    pub axes: [[i8; 2]; 2],
    /// Positions in units of 1/64 pixel, indexed by observer, then avatar, then x/y.
    pub views: [[[i32; 2]; 2]; 2],
    pub can_undo: bool,
    pub can_redo: bool,
    pub digest: String,
    /// The last 16 committed batches, including history operations, oldest first.
    pub audit: Vec<PairAudit>,
}

#[derive(Debug, Serialize, thiserror::Error)]
#[error("{code} at {path}. Expected {expected}, got {got}. {hint}")]
pub struct PairError {
    pub code: String,
    pub path: String,
    pub expected: String,
    pub got: String,
    pub hint: String,
}

impl PairError {
    fn new(code: &str, path: &str, expected: &str, got: impl ToString, hint: &str) -> Self {
        Self {
            code: code.into(),
            path: path.into(),
            expected: expected.into(),
            got: got.to_string(),
            hint: hint.into(),
        }
    }

    fn replication(got: impl ToString) -> Self {
        Self::new(
            "pair_replication_failed",
            "session",
            "two synchronized players",
            got,
            "Check the session status and restart the pair.",
        )
    }

    fn history(got: impl ToString) -> Self {
        Self::new(
            "pair_history_failed",
            "revision",
            "an available history entry",
            got,
            "Read the latest pair status and retry.",
        )
    }
}

/// The checkpoint holds peer input cursors but excludes the server tick and snapshot caches.
/// Deliver a full snapshot to each client every tick so no delta depends on those caches.
#[derive(Clone, Default)]
struct Frame {
    checkpoint: Vec<u8>,
    tick: u64,
    axes: [[i8; 2]; 2],
    views: [[[i32; 2]; 2]; 2],
}

impl Frame {
    fn prepare(&mut self, op: &PairOp) -> Result<(), PairError> {
        match *op {
            PairOp::Undo | PairOp::Redo => Err(PairError::new(
                "invalid_pair_batch",
                "op",
                "undo or redo alone",
                "mixed batch",
                "Send the history command separately.",
            )),
            PairOp::Start if self.tick != 0 => Err(PairError::new(
                "pair_running",
                "op",
                "stopped session",
                "running",
                "Stop the current pair first.",
            )),
            PairOp::Start => self.advance(1),
            _ if self.tick == 0 => Err(PairError::new(
                "pair_stopped",
                "op",
                "running session",
                "stopped",
                "Start the pair first.",
            )),
            PairOp::Stop => {
                *self = Self::default();
                Ok(())
            }
            PairOp::Input { client, axis } => {
                if !(1..=2).contains(&client) {
                    return Err(PairError::new(
                        "invalid_pair_client",
                        "client",
                        "1 or 2",
                        client,
                        "Use the number shown on the player view.",
                    ));
                }
                if axis.contains(&i8::MIN) {
                    return Err(PairError::new(
                        "invalid_pair_axis",
                        "axis",
                        "two integers in -127..=127",
                        format!("{axis:?}"),
                        "Use [0, 0] to release movement.",
                    ));
                }
                self.axes[usize::from(client - 1)] = axis;
                Ok(())
            }
            PairOp::Step { ticks } => {
                if !(1..=MAX_TICKS).contains(&ticks) {
                    return Err(PairError::new(
                        "invalid_pair_ticks",
                        "ticks",
                        "1..=120",
                        ticks,
                        "Split a longer move into several steps.",
                    ));
                }
                self.advance(ticks)
            }
        }
    }

    fn digest(&self) -> String {
        let mut bytes = b"patina.play_pair.v1".to_vec();
        bytes.extend_from_slice(&self.tick.to_le_bytes());
        for axis in self.axes.into_iter().flatten() {
            bytes.extend_from_slice(&axis.to_le_bytes());
        }
        for q64 in self.views.into_iter().flatten().flatten() {
            bytes.extend_from_slice(&q64.to_le_bytes());
        }
        bytes.extend_from_slice(&self.checkpoint);
        engine_core::digest::sha256_hex(&bytes)
    }

    fn advance(&mut self, ticks: u16) -> Result<(), PairError> {
        let mut sim = BuiltInMoveSim::new(0.0, PEERS.len());
        let starting = self.tick == 0;
        if starting {
            for peer in PEERS {
                sim.admit(peer, PlayerId(peer.0), 0)
                    .map_err(|e| PairError::replication(e.detail))?;
            }
        } else {
            sim.restore_checkpoint(&self.checkpoint)
                .map_err(PairError::replication)?;
        }
        let mut clients =
            PEERS.map(|peer| ReplicationClient::new(PlayerId(peer.0), sim.controlled_entity(peer)));
        let mut anomalies = Vec::new();
        for _ in 0..ticks {
            self.tick = self.tick.checked_add(1).ok_or_else(|| {
                PairError::new(
                    "pair_tick_overflow",
                    "tick",
                    "a tick below u64::MAX",
                    self.tick,
                    "Stop the pair and start a new one.",
                )
            })?;
            // Start publishes the initial positions at tick 1. Clients ignore tick 0.
            if !starting {
                for (peer, [axis_x, axis_y]) in PEERS.into_iter().zip(self.axes) {
                    let input = MoveInput2d {
                        tick: self.tick,
                        axis_x,
                        axis_y,
                        actions: 0,
                    };
                    let bytes = input.encode().map_err(PairError::replication)?;
                    if sim.apply_input(peer, self.tick, &bytes, self.tick, &mut anomalies)
                        != SimInputOutcome::Applied
                        || !anomalies.is_empty()
                    {
                        return Err(PairError::replication("movement input refused"));
                    }
                }
            }
            sim.step_tick(self.tick, &mut anomalies);
            for ((peer, client), view) in PEERS.into_iter().zip(&mut clients).zip(&mut self.views) {
                let bytes = sim
                    .snapshot_for(peer, self.tick)
                    .ok_or_else(|| PairError::replication("missing snapshot"))?;
                let snapshot = SnapshotDelta::decode(&bytes).map_err(PairError::replication)?;
                client.apply_snapshot(&snapshot);
                for (avatar, position) in PEERS.into_iter().zip(view) {
                    let id = sim
                        .controlled_entity(avatar)
                        .ok_or_else(|| PairError::replication("missing avatar"))?;
                    let state = client
                        .entities
                        .get(&id)
                        .ok_or_else(|| PairError::replication("missing replicated avatar"))?;
                    if client.latest_server_tick != self.tick
                        || sim.replication().entity(id) != Some(state)
                    {
                        return Err(PairError::replication("client and server disagree"));
                    }
                    *position = [state.pos_x_q64, state.pos_y_q64];
                }
            }
        }
        self.checkpoint = sim.capture_checkpoint().map_err(PairError::replication)?;
        Ok(())
    }
}

struct PairEdit {
    before: Arc<Frame>,
    after: Arc<Frame>,
    step_revision: Option<u64>,
}

impl EditorCommand<Arc<Frame>> for PairEdit {
    fn label(&self) -> &str {
        "Play pair"
    }
    fn apply(
        &mut self,
        frame: &mut Arc<Frame>,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        frame.clone_from(&self.after);
        Ok(())
    }
    fn undo(
        &mut self,
        frame: &mut Arc<Frame>,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        frame.clone_from(&self.before);
        Ok(())
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn merge_with(&mut self, next: &mut dyn Any) -> bool {
        // The stack checks the actor. Undo and redo advance the revision even when
        // they put an earlier step back on top, so only adjacent steps can merge.
        if let Some(previous) = self.step_revision
            && let Some(step) = next.downcast_ref::<Self>()
            && let Some(revision) = step.step_revision
            && previous.checked_add(1) == Some(revision)
        {
            self.after.clone_from(&step.after);
            self.step_revision = Some(revision);
            return true;
        }
        false
    }
}

/// Play and undo affect only this disposable session. All edits touch the whole pair.
#[derive(Default)]
pub struct PlayPair {
    current: Arc<Frame>,
    history: UndoStack<Arc<Frame>>,
    // The stack exposes labels but not contents. Share the command snapshots for dry-run
    // undo/redo. Index n stores the state after n + 1 entries, including any redo branch.
    previews: Vec<Arc<Frame>>,
    audit: VecDeque<PairAudit>,
}

impl PlayPair {
    /// Cheap event-loop queries. Avoid building the digest and copying the audit on idle frames.
    #[must_use]
    pub fn running(&self) -> bool {
        self.current.tick != 0
    }

    #[must_use]
    pub fn revision(&self) -> u64 {
        self.history.revision()
    }

    #[must_use]
    pub fn status(&self) -> PairStatus {
        self.report(
            &self.current,
            self.history.undo_len() > 0,
            self.history.redo_len() > 0,
        )
    }

    fn report(&self, frame: &Frame, can_undo: bool, can_redo: bool) -> PairStatus {
        PairStatus {
            revision: self.history.revision(),
            running: frame.tick != 0,
            tick: frame.tick,
            axes: frame.axes,
            views: frame.views,
            can_undo,
            can_redo,
            digest: frame.digest(),
            audit: self.audit.iter().cloned().collect(),
        }
    }

    /// Validate the entire batch on a private copy. A preview projects its result
    /// while retaining the current revision and audit log.
    pub fn execute(
        &mut self,
        ops: &[PairOp],
        expected_revision: u64,
        dry_run: bool,
        actor: &str,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<PairStatus, PairError> {
        if expected_revision != self.history.revision() {
            return Err(PairError::new(
                "pair_revision_conflict",
                "expected_revision",
                &self.history.revision().to_string(),
                expected_revision,
                "Read the latest pair status before retrying.",
            ));
        }
        if actor.trim().is_empty() || actor.len() > 256 || actor.chars().any(char::is_control) {
            return Err(PairError::new(
                "invalid_pair_actor",
                "actor",
                "a name of 1..=256 bytes",
                if actor.len() > 256 {
                    "too long"
                } else {
                    "blank or control characters"
                },
                "Provide a nonblank name without control characters.",
            ));
        }
        if !(1..=usize::from(MAX_PAIR_COMMANDS)).contains(&ops.len()) {
            return Err(PairError::new(
                "invalid_pair_batch",
                "ops",
                "1..=16 operations",
                if ops.is_empty() {
                    "empty"
                } else {
                    "more than 16"
                },
                "Send between one and sixteen commands.",
            ));
        }
        let revision = self.history.next_revision().map_err(PairError::history)?;
        let cursor = self.history.undo_len();
        if matches!(ops, [PairOp::Undo | PairOp::Redo]) {
            let undo = matches!(ops, [PairOp::Undo]);
            let next = if undo {
                cursor.checked_sub(1)
            } else if self.history.redo_len() != 0 {
                cursor.checked_add(1)
            } else {
                None
            }
            .ok_or_else(|| {
                PairError::new(
                    "pair_history_empty",
                    "ops[0].op",
                    if undo {
                        "undo available"
                    } else {
                        "redo available"
                    },
                    "empty history",
                    "Read can_undo and can_redo first.",
                )
            })?;
            if dry_run {
                let projected = if next == 0 {
                    Arc::default()
                } else {
                    Arc::clone(&self.previews[next - 1])
                };
                return Ok(self.report(&projected, next > 0, next < self.previews.len()));
            }
            self.history.set_actor(actor);
            if undo {
                self.history.undo(&mut self.current, registry, prefabs)
            } else {
                self.history.redo(&mut self.current, registry, prefabs)
            }
            .map_err(PairError::history)?;
        } else {
            let mut after = (*self.current).clone();
            for (index, op) in (0..MAX_PAIR_COMMANDS).zip(ops) {
                after.prepare(op).map_err(|mut error| {
                    error.path = format!("ops[{index}].{}", error.path);
                    error
                })?;
            }
            // At capacity allow at most two releases and one Stop. A repeated
            // release must free a held input to consume another history entry.
            let releasing = after.axes != self.current.axes
                && ops
                    .iter()
                    .all(|op| matches!(op, PairOp::Input { axis: [0, 0], .. }));
            if cursor >= HISTORY_LIMIT && !releasing && !matches!(ops, [PairOp::Stop]) {
                return Err(PairError::new(
                    "pair_history_full",
                    "ops",
                    "fewer than 4096 live undo entries",
                    "history full",
                    "Release held inputs, stop the pair or undo earlier commands to make room.",
                ));
            }
            if dry_run {
                return Ok(self.report(&after, true, false));
            }
            let edit = PairEdit {
                before: Arc::clone(&self.current),
                after: Arc::new(after),
                step_revision: ops
                    .iter()
                    .all(|op| matches!(op, PairOp::Step { .. }))
                    .then_some(revision),
            };
            self.history.set_actor(actor);
            self.history
                .execute(&mut self.current, registry, prefabs, edit)
                .map_err(PairError::history)?;
            self.previews.truncate(self.history.undo_len() - 1);
            self.previews.push(Arc::clone(&self.current));
        }
        if self.audit.len() == AUDIT_LIMIT {
            self.audit.pop_front();
        }
        self.audit.push_back(PairAudit {
            revision: self.history.revision(),
            actor: actor.to_owned(),
            ops: ops.to_vec(),
        });
        Ok(self.status())
    }
}

#[cfg(test)]
mod tests {
    use super::PairOp::*;
    use super::*;

    fn run(pair: &mut PlayPair, ops: &[PairOp], preview: bool) -> Result<PairStatus, PairError> {
        pair.execute(
            ops,
            pair.history.revision(),
            preview,
            "Studio",
            &ComponentRegistry::new(),
            &PrefabRegistry::new(),
        )
    }

    const RIGHT: PairOp = Input {
        client: 1,
        axis: [127, 0],
    };
    const DOWN: PairOp = Input {
        client: 2,
        axis: [0, -127],
    };

    #[test]
    fn pair_replicates_two_avatars_and_replays_across_batch_boundaries() {
        let mut pair = PlayPair::default();
        let idle = pair.status();
        let batch = [Start, RIGHT, DOWN, Step { ticks: 4 }];
        let preview = run(&mut pair, &batch, true).unwrap();
        assert_eq!(pair.status(), idle);
        let played = run(&mut pair, &batch, false).unwrap();
        assert_eq!(played.tick, 5);
        assert_eq!(played.views, [[[768, 0], [1536, -768]]; 2]);
        assert_eq!(preview.digest, played.digest);
        // SHA-256 over the fixed-width tick, held inputs, both views and built-in checkpoint.
        assert_eq!(
            played.digest,
            "10735ad4363335b98e83c9f69de3e6550c035e9c467d7a4376b129e34696d1bc"
        );
        let json = serde_json::to_value(&played).unwrap();
        assert_eq!(json["revision"], "1");
        assert_eq!(json["audit"][0]["actor"], "Studio");
        assert_eq!(
            json["audit"][0]["ops"][1],
            json!({"op":"input","client":1,"axis":[127,0]})
        );
        let undo = run(&mut pair, &[Undo], true).unwrap();
        assert!(!undo.running && undo.can_redo && !undo.can_undo);
        assert_eq!(pair.status(), played);
        assert_eq!(run(&mut pair, &[Undo], false).unwrap().digest, idle.digest);
        assert_eq!(run(&mut pair, &[Redo], true).unwrap().digest, played.digest);
        assert_eq!(
            run(&mut pair, &[Redo], false).unwrap().digest,
            played.digest
        );
        assert!(!run(&mut pair, &[Stop], false).unwrap().running);
        assert_eq!(
            run(&mut pair, &[Undo], false).unwrap().digest,
            played.digest
        );

        let mut split = PlayPair::default();
        let start = run(&mut split, &[Start, RIGHT, DOWN], false).unwrap();
        assert_eq!(start.views, [[[0, 0], [1536, 0]]; 2]);
        for _ in 0..4 {
            run(&mut split, &[Step { ticks: 1 }], false).unwrap();
        }
        assert_eq!(split.status().digest, played.digest);
        assert_eq!(run(&mut split, &[Undo], true).unwrap().digest, start.digest);
        assert_eq!(
            run(&mut split, &[Undo], false).unwrap().digest,
            start.digest
        );
        let replay = run(&mut split, &[Step { ticks: 4 }], false).unwrap();
        assert_eq!(replay.digest, played.digest);
        assert!(!replay.can_redo);
    }

    #[test]
    fn pair_rejects_invalid_batches_without_partial_commands_or_losing_redo() {
        let mut pair = PlayPair::default();
        assert!(run(&mut pair, &[RIGHT], false).is_err());
        assert!(run(&mut pair, &[Undo], true).is_err());
        run(&mut pair, &[Start], false).unwrap();
        run(&mut pair, &[Stop], false).unwrap();
        let before = run(&mut pair, &[Undo], false).unwrap();
        for bad in [
            Start,
            Undo,
            Redo,
            Step { ticks: 0 },
            Step { ticks: 121 },
            Input {
                client: 0,
                axis: [0, 0],
            },
            Input {
                client: 3,
                axis: [0, 0],
            },
            Input {
                client: 1,
                axis: [0, -128],
            },
        ] {
            let batch = [RIGHT, Step { ticks: 2 }, bad];
            for preview in [true, false] {
                let err = run(&mut pair, &batch, preview).unwrap_err();
                assert!(err.path.starts_with("ops[2]."), "{err}");
                assert_eq!(pair.status(), before);
            }
        }
        assert!(run(&mut pair, &[], false).is_err());
        assert!(run(&mut pair, &[RIGHT; 17], true).is_err());
        let err = pair
            .execute(
                &[RIGHT],
                0,
                false,
                "A",
                &ComponentRegistry::new(),
                &PrefabRegistry::new(),
            )
            .unwrap_err();
        assert_eq!(err.code, "pair_revision_conflict");
        assert_eq!(pair.status(), before);
        assert!(!run(&mut pair, &[Redo], false).unwrap().running);
    }

    #[test]
    fn pair_audits_each_step_and_merges_only_for_the_same_actor() {
        let mut pair = PlayPair::default();
        run(&mut pair, &[Start, RIGHT], false).unwrap();
        for _ in 0..20 {
            run(&mut pair, &[Step { ticks: 120 }], false).unwrap();
        }
        let held = pair.status();
        assert_eq!(held.audit.len(), AUDIT_LIMIT);
        assert_eq!(held.tick, 2401);
        assert_eq!(held.views[1][0], [131_072, 0]);
        pair.execute(
            &[Step { ticks: 1 }],
            held.revision,
            false,
            "MCP",
            &ComponentRegistry::new(),
            &PrefabRegistry::new(),
        )
        .unwrap();
        assert_eq!(run(&mut pair, &[Undo], false).unwrap().digest, held.digest);
        assert_eq!(run(&mut pair, &[Undo], false).unwrap().tick, 1);
    }

    #[test]
    fn pair_history_operations_break_a_run_of_steps() {
        let mut pair = PlayPair::default();
        run(&mut pair, &[Start], false).unwrap();
        run(&mut pair, &[Step { ticks: 3 }], false).unwrap();
        run(&mut pair, &[RIGHT], false).unwrap();
        assert_eq!(run(&mut pair, &[Undo], false).unwrap().tick, 4);
        run(&mut pair, &[Step { ticks: 5 }], false).unwrap();
        assert_eq!(run(&mut pair, &[Undo], true).unwrap().tick, 4);
        assert_eq!(run(&mut pair, &[Undo], false).unwrap().tick, 4);
        assert_eq!(run(&mut pair, &[Redo], false).unwrap().tick, 9);
        run(&mut pair, &[Step { ticks: 2 }], false).unwrap();
        assert_eq!(run(&mut pair, &[Undo], false).unwrap().tick, 9);
    }

    #[test]
    fn pair_full_history_allows_both_releases_and_stop() {
        let mut pair = PlayPair::default();
        run(&mut pair, &[Start, RIGHT], false).unwrap();
        for _ in 1..HISTORY_LIMIT {
            run(&mut pair, &[DOWN], false).unwrap();
        }
        assert_eq!(pair.history.undo_len(), HISTORY_LIMIT);
        for client in [1, 2] {
            let release = [Input {
                client,
                axis: [0, 0],
            }];
            assert!(run(&mut pair, &release, true).is_ok());
            run(&mut pair, &release, false).unwrap();
            for refused in [&release, &[RIGHT]] {
                assert_eq!(
                    run(&mut pair, refused, false).unwrap_err().code,
                    "pair_history_full"
                );
            }
        }
        assert_eq!(pair.status().axes, [[0, 0]; 2]);
        assert!(!run(&mut pair, &[Stop], false).unwrap().running);
        assert_eq!(pair.history.undo_len(), HISTORY_LIMIT + 3);
        assert!(run(&mut pair, &[Start], false).is_err());
        assert!(run(&mut pair, &[Undo], false).unwrap().running);
    }

    #[test]
    fn pair_schema_and_closed_commands_agree() {
        let schema = op_schema();
        for (index, op) in [Start, RIGHT, Step { ticks: 1 }, Stop, Undo, Redo]
            .into_iter()
            .enumerate()
        {
            let mut value = serde_json::to_value(&op).unwrap();
            assert_eq!(
                schema["oneOf"][index]["properties"]["op"]["const"],
                value["op"]
            );
            assert_eq!(serde_json::from_value::<PairOp>(value.clone()).unwrap(), op);
            value["extra"] = json!(true);
            assert!(serde_json::from_value::<PairOp>(value).is_err());
        }
    }
}
