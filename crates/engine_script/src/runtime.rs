//! Deterministic fixed-tick Patina Script runtime, `JobPool` speculative multi-worker executor,
//! `(session, sequence)` intent deduplicator, checkpoint/restore, `ClientCueInbox`, and
//! `patina.behavior` scene component registration (`SCRIPTING_DESIGN.md` §§Fixed ticks–Delivery).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{
    Arc, RwLock,
    atomic::{AtomicI64, Ordering},
};

use engine_core::jobs::{
    AccessFootprint, JobCancelToken, JobPool, StagedBatch, VersionedState,
    execute_deterministic_handlers,
};
use engine_core::{Entity, World};
use engine_scene::{ComponentDescriptor, FieldKind, FieldSpec};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::ast::{BinOp, UnaryOp};
use crate::compiler::{CompiledBehavior, IrExpr, IrExprKind, IrStmt};
use crate::types::{
    CAMERA_SHAKE_ACTION, DiagnosticSeverity, HAS_MENU_ANSWER, MENU_ANSWER, PLAYER_IN_AREA,
    ScriptDiagnostic, ScriptType, ScriptValue, Span,
};

/// Deepest a handler may nest blocks, expressions and procedure calls while it runs, whatever
/// its [`ExecutionLimits`]: each level is a native stack frame, so the cap keeps a script that
/// recurses without end (or a host with raised limits) from overflowing the stack (1 MiB on
/// the web). It fails the invocation with PS0201 and rolls it back like any runtime error.
pub const MAX_VM_NESTING: u32 = 256;

/// Highest delivery, timer or instance write counter a checkpoint may carry. A runtime issues at
/// most a few IDs a tick, so it never gets near this from a real save; a larger value is a
/// corrupt or hand-made checkpoint, refused before it can run a counter out. A policy limit.
pub const MAX_CHECKPOINT_COUNTER: u64 = 1 << 62;

/// Resource caps enforced per handler invocation (`SCRIPTING_DESIGN.md` §Fixed ticks item 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionLimits {
    /// Maximum VM instructions/branches per handler invocation (`10_000` sample profile).
    pub max_instructions: u32,
    /// Maximum nested `proc` call depth (`32`).
    pub max_call_depth: u32,
    /// Maximum staged effects/cues per invocation (`64`).
    pub max_effects_per_invocation: u32,
    /// Maximum pending timers per behavior instance (`256`).
    pub max_timers_per_instance: u32,
}

impl Default for ExecutionLimits {
    fn default() -> Self {
        Self {
            max_instructions: 10_000,
            max_call_depth: 32,
            max_effects_per_invocation: 64,
            max_timers_per_instance: 256,
        }
    }
}

/// Per-recipient limits on script camera cues (`patina.camera_shake`), set by the host through
/// [`ScriptRuntime::with_cue_rate_limit`].
///
/// Unlike [`ExecutionLimits`], which caps one handler invocation, these limits span invocations
/// and ticks. The runtime enforces them at the serial commit, in canonical commit order, so the
/// result is the same for every worker count. A cue over a limit is dropped and reported in
/// [`TickOutcome::camera_dropped`]: it takes no delivery ID and never rolls back the invocation
/// that staged it. Only delivered cues count toward the limits. The host sets both windows in
/// ticks, because the runtime knows ticks, not seconds. The limiter state is saved in
/// [`RuntimeCheckpoint::cue_limiter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CueRateLimit {
    /// Most camera cues one recipient receives in any `window_ticks` consecutive ticks
    /// (`0` delivers none while the window is on).
    pub per_window: u32,
    /// Length of the sliding per-recipient window in ticks (`0` turns the window limit off).
    pub window_ticks: u64,
    /// Ticks after a delivered cue during which another cue from the same behavior instance to
    /// the same recipient is dropped (`0` turns the cooldown off).
    pub same_source_cooldown_ticks: u64,
}

impl Default for CueRateLimit {
    /// Engine default: at most 3 camera cues per recipient in any 60 ticks, no same-source
    /// cooldown.
    fn default() -> Self {
        Self {
            per_window: 3,
            window_ticks: 60,
            same_source_cooldown_ticks: 0,
        }
    }
}

/// [`CueRateLimit`] bookkeeping, saved in [`RuntimeCheckpoint::cue_limiter`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CueLimiterState {
    /// Recipient -> ticks of the camera cues delivered to it inside the current window, oldest
    /// first.
    #[serde(default)]
    pub recent: BTreeMap<u64, Vec<u64>>,
    /// Recipient -> source instance -> tick of the last camera cue delivered from that instance
    /// while its cooldown runs.
    #[serde(default)]
    pub last_from_source: BTreeMap<u64, BTreeMap<u64, u64>>,
}

impl CueLimiterState {
    /// Forgets deliveries that no longer affect any cue at `tick` or later.
    fn prune(&mut self, tick: u64, limit: &CueRateLimit) {
        self.recent.retain(|_, ticks| {
            ticks
                .retain(|&t| limit.window_ticks > 0 && t.saturating_add(limit.window_ticks) > tick);
            !ticks.is_empty()
        });
        self.last_from_source.retain(|_, by_source| {
            by_source.retain(|_, &mut t| {
                limit.same_source_cooldown_ticks > 0
                    && t.saturating_add(limit.same_source_cooldown_ticks) > tick
            });
            !by_source.is_empty()
        });
    }

    /// Admits a cue from `from` to `to` at `tick` and records it, or names the limit that drops
    /// it. The cooldown is checked before the window.
    fn admit(
        &mut self,
        tick: u64,
        from: u64,
        to: u64,
        limit: &CueRateLimit,
    ) -> Result<(), CameraCueDropReason> {
        if limit.same_source_cooldown_ticks > 0
            && let Some(&last) = self.last_from_source.get(&to).and_then(|m| m.get(&from))
            && tick < last.saturating_add(limit.same_source_cooldown_ticks)
        {
            return Err(CameraCueDropReason::SameSourceCooldown);
        }
        if limit.window_ticks > 0 {
            let in_window = self.recent.get(&to).map_or(0, |ticks| {
                ticks
                    .iter()
                    .filter(|&&t| t.saturating_add(limit.window_ticks) > tick)
                    .count()
            });
            if count_u64(in_window) >= u64::from(limit.per_window) {
                return Err(CameraCueDropReason::RecipientWindow);
            }
            self.recent.entry(to).or_default().push(tick);
        }
        if limit.same_source_cooldown_ticks > 0 {
            self.last_from_source
                .entry(to)
                .or_default()
                .insert(from, tick);
        }
        Ok(())
    }
}

/// Validated player interaction intent arriving on an authoritative tick (`guide-trace.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InteractionIntent {
    /// Logical client session name (`"alice"`, `"bea"`, `"local"`, etc.).
    pub session: String,
    /// Monotonic client intent sequence number (duplicates `<= accepted` are ignored).
    pub sequence: u64,
    /// Stable target instance entity ID.
    pub target: u64,
}

/// Validated player UI panel action intent targeting an in-world behavior instance (`patina.ui_action`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiActionIntent {
    /// Logical client session name (`"local"`, etc.).
    pub session: String,
    /// Monotonic client intent sequence number (duplicates `<= accepted` are ignored).
    pub sequence: u64,
    /// Stable target instance entity ID.
    pub target: u64,
    /// Action verb (`"act"`, `"dismiss"`, `"close"`, `"search"`, `"trail"`, `"resume"`, etc.).
    pub verb: String,
    /// Optional action argument (item ID, search query, or dismiss reason).
    pub arg: String,
}

/// Recipient-scoped dialogue cue committed by `say <text> to <player>` / `patina.show_dialogue`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DialogueCue {
    /// Stable monotonic authority delivery ID (used by clients to deduplicate redeliveries).
    pub delivery_id: u64,
    /// Simulation tick on which the cue committed.
    pub tick: u64,
    /// Speaking instance ID (`self`).
    pub from: u64,
    /// Sole recipient player entity ID (`to`).
    pub to: u64,
    /// Literal text or a visible key fallback for clients without a catalog.
    pub text: String,
    /// Keyed lines resolve using the recipient's locale at presentation time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<engine_core::message::StringKey>,
}

/// What a script camera cue asks the recipient's camera to do.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScriptCameraKind {
    /// `patina.camera_shake`: play the scene's named camera shake (`crate::camera`).
    Shake {
        /// Shake name, from the scene property `camera_shakes`. The runtime never checks it; the
        /// scene host does (`crate::camera::SceneCamera::check`).
        preset: String,
    },
}

/// Recipient-scoped camera cue committed by `do patina.camera_shake(to: ..., preset: ...)`.
///
/// Presentation only: it never changes simulation state. The host's [`CueRateLimit`] applies at
/// commit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptCameraCue {
    /// Stable monotonic authority delivery ID, from the same counter as dialogue cues and domain
    /// commands (clients deduplicate with [`ClientCueInbox::receive_id`]).
    pub delivery_id: u64,
    /// Simulation tick on which the cue committed.
    pub tick: u64,
    /// Staging behavior instance ID (`self`).
    pub from: u64,
    /// Sole recipient player entity ID (`to`).
    pub to: u64,
    /// What the camera does.
    pub kind: ScriptCameraKind,
}

/// The [`CueRateLimit`] rule that dropped a camera cue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CameraCueDropReason {
    /// The recipient already received `per_window` cues in the last `window_ticks` ticks.
    RecipientWindow,
    /// The same instance's last cue to this recipient is inside `same_source_cooldown_ticks`.
    SameSourceCooldown,
}

/// A staged camera cue that the host's [`CueRateLimit`] dropped at commit. It has no delivery
/// ID, and the invocation that staged it still committed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DroppedCameraCue {
    /// Simulation tick on which the cue was dropped.
    pub tick: u64,
    /// Staging behavior instance ID (`self`).
    pub from: u64,
    /// Intended recipient player entity ID.
    pub to: u64,
    /// What the camera would have done.
    pub kind: ScriptCameraKind,
    /// Which limit dropped it.
    pub reason: CameraCueDropReason,
}

/// Generic domain action staged via `do ns.action(...)` (for game plugins beyond `patina.show_dialogue`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedDomainCommand {
    /// Stable delivery ID.
    pub delivery_id: u64,
    /// Simulation tick.
    pub tick: u64,
    /// Originating behavior instance.
    pub source_instance: u64,
    /// Registered action ID (`"game.open_door"`, etc.).
    pub action_id: String,
    /// Evaluated named arguments.
    pub args: BTreeMap<String, ScriptValue>,
}

/// Pending scheduled timer (`after <delay> ticks emit <signal>(...)`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingTimer {
    /// Authoritative tick on which this timer fires.
    pub due_tick: u64,
    /// Deterministic tie-breaker sequence allocated when scheduled.
    pub order: u64,
    /// Target behavior instance ID.
    pub target: u64,
    /// Local signal / trigger ID.
    pub trigger_id: String,
    /// Serializable durable arguments.
    pub args: BTreeMap<String, ScriptValue>,
}

impl PendingTimer {
    // The timer stores the names used by emit. The handler may rename any
    // parameter, so bind by declaration position, never by sorted map order.
    // Restore and reload run this same check without staging any locals.
    fn bind_args(
        &self,
        behavior: &CompiledBehavior,
        mut bind: impl FnMut(&str, &ScriptValue),
    ) -> Result<(), String> {
        let id = &self.trigger_id;
        let handler = behavior
            .handlers
            .get(id)
            .ok_or_else(|| format!("pending timer handler `{id}` is missing."))?;
        let locals = &handler.param_names;
        let signal = behavior.signals.get(id);
        if let Some(signature) = signal
            && (signature.len() != locals.len() || signature.len() != self.args.len())
        {
            return Err(format!(
                "pending timer `{id}` expects {} arguments, got {}. Check its signal declaration.",
                signature.len(),
                self.args.len()
            ));
        }

        // Host calls historically used the handler's own names. Keep that
        // convention for custom triggers and old saves. Studio schedules
        // built-ins with the registered names, even for renamed locals.
        static DEFAULTS: std::sync::LazyLock<crate::BehaviorRegistry> =
            std::sync::LazyLock::new(crate::BehaviorRegistry::with_patina_defaults);
        let builtin =
            if signal.is_none() && !locals.iter().all(|(name, _)| self.args.contains_key(name)) {
                DEFAULTS
                    .resolve_trigger(id)
                    .filter(|trigger| trigger.id == *id && trigger.params.len() == locals.len())
            } else {
                None
            };
        for (index, (local, ty)) in locals.iter().enumerate() {
            let key = if let Some(signature) = signal {
                &signature[index].0
            } else if let Some(trigger) = builtin {
                &trigger.params[index].name
            } else {
                local
            };
            let value = self.args.get(key).ok_or_else(|| {
                format!(
                    "pending timer `{id}` missing parameter `{key}`. Supply its declared {} value.",
                    ty.display_name()
                )
            })?;
            if value.script_type() != *ty {
                return Err(format!(
                    "pending timer `{id}` parameter `{key}` expects {}, got {}. Check the scheduled value.",
                    ty.display_name(),
                    value.script_type().display_name()
                ));
            }
            bind(local, value);
        }
        Ok(())
    }
}

/// Persistent runtime state for one placed behavior instance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstanceRuntimeState {
    /// Stable instance ID (`SceneEntityId` or server authority ID).
    pub instance_id: u64,
    /// Asset ID (`"behaviors/guide.pscript"`).
    pub asset_id: String,
    /// Compiled `artifact_hash` active on this instance.
    pub compiled_hash: u64,
    /// Persistent `state` values keyed by `stable_id`.
    pub state: BTreeMap<String, ScriptValue>,
    /// Effective read-only `param` values keyed by `stable_id`.
    pub params: BTreeMap<String, ScriptValue>,
    /// Seeded deterministic per-instance RNG state.
    pub rng_state: u64,
    /// Monotonic version bumped on each committed write (used for speculative read-set validation).
    pub write_version: u64,
}

impl InstanceRuntimeState {
    // Keep the next checkpoint restorable even at the counter limit.
    fn next_write_version(&self) -> Result<u64, String> {
        self.write_version
            .checked_add(1)
            .filter(|next| *next <= MAX_CHECKPOINT_COUNTER)
            .ok_or_else(|| format!(
                "Instance #{} write_version is {}, expected less than {MAX_CHECKPOINT_COUNTER} to commit. Restore an earlier checkpoint.",
                self.instance_id, self.write_version
            ))
    }
}

/// Serializable end-of-tick authority + session cursor checkpoint (`SCRIPTING_DESIGN.md` §Saves).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeCheckpoint {
    /// Last completed simulation tick.
    pub completed_tick: u64,
    /// Per-instance persistent state.
    pub instances: BTreeMap<u64, InstanceRuntimeState>,
    /// Pending scheduled timers.
    pub timers: Vec<PendingTimer>,
    /// Host's accepted `(session -> highest_sequence)` input deduplication cursors.
    pub accepted_session_seq: BTreeMap<String, u64>,
    /// Next monotonic `delivery_id` for committed effects.
    pub next_delivery_id: u64,
    /// Next monotonic timer tie-break order.
    pub next_timer_order: u64,
    /// Camera cue rate-limiter bookkeeping ([`CueRateLimit`]); empty when loading a checkpoint
    /// saved before it existed.
    #[serde(default)]
    pub cue_limiter: CueLimiterState,
}

/// Ordered effects and diagnostics produced by a single fixed tick.
#[derive(Debug, Clone, Default)]
pub struct TickOutcome {
    /// Simulation tick executed.
    pub tick: u64,
    /// Ordered recipient-scoped dialogue cues committed on this tick.
    pub dialogue: Vec<DialogueCue>,
    /// Ordered game-plugin domain commands committed on this tick.
    pub commands: Vec<StagedDomainCommand>,
    /// Ordered recipient-scoped camera cues (`patina.camera_shake`) committed on this tick.
    pub camera: Vec<ScriptCameraCue>,
    /// Camera cues dropped at commit on this tick by the host's [`CueRateLimit`], in commit
    /// order. Not diagnostics: nothing was rolled back.
    pub camera_dropped: Vec<DroppedCameraCue>,
    /// Runtime errors (rolled-back invocations) recorded on this tick.
    pub diagnostics: Vec<ScriptDiagnostic>,
    /// Number of speculative worker conflicts replayed serially (0 on single worker).
    pub speculative_replays: usize,
}

/// Client-side cue deduplicator ensuring redelivered `DialogueCue`s display at most once per player!
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ClientCueInbox {
    seen_deliveries: BTreeMap<u64, BTreeSet<u64>>,
    displayed_lines: BTreeMap<u64, Vec<String>>,
}

impl ClientCueInbox {
    /// Delivers `cue` to its sole recipient `cue.to`, ignoring duplicate `delivery_id`s.
    /// Returns `true` if newly displayed, `false` if deduplicated!
    pub fn receive(&mut self, cue: &DialogueCue) -> bool {
        if !self.receive_id(cue.to, cue.delivery_id) {
            return false;
        }
        self.displayed_lines
            .entry(cue.to)
            .or_default()
            .push(cue.text.clone());
        true
    }

    /// Records that recipient `to` received the cue with `delivery_id`, for any cue kind (a
    /// [`ScriptCameraCue`], say). Returns `true` the first time and `false` for a redelivery.
    /// Delivery IDs come from one authority counter, so cues of different kinds never collide.
    pub fn receive_id(&mut self, to: u64, delivery_id: u64) -> bool {
        self.seen_deliveries
            .entry(to)
            .or_default()
            .insert(delivery_id)
    }

    /// Displayed lines in order for `player_entity_id`.
    pub fn displayed_for(&self, player_entity_id: u64) -> &[String] {
        self.displayed_lines
            .get(&player_entity_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}

/// Custom host query callback type (`fn(instance_id, args) -> Result<ScriptValue, String>`).
pub type HostQueryFn =
    Arc<dyn Fn(u64, &BTreeMap<String, ScriptValue>) -> Result<ScriptValue, String> + Send + Sync>;

/// Custom host action validator callback (`fn(instance_id, args) -> Result<(), String>`).
pub type HostActionValidatorFn =
    Arc<dyn Fn(u64, &BTreeMap<String, ScriptValue>) -> Result<(), String> + Send + Sync>;

/// Authoritative fixed-tick Patina Script runtime (`Standalone`, `Play-In-Editor`, and `Dedicated Server`).
#[derive(Default)]
pub struct ScriptRuntime {
    behaviors: BTreeMap<String, CompiledBehavior>,
    instances: BTreeMap<u64, InstanceRuntimeState>,
    session_players: BTreeMap<String, u64>,
    accepted_session_seq: BTreeMap<String, u64>,
    timers: Vec<PendingTimer>,
    limits: ExecutionLimits,
    next_delivery_id: u64,
    next_timer_order: u64,
    last_completed_tick: u64,
    host_queries: BTreeMap<String, HostQueryFn>,
    // A read-only input to this tick. The world owns the player transform.
    player_cell: Option<[i32; 2]>,
    host_action_validators: BTreeMap<String, HostActionValidatorFn>,
    cue_rate_limit: CueRateLimit,
    cue_limiter: CueLimiterState,
}

impl ScriptRuntime {
    /// Creates a new deterministic `ScriptRuntime` with default sample profile limits.
    pub fn new() -> Self {
        Self {
            limits: ExecutionLimits::default(),
            next_delivery_id: 1,
            next_timer_order: 1,
            ..Self::default()
        }
    }

    /// Overrides resource caps (`ExecutionLimits`).
    pub fn with_limits(mut self, limits: ExecutionLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Overrides the per-recipient camera cue limits ([`CueRateLimit`]; the default is 3 cues
    /// per recipient in any 60 ticks with no same-source cooldown).
    pub fn with_cue_rate_limit(mut self, limit: CueRateLimit) -> Self {
        self.cue_rate_limit = limit;
        self
    }

    /// Registers a compiled `.pscript` behavior artifact.
    pub fn register_behavior(&mut self, compiled: CompiledBehavior) {
        self.behaviors.insert(compiled.asset_id.clone(), compiled);
    }

    /// Registers a pure host query callback (`inventory.has_key`, etc.).
    pub fn register_query_handler(&mut self, query_id: impl Into<String>, handler: HostQueryFn) {
        self.host_queries.insert(query_id.into(), handler);
    }

    /// Supply the local player's logical tile before stepping a tick, including
    /// the first tick after restoring the world. Pass None when there is no player.
    pub fn set_player_cell(&mut self, cell: Option<[i32; 2]>) {
        self.player_cell = cell;
    }

    /// Replace the kept text visible to `patina.has_menu_answer` and `patina.menu_answer`.
    /// Supply the whole (page, input) snapshot when the menu closes, before the next tick.
    /// Like other host queries, these reads default to false and empty text before installation.
    /// Hosts replaying a session must supply the same snapshots at the same tick boundaries.
    pub fn set_menu_answers(&mut self, answers: BTreeMap<(String, String), String>) {
        let answers = Arc::new(answers);
        for id in [HAS_MENU_ANSWER, MENU_ANSWER] {
            let answers = Arc::clone(&answers);
            self.register_query_handler(
                id,
                Arc::new(move |_, args| {
                    let (Some(ScriptValue::Text(page)), Some(ScriptValue::Text(key))) =
                        (args.get("page"), args.get("key"))
                    else {
                        return Err("Pass both page and key as Text.".into());
                    };
                    let answer = answers.get(&(page.clone(), key.clone()));
                    Ok(if id == HAS_MENU_ANSWER {
                        ScriptValue::Bool(answer.is_some())
                    } else {
                        ScriptValue::Text(answer.cloned().unwrap_or_default())
                    })
                }),
            );
        }
    }

    /// Registers a host action validator (`game.open_door`, etc.; returning `Err` rolls back the invocation!).
    pub fn register_action_validator(
        &mut self,
        action_id: impl Into<String>,
        validator: HostActionValidatorFn,
    ) {
        self.host_action_validators
            .insert(action_id.into(), validator);
    }

    /// Binds a logical client `session` (`"alice"`) to its authoritative player entity ID (`3`).
    pub fn register_session(&mut self, session: impl Into<String>, player_entity_id: u64) {
        self.session_players
            .insert(session.into(), player_entity_id);
    }

    /// Queues a deterministic trigger (`"patina.enter_zone"` or any custom `TriggerDescriptor` ID)
    /// to execute on `target` during `step_tick(due_tick, ...)`. Fails, queueing nothing, only
    /// if the timer counter is exhausted.
    pub fn schedule_trigger(
        &mut self,
        due_tick: u64,
        target: u64,
        trigger_id: impl Into<String>,
        args: BTreeMap<String, ScriptValue>,
    ) -> Result<(), String> {
        let trigger_id = trigger_id.into();
        let order = self.next_timer_order;
        self.next_timer_order = order.checked_add(1).ok_or_else(|| {
            format!("Cannot schedule `{trigger_id}` on #{target}: the timer counter is exhausted.")
        })?;
        self.timers.push(PendingTimer {
            due_tick,
            order,
            target,
            trigger_id,
            args,
        });
        Ok(())
    }

    /// Spawns a behavior instance with optional parameter overrides. A key names
    /// a stable ID first, falling back to an authored name. When both keys are
    /// supplied for one field, its stable ID takes precedence.
    pub fn spawn_instance(
        &mut self,
        instance_id: u64,
        asset_id: &str,
        param_overrides: BTreeMap<String, ScriptValue>,
    ) -> Result<(), String> {
        let Some(beh) = self.behaviors.get(asset_id) else {
            return Err(format!("Behavior `{asset_id}` is not registered."));
        };
        let mut state = BTreeMap::new();
        for sf in beh.states.values() {
            state.insert(sf.stable_id.clone(), sf.default_value.clone());
        }
        let mut params = BTreeMap::new();
        for (key, value) in &param_overrides {
            let id = checked_override_id(beh, key, value).map_err(|e| e.message(key, asset_id))?;
            // When both spellings are supplied, the explicit ID wins regardless
            // of map order. Both values must still pass the type check.
            if key == id || !param_overrides.contains_key(id) {
                params.insert(id.to_owned(), value.clone());
            }
        }
        for pf in beh.params.values() {
            params
                .entry(pf.stable_id.clone())
                .or_insert_with(|| pf.default_value.clone());
        }
        self.instances.insert(
            instance_id,
            InstanceRuntimeState {
                instance_id,
                asset_id: asset_id.to_owned(),
                compiled_hash: beh.artifact_hash,
                state,
                params,
                rng_state: instance_id.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xBF58476D1CE4E5B9,
                write_version: 1,
            },
        );
        Ok(())
    }

    /// Despawns `instance_id` and predictably cancels any pending timers targeting it (`SCRIPTING_DESIGN.md` §Saves).
    pub fn despawn_instance(&mut self, instance_id: u64) {
        self.instances.remove(&instance_id);
        self.timers.retain(|t| t.target != instance_id);
    }

    /// Hot-reloads `new_compiled` at a tick boundary, preserving compatible persistent state & pending timers!
    /// Returns `Err` without mutating active state if an existing field changed to an incompatible type
    /// or a pending timer's handler was removed (`SCRIPTING_DESIGN.md` §Saves).
    pub fn hot_reload_behavior(&mut self, new_compiled: CompiledBehavior) -> Result<(), String> {
        let asset_id = new_compiled.asset_id.clone();

        // Preflight all live instances & timers BEFORE mutating anything!
        for inst in self.instances.values().filter(|i| i.asset_id == asset_id) {
            inst.next_write_version()?;
            for (saved_sid, existing_val) in &inst.state {
                let Some(new_sf) = new_compiled
                    .states
                    .values()
                    .find(|sf| sf.stable_id == *saved_sid)
                else {
                    return Err(format!(
                        "Incompatible hot-reload on `{asset_id}`: saved state field `{saved_sid}` was removed."
                    ));
                };
                if existing_val.script_type() != new_sf.ty {
                    return Err(format!(
                        "Incompatible hot-reload on `{asset_id}`: state `{saved_sid}` changed from `{}` to `{}`.",
                        existing_val.script_type().display_name(),
                        new_sf.ty.display_name()
                    ));
                }
            }
            for (saved_pid, existing_pval) in &inst.params {
                let Some(new_pf) = new_compiled
                    .params
                    .values()
                    .find(|pf| pf.stable_id == *saved_pid)
                else {
                    return Err(format!(
                        "Incompatible hot-reload on `{asset_id}`: persisted parameter `{saved_pid}` was removed."
                    ));
                };
                if existing_pval.script_type() != new_pf.ty {
                    return Err(format!(
                        "Incompatible hot-reload on `{asset_id}`: parameter `{saved_pid}` changed from `{}` to `{}`.",
                        existing_pval.script_type().display_name(),
                        new_pf.ty.display_name()
                    ));
                }
            }
        }
        for timer in &self.timers {
            if let Some(inst) = self.instances.get(&timer.target)
                && inst.asset_id == asset_id
            {
                timer
                    .bind_args(&new_compiled, |_, _| {})
                    .map_err(|error| format!("Incompatible hot-reload on `{asset_id}`: {error}"))?;
            }
        }

        for inst in self
            .instances
            .values_mut()
            .filter(|i| i.asset_id == asset_id)
        {
            let mut migrated = BTreeMap::new();
            for new_sf in new_compiled.states.values() {
                let val = inst
                    .state
                    .get(&new_sf.stable_id)
                    .cloned()
                    .unwrap_or_else(|| new_sf.default_value.clone());
                migrated.insert(new_sf.stable_id.clone(), val);
            }
            for new_pf in new_compiled.params.values() {
                inst.params
                    .entry(new_pf.stable_id.clone())
                    .or_insert_with(|| new_pf.default_value.clone());
            }
            inst.state = migrated;
            inst.compiled_hash = new_compiled.artifact_hash;
            // Preflight checked the same live instances before any migration.
            inst.write_version += 1;
        }

        self.behaviors.insert(asset_id, new_compiled);
        Ok(())
    }

    /// Reads a persistent `state` field on `instance_id` by `stable_id`.
    pub fn instance_state(&self, instance_id: u64, stable_id: &str) -> Option<&ScriptValue> {
        self.instances
            .get(&instance_id)
            .and_then(|i| i.state.get(stable_id))
    }

    /// Iterates all live instances in deterministic ascending ID order.
    pub fn instances(&self) -> &BTreeMap<u64, InstanceRuntimeState> {
        &self.instances
    }

    /// Captures a serializable checkpoint at the end of a committed tick.
    pub fn checkpoint(&self) -> RuntimeCheckpoint {
        RuntimeCheckpoint {
            completed_tick: self.last_completed_tick,
            instances: self.instances.clone(),
            timers: self.timers.clone(),
            accepted_session_seq: self.accepted_session_seq.clone(),
            next_delivery_id: self.next_delivery_id,
            next_timer_order: self.next_timer_order,
            cue_limiter: self.cue_limiter.clone(),
        }
    }

    /// Restores a previously captured `RuntimeCheckpoint`, verifying that every saved instance
    /// matches a registered `CompiledBehavior` with the **exact same `artifact_hash`**, state schema,
    /// and pending timer handlers (`SCRIPTING_DESIGN.md` §Saves).
    ///
    /// To load a checkpoint across a compatible code change, call [`Self::migrate_checkpoint`].
    pub fn restore(&mut self, cp: RuntimeCheckpoint) -> Result<(), String> {
        self.restore_internal(cp, false)
    }

    /// Restores a `RuntimeCheckpoint` across a compatible behavior revision, preserving saved state
    /// and timers, filling newly declared state defaults, and updating `compiled_hash` while rejecting
    /// removed fields, incompatible types, or removed timer handlers without mutating `self`.
    pub fn migrate_checkpoint(&mut self, cp: RuntimeCheckpoint) -> Result<(), String> {
        self.restore_internal(cp, true)
    }

    fn restore_internal(
        &mut self,
        mut cp: RuntimeCheckpoint,
        allow_compatible_hash_change: bool,
    ) -> Result<(), String> {
        for (name, value) in [
            ("next_delivery_id", cp.next_delivery_id),
            ("next_timer_order", cp.next_timer_order),
        ] {
            if !(1..=MAX_CHECKPOINT_COUNTER).contains(&value) {
                return Err(format!(
                    "Corrupted checkpoint: {name} is {value}, expected 1..={MAX_CHECKPOINT_COUNTER}."
                ));
            }
        }
        if let Some(timer) = cp.timers.iter().find(|t| t.order >= cp.next_timer_order) {
            return Err(format!(
                "Corrupted checkpoint: pending timer `{}` has order {}, but next_timer_order is {}.",
                timer.trigger_id, timer.order, cp.next_timer_order
            ));
        }
        for (&id, inst) in &cp.instances {
            if inst.instance_id != id {
                return Err(format!(
                    "Corrupted checkpoint: key #{id} does not match instance_id #{}.",
                    inst.instance_id
                ));
            }
            if !(1..=MAX_CHECKPOINT_COUNTER).contains(&inst.write_version) {
                return Err(format!(
                    "Corrupted checkpoint: instance #{id} write_version is {}, expected 1..={MAX_CHECKPOINT_COUNTER}. Restore an earlier checkpoint.",
                    inst.write_version
                ));
            }
            let Some(beh) = self.behaviors.get(&inst.asset_id) else {
                return Err(format!(
                    "Cannot restore instance #{id}: behavior `{}` is not registered.",
                    inst.asset_id
                ));
            };
            if !allow_compatible_hash_change && inst.compiled_hash != beh.artifact_hash {
                return Err(format!(
                    "Artifact hash mismatch restoring `{}` on instance #{id} (saved {:016x} != registered {:016x}); use migrate_checkpoint for compatible revisions.",
                    inst.asset_id, inst.compiled_hash, beh.artifact_hash
                ));
            }
            for (saved_sid, saved_val) in &inst.state {
                let Some(sf) = beh.states.values().find(|s| s.stable_id == *saved_sid) else {
                    return Err(format!(
                        "Incompatible checkpoint for `{}` on #{id}: saved state field `{saved_sid}` does not exist.",
                        inst.asset_id
                    ));
                };
                if saved_val.script_type() != sf.ty {
                    return Err(format!(
                        "Incompatible checkpoint for `{}` on #{id}: state `{saved_sid}` has type `{}`, expected `{}`.",
                        inst.asset_id,
                        saved_val.script_type().display_name(),
                        sf.ty.display_name()
                    ));
                }
            }
            if !allow_compatible_hash_change {
                for sf in beh.states.values() {
                    if !inst.state.contains_key(&sf.stable_id) {
                        return Err(format!(
                            "Incompatible checkpoint for `{}` on #{id}: state field `{}` is missing; use migrate_checkpoint to fill defaults.",
                            inst.asset_id, sf.stable_id
                        ));
                    }
                }
                for pf in beh.params.values() {
                    if !inst.params.contains_key(&pf.stable_id) {
                        return Err(format!(
                            "Incompatible checkpoint for `{}` on #{id}: parameter `{}` is missing; use migrate_checkpoint to fill defaults.",
                            inst.asset_id, pf.stable_id
                        ));
                    }
                }
            }
            for (saved_pid, saved_pval) in &inst.params {
                let Some(pf) = beh.params.values().find(|p| p.stable_id == *saved_pid) else {
                    return Err(format!(
                        "Incompatible checkpoint for `{}` on #{id}: persisted parameter `{saved_pid}` does not exist.",
                        inst.asset_id
                    ));
                };
                if saved_pval.script_type() != pf.ty {
                    return Err(format!(
                        "Incompatible checkpoint for `{}` on #{id}: parameter `{saved_pid}` has type `{}`, expected `{}`.",
                        inst.asset_id,
                        saved_pval.script_type().display_name(),
                        pf.ty.display_name()
                    ));
                }
            }
        }

        for timer in &cp.timers {
            let Some(inst) = cp.instances.get(&timer.target) else {
                return Err(format!(
                    "Cannot restore pending timer `{}` targeting missing instance #{}.",
                    timer.trigger_id, timer.target
                ));
            };
            let beh = self.behaviors.get(&inst.asset_id).expect("verified above");
            timer.bind_args(beh, |_, _| {}).map_err(|error| {
                format!("Incompatible checkpoint for `{}`: {error}", inst.asset_id)
            })?;
        }

        if allow_compatible_hash_change {
            for inst in cp.instances.values_mut() {
                let beh = self.behaviors.get(&inst.asset_id).expect("verified above");
                let mut migrated = BTreeMap::new();
                for sf in beh.states.values() {
                    let val = inst
                        .state
                        .get(&sf.stable_id)
                        .cloned()
                        .unwrap_or_else(|| sf.default_value.clone());
                    migrated.insert(sf.stable_id.clone(), val);
                }
                for pf in beh.params.values() {
                    inst.params
                        .entry(pf.stable_id.clone())
                        .or_insert_with(|| pf.default_value.clone());
                }
                inst.state = migrated;
                inst.compiled_hash = beh.artifact_hash;
            }
        }

        self.last_completed_tick = cp.completed_tick;
        self.instances = cp.instances;
        self.timers = cp.timers;
        self.accepted_session_seq = cp.accepted_session_seq;
        self.next_delivery_id = cp.next_delivery_id;
        self.next_timer_order = cp.next_timer_order;
        self.cue_limiter = cp.cue_limiter;
        Ok(())
    }

    /// Executes one authoritative fixed simulation `tick` (`pool = None` for single-thread, or `Some(&JobPool)`
    /// for parallel speculative multi-worker evaluation with canonical serial commit!).
    pub fn step_tick(
        &mut self,
        tick: u64,
        intents: &[InteractionIntent],
        pool: Option<&JobPool>,
    ) -> TickOutcome {
        self.step_tick_with_ui_actions(tick, intents, &[], pool)
    }

    /// Executes one authoritative fixed simulation `tick` with both `patina.interact` intents
    /// and `patina.ui_action` panel action intents targeting existing instances.
    pub fn step_tick_with_ui_actions(
        &mut self,
        tick: u64,
        intents: &[InteractionIntent],
        ui_actions: &[UiActionIntent],
        pool: Option<&JobPool>,
    ) -> TickOutcome {
        let mut outcome = TickOutcome {
            tick,
            ..TickOutcome::default()
        };
        self.cue_limiter.prune(tick, &self.cue_rate_limit);

        // 1. Drain due timers (`due_tick <= tick`) sorted by `(due_tick, order)`.
        let mut due_timers = Vec::new();
        let mut future_timers = Vec::new();
        for t in self.timers.drain(..) {
            if t.due_tick <= tick {
                due_timers.push(t);
            } else {
                future_timers.push(t);
            }
        }
        self.timers = future_timers;
        due_timers.sort_by_key(|t| (t.due_tick, t.order));

        let mut work_queue: Vec<RuntimeWorkItem> = due_timers
            .into_iter()
            .filter(|t| self.instances.contains_key(&t.target))
            .map(RuntimeWorkItem::Timer)
            .collect();

        // 2. Deduplicate `(session, sequence)` in arrival order (`SCRIPTING_DESIGN.md` lines 184–186)!
        for intent in intents {
            let Some(&player_id) = self.session_players.get(&intent.session) else {
                continue;
            };
            let last_seq = self
                .accepted_session_seq
                .get(&intent.session)
                .copied()
                .unwrap_or(0);
            if intent.sequence <= last_seq {
                // Duplicate or replayed intent -> dropped!
                continue;
            }
            self.accepted_session_seq
                .insert(intent.session.clone(), intent.sequence);
            if self.instances.contains_key(&intent.target) {
                work_queue.push(RuntimeWorkItem::Interact {
                    target: intent.target,
                    player: player_id,
                });
            }
        }

        for act in ui_actions {
            let Some(&player_id) = self.session_players.get(&act.session) else {
                continue;
            };
            let last_seq = self
                .accepted_session_seq
                .get(&act.session)
                .copied()
                .unwrap_or(0);
            if act.sequence <= last_seq {
                continue;
            }
            self.accepted_session_seq
                .insert(act.session.clone(), act.sequence);
            if self.instances.contains_key(&act.target) {
                work_queue.push(RuntimeWorkItem::UiAction {
                    target: act.target,
                    player: player_id,
                    verb: act.verb.clone(),
                    arg: act.arg.clone(),
                });
            }
        }

        if work_queue.is_empty() {
            self.last_completed_tick = tick;
            return outcome;
        }

        #[derive(Clone)]
        struct StagedInvocation {
            target: u64,
            prev_state: Option<(BTreeMap<String, ScriptValue>, u64)>,
            result: VmResult<EvalSuccess>,
        }

        // 3. Dispatch through `engine_core::jobs::execute_deterministic_handlers` when a `JobPool`
        //    is supplied (`1`, `2`, `4`, or `N` workers), evaluating disjoint instances in parallel
        //    and replaying same-instance conflicts (`guide-trace.json` tick 12!) serially!
        // Set once the pool has committed this tick's work; if it fails, the work runs on the
        // serial path below instead of being dropped, with the same result.
        let mut ran_pooled = false;
        if let Some(job_pool) = pool {
            let mut vstate = VersionedState::new();
            // Each token is an instance's state plus the timers it has queued, so a replayed
            // invocation sees the timer count left by the commits before it, as the serial path
            // does.
            let mut initial_tokens: BTreeMap<(u64, i64), (InstanceRuntimeState, u64)> =
                BTreeMap::new();
            let mut pending_timers: BTreeMap<u64, u64> = BTreeMap::new();
            for t in &self.timers {
                let n = pending_timers.entry(t.target).or_default();
                *n = n.saturating_add(1);
            }
            let mut next_tok: i64 = 1;
            for (&id, inst) in &self.instances {
                let tok = next_tok;
                next_tok += 1;
                vstate.insert(id, tok);
                let pending = pending_timers.get(&id).copied().unwrap_or(0);
                initial_tokens.insert((id, tok), (inst.clone(), pending));
            }

            let state_store = Arc::new(RwLock::new(initial_tokens));
            let token_alloc = Arc::new(AtomicI64::new(next_tok));
            let behaviors_arc = Arc::new(self.behaviors.clone());
            let queries_arc = Arc::new(self.host_queries.clone());
            let player_cell = self.player_cell;
            let validators_arc = Arc::new(self.host_action_validators.clone());
            let limits = self.limits;
            let cancel = JobCancelToken::new();

            let store_for_eval = Arc::clone(&state_store);
            let alloc_for_eval = Arc::clone(&token_alloc);
            // Work whose handler can reach a `SharedWorld` action or query (directly or through
            // procedures) runs on the serial lane, on this thread in canonical order: host
            // callbacks for shared state must never run concurrently or speculatively.
            let shared_world: BTreeSet<(u64, String)> = work_queue
                .iter()
                .filter(|item| {
                    let target = item.target_id();
                    self.instances
                        .get(&target)
                        .and_then(|inst| self.behaviors.get(&inst.asset_id))
                        .and_then(|beh| beh.handlers.get(item.trigger_id()))
                        .is_some_and(|h| h.uses_shared_world)
                })
                .map(|item| (item.target_id(), item.trigger_id().to_owned()))
                .collect();

            if let Ok(report) = execute_deterministic_handlers(
                job_pool,
                &mut vstate,
                &work_queue,
                &cancel,
                move |item: &RuntimeWorkItem| {
                    let t = item.target_id();
                    AccessFootprint {
                        reads: BTreeSet::from([t]),
                        writes: BTreeSet::from([t]),
                        serial_only: shared_world.contains(&(t, item.trigger_id().to_owned())),
                    }
                },
                move |_seq_idx, item, current_vstate| {
                    let target = item.target_id();
                    let cur_tok = current_vstate.get(target);
                    let mut snap_map = BTreeMap::new();
                    let mut prev_state = None;
                    let mut pending = 0;
                    if let Ok(guard) = store_for_eval.read()
                        && let Some((inst, queued)) = guard.get(&(target, cur_tok))
                    {
                        prev_state = Some((inst.state.clone(), inst.rng_state));
                        pending = *queued;
                        snap_map.insert(target, inst.clone());
                    }

                    let env = EvalEnv {
                        behaviors: &behaviors_arc,
                        host_queries: &queries_arc,
                        player_cell,
                        host_validators: &validators_arc,
                        limits,
                    };
                    let res = evaluate_work_item(tick, item, &snap_map, &env, pending);
                    match res {
                        Ok(Some(ok)) => {
                            let new_tok = alloc_for_eval.fetch_add(1, Ordering::Relaxed);
                            if let Ok(mut guard) = store_for_eval.write()
                                && let Some(mut next_inst) = snap_map.remove(&target)
                            {
                                next_inst.state = ok.new_state.clone();
                                next_inst.rng_state = ok.new_rng;
                                next_inst.write_version = ok.write_version;
                                let queued = pending.saturating_add(count_u64(ok.timers.len()));
                                guard.insert((target, new_tok), (next_inst, queued));
                            }
                            StagedBatch {
                                writes: BTreeMap::from([(target, new_tok)]),
                                effects: vec![StagedInvocation {
                                    target,
                                    prev_state,
                                    result: Ok(ok),
                                }],
                            }
                        }
                        Ok(None) => StagedBatch {
                            writes: BTreeMap::new(),
                            effects: Vec::new(),
                        },
                        Err(diag) => StagedBatch {
                            writes: BTreeMap::new(),
                            effects: vec![StagedInvocation {
                                target,
                                prev_state: None,
                                result: Err(diag),
                            }],
                        },
                    }
                },
            ) {
                ran_pooled = true;
                if let Ok(guard) = state_store.read() {
                    for (&id, inst_mut) in &mut self.instances {
                        let final_tok = vstate.get(id);
                        if let Some((updated, _)) = guard.get(&(id, final_tok)) {
                            *inst_mut = updated.clone();
                        }
                    }
                }
                outcome.speculative_replays = report.conflict_replays;
                for (_seq_idx, inv) in report.committed_effects {
                    self.finalize_committed_invocation(
                        tick,
                        inv.target,
                        inv.prev_state,
                        inv.result,
                        &mut outcome,
                    );
                }
            }
        }
        if !ran_pooled {
            // Single-thread sequential execution, also taken when the pool failed (a worker
            // panicked or the pool shut down). Nothing the pool evaluated was committed, so this
            // gives exactly the serial result; a host callback that panics here panics on this
            // thread, as it does without a pool.
            for item in &work_queue {
                let target = item.target_id();
                let prev_state = self
                    .instances
                    .get(&target)
                    .map(|i| (i.state.clone(), i.rng_state));
                let pending = count_u64(self.timers.iter().filter(|t| t.target == target).count());
                let env = EvalEnv {
                    behaviors: &self.behaviors,
                    host_queries: &self.host_queries,
                    player_cell: self.player_cell,
                    host_validators: &self.host_action_validators,
                    limits: self.limits,
                };
                let res = evaluate_work_item(tick, item, &self.instances, &env, pending);
                match res {
                    Ok(Some(ok)) => {
                        if let Some(inst) = self.instances.get_mut(&target) {
                            inst.state = ok.new_state.clone();
                            inst.rng_state = ok.new_rng;
                            inst.write_version = ok.write_version;
                        }
                        self.finalize_committed_invocation(
                            tick,
                            target,
                            prev_state,
                            Ok(ok),
                            &mut outcome,
                        );
                    }
                    Ok(None) => {}
                    Err(diag) => {
                        self.finalize_committed_invocation(
                            tick,
                            target,
                            prev_state,
                            Err(diag),
                            &mut outcome,
                        );
                    }
                }
            }
        }

        self.last_completed_tick = tick;
        outcome
    }

    fn finalize_committed_invocation(
        &mut self,
        tick: u64,
        target: u64,
        prev_state: Option<(BTreeMap<String, ScriptValue>, u64)>,
        res: VmResult<EvalSuccess>,
        outcome: &mut TickOutcome,
    ) {
        match res {
            Ok(eval_ok) => {
                let cues = eval_ok.cues;
                let commands = eval_ok.commands;
                let camera = eval_ok.camera;
                let timers = eval_ok.timers;
                // Evaluation already refused anything over the timer cap.
                debug_assert!(
                    count_u64(self.timers.iter().filter(|t| t.target == target).count())
                        .saturating_add(count_u64(timers.len()))
                        <= u64::from(self.limits.max_timers_per_instance)
                );
                // Every ID this commit could take must exist before anything is committed.
                let ids_needed =
                    u64::try_from(cues.len() + commands.len() + camera.len()).unwrap_or(u64::MAX);
                let orders_needed = u64::try_from(timers.len()).unwrap_or(u64::MAX);
                if self.next_delivery_id.checked_add(ids_needed).is_none()
                    || self.next_timer_order.checked_add(orders_needed).is_none()
                {
                    if let Some((old_state, old_rng)) = prev_state
                        && let Some(inst) = self.instances.get_mut(&target)
                    {
                        inst.state = old_state;
                        inst.rng_state = old_rng;
                    }
                    outcome.diagnostics.push(ScriptDiagnostic {
                        code: "PS0201".to_owned(),
                        severity: DiagnosticSeverity::Error,
                        title: "Delivery counter exhausted".to_owned(),
                        message: format!(
                            "Instance #{target} could not commit at tick {tick}: the runtime has run out of delivery IDs or timer orders. The checkpoint it was restored from is corrupt."
                        ),
                        span: Span::default(),
                        quick_fix: None,
                    });
                    return;
                }
                for (from, to, line) in cues {
                    let (text, key) = match line {
                        DialogueLine::Literal(line) => (line, None),
                        DialogueLine::Key(key) => (format!("⟦{}⟧", key.0), Some(key)),
                    };
                    let id = self.next_delivery_id;
                    self.next_delivery_id += 1; // Preflighted above.
                    outcome.dialogue.push(DialogueCue {
                        delivery_id: id,
                        tick,
                        from,
                        to,
                        text,
                        key,
                    });
                }
                for (action_id, args) in commands {
                    let id = self.next_delivery_id;
                    self.next_delivery_id += 1; // Preflighted above.
                    outcome.commands.push(StagedDomainCommand {
                        delivery_id: id,
                        tick,
                        source_instance: target,
                        action_id,
                        args,
                    });
                }
                // Camera cues pass the host's per-recipient limits here, at the serial commit in
                // canonical order, so every worker count drops the same cues. A dropped cue takes
                // no delivery ID and rolls nothing back.
                for (to, kind) in camera {
                    match self
                        .cue_limiter
                        .admit(tick, target, to, &self.cue_rate_limit)
                    {
                        Ok(()) => {
                            let id = self.next_delivery_id;
                            self.next_delivery_id += 1; // Preflighted above.
                            outcome.camera.push(ScriptCameraCue {
                                delivery_id: id,
                                tick,
                                from: target,
                                to,
                                kind,
                            });
                        }
                        Err(reason) => outcome.camera_dropped.push(DroppedCameraCue {
                            tick,
                            from: target,
                            to,
                            kind,
                            reason,
                        }),
                    }
                }
                for (due_tick, trigger_id, args) in timers {
                    let ord = self.next_timer_order;
                    self.next_timer_order += 1; // Preflighted above.
                    self.timers.push(PendingTimer {
                        due_tick,
                        order: ord,
                        target,
                        trigger_id,
                        args,
                    });
                }
            }
            Err(diag) => outcome.diagnostics.push(*diag),
        }
    }
}

type VmResult<T> = Result<T, Box<ScriptDiagnostic>>;

fn timer_cap_diagnostic(target: u64, limits: ExecutionLimits) -> ScriptDiagnostic {
    ScriptDiagnostic {
        code: "PS0201".to_owned(),
        severity: DiagnosticSeverity::Error,
        title: "Timer queue limit exceeded".to_owned(),
        message: format!(
            "Instance #{target} exceeded max_timers_per_instance ({}).",
            limits.max_timers_per_instance
        ),
        span: Span::default(),
        quick_fix: None,
    }
}

/// An in-memory count as a fixed-width number for comparing with a limit. Counts of things in
/// memory fit in `u64` on every target; saturate rather than wrap just in case.
fn count_u64(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

// Implement evaluation isolated from `&mut ScriptRuntime` so worker threads can run it safely in parallel!
/// What every invocation in a tick evaluates against: behaviors, host callbacks and limits.
struct EvalEnv<'a> {
    behaviors: &'a BTreeMap<String, CompiledBehavior>,
    player_cell: Option<[i32; 2]>,
    host_queries: &'a BTreeMap<String, HostQueryFn>,
    host_validators: &'a BTreeMap<String, HostActionValidatorFn>,
    limits: ExecutionLimits,
}

fn evaluate_work_item<W>(
    tick: u64,
    item: &W,
    instances: &BTreeMap<u64, InstanceRuntimeState>,
    env: &EvalEnv<'_>,
    pending_timers: u64,
) -> VmResult<Option<EvalSuccess>>
where
    W: WorkItemView,
{
    let EvalEnv {
        behaviors,
        player_cell,
        host_queries,
        host_validators,
        limits,
    } = *env;
    let target = item.target_id();
    let Some(inst) = instances.get(&target) else {
        return Ok(None);
    };
    let Some(beh) = behaviors.get(&inst.asset_id) else {
        return Ok(None);
    };
    let trigger_id = item.trigger_id();
    let Some(handler) = beh.handlers.get(trigger_id) else {
        return Ok(None);
    };

    let write_version = inst.next_write_version().map_err(|message| {
        Box::new(ScriptDiagnostic {
            code: "PS0201".to_owned(),
            severity: DiagnosticSeverity::Error,
            title: "Instance write counter exhausted".to_owned(),
            message,
            span: Span::default(),
            quick_fix: None,
        })
    })?;
    let mut locals = BTreeMap::new();
    item.bind_locals(beh, &handler.param_names, &mut locals)
        .map_err(|error| {
            Box::new(ScriptDiagnostic {
                code: "PS0201".to_owned(),
                severity: DiagnosticSeverity::Error,
                title: "Invalid scheduled arguments".to_owned(),
                message: format!(
                    "`{}` instance #{target} at tick {tick}: {error}",
                    inst.asset_id
                ),
                span: handler.span,
                quick_fix: None,
            })
        })?;

    let mut vm = InvocationVm {
        tick,
        player_cell,
        self_id: target,
        behavior: beh,
        staged_state: inst.state.clone(),
        params: &inst.params,
        rng_state: inst.rng_state,
        cues: Vec::new(),
        commands: Vec::new(),
        camera: Vec::new(),
        timers: Vec::new(),
        pending_timers,
        instructions: 0,
        call_depth: 0,
        nesting: 0,
        limits,
        host_queries,
        host_validators,
    };

    let _ = vm.exec_block(&handler.body, &mut locals)?;

    // Each `after` checks the timer cap as it runs, with its own span; this is the backstop.
    // The timer cap is checked here, before anything is staged, so a refused invocation never
    // becomes state a later invocation in the same tick builds on. `pending_timers` is what the
    // instance has queued after every earlier commit in canonical order, on either path.
    if pending_timers.saturating_add(count_u64(vm.timers.len()))
        > u64::from(limits.max_timers_per_instance)
    {
        return Err(Box::new(timer_cap_diagnostic(target, limits)));
    }

    Ok(Some(EvalSuccess {
        write_version,
        new_state: vm.staged_state,
        new_rng: vm.rng_state,
        cues: vm.cues,
        commands: vm.commands,
        camera: vm.camera,
        timers: vm.timers,
    }))
}

#[derive(Clone)]
enum DialogueLine {
    Literal(String),
    Key(engine_core::message::StringKey),
}

#[derive(Clone)]
struct EvalSuccess {
    write_version: u64,
    new_state: BTreeMap<String, ScriptValue>,
    new_rng: u64,
    cues: Vec<(u64, u64, DialogueLine)>,
    commands: Vec<(String, BTreeMap<String, ScriptValue>)>,
    /// `(to, kind)` camera cues staged by `self`.
    camera: Vec<(u64, ScriptCameraKind)>,
    timers: Vec<(u64, String, BTreeMap<String, ScriptValue>)>,
}

trait WorkItemView {
    fn target_id(&self) -> u64;
    fn trigger_id(&self) -> &str;
    fn bind_locals(
        &self,
        behavior: &CompiledBehavior,
        expected: &[(String, ScriptType)],
        out: &mut BTreeMap<String, ScriptValue>,
    ) -> Result<(), String>;
}

// Re-structure step_tick's WorkItem to be module-level so WorkItemView implements cleanly!
#[derive(Clone)]
enum RuntimeWorkItem {
    Timer(PendingTimer),
    Interact {
        target: u64,
        player: u64,
    },
    UiAction {
        target: u64,
        player: u64,
        verb: String,
        arg: String,
    },
}

impl WorkItemView for RuntimeWorkItem {
    fn target_id(&self) -> u64 {
        match self {
            Self::Timer(t) => t.target,
            Self::Interact { target, .. } | Self::UiAction { target, .. } => *target,
        }
    }

    fn trigger_id(&self) -> &str {
        match self {
            Self::Timer(t) => &t.trigger_id,
            Self::Interact { .. } => "patina.interact",
            Self::UiAction { .. } => "patina.ui_action",
        }
    }

    fn bind_locals(
        &self,
        behavior: &CompiledBehavior,
        expected: &[(String, ScriptType)],
        out: &mut BTreeMap<String, ScriptValue>,
    ) -> Result<(), String> {
        match self {
            Self::Interact { player, .. } => {
                if let Some((pname, _)) = expected.first() {
                    out.insert(pname.clone(), ScriptValue::Entity(*player));
                }
            }
            Self::UiAction {
                player, verb, arg, ..
            } => {
                if let Some((p0, _)) = expected.first() {
                    out.insert(p0.clone(), ScriptValue::Entity(*player));
                }
                if let Some((p1, _)) = expected.get(1) {
                    out.insert(p1.clone(), ScriptValue::Text(verb.clone()));
                }
                if let Some((p2, _)) = expected.get(2) {
                    out.insert(p2.clone(), ScriptValue::Text(arg.clone()));
                }
            }
            Self::Timer(t) => t.bind_args(behavior, |name, value| {
                out.insert(name.to_owned(), value.clone());
            })?,
        }
        Ok(())
    }
}

struct InvocationVm<'a> {
    tick: u64,
    self_id: u64,
    behavior: &'a CompiledBehavior,
    staged_state: BTreeMap<String, ScriptValue>,
    params: &'a BTreeMap<String, ScriptValue>,
    rng_state: u64,
    cues: Vec<(u64, u64, DialogueLine)>,
    commands: Vec<(String, BTreeMap<String, ScriptValue>)>,
    camera: Vec<(u64, ScriptCameraKind)>,
    timers: Vec<(u64, String, BTreeMap<String, ScriptValue>)>,
    /// Timers the instance already has queued, which [`Self::timers`] adds to.
    pending_timers: u64,
    instructions: u32,
    call_depth: u32,
    /// Blocks and expressions being evaluated, nested; see [`MAX_VM_NESTING`].
    nesting: u32,
    limits: ExecutionLimits,
    player_cell: Option<[i32; 2]>,
    host_queries: &'a BTreeMap<String, HostQueryFn>,
    host_validators: &'a BTreeMap<String, HostActionValidatorFn>,
}

impl<'a> InvocationVm<'a> {
    /// Run `f` one nesting level deeper, or fail with PS0201 past [`MAX_VM_NESTING`].
    fn nested<T>(&mut self, span: Span, f: impl FnOnce(&mut Self) -> VmResult<T>) -> VmResult<T> {
        if self.nesting >= MAX_VM_NESTING {
            return Err(self.rt_err(
                span,
                "Script nested too deeply",
                format!(
                    "Handler on `{}` (instance #{}) nested more than {MAX_VM_NESTING} blocks, \
                     expressions and procedure calls at tick {}. A procedure that calls \
                     itself needs a case that stops.",
                    self.behavior.object_name, self.self_id, self.tick
                ),
            ));
        }
        self.nesting += 1;
        let out = f(self);
        self.nesting -= 1;
        out
    }

    fn charge(&mut self, span: Span) -> VmResult<()> {
        self.instructions = self.instructions.saturating_add(1);
        if self.instructions > self.limits.max_instructions {
            return Err(self.rt_err(
                span,
                "Instruction budget exceeded",
                format!(
                    "Handler on `{}` (instance #{}) exceeded {} instructions at tick {}.",
                    self.behavior.object_name,
                    self.self_id,
                    self.limits.max_instructions,
                    self.tick
                ),
            ));
        }
        Ok(())
    }

    fn rt_err(
        &self,
        span: Span,
        title: impl Into<String>,
        msg: impl Into<String>,
    ) -> Box<ScriptDiagnostic> {
        Box::new(ScriptDiagnostic {
            code: "PS0201".to_owned(),
            severity: DiagnosticSeverity::Error,
            title: title.into(),
            message: msg.into(),
            span,
            quick_fix: None,
        })
    }

    fn exec_block(
        &mut self,
        stmts: &[IrStmt],
        locals: &mut BTreeMap<String, ScriptValue>,
    ) -> VmResult<Option<ScriptValue>> {
        let span = stmts.first().map(stmt_span).unwrap_or_default();
        self.nested(span, |vm| vm.exec_block_inner(stmts, locals))
    }

    fn exec_block_inner(
        &mut self,
        stmts: &[IrStmt],
        locals: &mut BTreeMap<String, ScriptValue>,
    ) -> VmResult<Option<ScriptValue>> {
        // A block's `let`s end with it. Only a `let` binds a local, so put back just what this
        // block's own `let`s bound (and any value one replaced), not a copy of every local
        // taken on each entry: that copy cost `O(locals)` per `repeat` iteration.
        let mut bound: Vec<(&str, Option<ScriptValue>)> = Vec::new();
        let result = (|| {
            for s in stmts {
                self.charge(stmt_span(s))?;
                if let IrStmt::Let { name, value, .. } = s {
                    let v = self.eval_expr(value, locals)?;
                    bound.push((name, locals.insert(name.clone(), v)));
                } else if let Some(rv) = self.exec_stmt(s, locals)? {
                    return Ok(Some(rv));
                }
            }
            Ok(None)
        })();
        for (name, replaced) in bound.into_iter().rev() {
            match replaced {
                Some(value) => {
                    locals.insert(name.to_owned(), value);
                }
                None => {
                    locals.remove(name);
                }
            }
        }
        result
    }

    fn exec_stmt(
        &mut self,
        stmt: &IrStmt,
        locals: &mut BTreeMap<String, ScriptValue>,
    ) -> VmResult<Option<ScriptValue>> {
        match stmt {
            IrStmt::Let { name, value, .. } => {
                let v = self.eval_expr(value, locals)?;
                locals.insert(name.clone(), v);
                Ok(None)
            }
            IrStmt::SetState {
                stable_id, value, ..
            } => {
                let v = self.eval_expr(value, locals)?;
                self.staged_state.insert(stable_id.clone(), v);
                Ok(None)
            }
            IrStmt::Action {
                action_id,
                args,
                span,
                ..
            } => {
                if count_u64(self.cues.len() + self.commands.len() + self.camera.len())
                    >= u64::from(self.limits.max_effects_per_invocation)
                {
                    return Err(self.rt_err(
                        *span,
                        "Effect limit exceeded",
                        format!(
                            "Invocation staged more than {} effects.",
                            self.limits.max_effects_per_invocation
                        ),
                    ));
                }
                let mut eval_map = BTreeMap::new();
                for (k, ex) in args {
                    eval_map.insert(k.clone(), self.eval_expr(ex, locals)?);
                }
                if let Some(validator) = self.host_validators.get(action_id)
                    && let Err(reason) = validator(self.self_id, &eval_map)
                {
                    return Err(self.rt_err(*span, format!("Action `{action_id}` failed"), reason));
                }
                if matches!(
                    action_id.as_str(),
                    "patina.show_dialogue" | "patina.show_message"
                ) {
                    let keyed = action_id == "patina.show_message";
                    let text = match eval_map.get(if keyed { "key" } else { "text" }) {
                        Some(ScriptValue::Text(s)) => s.clone(),
                        _ => String::new(),
                    };
                    let to = match eval_map.get("to") {
                        Some(ScriptValue::Entity(id)) => *id,
                        _ => 0,
                    };
                    let line = if keyed {
                        DialogueLine::Key(text.into())
                    } else {
                        DialogueLine::Literal(text)
                    };
                    self.cues.push((self.self_id, to, line));
                } else if action_id == CAMERA_SHAKE_ACTION {
                    // A presentation cue, not a domain command: staged apart and limited per
                    // recipient at commit (`CueRateLimit`).
                    let to = match eval_map.get("to") {
                        Some(ScriptValue::Entity(id)) => *id,
                        _ => 0,
                    };
                    let preset = match eval_map.get("preset") {
                        Some(ScriptValue::Text(s)) => s.clone(),
                        _ => String::new(),
                    };
                    self.camera.push((to, ScriptCameraKind::Shake { preset }));
                } else {
                    self.commands.push((action_id.clone(), eval_map));
                }
                Ok(None)
            }
            IrStmt::CallProc {
                proc_key,
                args,
                span,
            } => {
                let _ = self.call_proc(proc_key, args, *span, locals)?;
                Ok(None)
            }
            IrStmt::Return { value, .. } => match value {
                Some(ex) => Ok(Some(self.eval_expr(ex, locals)?)),
                None => Ok(Some(ScriptValue::Void)),
            },
            IrStmt::ScheduleTimer {
                delay,
                trigger_id,
                args,
                span,
            } => {
                let d_val = self.eval_expr(delay, locals)?;
                let ScriptValue::Int(d) = d_val else {
                    return Err(self.rt_err(*span, "Invalid timer delay", "Expected Int."));
                };
                if d < 1 {
                    return Err(self.rt_err(
                        *span,
                        "Timer delay must be >= 1 tick",
                        format!("`after {d} ticks` is invalid; delay must be at least 1."),
                    ));
                }
                // Stop at the `after` that goes over the cap, before it allocates anything.
                if self
                    .pending_timers
                    .saturating_add(count_u64(self.timers.len()))
                    >= u64::from(self.limits.max_timers_per_instance)
                {
                    let mut refused = timer_cap_diagnostic(self.self_id, self.limits);
                    refused.span = *span;
                    return Err(Box::new(refused));
                }
                // `d >= 1`, so its magnitude is the value itself.
                let Some(due) = self.tick.checked_add(d.unsigned_abs()) else {
                    return Err(self.rt_err(
                        *span,
                        "Timer due tick overflow",
                        "Due tick exceeds u64.",
                    ));
                };
                let mut map = BTreeMap::new();
                for (k, ex) in args {
                    map.insert(k.clone(), self.eval_expr(ex, locals)?);
                }
                self.timers.push((due, trigger_id.clone(), map));
                Ok(None)
            }
            IrStmt::Repeat { count, body, span } => {
                let ScriptValue::Int(n) = self.eval_expr(count, locals)? else {
                    return Err(self.rt_err(*span, "Invalid repeat count", "Expected Int."));
                };
                if n < 0 {
                    return Err(self.rt_err(
                        *span,
                        "Negative `repeat` count",
                        format!("`repeat {n}` failed because count must be >= 0."),
                    ));
                }
                for _ in 0..n {
                    self.charge(*span)?;
                    if let Some(rv) = self.exec_block(body, locals)? {
                        return Ok(Some(rv));
                    }
                }
                Ok(None)
            }
            IrStmt::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                let ScriptValue::Bool(b) = self.eval_expr(cond, locals)? else {
                    return Ok(None);
                };
                if b {
                    self.exec_block(then_branch, locals)
                } else {
                    self.exec_block(else_branch, locals)
                }
            }
        }
    }

    fn call_proc(
        &mut self,
        proc_key: &str,
        args: &[(String, IrExpr)],
        span: Span,
        caller_locals: &BTreeMap<String, ScriptValue>,
    ) -> VmResult<ScriptValue> {
        if self.call_depth >= self.limits.max_call_depth {
            return Err(self.rt_err(
                span,
                "Maximum call depth exceeded",
                format!(
                    "Exceeded {} nested procedure calls.",
                    self.limits.max_call_depth
                ),
            ));
        }
        let resolved_key = if proc_key.contains("::") {
            proc_key
        } else {
            self.behavior
                .active_procs
                .get(proc_key)
                .map(String::as_str)
                .unwrap_or(proc_key)
        };
        let Some(proc_def) = self.behavior.procs.get(resolved_key) else {
            return Err(self.rt_err(span, "Missing compiled procedure", proc_key));
        };
        let mut callee_locals = BTreeMap::new();
        for (k, ex) in args {
            callee_locals.insert(k.clone(), self.eval_expr(ex, caller_locals)?);
        }
        self.call_depth += 1;
        let res = self.exec_block(&proc_def.body, &mut callee_locals);
        self.call_depth -= 1;
        Ok(res?.unwrap_or(ScriptValue::Void))
    }

    fn eval_expr(
        &mut self,
        expr: &IrExpr,
        locals: &BTreeMap<String, ScriptValue>,
    ) -> VmResult<ScriptValue> {
        self.nested(expr.span, |vm| vm.eval_expr_inner(expr, locals))
    }

    fn eval_expr_inner(
        &mut self,
        expr: &IrExpr,
        locals: &BTreeMap<String, ScriptValue>,
    ) -> VmResult<ScriptValue> {
        self.charge(expr.span)?;
        match &expr.kind {
            IrExprKind::Const(v) => Ok(v.clone()),
            IrExprKind::SelfEntity => Ok(ScriptValue::Entity(self.self_id)),
            IrExprKind::ReadLocal(n) => Ok(locals.get(n).cloned().unwrap_or(ScriptValue::Void)),
            IrExprKind::ReadParam(id) => {
                Ok(self.params.get(id).cloned().unwrap_or(ScriptValue::Void))
            }
            IrExprKind::ReadState(id) => Ok(self
                .staged_state
                .get(id)
                .cloned()
                .unwrap_or(ScriptValue::Void)),
            IrExprKind::Unary { op, expr: inner } => {
                let v = self.eval_expr(inner, locals)?;
                match (op, v) {
                    (UnaryOp::Not, ScriptValue::Bool(b)) => Ok(ScriptValue::Bool(!b)),
                    (UnaryOp::Neg, ScriptValue::Int(n)) => {
                        n.checked_neg().map(ScriptValue::Int).ok_or_else(|| {
                            self.rt_err(
                                expr.span,
                                "Integer overflow",
                                "Negating i64::MIN overflowed.",
                            )
                        })
                    }
                    _ => Err(self.rt_err(expr.span, "Type error in unary op", "Invalid operand.")),
                }
            }
            IrExprKind::Binary { op, lhs, rhs } => {
                // Short-circuit `or` and `and` (`SCRIPTING_DESIGN.md` line 120)!
                if *op == BinOp::Or {
                    let ScriptValue::Bool(lb) = self.eval_expr(lhs, locals)? else {
                        return Ok(ScriptValue::Bool(false));
                    };
                    if lb {
                        return Ok(ScriptValue::Bool(true));
                    }
                    return self.eval_expr(rhs, locals);
                }
                if *op == BinOp::And {
                    let ScriptValue::Bool(lb) = self.eval_expr(lhs, locals)? else {
                        return Ok(ScriptValue::Bool(false));
                    };
                    if !lb {
                        return Ok(ScriptValue::Bool(false));
                    }
                    return self.eval_expr(rhs, locals);
                }

                let lv = self.eval_expr(lhs, locals)?;
                let rv = self.eval_expr(rhs, locals)?;
                match op {
                    BinOp::Eq => Ok(ScriptValue::Bool(lv == rv)),
                    BinOp::Ne => Ok(ScriptValue::Bool(lv != rv)),
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        let (ScriptValue::Int(a), ScriptValue::Int(b)) = (lv, rv) else {
                            return Ok(ScriptValue::Bool(false));
                        };
                        let res = match op {
                            BinOp::Lt => a < b,
                            BinOp::Le => a <= b,
                            BinOp::Gt => a > b,
                            BinOp::Ge => a >= b,
                            _ => false,
                        };
                        Ok(ScriptValue::Bool(res))
                    }
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem => {
                        let (ScriptValue::Int(a), ScriptValue::Int(b)) = (lv, rv) else {
                            return Err(self.rt_err(
                                expr.span,
                                "Expected Int",
                                "Non-integer operand.",
                            ));
                        };
                        let checked = match op {
                            BinOp::Add => a.checked_add(b),
                            BinOp::Sub => a.checked_sub(b),
                            BinOp::Mul => a.checked_mul(b),
                            BinOp::Div => {
                                if b == 0 {
                                    return Err(self.rt_err(
                                        expr.span,
                                        "Division by zero",
                                        "Cannot divide by 0 in Patina Script.",
                                    ));
                                }
                                a.checked_div(b)
                            }
                            BinOp::Rem => {
                                if b == 0 {
                                    return Err(self.rt_err(
                                        expr.span,
                                        "Remainder by zero",
                                        "Cannot compute `% 0` in Patina Script.",
                                    ));
                                }
                                a.checked_rem(b)
                            }
                            _ => None,
                        };
                        checked.map(ScriptValue::Int).ok_or_else(|| {
                            self.rt_err(
                                expr.span,
                                "Arithmetic overflow",
                                "Signed 64-bit integer arithmetic overflowed.",
                            )
                        })
                    }
                    BinOp::Or | BinOp::And => unreachable!(),
                }
            }
            IrExprKind::Query { query_id, args, .. } => {
                let mut map = BTreeMap::new();
                for (k, ex) in args {
                    map.insert(k.clone(), self.eval_expr(ex, locals)?);
                }
                if let Some(qfn) = self.host_queries.get(query_id) {
                    let value = qfn(self.self_id, &map).map_err(|msg| {
                        self.rt_err(expr.span, format!("Query `{query_id}` failed"), msg)
                    })?;
                    // The compiler typed this expression from the query's declared return type;
                    // a host that returns anything else would put an ill-typed value in state.
                    if value.script_type() != expr.ty {
                        return Err(self.rt_err(
                            expr.span,
                            format!("Query `{query_id}` returned the wrong type"),
                            format!(
                                "Expected `{}`, got `{}`. Fix the host's query handler.",
                                expr.ty.display_name(),
                                value.script_type().display_name()
                            ),
                        ));
                    }
                    Ok(value)
                } else if query_id == PLAYER_IN_AREA && expr.ty == ScriptType::Bool {
                    let [
                        Some(ScriptValue::Int(left)),
                        Some(ScriptValue::Int(top)),
                        Some(ScriptValue::Int(right)),
                        Some(ScriptValue::Int(bottom)),
                    ] = ["left", "top", "right", "bottom"].map(|name| map.get(name))
                    else {
                        return Err(self.rt_err(
                            expr.span,
                            "Invalid player area",
                            "Pass left, top, right and bottom as Int tile coordinates.",
                        ));
                    };
                    if left > right || top > bottom {
                        return Err(self.rt_err(expr.span, "Reversed player area",
                            format!("Got ({left}, {top}) to ({right}, {bottom}). Set left <= right and top <= bottom.")));
                    }
                    Ok(ScriptValue::Bool(self.player_cell.is_some_and(|[x, y]| {
                        (*left..=*right).contains(&i64::from(x))
                            && (*top..=*bottom).contains(&i64::from(y))
                    })))
                } else {
                    Ok(match &expr.ty {
                        crate::types::ScriptType::Bool => ScriptValue::Bool(false),
                        crate::types::ScriptType::Int => ScriptValue::Int(0),
                        crate::types::ScriptType::Text => ScriptValue::Text(String::new()),
                        crate::types::ScriptType::Entity => ScriptValue::Entity(0),
                        crate::types::ScriptType::Tile => ScriptValue::Tile([0, 0]),
                        crate::types::ScriptType::Asset(k) => ScriptValue::Asset {
                            kind: k.clone(),
                            path: String::new(),
                        },
                        crate::types::ScriptType::Void => ScriptValue::Void,
                    })
                }
            }
            IrExprKind::PureProc { proc_key, args } => {
                let value = self.call_proc(proc_key, args, expr.span, locals)?;
                if value.script_type() != expr.ty {
                    return Err(self.rt_err(
                        expr.span,
                        format!("Procedure `{proc_key}` returned the wrong type"),
                        format!(
                            "Expected `{}`, got `{}`.",
                            expr.ty.display_name(),
                            value.script_type().display_name()
                        ),
                    ));
                }
                Ok(value)
            }
        }
    }
}

fn stmt_span(s: &IrStmt) -> Span {
    match s {
        IrStmt::Let { span, .. }
        | IrStmt::SetState { span, .. }
        | IrStmt::Action { span, .. }
        | IrStmt::CallProc { span, .. }
        | IrStmt::Return { span, .. }
        | IrStmt::ScheduleTimer { span, .. }
        | IrStmt::Repeat { span, .. }
        | IrStmt::If { span, .. } => *span,
    }
}

// ---------------- `patina.behavior` ECS & Scene Component (`SCRIPTING_DESIGN.md` lines 37–47) ----------------

/// ECS component attached to entities carrying a `.pscript` behavior asset (`"patina.behavior"`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PatinaBehavior {
    /// Project-relative `.pscript` asset path (`"behaviors/guide.pscript"`).
    pub asset: String,
    /// Optional per-instance parameter overrides (`"greeting" -> "Welcome!"`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, Value>,
}

fn def_behavior_asset() -> Value {
    json!("behaviors/guide.pscript")
}

/// Why a parameter override does not fit the behavior it is given to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OverrideError {
    /// The behavior declares no parameter by that stable ID or authored name.
    Unknown,
    /// The value's type is not the parameter's declared type.
    WrongType {
        got: ScriptType,
        expected: ScriptType,
    },
}

impl OverrideError {
    /// What [`ScriptRuntime::spawn_instance`] says, for override `key` on behavior `asset_id`.
    pub fn message(&self, key: &str, asset_id: &str) -> String {
        match self {
            Self::Unknown => format!("Unknown parameter `{key}` on behavior `{asset_id}`."),
            Self::WrongType { got, expected } => format!(
                "Invalid parameter `{key}` on `{asset_id}`: got `{}`, expected `{}`.",
                got.display_name(),
                expected.display_name()
            ),
        }
    }
}

/// Whether override `key` = `value` fits `beh`: a parameter it declares, by stable ID first
/// and then by authored name, of the value's type. The rule [`ScriptRuntime::spawn_instance`] applies,
/// so validation can judge an override without starting an instance.
pub fn check_override(
    beh: &CompiledBehavior,
    key: &str,
    value: &ScriptValue,
) -> Result<(), OverrideError> {
    checked_override_id(beh, key, value).map(|_| ())
}

// A rename can leave one field's stable ID as another field's authored
// name. Resolve the stored ID first so a scene override keeps its target.
fn checked_override_id<'a>(
    beh: &'a CompiledBehavior,
    key: &str,
    value: &ScriptValue,
) -> Result<&'a str, OverrideError> {
    let pf = beh
        .params
        .values()
        .find(|p| p.stable_id == key)
        .or_else(|| beh.params.get(key))
        .ok_or(OverrideError::Unknown)?;
    if value.script_type() == pf.ty {
        Ok(&pf.stable_id)
    } else {
        Err(OverrideError::WrongType {
            got: value.script_type(),
            expected: pf.ty.clone(),
        })
    }
}

fn def_behavior_params() -> Value {
    json!({})
}

/// The `params` field's shape: an object (or null, read as none). What each value must be is
/// judged against the script it is given to ([`crate::scene_play::param_problems`]).
static PATINA_BEHAVIOR_PARAMS: engine_scene::registry::JsonField =
    engine_scene::registry::JsonField {
        id: "patina.behavior.params",
        schema: || {
            json!({"type": "object", "description": "Parameter overrides by name: a bool, whole number or text each, of the type the script declares.",
            "additionalProperties": {"type": ["boolean", "integer", "string"]}})
        },
        validate: |v| match v {
            Value::Object(_) | Value::Null => Ok(()),
            other => Err(format!("expected an object, got {}", json_kind(other))),
        },
    };

static PATINA_BEHAVIOR_FIELDS: &[FieldSpec] = &[
    FieldSpec {
        name: "asset",
        label: "Behavior script",
        tooltip: "Project-relative `.pscript` asset controlling this object's events and dialogue.",
        category: "Behavior",
        default_value: def_behavior_asset,
        step: None,
        hidden: false,
        kind: FieldKind::Asset { kind: "pscript" },
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "params",
        label: "Parameters",
        tooltip: "Overrides for the script's `param` values, by name. Each must be a parameter the script declares, of its type.",
        category: "Behavior",
        default_value: def_behavior_params,
        step: None,
        hidden: false,
        kind: FieldKind::ValidatedJson(&PATINA_BEHAVIOR_PARAMS),
        ..FieldSpec::BASE
    },
];

/// Returns the `ComponentDescriptor` for `"patina.behavior"` to register in `engine_scene::ComponentRegistry`.
/// A JSON value's kind, for error messages.
fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a bool",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// What every authoring host adds to its registries, Studio and the MCP host alike, so a map
/// validates the same in both (ADR-0014 Phase 2): the starter components and prefabs, and
/// script behaviours. A project's own prefabs are loaded on top, from the project. Whether
/// Studio offers the starter prefabs for placing is the project's choice
/// ([`engine_scene::starter::is_starter_prefab`]); they resolve either way.
pub fn register_authoring(
    registry: &mut engine_scene::ComponentRegistry,
    prefabs: &mut engine_scene::PrefabRegistry,
) {
    engine_scene::starter::register_starter_pack(registry, prefabs);
    registry.register(patina_behavior_descriptor());
}

pub fn patina_behavior_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "patina.behavior",
        display_name: "Patina Script Behavior",
        category: "Behavior",
        fields: PATINA_BEHAVIOR_FIELDS,
        default_json: || json!({ "asset": "behaviors/guide.pscript" }),
        serialize_entity: |world: &World, entity: Entity| {
            let c = world.get::<&PatinaBehavior>(entity).ok()?;
            serde_json::to_value(&*c).ok()
        },
        apply_to_entity: |world: &mut World, entity: Entity, val: &Value| {
            // A missing field keeps its default; a present one of the wrong kind is an error
            // naming the field, never a silent fallback.
            let asset = match val.get("asset") {
                None => "behaviors/guide.pscript".to_owned(),
                Some(Value::String(asset)) => asset.clone(),
                Some(other) => {
                    return Err(format!(
                        "patina.behavior.asset: expected a string, got {}",
                        json_kind(other)
                    ));
                }
            };
            let params = match val.get("params") {
                None | Some(Value::Null) => BTreeMap::new(),
                Some(Value::Object(m)) => m.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
                Some(other) => {
                    return Err(format!(
                        "patina.behavior.params: expected an object, got {}",
                        json_kind(other)
                    ));
                }
            };
            world
                .insert_one(entity, PatinaBehavior { asset, params })
                .map_err(|e| format!("patina.behavior: {e}"))
        },
        spaces: engine_scene::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BehaviorRegistry, compile_pscript};

    fn guide_runtime() -> ScriptRuntime {
        let out = compile_pscript(
            "behaviors/guide.pscript",
            include_str!("../../../testdata/patina-script/guide.pscript"),
            &BehaviorRegistry::with_patina_defaults(),
        );
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(out.artifact.expect("guide compiles"));
        rt.register_session("alice", 3);
        rt.spawn_instance(1, "behaviors/guide.pscript", BTreeMap::new())
            .unwrap();
        rt
    }

    fn tap(rt: &mut ScriptRuntime) -> TickOutcome {
        rt.step_tick(
            1,
            &[InteractionIntent {
                session: "alice".to_owned(),
                sequence: 1,
                target: 1,
            }],
            None,
        )
    }

    #[test]
    fn execution_limits_are_fixed_width_and_round_trip() {
        // Pointer-width hard rule 3: the same bytes on wasm32 and 64-bit native.
        let limits = ExecutionLimits {
            max_effects_per_invocation: u32::MAX,
            max_timers_per_instance: u32::MAX,
            ..ExecutionLimits::default()
        };
        let json = serde_json::to_string(&limits).unwrap();
        assert_eq!(
            json,
            r#"{"max_instructions":10000,"max_call_depth":32,"max_effects_per_invocation":4294967295,"max_timers_per_instance":4294967295}"#
        );
        assert_eq!(
            serde_json::from_str::<ExecutionLimits>(&json).unwrap(),
            limits
        );
        // A value past u32 is refused rather than truncated.
        let too_big = json.replace("4294967295", "4294967296");
        assert!(serde_json::from_str::<ExecutionLimits>(&too_big).is_err());
    }

    // A checkpoint cannot carry counters this high (restore caps them), so set them directly:
    // the runtime must still refuse rather than overflow or reuse an ID.
    #[test]
    fn an_exhausted_delivery_counter_rolls_the_commit_back() {
        let mut rt = guide_runtime();
        let before = rt.checkpoint();
        rt.next_delivery_id = u64::MAX;
        let out = tap(&mut rt);
        assert!(out.dialogue.is_empty(), "{:?}", out.dialogue);
        assert_eq!(out.diagnostics[0].title, "Delivery counter exhausted");
        assert_eq!(rt.next_delivery_id, u64::MAX);
        assert_eq!(
            rt.instances()[&1].state,
            before.instances[&1].state,
            "the guide's state write is rolled back"
        );
    }

    #[test]
    fn an_exhausted_timer_counter_refuses_the_trigger() {
        let mut rt = guide_runtime();
        rt.next_timer_order = u64::MAX;
        let err = rt
            .schedule_trigger(
                5,
                1,
                "patina.interact",
                BTreeMap::from([("player".to_owned(), ScriptValue::Entity(3))]),
            )
            .unwrap_err();
        assert!(err.contains("exhausted"), "{err}");
        assert!(rt.checkpoint().timers.is_empty(), "nothing was queued");
    }
}
