//! Transient control of the one canonical, saved map owned by this Session.
//! Only the owner changes leases. Each reader can record receipts for its own
//! connection, even while the owner is busy. Connection IDs never come from RPC.
use super::{Session, ToolResult, arguments, decimal, failure};
use engine_scene::{UndoStack, actor::STUDIO, tier::Tier};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    sync::{Arc, Mutex, PoisonError},
    time::{Duration, Instant},
};

const TTL: Duration = Duration::from_secs(30);

#[derive(Clone, Default)]
struct Clock {
    #[cfg(test)]
    fixed: Arc<Mutex<Option<Instant>>>,
}

impl Clock {
    fn now(&self) -> Instant {
        #[cfg(test)]
        if let Some(now) = *self.fixed.lock().unwrap() {
            return now;
        }
        Instant::now()
    }
}

// One bounded receipt slot per connection. Fold a contiguous chain of timely
// stamps into the deadline *before* queueing a wake. An earlier queued frame,
// the end of a long tool call and Studio between lends all see the same time.
// A gap of one TTL is final, even if the owner hasn't audited expiry yet.
#[derive(Default)]
pub(crate) struct Heartbeats(Mutex<Option<Deadline>>);

struct Deadline {
    clock: Clock,
    until: Instant,
}

impl Heartbeats {
    fn start(&self, clock: Clock) {
        let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *slot = Some(Deadline {
            until: clock.now() + TTL,
            clock,
        });
    }

    pub(crate) fn receive(&self) {
        let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(d) = slot.as_mut() {
            let received = d.clock.now();
            if received < d.until {
                d.until = d.until.max(received + TTL);
            }
        }
    }

    pub(crate) fn remaining(&self) -> Duration {
        let slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        slot.as_ref().map_or(Duration::ZERO, |d| {
            d.until.saturating_duration_since(d.clock.now())
        })
    }
}

#[derive(Default)]
pub(super) struct LeaseState {
    // None is the person between lends. Standalone commands are refused separately.
    caller: Option<u64>,
    receipts: Option<Arc<Heartbeats>>,
    clock: Clock,
    held: Option<Held>,
    studio_revision: u64,
}

struct Held {
    owner: Option<u64>,
    actor: String,
    generation: u64,
    receipts: Arc<Heartbeats>,
    live: Arc<()>,
}

impl Held {
    fn remaining_ms(&self) -> u32 {
        let left = self.receipts.remaining();
        // The lifetime is at most 30 seconds. Show a fraction of a millisecond as one.
        u32::try_from(left.as_millis())
            .expect("bounded lease TTL")
            .max(1)
    }
}

// A Studio process can stop and restart sharing many times. Allocate from the
// same sequence across those hosts and upgrade reopens. A fresh OS nonce on
// process start keeps an old observed ID from predictably naming a new lease.
// The external ID stays a canonical decimal u64, never an authentication token.
fn next_generation() -> Result<u64, Value> {
    static LAST: Mutex<Option<u64>> = Mutex::new(None);
    allocate_generation(&mut LAST.lock().unwrap_or_else(PoisonError::into_inner))
}

fn allocate_generation(last: &mut Option<u64>) -> Result<u64, Value> {
    let next = if let Some(previous) = *last {
        previous.checked_add(1).ok_or_else(|| {
            failure(
                "lease_id_exhausted",
                "No lease IDs remain",
                "lease_id",
                "Restart the hosting application.",
            )
        })?
    } else {
        let mut bytes = [0; 8];
        getrandom::getrandom(&mut bytes).map_err(|e| {
            failure(
                "lease_unavailable",
                format!("Could not draw a lease ID: {e}"),
                "lease_id",
                "Check the operating system random source and retry.",
            )
        })?;
        u64::from_le_bytes(bytes)
    };
    *last = Some(next);
    Ok(next)
}

impl LeaseState {
    fn acquire(&mut self, actor: &str) -> Result<(), Value> {
        let generation = next_generation()?;
        let receipts = self.receipts.clone().unwrap_or_default();
        receipts.start(self.clock.clone());
        self.held = Some(Held {
            owner: self.caller,
            actor: actor.to_owned(),
            generation,
            receipts,
            live: Arc::default(),
        });
        Ok(())
    }

    fn expire(&mut self) -> Option<Held> {
        self.held.take_if(|h| h.receipts.remaining().is_zero())
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Operation {
    Acquire,
    Release,
    Break,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Command {
    op: Operation,
    lease_id: Option<String>,
    dry_run: bool,
}

impl Session {
    #[cfg(test)]
    pub(crate) fn set_lease_time(&self, now: Instant) {
        *self.lease.clock.fixed.lock().unwrap() = Some(now);
    }

    pub(crate) fn set_connection(&mut self, caller: Option<(u64, &Arc<Heartbeats>)>) {
        // Check before changing the caller in both directions. On entry we
        // must retire an idle lease first. On return the caller guard still
        // identifies the synchronous work that kept Studio's pump busy.
        self.expire_lease();
        self.lease.caller = caller.map(|(id, _)| id);
        self.lease.receipts = caller.map(|(_, receipts)| Arc::clone(receipts));
    }

    fn audit_lease(&mut self, reason: &str, actor: &str, tier: Tier, ended: Option<&Held>) {
        let Some(h) = ended.or(self.lease.held.as_ref()) else {
            return;
        };
        let revision = if matches!(self.disk, super::Disk::Lent { lent: false, .. }) {
            self.lease.studio_revision
        } else {
            self.history.revision()
        };
        let mut event = json!({"actor":actor,"tool":"session_lease","label":reason,
            "tier":tier.as_str(),"revision":revision.to_string(),"holder":h.actor,
            "lease_id":h.generation.to_string(),"path":self.scene_path()});
        event["command"] = json!(format!("session.lease.{reason}"));
        if self.audit.len() == super::AUDIT_LIMIT {
            self.audit.pop_front();
        }
        self.audit.push_back(event);
    }

    fn end_lease(&mut self, reason: &str) {
        if let Some(h) = &self.lease.held {
            let actor = h.actor.clone();
            self.audit_lease(reason, &actor, Tier::Write, None);
            self.lease.held = None;
        }
    }

    pub(crate) fn expire_lease(&mut self) {
        // Answering an agent on Studio's own thread proves the lender is
        // alive, even if one operation takes longer than the entire TTL.
        // Only the person's lease gets this proof. A bridge still has to
        // send its own timely heartbeats.
        if self.lease.caller.is_some()
            && self.is_lent()
            && let Some(h) = &self.lease.held
            && h.owner.is_none()
        {
            h.receipts.start(self.lease.clock.clone());
            return;
        }
        if let Some(expired) = self.lease.expire() {
            self.audit_lease("expired", &expired.actor, Tier::Write, Some(&expired));
        }
    }

    pub(crate) fn lease_disconnect(&mut self, id: u64) {
        if self
            .lease
            .held
            .as_ref()
            .is_some_and(|h| h.owner == Some(id))
        {
            self.end_lease("disconnect");
        }
    }

    pub(crate) fn renew_studio_lease(&mut self) {
        if let Some(h) = &self.lease.held
            && h.owner.is_none()
        {
            h.receipts.receive();
        }
        self.expire_lease();
    }

    pub(crate) fn lease_info(&mut self) -> Value {
        self.expire_lease();
        let Some(h) = &self.lease.held else {
            return Value::Null;
        };
        let ms = h.remaining_ms();
        json!({"path":self.scene_path(),"holder":h.actor,"lease_id":h.generation.to_string(),
            "mine":h.owner == self.lease.caller, "expires_in_ms":ms})
    }

    pub(crate) fn check_lease(&mut self, replacing: bool) -> Result<(), Value> {
        self.expire_lease();
        let Some(h) = &self.lease.held else {
            return Ok(());
        };
        if !replacing && h.owner == self.lease.caller {
            return Ok(());
        }
        let mut e = failure(
            "lease_held",
            format!("Map leased by {}", h.actor),
            &self.scene_path(),
            "Read session_info, wait for release or expiry, then recheck the revision. Release or explicitly break the lease before replacing the map.",
        );
        e["expected"] = json!(if replacing {
            "free"
        } else {
            "free or owned by caller"
        });
        e["actual"] = json!(h.actor);
        e["holder"] = json!(h.actor);
        e["lease_id"] = json!(h.generation.to_string());
        e["expires_in_ms"] = json!(h.remaining_ms());
        Err(e)
    }

    pub(crate) fn lease_command(&mut self, args: Value) -> ToolResult {
        if args.get("lease_id").is_some_and(Value::is_null) {
            return Err(failure(
                "invalid_id",
                "Expected a decimal lease ID",
                "lease_id",
                "Omit the ID for acquire or pass the string from session_info.lease.",
            ));
        }
        let Command {
            op,
            lease_id,
            dry_run,
        } = arguments(args)?;
        let caller = self.lease.caller;
        if caller.is_none() && !self.is_lent() {
            return Err(failure(
                "lease_unavailable",
                "Only a shared map can be leased",
                "session",
                "Start sharing in Studio or attach to a patina-mcp --host session.",
            ));
        }
        if !dry_run && caller.is_some() {
            self.require_writer()?;
        }
        let actor = if caller.is_some() {
            self.actor.clone()
        } else {
            STUDIO.to_owned()
        };
        self.expire_lease();
        let mut tier = Tier::Write;
        match op {
            Operation::Acquire => {
                if lease_id.is_some() {
                    return Err(failure(
                        "invalid_id",
                        "Acquire does not take an ID",
                        "lease_id",
                        "Omit lease_id.",
                    ));
                }
                self.check_lease(false)?;
                if !self.opened_unchanged() {
                    return Err(failure(
                        "lease_unavailable",
                        "The shared path no longer identifies the open map",
                        &self.scene_path(),
                        "Save and reopen the original map before sharing.",
                    ));
                }
                if self.lease.held.is_none() && !dry_run {
                    self.lease.acquire(&actor)?;
                    self.audit_lease("acquire", &actor, tier, None);
                }
            }
            Operation::Release | Operation::Break => {
                let id = decimal(lease_id.as_deref().unwrap_or_default(), "lease_id")?;
                if self.lease.held.as_ref().is_none_or(|h| h.generation != id) {
                    return Err(failure(
                        "lease_changed",
                        "The observed lease is no longer current",
                        "lease_id",
                        "Read session_info and review the current holder.",
                    ));
                }
                let reason = if matches!(op, Operation::Break) {
                    tier = engine_scene::tier::of_change("session.lease.break");
                    "break"
                } else {
                    self.check_lease(false)?;
                    "release"
                };
                if !dry_run {
                    self.audit_lease(reason, &actor, tier, None);
                    self.lease.held = None;
                }
            }
        }
        Ok(json!({"lease":self.lease_info(),"tier":tier,"dry_run":dry_run}))
    }

    pub(crate) fn sync_lease(&mut self, history: &mut UndoStack) {
        self.lease.studio_revision = history.revision();
        self.expire_lease();
        let guard = self
            .lease
            .held
            .as_ref()
            .filter(|h| h.owner.is_some())
            .map(|h| {
                let reason = format!(
                    "{} is leased by {}. Wait for release or break the lease in Studio's Undo history drawer.",
                    self.scene_path(),
                    h.actor
                );
                let live = Arc::downgrade(&h.live);
                let receipts = Arc::clone(&h.receipts);
                engine_scene::commands::LeaseGuard::new(
                    move || live.upgrade().is_some() && !receipts.remaining().is_zero(),
                    reason,
                )
            });
        history.set_lease_guard(guard);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lease_id_exhaustion_never_wraps_or_reuses_the_last_id() {
        let mut last = Some(u64::MAX - 1);
        assert_eq!(allocate_generation(&mut last).unwrap(), u64::MAX);
        for _ in 0..2 {
            let error = allocate_generation(&mut last).unwrap_err();
            assert_eq!(error["code"], "lease_id_exhausted");
            assert_eq!(error["path"], "lease_id");
            assert!(error["hint"].as_str().unwrap().contains("Restart"));
            assert_eq!(last, Some(u64::MAX));
        }
    }

    #[test]
    fn timely_heartbeat_counts_after_a_slow_request() {
        let start = Instant::now();
        let mut state = LeaseState::default();
        let clock = state.clock.clone();
        let tick = |at| *clock.fixed.lock().unwrap() = Some(start + Duration::from_secs(at));
        tick(0);
        state.acquire("studio").unwrap();
        let beats = Arc::clone(&state.held.as_ref().unwrap().receipts);
        tick(20);
        beats.receive();
        tick(40);
        assert!(state.expire().is_none());
        tick(50);
        beats.receive();
        assert!(state.expire().is_some());
    }

    #[test]
    fn expired_heartbeats_cannot_revive_a_lease_or_renew_another_owner() {
        let start = Instant::now();
        let mut state = LeaseState::default();
        let clock = state.clock.clone();
        let tick = |at| *clock.fixed.lock().unwrap() = Some(start + Duration::from_secs(at));
        tick(0);
        state.acquire("stdio:reused").unwrap();
        let old = Arc::clone(&state.held.as_ref().unwrap().receipts);
        tick(29);
        assert!(state.expire().is_none());
        tick(31);
        old.receive();
        let first = state.expire().unwrap().generation;
        state.acquire("stdio:reused").unwrap();
        tick(50);
        old.receive();
        tick(61);
        assert!(state.expire().unwrap().generation > first);
    }
}
