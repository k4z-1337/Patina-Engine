//! A checkpoint is a save: restoring a corrupt or hand-edited one must fail with an error,
//! never leave the runtime with missing fields or a counter that overflows on the next tick.
#![forbid(unsafe_code)]

use engine_script::{
    BehaviorRegistry, CompiledBehavior, InteractionIntent, MAX_CHECKPOINT_COUNTER,
    RuntimeCheckpoint, ScriptRuntime, ScriptValue, compile_pscript,
};
use std::collections::BTreeMap;

fn compiled(path: &str, src: &str) -> CompiledBehavior {
    let out = compile_pscript(path, src, &BehaviorRegistry::with_patina_defaults());
    assert!(out.is_ok(), "{:?}", out.diagnostics);
    out.artifact.expect("artifact")
}

fn runtime(artifact: &CompiledBehavior) -> ScriptRuntime {
    let mut rt = ScriptRuntime::new();
    rt.register_behavior(artifact.clone());
    rt.register_session("alice", 3);
    rt
}

#[test]
fn restore_refuses_a_checkpoint_missing_declared_state_or_params() {
    let lamp = compiled(
        "behaviors/lamp.pscript",
        "object Lamp\n  param brightness: Int = 3\n  state lit: Bool = false\n\n  on interact(player)\n    set lit = true\n  end\nend\n",
    );
    let mut rt = runtime(&lamp);
    rt.spawn_instance(5, "behaviors/lamp.pscript", BTreeMap::new())
        .unwrap();
    let saved = rt.checkpoint();

    let mut no_state = saved.clone();
    no_state.instances.get_mut(&5).unwrap().state.clear();
    let mut fresh = runtime(&lamp);
    let err = fresh.restore(no_state.clone()).unwrap_err();
    assert!(
        err.contains("missing") && err.contains("migrate_checkpoint"),
        "{err}"
    );
    assert!(
        fresh.instances().is_empty(),
        "a refused restore changes nothing"
    );

    let mut no_params = saved.clone();
    no_params.instances.get_mut(&5).unwrap().params.clear();
    assert!(runtime(&lamp).restore(no_params.clone()).is_err());

    // Migration is the documented way to fill defaults, and still accepts both.
    for cp in [no_state, no_params] {
        let mut migrated = runtime(&lamp);
        migrated.migrate_checkpoint(cp).unwrap();
        let inst = &migrated.instances()[&5];
        assert_eq!(inst.state.len(), 1);
        assert_eq!(inst.params.len(), 1);
    }
    // A complete checkpoint restores as before.
    runtime(&lamp).restore(saved).unwrap();
}

fn guide() -> (CompiledBehavior, RuntimeCheckpoint) {
    let guide = compiled(
        "behaviors/guide.pscript",
        include_str!("../../../testdata/patina-script/guide.pscript"),
    );
    let mut rt = runtime(&guide);
    rt.spawn_instance(1, "behaviors/guide.pscript", BTreeMap::new())
        .unwrap();
    let cp = rt.checkpoint();
    (guide, cp)
}

fn tap(rt: &mut ScriptRuntime, tick: u64) -> engine_script::TickOutcome {
    rt.step_tick(
        tick,
        &[InteractionIntent {
            session: "alice".to_owned(),
            sequence: tick + 1,
            target: 1,
        }],
        None,
    )
}

#[test]
fn restore_refuses_counters_a_runtime_never_issues() {
    let (guide, saved) = guide();
    for (delivery, order) in [
        (0, 1),
        (1, 0),
        (u64::MAX, 1),
        (1, u64::MAX),
        (MAX_CHECKPOINT_COUNTER + 1, 1),
    ] {
        let mut cp = saved.clone();
        cp.next_delivery_id = delivery;
        cp.next_timer_order = order;
        let err = runtime(&guide).restore(cp).unwrap_err();
        assert!(err.starts_with("Corrupted checkpoint"), "{err}");
    }
    // A pending timer at or past the next order was never issued by this runtime.
    let mut rt = runtime(&guide);
    rt.spawn_instance(1, "behaviors/guide.pscript", BTreeMap::new())
        .unwrap();
    rt.schedule_trigger(
        9,
        1,
        "patina.interact",
        BTreeMap::from([("player".to_owned(), ScriptValue::Entity(3))]),
    )
    .unwrap();
    let mut cp = rt.checkpoint();
    cp.next_timer_order = cp.timers[0].order;
    assert!(runtime(&guide).restore(cp).is_err());

    // The highest accepted counters still run: the guide speaks and nothing overflows.
    let mut cp = saved;
    cp.next_delivery_id = MAX_CHECKPOINT_COUNTER;
    cp.next_timer_order = MAX_CHECKPOINT_COUNTER;
    let mut rt = runtime(&guide);
    rt.restore(cp).unwrap();
    let out = tap(&mut rt, 1);
    assert_eq!(out.dialogue[0].delivery_id, MAX_CHECKPOINT_COUNTER);
}

#[test]
fn corrupt_write_version_is_refused_before_restore_or_migration() {
    let (guide, saved) = guide();
    for version in [u64::MAX, 0, MAX_CHECKPOINT_COUNTER + 1] {
        let mut corrupt = saved.clone();
        corrupt.instances.get_mut(&1).unwrap().write_version = version;
        for restore in [ScriptRuntime::restore, ScriptRuntime::migrate_checkpoint] {
            let mut rt = runtime(&guide);
            let before = rt.checkpoint();
            let err = restore(&mut rt, corrupt.clone()).unwrap_err();
            assert!(err.contains("instance #1 write_version"), "{err}");
            assert!(err.contains(&version.to_string()), "{err}");
            assert_eq!(rt.checkpoint(), before);
        }
    }
}

#[test]
fn last_write_is_restorable_and_further_writes_fail_before_mutation() {
    let (guide, mut saved) = guide();
    saved.instances.get_mut(&1).unwrap().write_version = MAX_CHECKPOINT_COUNTER - 1;
    let mut rt = runtime(&guide);
    rt.restore(saved).unwrap();
    assert_eq!(tap(&mut rt, 1).dialogue.len(), 1);
    let last = rt.checkpoint();
    assert_eq!(last.instances[&1].write_version, MAX_CHECKPOINT_COUNTER);
    for pool in [None, Some(engine_core::jobs::JobPool::with_workers(2, 16))] {
        let mut rt = runtime(&guide);
        rt.restore(last.clone()).unwrap();
        let err = rt.hot_reload_behavior(guide.clone()).unwrap_err();
        assert!(err.contains("write_version"), "{err}");
        assert_eq!(rt.checkpoint(), last);
        let out = rt.step_tick(
            2,
            &[InteractionIntent {
                session: "alice".to_owned(),
                sequence: 3,
                target: 1,
            }],
            pool.as_ref(),
        );
        assert_eq!(out.diagnostics[0].code, "PS0201");
        assert!(out.diagnostics[0].message.contains("write_version"));
        assert!(out.dialogue.is_empty());
        assert_eq!(rt.instances(), &last.instances);
    }
}
