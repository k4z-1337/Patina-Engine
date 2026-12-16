//! Scripting audit regressions for job-pool determinism and checkpoint integrity.

fn bell_with_pending_toll() -> engine_script::ScriptRuntime {
    use engine_script::{BehaviorRegistry, InteractionIntent, ScriptRuntime, compile_pscript};

    // Both the named arguments and sorted map keys put accent before times.
    // The handler binds in signal declaration order, even with two Int arguments.
    let src = "object Bell
  state rings: Int = 0
  state volume: Int = 0
  signal toll(times: Int, accent: Int)

  on interact(player)
    after 3 ticks emit toll(accent: 9, times: 2)
  end

  on toll(n: Int, strength: Int)
    set rings = n
    set volume = strength
  end
end
";
    let asset = "behaviors/bell.pscript";
    let compiled = compile_pscript(asset, src, &BehaviorRegistry::with_patina_defaults());
    assert!(compiled.is_ok(), "{:?}", compiled.diagnostics);
    let mut rt = ScriptRuntime::new();
    rt.register_behavior(compiled.artifact.expect("compiled Bell"));
    rt.spawn_instance(7, asset, Default::default())
        .expect("spawn Bell");
    rt.register_session("alice", 3);
    let tap = InteractionIntent {
        session: "alice".to_owned(),
        sequence: 1,
        target: 7,
    };
    let out = rt.step_tick(1, &[tap], None);
    assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
    rt
}

#[test]
fn timer_handler_alias_restores_pending_checkpoint() {
    use engine_script::ScriptValue;

    let mut rt = bell_with_pending_toll();
    let pending = rt.checkpoint();
    assert_eq!(pending.timers.len(), 1);
    assert_eq!(pending.timers[0].args["times"], ScriptValue::Int(2));
    assert_eq!(pending.timers[0].args["accent"], ScriptValue::Int(9));
    rt.despawn_instance(7);
    rt.restore(pending).expect("restore pending toll");
    let pool = engine_core::jobs::JobPool::with_workers(2, 16);
    let out = rt.step_tick(4, &[], Some(&pool));
    assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
    assert_eq!(rt.instance_state(7, "rings"), Some(&ScriptValue::Int(2)));
    assert_eq!(rt.instance_state(7, "volume"), Some(&ScriptValue::Int(9)));
}

#[test]
fn timer_handler_alias_fires_with_signal_values() {
    use engine_script::ScriptValue;

    let mut rt = bell_with_pending_toll();
    let out = rt.step_tick(4, &[], None);
    assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
    assert_eq!(rt.instance_state(7, "rings"), Some(&ScriptValue::Int(2)));
    assert_eq!(rt.instance_state(7, "volume"), Some(&ScriptValue::Int(9)));
    rt.restore(rt.checkpoint()).expect("restore after toll");
}

#[test]
fn timer_cap_rollback_matches_between_serial_and_job_pool() {
    use std::collections::BTreeMap;

    use engine_core::jobs::JobPool;
    use engine_script::{
        BehaviorRegistry, ExecutionLimits, InteractionIntent, ScriptRuntime, ScriptValue,
        compile_pscript,
    };

    let src = "object Bell\n  state rings: Int = 0\n  signal toll(times: Int)\n\n  on interact(player)\n    set rings = rings + 1\n    say \"Bong.\" to player\n    after 100 ticks emit toll(times: 1)\n  end\n\n  on toll(times: Int)\n    set rings = rings + 0\n  end\nend\n";
    let registry = BehaviorRegistry::with_patina_defaults();
    let compiled = compile_pscript("behaviors/bell.pscript", src, &registry);
    assert!(compiled.is_ok(), "{:?}", compiled.diagnostics);
    let artifact = compiled.artifact.expect("compiled Bell");
    let tap = |session: &str, sequence: u64| InteractionIntent {
        session: session.to_owned(),
        sequence,
        target: 7,
    };
    let run = |pool: Option<&JobPool>| {
        let mut rt = ScriptRuntime::new().with_limits(ExecutionLimits {
            max_timers_per_instance: 1,
            ..ExecutionLimits::default()
        });
        rt.register_behavior(artifact.clone());
        rt.register_session("alice", 3);
        rt.register_session("bea", 4);
        rt.spawn_instance(7, "behaviors/bell.pscript", BTreeMap::new())
            .expect("spawn Bell");
        let first = rt.step_tick(1, &[tap("alice", 1)], pool);
        assert!(first.diagnostics.is_empty(), "{:?}", first.diagnostics);
        // The tick-1 toll is still pending, so both taps exceed the 1-timer cap and roll back.
        let out = rt.step_tick(50, &[tap("alice", 2), tap("bea", 1)], pool);
        let codes: Vec<String> = out.diagnostics.iter().map(|d| d.code.clone()).collect();
        (
            rt.instance_state(7, "rings").cloned(),
            codes,
            out.dialogue.len(),
        )
    };
    let serial = run(None);
    assert_eq!(
        serial,
        (
            Some(ScriptValue::Int(1)),
            vec!["PS0201".to_owned(), "PS0201".to_owned()],
            0
        )
    );
    for pool in [
        JobPool::single_worker_reference(),
        JobPool::with_workers(2, 16),
    ] {
        assert_eq!(run(Some(&pool)), serial, "workers={}", pool.worker_count());
    }
}

#[test]
fn shared_world_query_handlers_run_on_the_serial_lane() {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    use engine_core::jobs::JobPool;
    use engine_script::{
        AccessFootprint, BehaviorRegistry, InteractionIntent, QueryDescriptor, ScriptRuntime,
        ScriptType, ScriptValue, compile_pscript,
    };

    let mut registry = BehaviorRegistry::with_patina_defaults();
    registry.register_query(QueryDescriptor {
        id: "game.ticket".to_owned(),
        params: Vec::new(),
        return_type: ScriptType::Int,
        label: "Next ticket".to_owned(),
        help: "Hands out the next shared ticket number.".to_owned(),
        provider: "test.world 0.1".to_owned(),
        access: AccessFootprint::SharedWorld,
        registered_by: "runtime_state_audit".to_owned(),
    });
    let src = "object Counter\n  state seen: Int = 0\n\n  on interact(player)\n    set seen = game.ticket()\n  end\nend\n";
    let compiled = compile_pscript("behaviors/counter.pscript", src, &registry);
    assert!(compiled.is_ok(), "{:?}", compiled.diagnostics);
    let artifact = compiled.artifact.expect("compiled Counter");
    assert!(artifact.handlers["patina.interact"].uses_shared_world);

    let main = std::thread::current().id();
    let callers = Arc::new(Mutex::new(Vec::new()));
    let rec = Arc::clone(&callers);
    let mut rt = ScriptRuntime::new();
    rt.register_behavior(artifact);
    rt.register_query_handler(
        "game.ticket",
        Arc::new(
            move |_id: u64, _args: &BTreeMap<String, ScriptValue>| -> Result<ScriptValue, String> {
                let mut seen = rec.lock().expect("callers");
                seen.push(std::thread::current().id());
                Ok(ScriptValue::Int(
                    i64::try_from(seen.len()).expect("small count"),
                ))
            },
        ),
    );
    rt.register_session("alice", 3);
    rt.register_session("bea", 4);
    rt.spawn_instance(7, "behaviors/counter.pscript", BTreeMap::new())
        .expect("spawn 7");
    rt.spawn_instance(8, "behaviors/counter.pscript", BTreeMap::new())
        .expect("spawn 8");
    let pool = JobPool::with_workers(2, 16);
    let intents = [
        InteractionIntent {
            session: "alice".to_owned(),
            sequence: 1,
            target: 7,
        },
        InteractionIntent {
            session: "bea".to_owned(),
            sequence: 1,
            target: 8,
        },
    ];
    let out = rt.step_tick(1, &intents, Some(&pool));
    assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
    let callers = callers.lock().expect("callers").clone();
    assert_eq!(callers.len(), 2, "one query call per work item");
    assert!(
        callers.iter().all(|&id| id == main),
        "SharedWorld query ran off the serial lane: {callers:?}"
    );
}

#[test]
fn handler_calling_a_shared_world_proc_uses_the_shared_world() {
    use engine_script::{AccessFootprint, ActionDescriptor, BehaviorRegistry, compile_pscript};

    let mut registry = BehaviorRegistry::with_patina_defaults();
    registry.register_action(ActionDescriptor {
        id: "world.ring_bell".to_owned(),
        label: "Ring the town bell".to_owned(),
        help: "Rings the shared town bell.".to_owned(),
        params: Vec::new(),
        example_pscript: "do world.ring_bell()".to_owned(),
        provider: "test.world 0.1".to_owned(),
        access: AccessFootprint::SharedWorld,
        registered_by: "runtime_state_audit".to_owned(),
    });
    let direct = "object Direct\n  on interact(player)\n    do world.ring_bell()\n  end\nend\n";
    let via_proc = "object ViaProc\n  proc ring(who: Entity)\n    do world.ring_bell()\n  end\n\n  on interact(player)\n    call ring(who: player)\n  end\nend\n";
    for (asset, src) in [
        ("behaviors/direct.pscript", direct),
        ("behaviors/via_proc.pscript", via_proc),
    ] {
        let compiled = compile_pscript(asset, src, &registry);
        assert!(compiled.is_ok(), "{asset}: {:?}", compiled.diagnostics);
        let artifact = compiled.artifact.expect("artifact");
        assert!(
            artifact.handlers["patina.interact"].uses_shared_world,
            "{asset}: handler reaches a SharedWorld action"
        );
    }
}

fn bell_registry() -> engine_script::BehaviorRegistry {
    use engine_script::{AccessFootprint, ActionDescriptor, BehaviorRegistry};
    let mut registry = BehaviorRegistry::with_patina_defaults();
    registry.register_action(ActionDescriptor {
        id: "world.ring_bell".to_owned(),
        label: "Ring the town bell".to_owned(),
        help: "Rings the shared town bell.".to_owned(),
        params: Vec::new(),
        example_pscript: "do world.ring_bell()".to_owned(),
        provider: "test.world 0.1".to_owned(),
        access: AccessFootprint::SharedWorld,
        registered_by: "runtime_state_audit".to_owned(),
    });
    registry
}

#[test]
fn an_override_that_rings_the_bell_flags_the_inherited_handler() {
    use std::collections::BTreeMap;
    // The parent's handler calls `greet`, which only talks; the child's override rings the
    // shared bell. Bare calls dispatch through the child's overrides, so the child's copy of
    // the inherited handler touches the shared world and the parent's does not.
    let base = "object Base\n  proc greet(who: Entity)\n    say \"Hi.\" to who\n  end\n\n  on interact(player)\n    call greet(who: player)\n  end\nend\n";
    let child = "object Child extends Base\n  override proc greet(who: Entity)\n    do world.ring_bell()\n  end\nend\n";
    let sources = BTreeMap::from([
        ("behaviors/base.pscript".to_owned(), base.to_owned()),
        ("behaviors/child.pscript".to_owned(), child.to_owned()),
    ]);
    let package = engine_script::compile_package(&sources, &bell_registry());
    assert!(package.diagnostics.is_empty(), "{:?}", package.diagnostics);
    let base = &package.artifacts["behaviors/base.pscript"];
    let child = &package.artifacts["behaviors/child.pscript"];
    assert!(!base.handlers["patina.interact"].uses_shared_world);
    assert!(child.handlers["patina.interact"].uses_shared_world);
    assert!(child.procs["Child::greet"].uses_shared_world);
    assert!(!child.procs["Base::greet"].uses_shared_world);
}

#[test]
fn recursive_procedures_still_get_a_shared_world_answer() {
    // `a` and `b` call each other; only `b` rings the bell. The walk must end and find it.
    let src = "object Loop\n  proc a(n: Int)\n    if n > 0\n      call b(n: n - 1)\n    end\n  end\n\n  proc b(n: Int)\n    do world.ring_bell()\n    call a(n: n)\n  end\n\n  on interact(player)\n    call a(n: 2)\n  end\nend\n";
    let compiled = engine_script::compile_pscript("behaviors/loop.pscript", src, &bell_registry());
    assert!(compiled.is_ok(), "{:?}", compiled.diagnostics);
    let artifact = compiled.artifact.expect("artifact");
    assert!(artifact.handlers["patina.interact"].uses_shared_world);
    assert!(artifact.procs["Loop::a"].uses_shared_world);
}

#[test]
fn host_query_returning_the_wrong_type_is_rejected() {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use engine_script::{
        AccessFootprint, BehaviorRegistry, InteractionIntent, QueryDescriptor, ScriptRuntime,
        ScriptType, ScriptValue, compile_pscript,
    };

    let mut registry = BehaviorRegistry::with_patina_defaults();
    registry.register_query(QueryDescriptor {
        id: "game.is_lit".to_owned(),
        params: Vec::new(),
        return_type: ScriptType::Bool,
        label: "Is lit".to_owned(),
        help: "Whether the shrine is lit.".to_owned(),
        provider: "test.world 0.1".to_owned(),
        access: AccessFootprint::InstanceOnly,
        registered_by: "runtime_state_audit".to_owned(),
    });
    let src = "object Shrine\n  state lit: Bool = false\n\n  on interact(player)\n    set lit = game.is_lit()\n  end\nend\n";
    let compiled = compile_pscript("behaviors/shrine.pscript", src, &registry);
    assert!(compiled.is_ok(), "{:?}", compiled.diagnostics);
    let artifact = compiled.artifact.expect("compiled Shrine");

    let mut rt = ScriptRuntime::new();
    rt.register_behavior(artifact.clone());
    rt.register_query_handler(
        "game.is_lit",
        Arc::new(
            |_id: u64, _args: &BTreeMap<String, ScriptValue>| -> Result<ScriptValue, String> {
                Ok(ScriptValue::Int(1))
            },
        ),
    );
    rt.register_session("alice", 3);
    rt.spawn_instance(5, "behaviors/shrine.pscript", BTreeMap::new())
        .expect("spawn Shrine");
    let out = rt.step_tick(
        1,
        &[InteractionIntent {
            session: "alice".to_owned(),
            sequence: 1,
            target: 5,
        }],
        None,
    );
    let codes: Vec<&str> = out.diagnostics.iter().map(|d| d.code.as_str()).collect();
    assert_eq!(
        codes,
        ["PS0201"],
        "ill-typed query result must fail the invocation"
    );
    assert_eq!(rt.instance_state(5, "lit"), Some(&ScriptValue::Bool(false)));

    let mut fresh = ScriptRuntime::new();
    fresh.register_behavior(artifact);
    fresh
        .restore(rt.checkpoint())
        .expect("the runtime's own checkpoint must restore");
}

/// A pooled tick whose worker fails (here a host query that panics off the main thread, as a
/// host callback with a thread-bound resource would) runs that tick's work on the serial path
/// instead: the state, cues and diagnostics are the serial run's, and the next tick goes on.
/// It used to hang forever waiting on the panicked job; with the hang fixed alone, the tick's
/// intents were silently dropped while the tick still counted as completed.
#[cfg(not(target_family = "wasm"))]
#[test]
fn a_failed_pooled_tick_runs_its_work_serially_instead_of_dropping_it() {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::time::Duration;

    use engine_core::jobs::JobPool;
    use engine_script::{
        AccessFootprint, BehaviorRegistry, InteractionIntent, QueryDescriptor, ScriptRuntime,
        ScriptType, ScriptValue, compile_pscript,
    };

    let run = |pooled: bool| {
        let mut registry = BehaviorRegistry::with_patina_defaults();
        registry.register_query(QueryDescriptor {
            id: "game.weight".to_owned(),
            params: Vec::new(),
            return_type: ScriptType::Int,
            label: "Weight".to_owned(),
            help: "The weight on this plate.".to_owned(),
            provider: "test.world 0.1".to_owned(),
            access: AccessFootprint::InstanceOnly,
            registered_by: "runtime_state_audit".to_owned(),
        });
        let src = "object Plate\n  state weight: Int = 0\n  state presses: Int = 0\n\n  on interact(player)\n    set weight = game.weight()\n    set presses = presses + 1\n  end\nend\n";
        let compiled = compile_pscript("behaviors/plate.pscript", src, &registry);
        assert!(compiled.is_ok(), "{:?}", compiled.diagnostics);
        let main = std::thread::current().id();
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(compiled.artifact.expect("compiled Plate"));
        rt.register_query_handler(
            "game.weight",
            Arc::new(
                move |id: u64,
                      _args: &BTreeMap<String, ScriptValue>|
                      -> Result<ScriptValue, String> {
                    assert_eq!(
                        std::thread::current().id(),
                        main,
                        "weighed off the main thread"
                    );
                    Ok(ScriptValue::Int(i64::try_from(id).expect("small id") * 10))
                },
            ),
        );
        rt.register_session("alice", 3);
        rt.register_session("bea", 4);
        for id in [7, 8] {
            rt.spawn_instance(id, "behaviors/plate.pscript", BTreeMap::new())
                .expect("spawn Plate");
        }
        let pool = JobPool::with_workers(2, 16);
        let mut outcomes = Vec::new();
        for tick in 1..=2 {
            let intents = [("alice", 7), ("bea", 8)].map(|(session, target)| InteractionIntent {
                session: session.to_owned(),
                sequence: tick,
                target,
            });
            let out = rt.step_tick(tick, &intents, pooled.then_some(&pool));
            outcomes.push(format!(
                "{:?} {:?} {:?}",
                out.dialogue, out.commands, out.diagnostics
            ));
        }
        let state = [7, 8].map(|id| format!("{:?}", rt.instances().get(&id)));
        (outcomes, state)
    };

    let serial = run(false);
    let (tx, rx) = std::sync::mpsc::channel();
    // Run the pooled ticks here and watch them from another thread: a hang fails the test.
    let watchdog = std::thread::spawn(move || {
        if rx.recv_timeout(Duration::from_secs(60)).is_err() {
            eprintln!("pooled tick hung waiting on a panicked worker");
            std::process::exit(101);
        }
    });
    let pooled = run(true);
    let _ = tx.send(());
    watchdog.join().unwrap();
    assert_eq!(pooled, serial);
    assert!(
        serial.1.iter().all(|s| s.contains("\"presses\": Int(2)")),
        "{serial:?}"
    );
}
