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
fn reusing_an_old_parameter_name_keeps_the_checkpoint_restorable() {
    // A scene still uses "speed" after its parameter was renamed. A different
    // parameter now has that name, but keeps its own stable ID.
    let lamp = compiled(
        "lamp.pscript",
        r#"object Lamp
  @id("speed")
  param amount: Int = 1
  @id("enabled")
  param speed: Bool = false
end
"#,
    );
    let original = compiled(
        "lamp.pscript",
        "object Lamp\n  param speed: Int = 1\n  param enabled: Bool = false\nend\n",
    );
    let overrides = BTreeMap::from([("speed".into(), ScriptValue::Int(7))]);
    let mut live = runtime(&original);
    live.spawn_instance(5, &original.asset_id, overrides.clone())
        .unwrap();
    live.hot_reload_behavior(lamp.clone()).unwrap();

    let mut rt = runtime(&lamp);
    rt.spawn_instance(5, &lamp.asset_id, overrides).unwrap();
    let mut restored = runtime(&lamp);
    restored.restore(rt.checkpoint()).unwrap();
    let params = &restored.instances()[&5].params;
    assert_eq!(params["speed"], ScriptValue::Int(7));
    assert_eq!(params["enabled"], ScriptValue::Bool(false));
    assert_eq!(params, &live.instances()[&5].params);
}

#[test]
fn a_stable_parameter_id_wins_even_when_the_other_name_sorts_first() {
    use engine_script::scene_play::param_problems;
    use serde_json::json;

    let lamp = compiled(
        "lamp.pscript",
        r#"object Lamp
  @id("speed")
  param velocity: Int = 1
  @id("enabled")
  param speed: Bool = false
end
"#,
    );
    let mut rt = runtime(&lamp);
    let valid = json!({"speed": 7, "enabled": true, "velocity": 3});
    assert!(param_problems(&lamp, valid.as_object().unwrap()).is_empty());
    rt.spawn_instance(
        5,
        &lamp.asset_id,
        BTreeMap::from([
            ("speed".into(), ScriptValue::Int(7)),
            ("enabled".into(), ScriptValue::Bool(true)),
            ("velocity".into(), ScriptValue::Int(3)),
        ]),
    )
    .unwrap();
    let before = rt.checkpoint();
    assert_eq!(before.instances[&5].params["speed"], ScriptValue::Int(7));
    assert_eq!(
        before.instances[&5].params["enabled"],
        ScriptValue::Bool(true)
    );
    let invalid = json!({"speed": true});
    let problems = param_problems(&lamp, invalid.as_object().unwrap());
    assert_eq!(problems.len(), 1);
    let error = rt
        .spawn_instance(
            5,
            &lamp.asset_id,
            BTreeMap::from([("speed".into(), ScriptValue::Bool(true))]),
        )
        .unwrap_err();
    assert_eq!(
        problems[0].refusal(5, &lamp.asset_id),
        format!("Entity 5: {error}")
    );
    assert!(error.contains("expected `Int`"), "{error}");
    assert_eq!(rt.checkpoint(), before);
    runtime(&lamp).restore(before).unwrap();
}

#[test]
fn an_alias_shadowed_by_its_stable_id_is_still_type_checked() {
    use engine_script::scene_play::param_problems;
    use serde_json::json;

    let lamp = compiled(
        "lamp.pscript",
        r#"object Lamp
  @id("speed")
  param velocity: Int = 1
  @id("enabled")
  param speed: Bool = false
end
"#,
    );
    let mut rt = runtime(&lamp);
    rt.spawn_instance(5, &lamp.asset_id, BTreeMap::new())
        .unwrap();
    let before = rt.checkpoint();
    // The explicit ID wins, but the alias for the same field must still fit.
    let both = json!({"speed": 7, "velocity": true});
    let problems = param_problems(&lamp, both.as_object().unwrap());
    assert_eq!(problems.len(), 1);
    assert_eq!(problems[0].name, "velocity");
    let error = rt
        .spawn_instance(
            5,
            &lamp.asset_id,
            BTreeMap::from([
                ("speed".into(), ScriptValue::Int(7)),
                ("velocity".into(), ScriptValue::Bool(true)),
            ]),
        )
        .unwrap_err();
    assert_eq!(
        problems[0].refusal(5, &lamp.asset_id),
        format!("Entity 5: {error}")
    );
    assert_eq!(rt.checkpoint(), before);
}

#[test]
fn one_override_does_not_silently_change_two_integer_parameters() {
    let lamp = compiled(
        "lamp.pscript",
        r#"object Lamp
  @id("speed")
  param amount: Int = 1
  @id("interval")
  param speed: Int = 2
end
"#,
    );
    let mut rt = runtime(&lamp);
    // The new name is still usable as an alias. Supplying both keys for
    // the same field keeps the existing stable-ID precedence.
    for (keys, expected) in [
        (vec![("amount", 3)], 3),
        (vec![("speed", 7)], 7),
        (vec![("speed", 7), ("amount", 3)], 7),
    ] {
        let overrides = keys
            .into_iter()
            .map(|(k, v)| (k.to_owned(), ScriptValue::Int(v)))
            .collect();
        rt.spawn_instance(5, &lamp.asset_id, overrides).unwrap();
        let params = &rt.instances()[&5].params;
        assert_eq!(params["speed"], ScriptValue::Int(expected));
        assert_eq!(params["interval"], ScriptValue::Int(2));
    }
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

#[test]
fn scheduled_zone_binds_the_player_to_the_authored_local() {
    let zone = compiled(
        "zone.pscript",
        "object Zone\n  on enter_zone(visitor)\n    say \"Welcome\" to visitor\n  end\nend\n",
    );
    for key in ["player", "visitor"] {
        let mut rt = runtime(&zone);
        rt.spawn_instance(7, "zone.pscript", BTreeMap::new())
            .unwrap();
        rt.schedule_trigger(
            2,
            7,
            "patina.enter_zone",
            BTreeMap::from([(key.to_owned(), ScriptValue::Entity(48))]),
        )
        .unwrap();
        let mut restored = runtime(&zone);
        restored.restore(rt.checkpoint()).unwrap();
        let out = restored.step_tick(2, &[], None);
        assert_eq!(out.dialogue[0].to, 48);
    }
}

#[test]
fn scheduled_signal_survives_local_rename_and_rejects_payload_changes() {
    let bell = |signature: &str, locals: &str, first: &str| {
        compiled(
            "bell.pscript",
            &format!(
                "object Bell\n  state rings: Int = 0\n  signal toll({signature})\n  on toll({locals})\n    set rings = {first}\n  end\nend\n"
            ),
        )
    };
    let original = bell("times: Int, level: Int", "times, level", "times");
    let mut rt = runtime(&original);
    rt.spawn_instance(7, "bell.pscript", BTreeMap::new())
        .unwrap();
    rt.schedule_trigger(
        2,
        7,
        "toll",
        BTreeMap::from([
            ("times".to_owned(), ScriptValue::Int(4)),
            ("level".to_owned(), ScriptValue::Int(9)),
        ]),
    )
    .unwrap();
    let saved = rt.checkpoint();
    for changed in [
        bell("times: Int", "times", "times"),
        bell("times: Int, level: Bool", "times, level", "times"),
        bell("times: Int, tone: Int", "times, level", "times"),
    ] {
        assert!(rt.hot_reload_behavior(changed.clone()).is_err());
        assert_eq!(rt.checkpoint(), saved);
        assert!(runtime(&changed).migrate_checkpoint(saved.clone()).is_err());
    }
    let swapped = bell("times: Int, level: Int", "level, times", "level");
    let mut migrated = runtime(&swapped);
    migrated.migrate_checkpoint(saved).unwrap();
    rt.hot_reload_behavior(swapped).unwrap();
    for mut live in [rt, migrated] {
        assert!(live.step_tick(2, &[], None).diagnostics.is_empty());
        assert_eq!(live.instance_state(7, "rings"), Some(&ScriptValue::Int(4)));
    }
}

#[test]
fn scheduled_bad_payload_fails_before_any_handler_write() {
    let bell = compiled(
        "bell.pscript",
        "object Bell\n  state rings: Int = 0\n  signal toll(times: Int)\n  on toll(n)\n    set rings = n\n  end\nend\n",
    );
    for args in [
        BTreeMap::new(),
        BTreeMap::from([("times".to_owned(), ScriptValue::Bool(true))]),
    ] {
        let mut rt = runtime(&bell);
        rt.spawn_instance(7, "bell.pscript", BTreeMap::new())
            .unwrap();
        rt.schedule_trigger(2, 7, "toll", args).unwrap();
        let out = rt.step_tick(2, &[], None);
        assert_eq!(out.diagnostics.len(), 1);
        assert_eq!(out.diagnostics[0].code, "PS0201");
        assert_eq!(rt.instance_state(7, "rings"), Some(&ScriptValue::Int(0)));
        rt.restore(rt.checkpoint()).unwrap();
    }
}

#[test]
fn duplicate_signal_keys_cannot_create_an_unrestorable_timer() {
    assert_invalid_timer(
        "signal toll(times: Int, times: Int)\n  on interact(player)\n    after 1 ticks emit toll(times: 2)\n  end\n  on toll(a, b)\n    set rings = b\n  end",
    );
}

#[test]
fn signal_shadowing_a_trigger_cannot_schedule_an_unreachable_handler() {
    assert_invalid_timer(
        "signal enter_zone()\n  on interact(player)\n    after 1 ticks emit enter_zone()\n  end\n  on enter_zone(visitor)\n    set rings = 1\n  end",
    );
}

fn assert_invalid_timer(body: &str) {
    let src = format!("object Bell\n  state rings: Int = 0\n  {body}\nend\n");
    let result = compile_pscript(
        "bell.pscript",
        &src,
        &BehaviorRegistry::with_patina_defaults(),
    );
    assert!(
        result.diagnostics.iter().any(|d| d.code == "PS0101"),
        "{:?}",
        result.diagnostics
    );
}
