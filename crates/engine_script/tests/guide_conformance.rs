//! S1 Conformance & Language v1 verification suite (`SCRIPTING_DESIGN.md` & `testdata/patina-script/guide-trace.json`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use engine_core::jobs::JobPool;
use engine_script::{
    AccessFootprint, ActionDescriptor, BehaviorRegistry, CAMERA_SHAKE_ACTION, CameraCueDropReason,
    ClientCueInbox, CompiledBehavior, CueLimiterState, CueRateLimit, DialogueCue, DroppedCameraCue,
    ExecutionLimits, InteractionIntent, ParamSpec, RuntimeCheckpoint, ScriptCameraCue,
    ScriptCameraKind, ScriptCardKind, ScriptRuntime, ScriptType, ScriptValue, StagedDomainCommand,
    TALKING_CHARACTER_TEMPLATE, TickOutcome, action_card_caption, apply_card_say_edit,
    build_cards_from_ast, compile_package, compile_pscript,
};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct GuideTraceFixture {
    format_version: u32,
    source: String,
    object: String,
    guide_instances: Vec<u64>,
    sessions: BTreeMap<String, u64>,
    worker_counts: Vec<usize>,
    checkpoint_after_tick: u64,
    redeliver_committed_cues_at_ticks: Vec<u64>,
    ticks: Vec<TraceTick>,
}

#[derive(Debug, Deserialize)]
struct TraceTick {
    tick: u64,
    intents: Vec<InteractionIntent>,
    expected_greeted: Vec<u64>,
    expected_dialogue: Vec<ExpectedCue>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct ExpectedCue {
    from: u64,
    to: u64,
    text: String,
}

#[test]
fn guide_trace_conformance_multi_worker_checkpoint_and_redelivery() {
    let guide_src = include_str!("../../../testdata/patina-script/guide.pscript");
    let trace_json = include_str!("../../../testdata/patina-script/guide-trace.json");
    let fixture: GuideTraceFixture =
        serde_json::from_str(trace_json).expect("valid guide-trace.json");

    assert_eq!(fixture.format_version, 1);
    assert_eq!(fixture.source, "guide.pscript");
    assert_eq!(fixture.object, "Guide");

    let registry = BehaviorRegistry::with_patina_defaults();
    let compiled = compile_pscript("behaviors/guide.pscript", guide_src, &registry);
    assert!(
        compiled.is_ok(),
        "guide.pscript must compile cleanly: {:?}",
        compiled.diagnostics
    );
    let artifact = compiled.artifact.expect("compiled Guide artifact");

    // Verify pure single-thread (`None`) and all fixture `worker_counts` (`1, 2, 4`)!
    let mut modes: Vec<Option<usize>> = vec![None];
    for &wc in &fixture.worker_counts {
        modes.push(Some(wc));
    }

    for worker_opt in modes {
        let pool_opt = worker_opt.map(|wc| JobPool::with_workers(wc, 64));
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(artifact.clone());
        for (sess, &player_id) in &fixture.sessions {
            rt.register_session(sess.clone(), player_id);
        }
        for &inst_id in &fixture.guide_instances {
            rt.spawn_instance(inst_id, "behaviors/guide.pscript", BTreeMap::new())
                .expect("spawn guide instance");
        }

        let mut saved_checkpoint = None;
        let mut post_checkpoint_outcomes = Vec::new();
        let mut inbox = ClientCueInbox::default();

        for step in &fixture.ticks {
            let out = rt.step_tick(step.tick, &step.intents, pool_opt.as_ref());
            assert!(
                out.diagnostics.is_empty(),
                "no runtime errors on tick {}: {:?}",
                step.tick,
                out.diagnostics
            );

            // Check `expected_greeted` across all guide instances.
            let actual_greeted: Vec<u64> = fixture
                .guide_instances
                .iter()
                .copied()
                .filter(|&id| rt.instance_state(id, "greeted") == Some(&ScriptValue::Bool(true)))
                .collect();
            assert_eq!(
                actual_greeted, step.expected_greeted,
                "greeted mismatch at tick {} (workers={worker_opt:?})",
                step.tick
            );

            // Check `expected_dialogue` in exact canonical order.
            let actual_cues: Vec<ExpectedCue> = out
                .dialogue
                .iter()
                .map(|c| ExpectedCue {
                    from: c.from,
                    to: c.to,
                    text: c.text.clone(),
                })
                .collect();
            assert_eq!(
                actual_cues, step.expected_dialogue,
                "dialogue mismatch at tick {} (workers={worker_opt:?})",
                step.tick
            );

            // Multi-worker tick 12 touches Guide 8 twice in the same tick -> conflict replay!
            // Only with two workers that really run: a pool asked for two on a target without
            // threads (wasm32-wasip1) runs one, and then nothing is replayed.
            if step.tick == 12 {
                if pool_opt.as_ref().is_some_and(|p| p.worker_count() >= 2) {
                    assert!(
                        out.speculative_replays >= 1,
                        "expected speculative conflict replay on Guide 8 at tick 12 with {worker_opt:?} workers"
                    );
                } else {
                    assert_eq!(out.speculative_replays, 0, "{worker_opt:?} workers");
                }
            }

            // Deliver cues to client inbox (redelivering twice on configured ticks!).
            for cue in &out.dialogue {
                assert!(
                    inbox.receive(cue),
                    "first delivery of cue {} must be accepted",
                    cue.delivery_id
                );
            }
            if fixture
                .redeliver_committed_cues_at_ticks
                .contains(&step.tick)
            {
                for cue in &out.dialogue {
                    assert!(
                        !inbox.receive(cue),
                        "duplicate redelivery of cue {} at tick {} must be ignored",
                        cue.delivery_id,
                        step.tick
                    );
                }
            }

            if step.tick == fixture.checkpoint_after_tick {
                saved_checkpoint = Some(
                    serde_json::to_string(&rt.checkpoint()).expect("serialize RuntimeCheckpoint"),
                );
            } else if step.tick > fixture.checkpoint_after_tick {
                post_checkpoint_outcomes.push((step.tick, out));
            }
        }

        // Alice (3): tick 10 ("Welcome...") + tick 12 ("The bridge...")
        assert_eq!(
            inbox.displayed_for(3),
            &["Welcome to the valley!", "The bridge is east of here."]
        );
        // Bea (4): tick 11 ("The bridge...") + tick 12 ("Welcome...")
        assert_eq!(
            inbox.displayed_for(4),
            &["The bridge is east of here.", "Welcome to the valley!"]
        );

        // Restore from tick-10 checkpoint and replay ticks 11..=13 -> must match uninterrupted run!
        let cp_json = saved_checkpoint.expect("captured checkpoint at tick 10");
        let restored_cp = serde_json::from_str(&cp_json).expect("deserialize RuntimeCheckpoint");
        let mut replay_rt = ScriptRuntime::new();
        replay_rt.register_behavior(artifact.clone());
        for (sess, &player_id) in &fixture.sessions {
            replay_rt.register_session(sess.clone(), player_id);
        }
        replay_rt
            .restore(restored_cp)
            .expect("restore matching checkpoint");

        let mut replay_outcomes = Vec::new();
        for step in fixture
            .ticks
            .iter()
            .filter(|s| s.tick > fixture.checkpoint_after_tick)
        {
            let out = replay_rt.step_tick(step.tick, &step.intents, pool_opt.as_ref());
            replay_outcomes.push((step.tick, out));
        }

        assert_eq!(replay_rt.instances(), rt.instances());
        for ((t1, o1), (t2, o2)) in post_checkpoint_outcomes.iter().zip(replay_outcomes.iter()) {
            assert_eq!(t1, t2);
            assert_eq!(o1.dialogue, o2.dialogue);
            assert_eq!(o1.commands, o2.commands);
        }
    }
}

#[test]
fn cards_and_text_projection_round_trips_losslessly() {
    let registry = BehaviorRegistry::with_patina_defaults();
    let initial = compile_pscript(
        "behaviors/rowan.pscript",
        TALKING_CHARACTER_TEMPLATE,
        &registry,
    );
    assert!(initial.is_ok(), "{:?}", initial.diagnostics);
    let ast = initial.ast.as_ref().expect("parsed AST");
    let groups = build_cards_from_ast(ast, TALKING_CHARACTER_TEMPLATE);
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].trigger, "interact");

    // Locate the first nested `Say` card inside `if not greeted` and edit its line!
    let first_say_span = groups[0]
        .cards
        .iter()
        .find_map(|c| match &c.kind {
            ScriptCardKind::If { then_cards, .. } => {
                then_cards.iter().find_map(|tc| match &tc.kind {
                    ScriptCardKind::Say { literal_span, .. } => *literal_span,
                    _ => None,
                })
            }
            _ => None,
        })
        .expect("found Say card inside If");

    let updated_from_card = apply_card_say_edit(
        TALKING_CHARACTER_TEMPLATE,
        first_say_span,
        "Hello from Meadowbrook!",
    );
    // Header `#` comment and surrounding structure are preserved intact!
    assert!(updated_from_card.starts_with("# Greets visitors once"));
    assert!(updated_from_card.contains("say \"Hello from Meadowbrook!\" to player"));

    let manual_text = TALKING_CHARACTER_TEMPLATE.replace(
        "\"Welcome to Meadowbrook! The old bridge is east of here.\"",
        "\"Hello from Meadowbrook!\"",
    );
    assert_eq!(updated_from_card, manual_text);

    let c_card = compile_pscript("behaviors/rowan.pscript", &updated_from_card, &registry)
        .artifact
        .expect("card-edited compiles");
    let c_text = compile_pscript("behaviors/rowan.pscript", &manual_text, &registry)
        .artifact
        .expect("text-edited compiles");
    assert_eq!(c_card.artifact_hash, c_text.artifact_hash);
    assert_eq!(c_card.handlers, c_text.handlers);
}

#[test]
fn single_inheritance_extends_super_and_transitive_artifact_hash() {
    let registry = BehaviorRegistry::with_patina_defaults();
    let base_v1 = r#"
object BaseGuide
  state visits: Int = 0

  proc welcome(who: Entity)
    say "Greetings, traveler." to who
  end

  on interact(player)
    set visits = visits + 1
    call welcome(who: player)
  end
end
"#;
    let child_src = r#"
object ElderGuide extends BaseGuide
  override proc welcome(who: Entity)
    call super.welcome(who: who)
    say "May the lantern light your path." to who
  end
end
"#;

    let mut pkg_v1 = BTreeMap::new();
    pkg_v1.insert("behaviors/base.pscript".to_owned(), base_v1.to_owned());
    pkg_v1.insert("behaviors/elder.pscript".to_owned(), child_src.to_owned());

    let compiled_v1 = compile_package(&pkg_v1, &registry);
    assert!(
        compiled_v1.diagnostics.is_empty(),
        "{:?}",
        compiled_v1.diagnostics
    );
    let elder_v1 = compiled_v1
        .artifacts
        .get("behaviors/elder.pscript")
        .expect("compiled ElderGuide")
        .clone();

    let mut rt = ScriptRuntime::new();
    rt.register_behavior(elder_v1.clone());
    rt.register_session("local", 1);
    rt.spawn_instance(50, "behaviors/elder.pscript", BTreeMap::new())
        .expect("spawn elder");

    let tick_out = rt.step_tick(
        1,
        &[InteractionIntent {
            session: "local".to_owned(),
            sequence: 1,
            target: 50,
        }],
        None,
    );
    assert_eq!(tick_out.dialogue.len(), 2);
    assert_eq!(tick_out.dialogue[0].text, "Greetings, traveler.");
    assert_eq!(
        tick_out.dialogue[1].text,
        "May the lantern light your path."
    );
    assert_eq!(rt.instance_state(50, "visits"), Some(&ScriptValue::Int(1)));

    // Editing parent `BaseGuide` must invalidate child `ElderGuide`'s `artifact_hash`!
    let base_v2 = base_v1.replace("Greetings, traveler.", "Hail, wanderer.");
    let mut pkg_v2 = pkg_v1.clone();
    pkg_v2.insert("behaviors/base.pscript".to_owned(), base_v2);
    let compiled_v2 = compile_package(&pkg_v2, &registry);
    let elder_v2 = compiled_v2
        .artifacts
        .get("behaviors/elder.pscript")
        .expect("compiled ElderGuide v2");
    assert_ne!(elder_v1.artifact_hash, elder_v2.artifact_hash);

    // Inheritance cycles must fail cleanly with a compile error!
    let mut cycle_pkg = BTreeMap::new();
    cycle_pkg.insert(
        "a.pscript".to_owned(),
        "object Alpha extends Beta\nend\n".to_owned(),
    );
    cycle_pkg.insert(
        "b.pscript".to_owned(),
        "object Beta extends Alpha\nend\n".to_owned(),
    );
    let cycle_res = compile_package(&cycle_pkg, &registry);
    assert!(
        cycle_res.diagnostics.iter().any(|d| d.code == "PS0107"),
        "expected cycle diagnostic PS0107, got {:?}",
        cycle_res.diagnostics
    );
}

#[test]
fn diagnostics_quick_fixes_and_transient_timer_entity_rejection() {
    let registry = BehaviorRegistry::with_patina_defaults();

    // 1. Misspelled variable `playr` -> QuickFix `Change to player`
    let typo_var = r#"object TypoGuide
  on interact(player)
    say "Hi!" to playr
  end
end
"#;
    let res1 = compile_pscript("typo.pscript", typo_var, &registry);
    assert!(!res1.is_ok());
    let qf = res1.diagnostics[0]
        .quick_fix
        .as_ref()
        .expect("QuickFix suggested for `playr`");
    assert_eq!(qf.replacement, "player");
    let mut fixed = typo_var.to_owned();
    fixed.replace_range(qf.replace_span.range(), &qf.replacement);
    assert!(compile_pscript("typo.pscript", &fixed, &registry).is_ok());

    // 2. Misspelled verb `patina.show_dialgue` -> QuickFix `Change to patina.show_dialogue`
    let typo_verb = r#"object VerbTypo
  on interact(player)
    do patina.show_dialgue(to: player, text: "Hi")
  end
end
"#;
    let res2 = compile_pscript("verb_typo.pscript", typo_verb, &registry);
    assert!(!res2.is_ok());
    let qf2 = res2.diagnostics[0]
        .quick_fix
        .as_ref()
        .expect("QuickFix suggested for verb");
    assert_eq!(qf2.replacement, "patina.show_dialogue");

    // 3. Transient `Entity` payload in `after ... ticks emit` must fail statically (`PS0105`)!
    let bad_timer = r#"object BadTimer
  signal follow_up(who: Entity)

  on interact(player)
    after 5 ticks emit follow_up(who: player)
  end

  on follow_up(who: Entity)
    say "Later!" to who
  end
end
"#;
    let res3 = compile_pscript("bad_timer.pscript", bad_timer, &registry);
    assert!(
        res3.diagnostics.iter().any(|d| d.code == "PS0105"),
        "expected PS0105 rejecting Entity in persisted timer, got {:?}",
        res3.diagnostics
    );
}

#[test]
fn atomic_rollback_on_failed_action_and_budget_cap() {
    let mut registry = BehaviorRegistry::with_patina_defaults();
    registry.register_action(ActionDescriptor {
        id: "world.unlock_gate".to_owned(),
        label: "Unlock Gate".to_owned(),
        help: "Unlocks a gate if its precondition passes.".to_owned(),
        params: vec![ParamSpec {
            name: "code".to_owned(),
            ty: ScriptType::Int,
            default_value: None,
            help: "Gate passkey.".to_owned(),
        }],
        example_pscript: "do world.unlock_gate(code: 1)".to_owned(),
        provider: "test.world 0.1".to_owned(),
        access: AccessFootprint::InstanceOnly,
        registered_by: "guide_conformance".to_owned(),
    });

    let src = r#"object Gatekeeper
  state attempts: Int = 0

  on interact(player)
    set attempts = attempts + 1
    say "Trying key..." to player
    do world.unlock_gate(code: 999)
  end
end
"#;
    let compiled = compile_pscript("gate.pscript", src, &registry)
        .artifact
        .expect("compiled Gatekeeper");

    let mut rt = ScriptRuntime::new();
    rt.register_behavior(compiled);
    rt.register_session("local", 1);
    rt.register_action_validator(
        "world.unlock_gate",
        Arc::new(|_inst, args| {
            if args.get("code") == Some(&ScriptValue::Int(42)) {
                Ok(())
            } else {
                Err("Wrong gate code".to_owned())
            }
        }),
    );
    rt.spawn_instance(10, "gate.pscript", BTreeMap::new())
        .expect("spawn gatekeeper");

    let out = rt.step_tick(
        1,
        &[InteractionIntent {
            session: "local".to_owned(),
            sequence: 1,
            target: 10,
        }],
        None,
    );
    assert_eq!(out.diagnostics.len(), 1);
    // Both `attempts` mutation AND queued `"Trying key..."` dialogue were rolled back!
    assert_eq!(
        rt.instance_state(10, "attempts"),
        Some(&ScriptValue::Int(0))
    );
    assert!(out.dialogue.is_empty());
    assert!(out.commands.is_empty());

    // Also verify instruction budget cap rolls back cleanly!
    let loop_like_src = r#"object DeepCalc
  state counter: Int = 0
  on interact(player)
    set counter = counter + 1
    let a = 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8
    say "Done" to player
  end
end
"#;
    let deep_art = compile_pscript("deep.pscript", loop_like_src, &registry)
        .artifact
        .expect("compiled DeepCalc");
    let mut capped_rt = ScriptRuntime::new().with_limits(ExecutionLimits {
        max_instructions: 4,
        ..ExecutionLimits::default()
    });
    capped_rt.register_behavior(deep_art);
    capped_rt.register_session("local", 1);
    capped_rt
        .spawn_instance(11, "deep.pscript", BTreeMap::new())
        .expect("spawn deep");
    let capped_out = capped_rt.step_tick(
        1,
        &[InteractionIntent {
            session: "local".to_owned(),
            sequence: 1,
            target: 11,
        }],
        None,
    );
    assert_eq!(capped_out.diagnostics.len(), 1);
    assert_eq!(
        capped_rt.instance_state(11, "counter"),
        Some(&ScriptValue::Int(0))
    );
    assert!(capped_out.dialogue.is_empty());
}

#[test]
fn timers_save_restore_despawn_and_hot_reload_migration() {
    let registry = BehaviorRegistry::with_patina_defaults();
    let v1_src = r#"object Beacon
  state lit: Bool = false
  state pulses: Int = 0
  signal pulse(amount: Int)

  on interact(player)
    set lit = true
    after 3 ticks emit pulse(amount: 2)
  end

  on pulse(amount: Int)
    set pulses = pulses + amount
  end
end
"#;
    let art_v1 = compile_pscript("beacon.pscript", v1_src, &registry)
        .artifact
        .expect("compiled Beacon v1");

    let mut rt = ScriptRuntime::new();
    rt.register_behavior(art_v1.clone());
    rt.register_session("local", 1);
    rt.spawn_instance(20, "beacon.pscript", BTreeMap::new())
        .expect("spawn 20");
    rt.spawn_instance(21, "beacon.pscript", BTreeMap::new())
        .expect("spawn 21");

    // Trigger both beacons at tick 10 -> timers due at tick 13.
    rt.step_tick(
        10,
        &[
            InteractionIntent {
                session: "local".to_owned(),
                sequence: 1,
                target: 20,
            },
            InteractionIntent {
                session: "local".to_owned(),
                sequence: 2,
                target: 21,
            },
        ],
        None,
    );
    // Despawn 21 at tick 11 -> cancels 21's pending timer!
    rt.despawn_instance(21);
    rt.step_tick(11, &[], None);
    let cp = rt.checkpoint();

    let mut restored = ScriptRuntime::new();
    restored.register_behavior(art_v1);
    restored
        .restore(cp)
        .expect("restore matching beacon checkpoint");

    // Tick 12: not due yet.
    restored.step_tick(12, &[], None);
    assert_eq!(
        restored.instance_state(20, "pulses"),
        Some(&ScriptValue::Int(0))
    );

    // Tick 13: fires once at original `due_tick == 13`!
    restored.step_tick(13, &[], None);
    assert_eq!(
        restored.instance_state(20, "pulses"),
        Some(&ScriptValue::Int(2))
    );
    restored.step_tick(14, &[], None);
    assert_eq!(
        restored.instance_state(20, "pulses"),
        Some(&ScriptValue::Int(2))
    );

    // Compatible hot-reload: keeps `lit == true` and `pulses == 2`, initializes new `color_idx = 5`.
    let v2_compatible = r#"object Beacon
  state lit: Bool = false
  state pulses: Int = 0
  state color_idx: Int = 5
  signal pulse(amount: Int)

  on interact(player)
    set lit = true
  end

  on pulse(amount: Int)
    set pulses = pulses + amount
  end
end
"#;
    let art_v2 = compile_pscript("beacon.pscript", v2_compatible, &registry)
        .artifact
        .expect("compiled Beacon v2");
    restored
        .hot_reload_behavior(art_v2)
        .expect("compatible hot-reload succeeds");
    assert_eq!(
        restored.instance_state(20, "lit"),
        Some(&ScriptValue::Bool(true))
    );
    assert_eq!(
        restored.instance_state(20, "pulses"),
        Some(&ScriptValue::Int(2))
    );
    assert_eq!(
        restored.instance_state(20, "color_idx"),
        Some(&ScriptValue::Int(5))
    );

    // Incompatible hot-reload (`lit` changed from `Bool` to `Int`) must be rejected cleanly!
    let v3_incompatible = v2_compatible
        .replace("state lit: Bool = false", "state lit: Int = 0")
        .replace("set lit = true", "set lit = 1");
    let art_v3 = compile_pscript("beacon.pscript", &v3_incompatible, &registry)
        .artifact
        .expect("compiled Beacon v3");
    assert!(restored.hot_reload_behavior(art_v3).is_err());
    // Existing live state remains untouched!
    assert_eq!(
        restored.instance_state(20, "lit"),
        Some(&ScriptValue::Bool(true))
    );
}

#[test]
fn restore_hash_integrity_and_no_handler_preserves_state_and_rng() {
    let registry = BehaviorRegistry::with_patina_defaults();

    // 1. Object WITH persistent state + RNG and NO `on interact` handler:
    //    dispatching `interact` (both single-thread and multi-worker `JobPool`) must NOT wipe `state` or `rng_state`!
    let passive_src = r#"object PassiveLantern
  state lit: Bool = true
  state charges: Int = 7
end
"#;
    let passive_art = compile_pscript("lantern.pscript", passive_src, &registry)
        .artifact
        .expect("compiled PassiveLantern");

    for pool_opt in [None, Some(JobPool::with_workers(2, 16))] {
        let mut rt = ScriptRuntime::new();
        rt.register_behavior(passive_art.clone());
        rt.register_session("local", 1);
        rt.spawn_instance(42, "lantern.pscript", BTreeMap::new())
            .unwrap();
        let before_inst = rt.instances().get(&42).cloned().unwrap();

        let out = rt.step_tick(
            1,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: 1,
                target: 42,
            }],
            pool_opt.as_ref(),
        );
        assert!(out.diagnostics.is_empty());
        let after_inst = rt.instances().get(&42).cloned().unwrap();
        assert_eq!(after_inst.state, before_inst.state);
        assert_eq!(after_inst.rng_state, before_inst.rng_state);
        assert_eq!(after_inst.write_version, before_inst.write_version);
    }

    // 2. Checkpoint hash integrity: strict `restore` rejects binding an old checkpoint's `compiled_hash`
    //    to modified code registered at the same path, while `migrate_checkpoint` migrates compatible
    //    revisions (updating `compiled_hash`) and rejects removed fields or type changes!
    let mut rt1 = ScriptRuntime::new();
    rt1.register_behavior(passive_art);
    rt1.spawn_instance(42, "lantern.pscript", BTreeMap::new())
        .unwrap();
    let cp_v1 = rt1.checkpoint();

    let modified_compatible_src = r#"object PassiveLantern
  state lit: Bool = true
  state charges: Int = 7
  state brightness: Int = 100
end
"#;
    let mod_art = compile_pscript("lantern.pscript", modified_compatible_src, &registry)
        .artifact
        .unwrap();

    let mut rt_mismatch = ScriptRuntime::new();
    rt_mismatch.register_behavior(mod_art.clone());
    // Strict `restore` refuses silent hash mismatch!
    assert!(rt_mismatch.restore(cp_v1.clone()).is_err());
    assert!(rt_mismatch.instances().is_empty());

    // Explicit `migrate_checkpoint` succeeds, preserves `lit`/`charges`, initializes `brightness = 100`,
    // and updates `compiled_hash` to `mod_art.artifact_hash`!
    rt_mismatch
        .migrate_checkpoint(cp_v1.clone())
        .expect("compatible migration succeeds");
    let migrated_inst = rt_mismatch.instances().get(&42).unwrap();
    assert_eq!(migrated_inst.compiled_hash, mod_art.artifact_hash);
    assert_eq!(
        migrated_inst.state.get("charges"),
        Some(&ScriptValue::Int(7))
    );
    assert_eq!(
        migrated_inst.state.get("brightness"),
        Some(&ScriptValue::Int(100))
    );

    // Removed saved field (`charges` dropped) must fail `migrate_checkpoint` too!
    let dropped_field_src = r#"object PassiveLantern
  state lit: Bool = true
end
"#;
    let dropped_art = compile_pscript("lantern.pscript", dropped_field_src, &registry)
        .artifact
        .unwrap();
    let mut rt_dropped = ScriptRuntime::new();
    rt_dropped.register_behavior(dropped_art);
    assert!(rt_dropped.migrate_checkpoint(cp_v1).is_err());

    // 3. Changing an existing `param` type (`greeting: Int = 5` -> `greeting: Text = "Welcome!"`)
    //    must fail BOTH `hot_reload_behavior` AND `migrate_checkpoint` while preserving the prior version!
    let param_int_src = r#"object ParamGuide
  param greeting: Int = 5
end
"#;
    let param_txt_src = r#"object ParamGuide
  param greeting: Text = "Welcome!"
  on interact(player)
    say greeting to player
  end
end
"#;
    let p_int_art = compile_pscript("param_guide.pscript", param_int_src, &registry)
        .artifact
        .unwrap();
    let p_txt_art = compile_pscript("param_guide.pscript", param_txt_src, &registry)
        .artifact
        .unwrap();

    let mut rt_param = ScriptRuntime::new();
    rt_param.register_behavior(p_int_art.clone());
    rt_param
        .spawn_instance(77, "param_guide.pscript", BTreeMap::new())
        .unwrap();
    let cp_param_int = rt_param.checkpoint();

    assert!(rt_param.hot_reload_behavior(p_txt_art.clone()).is_err());
    assert_eq!(
        rt_param.instances().get(&77).unwrap().compiled_hash,
        p_int_art.artifact_hash
    );

    let mut rt_param_mig = ScriptRuntime::new();
    rt_param_mig.register_behavior(p_txt_art);
    assert!(rt_param_mig.migrate_checkpoint(cp_param_int).is_err());
    assert!(rt_param_mig.instances().is_empty());
}

// ---------------- Camera cues (`patina.camera_shake`) and the host's `CueRateLimit` ----------------

const QUAKE_SRC: &str = r#"object Quake
  state rumbles: Int = 0

  on interact(player)
    set rumbles = rumbles + 1
    do patina.camera_shake(to: player, preset: "tremor")
    say "The ground shudders." to player
  end
end
"#;

const QUAKE_ASSET: &str = "behaviors/quake.pscript";

fn quake_artifact() -> CompiledBehavior {
    let registry = BehaviorRegistry::with_patina_defaults();
    let compiled = compile_pscript(QUAKE_ASSET, QUAKE_SRC, &registry);
    assert!(compiled.is_ok(), "{:?}", compiled.diagnostics);
    compiled.artifact.expect("compiled Quake")
}

/// A runtime with `limit`, sessions `alice` (player 3) and `bea` (player 4), and one Quake per
/// instance ID.
fn quake_runtime(limit: CueRateLimit, instances: &[u64]) -> ScriptRuntime {
    let mut rt = ScriptRuntime::new().with_cue_rate_limit(limit);
    rt.register_behavior(quake_artifact());
    rt.register_session("alice", 3);
    rt.register_session("bea", 4);
    for &id in instances {
        rt.spawn_instance(id, QUAKE_ASSET, BTreeMap::new())
            .expect("spawn Quake");
    }
    rt
}

fn tap(session: &str, sequence: u64, target: u64) -> InteractionIntent {
    InteractionIntent {
        session: session.to_owned(),
        sequence,
        target,
    }
}

fn shake(preset: &str) -> ScriptCameraKind {
    ScriptCameraKind::Shake {
        preset: preset.to_owned(),
    }
}

/// `(from, to)` of each delivered camera cue.
fn delivered(out: &TickOutcome) -> Vec<(u64, u64)> {
    out.camera.iter().map(|c| (c.from, c.to)).collect()
}

/// `(from, to, reason)` of each dropped camera cue.
fn dropped(out: &TickOutcome) -> Vec<(u64, u64, CameraCueDropReason)> {
    out.camera_dropped
        .iter()
        .map(|d| (d.from, d.to, d.reason))
        .collect()
}

/// Everything a tick commits, for comparing runs.
type CommittedTick = (
    u64,
    Vec<DialogueCue>,
    Vec<StagedDomainCommand>,
    Vec<ScriptCameraCue>,
    Vec<DroppedCameraCue>,
);

fn committed(out: &TickOutcome) -> CommittedTick {
    (
        out.tick,
        out.dialogue.clone(),
        out.commands.clone(),
        out.camera.clone(),
        out.camera_dropped.clone(),
    )
}

/// One scripted tick: (tick, intents, delivered (from, to), dropped (from, to, reason)).
type CameraStep = (
    u64,
    Vec<InteractionIntent>,
    Vec<(u64, u64)>,
    Vec<(u64, u64, CameraCueDropReason)>,
);

/// The game-style limit: 3 cues per recipient in any 60 ticks, and a 180-tick cooldown per
/// (instance, recipient).
const GAME_LIMIT: CueRateLimit = CueRateLimit {
    per_window: 3,
    window_ticks: 60,
    same_source_cooldown_ticks: 180,
};

#[test]
fn camera_cues_match_across_workers_survive_checkpoint_and_dedupe_on_redelivery() {
    use CameraCueDropReason::{RecipientWindow, SameSourceCooldown};
    let instances = [7, 8, 9, 10];
    let script: Vec<CameraStep> = vec![
        (
            10,
            vec![tap("alice", 1, 7), tap("bea", 1, 7)],
            vec![(7, 3), (7, 4)],
            vec![],
        ),
        (
            11,
            vec![tap("alice", 2, 8), tap("alice", 3, 9)],
            vec![(8, 3), (9, 3)],
            vec![],
        ),
        // Alice's 4th cue inside 60 ticks is dropped; Bea's repeat on Guide 8 in the same tick
        // (a speculative conflict replay with 2+ workers) hits the cooldown.
        (
            12,
            vec![tap("alice", 4, 10), tap("bea", 2, 8), tap("bea", 3, 8)],
            vec![(8, 4)],
            vec![(10, 3, RecipientWindow), (8, 4, SameSourceCooldown)],
        ),
        (
            13,
            vec![tap("alice", 5, 7)],
            vec![],
            vec![(7, 3, SameSourceCooldown)],
        ),
        (71, vec![tap("alice", 6, 10)], vec![(10, 3)], vec![]),
        (72, vec![tap("bea", 4, 9)], vec![(9, 4)], vec![]),
        (
            189,
            vec![tap("alice", 7, 8)],
            vec![],
            vec![(8, 3, SameSourceCooldown)],
        ),
        (190, vec![tap("alice", 8, 7)], vec![(7, 3)], vec![]),
    ];
    let checkpoint_after = 12;
    let redeliver_at = [12, 71];

    let mut reference: Option<Vec<CommittedTick>> = None;
    for workers in [None, Some(1), Some(2), Some(4)] {
        let pool = workers.map(|w| JobPool::with_workers(w, 64));
        let mut rt = quake_runtime(GAME_LIMIT, &instances);
        let mut inbox = ClientCueInbox::default();
        let mut played: BTreeMap<u64, usize> = BTreeMap::new();
        let mut run = Vec::new();
        let mut checkpoint_json = None;
        for (tick, intents, want_delivered, want_dropped) in &script {
            let out = rt.step_tick(*tick, intents, pool.as_ref());
            assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
            assert!(
                out.commands.is_empty(),
                "camera cues are never domain commands"
            );
            assert_eq!(
                &delivered(&out),
                want_delivered,
                "tick {tick} ({workers:?})"
            );
            assert_eq!(&dropped(&out), want_dropped, "tick {tick} ({workers:?})");
            // Nothing is rolled back: every interaction speaks its line.
            assert_eq!(out.dialogue.len(), intents.len());
            for cue in &out.camera {
                assert_eq!(cue.tick, *tick);
                assert_eq!(cue.kind, shake("tremor"));
            }
            // Speculation needs two workers that really run: a pool asked for two on a target
            // without threads (wasm32-wasip1) runs one, and then nothing is replayed.
            if *tick == 12 {
                if pool.as_ref().is_some_and(|p| p.worker_count() >= 2) {
                    assert!(out.speculative_replays >= 1, "{workers:?}");
                } else {
                    assert_eq!(out.speculative_replays, 0, "{workers:?}");
                }
            }

            for cue in &out.dialogue {
                assert!(inbox.receive(cue));
            }
            for cue in &out.camera {
                assert!(inbox.receive_id(cue.to, cue.delivery_id));
                *played.entry(cue.to).or_default() += 1;
            }
            if redeliver_at.contains(tick) {
                for cue in &out.camera {
                    assert!(
                        !inbox.receive_id(cue.to, cue.delivery_id),
                        "redelivered camera cue {} must be ignored",
                        cue.delivery_id
                    );
                }
                for cue in &out.dialogue {
                    assert!(!inbox.receive(cue));
                }
            }
            if *tick == checkpoint_after {
                checkpoint_json = Some(serde_json::to_string(&rt.checkpoint()).unwrap());
            }
            run.push(committed(&out));
        }
        // Each recipient's client plays every delivered cue once.
        assert_eq!(played, BTreeMap::from([(3, 5), (4, 3)]), "{workers:?}");

        // Delivery IDs: one shared counter for dialogue and camera, strictly increasing within a
        // tick and unique overall; a dropped cue takes none.
        let mut ids: Vec<u64> = run
            .iter()
            .flat_map(|(_, d, _, c, _)| {
                d.iter()
                    .map(|x| x.delivery_id)
                    .chain(c.iter().map(|x| x.delivery_id))
            })
            .collect();
        ids.sort_unstable();
        let total = ids.len() as u64;
        assert_eq!(ids, (1..=total).collect::<Vec<u64>>(), "{workers:?}");
        assert_eq!(rt.checkpoint().next_delivery_id, total + 1);

        match &reference {
            None => reference = Some(run.clone()),
            Some(r) => assert_eq!(&run, r, "outcomes differ with {workers:?} workers"),
        }

        // Restore from the tick-12 checkpoint (it carries the limiter state) and replay the rest.
        let cp_json = checkpoint_json.expect("checkpoint at tick 12");
        let cp: RuntimeCheckpoint = serde_json::from_str(&cp_json).unwrap();
        assert!(
            !cp.cue_limiter.recent.is_empty() && !cp.cue_limiter.last_from_source.is_empty(),
            "the checkpoint carries the camera cue limiter"
        );
        let mut restored = quake_runtime(GAME_LIMIT, &[]);
        restored.restore(cp).expect("restore");
        let mut replayed = Vec::new();
        for (tick, intents, _, _) in script.iter().filter(|s| s.0 > checkpoint_after) {
            replayed.push(committed(&restored.step_tick(
                *tick,
                intents,
                pool.as_ref(),
            )));
        }
        let tail: Vec<CommittedTick> = run
            .iter()
            .filter(|t| t.0 > checkpoint_after)
            .cloned()
            .collect();
        assert_eq!(replayed, tail, "restored run differs ({workers:?})");
        assert_eq!(restored.instances(), rt.instances());
        assert_eq!(restored.checkpoint(), rt.checkpoint());

        // A checkpoint saved before the limiter existed still loads (serde default) and starts
        // with an empty limiter, so tick 13's cooldown drop is delivered instead.
        let mut old_json: serde_json::Value = serde_json::from_str(&cp_json).unwrap();
        old_json.as_object_mut().unwrap().remove("cue_limiter");
        let old_cp: RuntimeCheckpoint = serde_json::from_value(old_json).unwrap();
        assert_eq!(old_cp.cue_limiter, CueLimiterState::default());
        let mut from_old = quake_runtime(GAME_LIMIT, &[]);
        from_old
            .restore(old_cp)
            .expect("restore an older checkpoint");
        let out13 = from_old.step_tick(13, &script[3].1, pool.as_ref());
        assert_eq!(delivered(&out13), vec![(7, 3)]);
        assert!(out13.camera_dropped.is_empty());
    }
}

#[test]
fn camera_cue_window_drops_the_fourth_cue_for_one_recipient_only() {
    assert_eq!(
        CueRateLimit::default(),
        CueRateLimit {
            per_window: 3,
            window_ticks: 60,
            same_source_cooldown_ticks: 0,
        },
        "engine default: 3 per 60 ticks, no cooldown"
    );
    let mut rt = quake_runtime(CueRateLimit::default(), &[7]);
    for tick in 1..=3 {
        let out = rt.step_tick(tick, &[tap("alice", tick, 7)], None);
        assert_eq!(delivered(&out), vec![(7, 3)], "tick {tick}");
    }
    // Tick 4: Alice's 4th cue in 60 ticks is dropped and counted; Bea's is delivered.
    let out = rt.step_tick(4, &[tap("alice", 4, 7), tap("bea", 1, 7)], None);
    assert_eq!(delivered(&out), vec![(7, 4)]);
    assert_eq!(
        out.camera_dropped,
        vec![DroppedCameraCue {
            tick: 4,
            from: 7,
            to: 3,
            kind: shake("tremor"),
            reason: CameraCueDropReason::RecipientWindow,
        }]
    );
    assert!(out.diagnostics.is_empty(), "a drop is not a diagnostic");
    assert_eq!(out.dialogue.len(), 2, "the dropped cue rolled nothing back");
    assert_eq!(rt.instance_state(7, "rumbles"), Some(&ScriptValue::Int(5)));
    // Delivery IDs stay dense: dialogue then camera per invocation, none for the drop.
    let ids: Vec<u64> = out
        .dialogue
        .iter()
        .map(|d| d.delivery_id)
        .chain(out.camera.iter().map(|c| c.delivery_id))
        .collect();
    assert_eq!(ids, vec![7, 8, 9], "alice line 7, bea line 8, bea shake 9");

    // The window slides: ticks 1-3 still fill [1, 60]; tick 61 sees only ticks 2 and 3.
    let out = rt.step_tick(60, &[tap("alice", 5, 7)], None);
    assert_eq!(
        dropped(&out),
        vec![(7, 3, CameraCueDropReason::RecipientWindow)]
    );
    let out = rt.step_tick(61, &[tap("alice", 6, 7)], None);
    assert_eq!(delivered(&out), vec![(7, 3)]);
    assert!(out.camera_dropped.is_empty());

    // One invocation staging 4 shakes for one recipient: 3 delivered, the 4th dropped.
    let registry = BehaviorRegistry::with_patina_defaults();
    let burst_src = r#"object Burst
  on interact(player)
    repeat 4
      do patina.camera_shake(to: player, preset: "tremor")
    end
  end
end
"#;
    let burst = compile_pscript("behaviors/burst.pscript", burst_src, &registry)
        .artifact
        .expect("compiled Burst");
    let mut rt = ScriptRuntime::new();
    rt.register_behavior(burst);
    rt.register_session("bea", 4);
    rt.spawn_instance(30, "behaviors/burst.pscript", BTreeMap::new())
        .unwrap();
    let out = rt.step_tick(1, &[tap("bea", 1, 30)], None);
    assert_eq!(delivered(&out), vec![(30, 4); 3]);
    assert_eq!(
        dropped(&out),
        vec![(30, 4, CameraCueDropReason::RecipientWindow)]
    );
}

#[test]
fn camera_cue_cooldown_drops_the_same_instance_but_not_another() {
    let mut rt = quake_runtime(GAME_LIMIT, &[7, 8, 9]);
    let out = rt.step_tick(1, &[tap("alice", 1, 7)], None);
    assert_eq!(delivered(&out), vec![(7, 3)]);

    // Inside the 180-tick cooldown: Quake 7 -> Alice is dropped; Quake 8 -> Alice and
    // Quake 7 -> Bea are not.
    let out = rt.step_tick(
        2,
        &[tap("alice", 2, 7), tap("alice", 3, 8), tap("bea", 1, 7)],
        None,
    );
    assert_eq!(delivered(&out), vec![(8, 3), (7, 4)]);
    assert_eq!(
        out.camera_dropped,
        vec![DroppedCameraCue {
            tick: 2,
            from: 7,
            to: 3,
            kind: shake("tremor"),
            reason: CameraCueDropReason::SameSourceCooldown,
        }]
    );
    assert!(out.diagnostics.is_empty());
    assert_eq!(rt.instance_state(7, "rumbles"), Some(&ScriptValue::Int(3)));

    // The cooldown ends 180 ticks after the delivered cue (tick 1): tick 180 drops, 181 delivers.
    let out = rt.step_tick(180, &[tap("alice", 4, 7)], None);
    assert_eq!(
        dropped(&out),
        vec![(7, 3, CameraCueDropReason::SameSourceCooldown)]
    );
    let out = rt.step_tick(181, &[tap("alice", 5, 7)], None);
    assert_eq!(delivered(&out), vec![(7, 3)]);

    // Only delivered cues count toward the window: Quake 7's cues at 182 and 183 hit the
    // cooldown, so at 184 Alice has 1 cue in the last 60 ticks and Quakes 8 and 9 both reach her.
    for (tick, seq) in [(182, 6), (183, 7)] {
        let out = rt.step_tick(tick, &[tap("alice", seq, 7)], None);
        assert_eq!(
            dropped(&out),
            vec![(7, 3, CameraCueDropReason::SameSourceCooldown)],
            "tick {tick}"
        );
    }
    let out = rt.step_tick(184, &[tap("alice", 8, 8), tap("alice", 9, 9)], None);
    assert_eq!(delivered(&out), vec![(8, 3), (9, 3)]);
    assert!(out.camera_dropped.is_empty(), "{:?}", out.camera_dropped);

    // The limiter stays bounded: it keeps a delivery only while it can still drop a cue. The
    // last cues went out at 184, so the cooldowns still run at 363 and nothing is left at 364.
    rt.step_tick(363, &[], None);
    assert_ne!(rt.checkpoint().cue_limiter, CueLimiterState::default());
    rt.step_tick(364, &[], None);
    assert_eq!(rt.checkpoint().cue_limiter, CueLimiterState::default());
}

/// A rolled-back invocation commits no camera cue. When the timer cap (PS0201) rolls an
/// invocation back, its cue is neither delivered nor dropped, takes no delivery ID and is not
/// charged to the limiter.
#[test]
fn camera_cue_of_a_rolled_back_invocation_is_neither_delivered_nor_charged() {
    let src = r#"object Bell
  state rings: Int = 0
  signal toll(times: Int)

  on interact(player)
    set rings = rings + 1
    do patina.camera_shake(to: player, preset: "tremor")
    say "Bong." to player
    after 100 ticks emit toll(times: 1)
  end

  on toll(times: Int)
    set rings = rings + 0
  end
end
"#;
    let registry = BehaviorRegistry::with_patina_defaults();
    let compiled = compile_pscript("behaviors/bell.pscript", src, &registry);
    assert!(compiled.is_ok(), "{:?}", compiled.diagnostics);
    // The engine default limit has no cooldown, so only the rollback can stop the second cue.
    let mut rt = ScriptRuntime::new()
        .with_limits(ExecutionLimits {
            max_timers_per_instance: 1,
            ..ExecutionLimits::default()
        })
        .with_cue_rate_limit(CueRateLimit::default());
    rt.register_behavior(compiled.artifact.expect("compiled Bell"));
    rt.register_session("alice", 3);
    rt.spawn_instance(7, "behaviors/bell.pscript", BTreeMap::new())
        .unwrap();
    let out = rt.step_tick(1, &[tap("alice", 1, 7)], None);
    assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
    assert_eq!(delivered(&out), vec![(7, 3)]);
    let before = rt.checkpoint();

    // Tick 50: the first toll is still pending, so the second exceeds the cap of 1 timer.
    let out = rt.step_tick(50, &[tap("alice", 2, 7)], None);
    let codes: Vec<&str> = out.diagnostics.iter().map(|d| d.code.as_str()).collect();
    assert_eq!(codes, ["PS0201"]);
    assert!(out.camera.is_empty(), "{:?}", out.camera);
    assert!(out.camera_dropped.is_empty(), "{:?}", out.camera_dropped);
    assert!(out.dialogue.is_empty() && out.commands.is_empty());
    assert_eq!(rt.instance_state(7, "rings"), Some(&ScriptValue::Int(1)));
    let after = rt.checkpoint();
    assert_eq!(after.cue_limiter, before.cue_limiter, "nothing charged");
    assert_eq!(after.next_delivery_id, before.next_delivery_id);
    assert_eq!(after.timers, before.timers);
}

#[test]
fn camera_shake_is_a_built_in_presentation_cue_within_the_effect_cap() {
    let registry = BehaviorRegistry::with_patina_defaults();
    assert!(registry.registration_diagnostics().is_empty());
    let action = registry.action(CAMERA_SHAKE_ACTION).expect("built in");
    assert_eq!(action.id, "patina.camera_shake");
    assert_eq!(action.label, "Shake the camera");
    assert_eq!(action.access, AccessFootprint::InstanceOnly);
    let params: Vec<(&str, ScriptType)> = action
        .params
        .iter()
        .map(|p| (p.name.as_str(), p.ty.clone()))
        .collect();
    assert_eq!(
        params,
        vec![("to", ScriptType::Entity), ("preset", ScriptType::Text)]
    );
    assert!(action.help.contains("camera_shakes") && action.help.contains("is reported"));

    // The F1 manual lists it with a runnable example using the generic preset "tremor".
    let manual = registry.offline_manual();
    let entry = manual
        .iter()
        .find(|m| m.symbol == CAMERA_SHAKE_ACTION)
        .expect("manual entry");
    assert_eq!(entry.kind_badge, "Action");
    assert_eq!(
        entry.signature,
        "do patina.camera_shake(to: Entity, preset: Text)"
    );
    assert!(
        entry
            .example_pscript
            .contains("do patina.camera_shake(to: player, preset: \"tremor\")")
    );
    let example = compile_pscript("manual/example.pscript", &entry.example_pscript, &registry)
        .artifact
        .expect("the manual example compiles");
    let mut rt = ScriptRuntime::new();
    rt.register_behavior(example);
    rt.register_session("local", 1);
    rt.spawn_instance(100, "manual/example.pscript", BTreeMap::new())
        .unwrap();
    let out = rt.step_tick(1, &[tap("local", 1, 100)], None);
    assert_eq!(out.camera.len(), 1);
    assert_eq!(out.camera[0].kind, shake("tremor"));
    assert_eq!((out.camera[0].from, out.camera[0].to), (100, 1));
    assert_eq!(out.dialogue.len(), 1);
    assert!(out.commands.is_empty());

    // The cue never changes simulation state: the same script without it ends identically.
    let quiet_src = QUAKE_SRC.replace(
        "    do patina.camera_shake(to: player, preset: \"tremor\")\n",
        "",
    );
    assert_ne!(quiet_src, QUAKE_SRC);
    let quiet = compile_pscript(QUAKE_ASSET, &quiet_src, &registry)
        .artifact
        .unwrap();
    let mut loud_rt = quake_runtime(CueRateLimit::default(), &[7]);
    let mut quiet_rt = ScriptRuntime::new();
    quiet_rt.register_behavior(quiet);
    quiet_rt.register_session("alice", 3);
    quiet_rt
        .spawn_instance(7, QUAKE_ASSET, BTreeMap::new())
        .unwrap();
    for tick in 1..=5 {
        let a = loud_rt.step_tick(tick, &[tap("alice", tick, 7)], None);
        let b = quiet_rt.step_tick(tick, &[tap("alice", tick, 7)], None);
        let lines = |o: &TickOutcome| {
            o.dialogue
                .iter()
                .map(|d| d.text.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(lines(&a), lines(&b));
    }
    let state = |rt: &ScriptRuntime| {
        rt.instances()
            .values()
            .map(|i| (i.state.clone(), i.rng_state))
            .collect::<Vec<_>>()
    };
    assert_eq!(state(&loud_rt), state(&quiet_rt));

    // Camera cues count toward the per-invocation effect cap (64 by default) with dialogue.
    let unlimited = CueRateLimit {
        per_window: 0,
        window_ticks: 0,
        same_source_cooldown_ticks: 0,
    };
    for (shakes, ok) in [(32, true), (33, false)] {
        let src = format!(
            "object Crowd\n  state runs: Int = 0\n\n  on interact(player)\n    set runs = runs + 1\n    repeat 32\n      say \"Hey!\" to player\n    end\n    repeat {shakes}\n      do patina.camera_shake(to: player, preset: \"tremor\")\n    end\n  end\nend\n"
        );
        let art = compile_pscript("behaviors/crowd.pscript", &src, &registry)
            .artifact
            .expect("compiled Crowd");
        let mut rt = ScriptRuntime::new().with_cue_rate_limit(unlimited);
        rt.register_behavior(art);
        rt.register_session("local", 1);
        rt.spawn_instance(40, "behaviors/crowd.pscript", BTreeMap::new())
            .unwrap();
        let out = rt.step_tick(1, &[tap("local", 1, 40)], None);
        if ok {
            assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
            assert_eq!((out.dialogue.len(), out.camera.len()), (32, 32));
            assert_eq!(rt.instance_state(40, "runs"), Some(&ScriptValue::Int(1)));
        } else {
            assert_eq!(out.diagnostics.len(), 1);
            assert_eq!(out.diagnostics[0].title, "Effect limit exceeded");
            assert!(out.dialogue.is_empty() && out.camera.is_empty());
            assert!(out.camera_dropped.is_empty(), "a rollback is not a drop");
            assert_eq!(rt.instance_state(40, "runs"), Some(&ScriptValue::Int(0)));
        }
    }
}

#[test]
fn action_cards_show_the_registered_label_and_stay_display_only() {
    let mut registry = BehaviorRegistry::with_patina_defaults();
    registry.register_action(ActionDescriptor {
        id: "chime".to_owned(),
        label: "Ring the chime".to_owned(),
        help: "Rings a chime.".to_owned(),
        params: vec![ParamSpec {
            name: "who".to_owned(),
            ty: ScriptType::Entity,
            default_value: None,
            help: "Who hears it.".to_owned(),
        }],
        example_pscript: String::new(),
        provider: "test.chime 0.1".to_owned(),
        access: AccessFootprint::InstanceOnly,
        registered_by: "guide_conformance".to_owned(),
    });
    // Actions and procs have separate namespaces: `call chime` is the proc, `do chime` the action.
    let src = r#"object Bell
  proc chime(who: Entity)
    say "Ding." to who
  end

  on interact(player)
    do patina.camera_shake(to: player, preset: "tremor")
    call chime(who: player)
    do chime(who: player)
  end
end
"#;
    let compiled = compile_pscript("behaviors/bell.pscript", src, &registry);
    assert!(compiled.is_ok(), "{:?}", compiled.diagnostics);
    let groups = build_cards_from_ast(compiled.ast.as_ref().unwrap(), src);
    let cards = &groups[0].cards;
    let captions: Vec<Option<String>> = cards
        .iter()
        .map(|c| action_card_caption(&registry, c))
        .collect();
    assert_eq!(
        captions,
        vec![
            Some("Shake the camera · to: player, preset: \"tremor\"".to_owned()),
            Some("Action · chime(who: player)".to_owned()),
            Some("Ring the chime · who: player".to_owned()),
        ]
    );
    // An unregistered action keeps the generic caption; a non-action card has none.
    let bare = BehaviorRegistry::new();
    assert_eq!(
        action_card_caption(&bare, &cards[0]).as_deref(),
        Some("Action · patina.camera_shake(to: player, preset: \"tremor\")")
    );
    let say_src = TALKING_CHARACTER_TEMPLATE;
    let say_ast = compile_pscript("behaviors/rowan.pscript", say_src, &registry)
        .ast
        .unwrap();
    let say_groups = build_cards_from_ast(&say_ast, say_src);
    assert!(
        say_groups[0]
            .cards
            .iter()
            .all(|c| action_card_caption(&registry, c).is_none())
    );
    // The camera card is a plain ActionCall: the card editor has no camera mutation. Each card
    // records `do` versus `call` when it is built.
    assert!(matches!(
        &cards[0].kind,
        ScriptCardKind::ActionCall { target, is_do: true, .. } if target == CAMERA_SHAKE_ACTION
    ));
    assert!(matches!(
        &cards[1].kind,
        ScriptCardKind::ActionCall { is_do: false, .. }
    ));
}
