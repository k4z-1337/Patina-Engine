//! A handler that schedules more timers than its instance may hold stops at the `after` that
//! goes over, with that statement's span, instead of running on and being refused at the end.
#![forbid(unsafe_code)]

use engine_script::{
    BehaviorRegistry, ExecutionLimits, InteractionIntent, ScriptDiagnostic, ScriptRuntime,
    compile_pscript,
};
use std::collections::BTreeMap;

fn runtime(src: &str, limits: ExecutionLimits) -> ScriptRuntime {
    let compiled = compile_pscript(
        "bell.pscript",
        src,
        &BehaviorRegistry::with_patina_defaults(),
    );
    assert!(compiled.is_ok(), "{:?}", compiled.diagnostics);
    let mut rt = ScriptRuntime::new().with_limits(limits);
    rt.register_session("local", 3);
    rt.register_behavior(compiled.artifact.expect("artifact"));
    rt.spawn_instance(1, "bell.pscript", BTreeMap::new())
        .expect("spawn");
    rt
}

fn interact(rt: &mut ScriptRuntime, tick: u64) -> Vec<ScriptDiagnostic> {
    rt.step_tick(
        tick,
        &[InteractionIntent {
            session: "local".to_owned(),
            sequence: tick + 1,
            target: 1,
        }],
        None,
    )
    .diagnostics
}

fn over_cap(diagnostics: &[ScriptDiagnostic]) -> &ScriptDiagnostic {
    match diagnostics {
        [d] if d.code == "PS0201" && d.title == "Timer queue limit exceeded" => d,
        other => panic!("expected one timer-cap error, got {other:?}"),
    }
}

/// `repeat 1000` scheduling a timer each time stops at the fifth, under a cap of four. Run to
/// the end it would spend the whole instruction budget first, and allocate every timer.
#[test]
fn a_handler_stops_at_the_timer_that_goes_over_the_cap() {
    let src = "object Bell\n  signal toll(n: Int)\n  on interact(player)\n    repeat 1000\n      after 100 ticks emit toll(n: 1)\n    end\n  end\n  on toll(n)\n  end\nend\n";
    let mut rt = runtime(
        src,
        ExecutionLimits {
            max_instructions: 100,
            max_timers_per_instance: 4,
            ..ExecutionLimits::default()
        },
    );
    let diagnostics = interact(&mut rt, 0);
    let refused = over_cap(&diagnostics);
    assert_eq!(refused.span.line, 5, "the `after` line: {refused:?}");
    assert!(
        refused.message.contains("max_timers_per_instance (4)"),
        "{refused:?}"
    );
}

/// Timers already queued by earlier invocations count: the second interaction may add one
/// more, and its second `after` is the one refused, by its line.
#[test]
fn timers_already_queued_count_toward_the_cap() {
    let src = "object Bell\n  signal toll(n: Int)\n  on interact(player)\n    repeat 3\n      after 100 ticks emit toll(n: 1)\n    end\n  end\n  on toll(n)\n  end\nend\n";
    let mut rt = runtime(
        src,
        ExecutionLimits {
            max_timers_per_instance: 4,
            ..ExecutionLimits::default()
        },
    );
    assert!(interact(&mut rt, 0).is_empty());
    let diagnostics = interact(&mut rt, 1);
    let refused = over_cap(&diagnostics);
    assert_eq!(refused.span.line, 5, "{refused:?}");
    // The refused invocation queued nothing: a third is refused at its second timer too.
    let again = interact(&mut rt, 2);
    assert_eq!(over_cap(&again).span.line, 5);
}
