//! A signal or handler annotation cannot change dispatch or block a working script.
#![forbid(unsafe_code)]

use engine_script::{
    BehaviorRegistry, DiagnosticSeverity, InteractionIntent, ScriptRuntime, ScriptValue,
    compile_pscript,
};

const PATH: &str = "bell.pscript";
const BELL: &str = r#"object Bell
  @id("count")
  param times: Int = 2
  state rings: Int = 0
  @id("old_signal")
  signal toll(n: Int)
  on interact(player)
    after 1 ticks emit toll(n: times)
  end
  @id("old_handler")
  on toll(n)
    set rings = n
  end
end
"#;

#[test]
fn annotated_signal_and_handler_still_run_by_name() {
    let result = compile_pscript(PATH, BELL, &BehaviorRegistry::with_patina_defaults());
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let art = result.artifact.unwrap();
    assert_eq!(art.params["times"].stable_id, "count");
    assert!(art.signals.contains_key("toll") && !art.signals.contains_key("old_signal"));
    assert!(art.handlers.contains_key("toll") && !art.handlers.contains_key("old_handler"));
    let mut rt = ScriptRuntime::new();
    rt.register_behavior(art);
    rt.spawn_instance(7, PATH, Default::default()).unwrap();
    rt.register_session("alice", 3);
    let tap = InteractionIntent {
        session: "alice".to_owned(),
        sequence: 1,
        target: 7,
    };
    assert!(rt.step_tick(1, &[tap], None).diagnostics.is_empty());
    let pending = rt.checkpoint();
    assert_eq!(pending.timers[0].trigger_id, "toll");
    rt.restore(pending).unwrap();
    assert!(rt.step_tick(2, &[], None).diagnostics.is_empty());
    assert_eq!(rt.instance_state(7, "rings"), Some(&ScriptValue::Int(2)));
    assert_eq!(result.diagnostics.len(), 2, "{:?}", result.diagnostics);
}

fn warns(source: &str, kind: &str, name: &str) {
    let result = compile_pscript(PATH, source, &BehaviorRegistry::with_patina_defaults());
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    assert_eq!(result.diagnostics.len(), 1, "{:?}", result.diagnostics);
    let diagnostic = &result.diagnostics[0];
    assert_eq!(diagnostic.severity, DiagnosticSeverity::Warning);
    assert_eq!(diagnostic.code, "PS0108");
    assert_eq!(&source[diagnostic.span.range()], name);
    assert!(diagnostic.title.contains(kind) && diagnostic.title.contains(name));
    assert!(diagnostic.title.contains("@id") && diagnostic.title.contains("no effect"));
    assert!(diagnostic.quick_fix.is_none());
}

#[test]
fn warns_on_a_signal_id() {
    warns(
        &BELL.replace("  @id(\"old_handler\")\n", ""),
        "signal",
        "toll",
    );
}

#[test]
fn warns_on_a_qualified_handler_id() {
    warns(
        "object Bell\n  @id(\"old\")\n  on patina.interact(player)\n  end\nend\n",
        "handler",
        "patina.interact",
    );
}

#[test]
fn warnings_do_not_displace_errors_or_block_a_large_script() {
    let mut source = String::from("object Bell\n");
    for i in 0..=engine_script::MAX_REPORTED_DIAGNOSTICS {
        source.push_str(&format!("  @id(\"old_{i}\")\n  signal toll_{i}()\n"));
    }
    source.push_str("end\n");
    let registry = BehaviorRegistry::with_patina_defaults();
    let ok = compile_pscript(PATH, &source, &registry);
    assert!(ok.is_ok());
    let summary = ok.diagnostics.last().unwrap();
    assert_eq!(summary.code, "PS0003");
    assert_eq!(summary.severity, DiagnosticSeverity::Warning);

    let bad = compile_pscript(PATH, &source.replace("toll_1()", "toll_0()"), &registry);
    assert!(!bad.is_ok());
    assert_eq!(bad.diagnostics[0].severity, DiagnosticSeverity::Error);
    assert!(bad.diagnostics[0].title.contains("Duplicate signal"));
}

#[test]
fn a_parent_reports_each_annotation_once() {
    let sources = [
        (PATH.to_owned(), BELL.to_owned()),
        (
            "child.pscript".to_owned(),
            "object Chime extends Bell\nend\n".to_owned(),
        ),
    ]
    .into();
    let package =
        engine_script::compile_package(&sources, &BehaviorRegistry::with_patina_defaults());
    assert_eq!(package.diagnostics.len(), 2, "{:?}", package.diagnostics);
    assert_eq!(
        engine_script::scene_play::check_scripts(&sources)
            .unwrap()
            .len(),
        2
    );
}
