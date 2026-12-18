//! The check before Play (`engine_scene::dynamics::findings`) finds exactly what the solver
//! Studio's Play, MCP's `debug_session` and an exported game step drops, in its words.
#![cfg(feature = "dynamic-physics")]
use engine_core::{App, AppConfig, Time};
use engine_physics_rapier2d::{
    DynamicsIssues, DynamicsWorld, MAX_BODIES, MAX_JOINTS, Settings, step_dynamics,
};
use engine_scene::{ComponentRegistry, EntityRecord, PrefabRegistry, SceneDocument, dynamics};
use serde_json::{Value, json};

fn add(doc: &mut SceneDocument, components: Value) {
    let id = doc.allocate_entity_id();
    doc.entities.insert(
        id,
        EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            components: serde_json::from_value(components).unwrap(),
        },
    );
}

fn body(id: &str, xy: Option<[f32; 2]>) -> Value {
    let mut c = json!({"engine.rigid_body_2d": {"settings": {"id": id, "kind": "fixed",
        "collider": {"shape": {"kind": "box", "half": [1.0, 1.0]}}}}});
    if let Some(xy) = xy {
        c["engine.transform"] = json!({"xy": xy});
    }
    c
}

fn joint(id: &str, first: &str, second: &str) -> Value {
    json!({"engine.joint_2d": {"settings": {"id": id, "first": first, "second": second,
        "anchor_first": [0.0, 0.0], "anchor_second": [0.0, 0.0]}}})
}

/// What the solver reports after one step of `doc`, and what the check before Play finds.
fn both(doc: &SceneDocument) -> (Vec<String>, Vec<dynamics::Finding>) {
    let registry = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::default();
    let findings = dynamics::findings(doc, &registry, &prefabs);
    let mut app = App::new(AppConfig {
        worker_threads: Some(1),
        ..AppConfig::default()
    });
    doc.instantiate(&mut app.world, &registry, &prefabs)
        .unwrap();
    app.resources.insert(Time::new(60.0));
    app.resources
        .insert(DynamicsWorld::new(Settings::default()).unwrap());
    step_dynamics(&mut app.world, &mut app.resources);
    let mut issues = app.resources.get::<DynamicsIssues>().unwrap().0.clone();
    issues.sort();
    issues.dedup();
    (issues, findings)
}

fn words(findings: &[dynamics::Finding]) -> Vec<String> {
    let mut w: Vec<String> = findings.iter().map(|f| f.words.clone()).collect();
    w.sort();
    w.dedup();
    w
}

#[test]
fn every_body_and_hinge_the_solver_drops_is_found_before_play_in_its_words() {
    let mut doc = SceneDocument::new_template("Yard", 16);
    add(&mut doc, body("a", Some([0.0, 0.0])));
    add(&mut doc, body("twin", Some([10.0, 0.0])));
    add(&mut doc, body("twin", Some([20.0, 0.0])));
    add(&mut doc, body("nowhere", None));
    add(&mut doc, joint("j", "a", "twin"));
    add(&mut doc, joint("k", "nowhere", "a"));
    add(&mut doc, joint("dup", "a", "a2"));
    add(&mut doc, joint("dup", "a", "a2"));
    add(&mut doc, body("a2", Some([30.0, 0.0])));
    add(&mut doc, joint("fine", "a", "a2"));
    let (issues, findings) = both(&doc);
    assert_eq!(
        issues,
        vec![
            "duplicate body ID twin",
            "duplicate joint dup",
            "j: missing second joint endpoint",
            "k: missing first joint endpoint",
            "physics body nowhere has no transform",
        ]
    );
    assert_eq!(words(&findings), issues);
    let codes: Vec<(u64, &str, &str)> = findings
        .iter()
        .map(|f| (f.entity.0, f.code, f.path.as_str()))
        .collect();
    assert_eq!(
        codes,
        vec![
            (
                2,
                "dynamics.duplicate_body",
                "scene/entities/2/components/engine.rigid_body_2d/settings/id"
            ),
            (
                3,
                "dynamics.duplicate_body",
                "scene/entities/3/components/engine.rigid_body_2d/settings/id"
            ),
            (
                4,
                "dynamics.no_transform",
                "scene/entities/4/components/engine.transform"
            ),
            (
                5,
                "dynamics.missing_endpoint",
                "scene/entities/5/components/engine.joint_2d/settings/second"
            ),
            (
                6,
                "dynamics.missing_endpoint",
                "scene/entities/6/components/engine.joint_2d/settings/first"
            ),
            (
                7,
                "dynamics.duplicate_joint",
                "scene/entities/7/components/engine.joint_2d/settings/id"
            ),
            (
                8,
                "dynamics.duplicate_joint",
                "scene/entities/8/components/engine.joint_2d/settings/id"
            ),
        ]
    );
}

/// Past the solver's limit, the bodies last in ID order are refused, before Play as in it.
#[test]
fn bodies_past_the_solvers_limit_are_found_by_id_order() {
    let mut doc = SceneDocument::new_template("Crowd", 16);
    let n = MAX_BODIES + 2;
    // Entity order is the reverse of ID order, so the check must not count by entity. Apart on
    // a grid, so the step stays quick.
    for i in (0..n).rev() {
        let xy = [
            f32::from(u16::try_from(i % 64).unwrap()) * 8.0,
            f32::from(u16::try_from(i / 64).unwrap()) * 8.0,
        ];
        add(&mut doc, body(&format!("b{i:05}"), Some(xy)));
    }
    add(&mut doc, joint("last", "b00000", &format!("b{:05}", n - 1)));
    let (issues, findings) = both(&doc);
    let last = |k: u32| format!("b{:05}", n - k);
    assert_eq!(
        issues,
        vec![
            format!("invalid or duplicate body {}", last(2)),
            format!("invalid or duplicate body {}", last(1)),
            "last: missing second joint endpoint".to_owned(),
        ]
    );
    assert_eq!(words(&findings), issues);
    assert!(
        findings
            .iter()
            .filter(|f| f.code == "dynamics.too_many_bodies")
            .all(|f| f.expected == format!("at most {MAX_BODIES} bodies in one scene"))
    );
}

#[test]
fn a_scene_the_solver_stands_whole_has_no_findings() {
    let mut doc = SceneDocument::new_template("Fine", 16);
    add(&mut doc, body("a", Some([0.0, 0.0])));
    add(&mut doc, body("b", Some([40.0, 0.0])));
    add(&mut doc, joint("hinge", "a", "b"));
    let (issues, findings) = both(&doc);
    assert_eq!(issues, Vec::<String>::new());
    assert_eq!(findings, vec![]);
}

/// A body placed beyond the solver's range is refused, takes no place, and leaves a hinge to it
/// unattached, before Play as in it.
#[test]
fn a_body_placed_beyond_the_solvers_range_is_found_with_its_hinge() {
    let mut doc = SceneDocument::new_template("Far", 16);
    add(&mut doc, body("pin", Some([0.0, 0.0])));
    add(&mut doc, body("far", Some([2_000_000.0, 0.0])));
    add(&mut doc, joint("j", "pin", "far"));
    let (issues, findings) = both(&doc);
    assert_eq!(
        issues,
        vec![
            "invalid or duplicate body far",
            "j: missing second joint endpoint",
        ]
    );
    assert_eq!(words(&findings), issues);
    let paths: Vec<(&str, &str)> = findings.iter().map(|f| (f.code, f.path.as_str())).collect();
    assert_eq!(
        paths,
        vec![
            (
                "dynamics.out_of_range",
                "scene/entities/2/components/engine.transform/xy"
            ),
            (
                "dynamics.missing_endpoint",
                "scene/entities/3/components/engine.joint_2d/settings/second"
            ),
        ]
    );
    // Beyond f32's range the transform itself is refused (3D-1 #14, review 3-16.7): Play
    // cannot load it, so the solver never sees it.
    let mut huge = body("huge", None);
    huge["engine.transform"] = json!({"xy": [1e39, 0.0]});
    add(&mut doc, huge);
    let error = doc
        .instantiate(
            &mut engine_core::World::new(),
            &ComponentRegistry::with_engine_defaults(),
            &PrefabRegistry::default(),
        )
        .unwrap_err();
    assert_eq!(error.field_refusal().unwrap().detail.code(), "f32_overflow");
}

/// Past the solver's hinge limit, the hinges last in ID order are refused, before Play as in it;
/// a hinge that attaches nothing does not count.
#[test]
fn hinges_past_the_solvers_limit_are_found_by_id_order() {
    let mut doc = SceneDocument::new_template("Chain", 16);
    add(&mut doc, body("a", Some([0.0, 0.0])));
    add(&mut doc, body("b", Some([40.0, 0.0])));
    // One early hinge to nobody, which takes no place.
    add(&mut doc, joint("h00000", "a", "nobody"));
    let n = MAX_JOINTS + 1;
    for i in (1..=n).rev() {
        add(&mut doc, joint(&format!("h{i:05}"), "a", "b"));
    }
    let (issues, findings) = both(&doc);
    assert_eq!(
        issues,
        vec![
            "h00000: missing second joint endpoint".to_owned(),
            format!("h{n:05}: invalid or duplicate joint"),
        ]
    );
    assert_eq!(words(&findings), issues);
    assert_eq!(
        findings
            .iter()
            .filter(|f| f.code == "dynamics.too_many_joints")
            .count(),
        1
    );
}
