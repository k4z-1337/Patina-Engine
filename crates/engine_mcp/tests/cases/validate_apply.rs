//! Validation judges each resolved component as Play and an exported game load it
//! (`ComponentDescriptor::attach`, item 87), into a scratch world it drops: a component that
//! validates field by field but does not apply is reported on its entity in Play's words, alike
//! in Studio's Problems list and MCP `scene_validate`. Play and export refuse it as before.
use super::export_components::{carried, play, with_component};
use super::export_transforms::export;
use super::meadowbrook::open;
use super::preflight_files::studio_preflight;
use super::rename_prefab_references::{KIT, MAIN, with_prefabs};
use super::uncompilable_script::{export_error, mcp_problems, studio, studio_problems};
use serde_json::{Value, json};

fn apply(component: &str, reason: &str) -> String {
    format!("Invalid value for `{component}.<apply>`: {reason}")
}

/// Every class that validates but does not apply, on a map entity, in a prefab file its
/// instance resolves, and as an instance's override, with Play's words and export's refusal.
fn cases() -> Vec<(
    &'static str,
    &'static str,
    u64,
    &'static str,
    Value,
    String,
    String,
)> {
    let no_size = "Expected a positive width and height within the world coordinate range";
    let far = "far_px must be finite and strictly greater than near_px";
    let life = "lifetime_max_ticks must be >= lifetime_min_ticks";
    let collider = |id: u64| {
        format!(
            "Scene entity {id} component engine.collider2d: {}",
            apply("engine.collider2d", no_size)
        )
    };
    vec![
        (
            MAIN,
            "2",
            2,
            "engine.collider2d",
            json!({"size": [0.0, 16.0]}),
            apply("engine.collider2d", no_size),
            collider(2),
        ),
        (
            KIT,
            "",
            12,
            "engine.collider2d",
            json!({"size": [-4.0, 16.0]}),
            apply("engine.collider2d", no_size),
            collider(12),
        ),
        (
            MAIN,
            "12",
            12,
            "engine.collider2d",
            json!({"offset": [1e39, 0.0]}),
            apply("engine.collider2d", no_size),
            collider(12),
        ),
        (
            MAIN,
            "2",
            2,
            "engine.audio_emitter_2d",
            json!({"near_px": 500.0, "far_px": 10.0}),
            apply("engine.audio_emitter_2d", far),
            far.into(),
        ),
        (
            KIT,
            "",
            12,
            "engine.audio_emitter_2d",
            json!({"near_px": 500.0, "far_px": 10.0}),
            apply("engine.audio_emitter_2d", far),
            far.into(),
        ),
        (
            MAIN,
            "12",
            12,
            "engine.audio_emitter_2d",
            json!({"near_px": 500.0, "far_px": 10.0}),
            apply("engine.audio_emitter_2d", far),
            far.into(),
        ),
        (
            MAIN,
            "2",
            2,
            "engine.particle_emitter_2d",
            json!({"lifetime_min_ticks": 30, "lifetime_max_ticks": 10}),
            apply("engine.particle_emitter_2d", life),
            life.into(),
        ),
        (
            MAIN,
            "12",
            12,
            "engine.particle_emitter_2d",
            json!({"lifetime_min_ticks": 30, "lifetime_max_ticks": 10}),
            apply("engine.particle_emitter_2d", life),
            life.into(),
        ),
        // A prefab file's component is not filled with defaults, so one with no settings
        // reaches Play and export without them.
        (
            KIT,
            "",
            12,
            "engine.rig_2d",
            json!({}),
            apply(
                "engine.rig_2d",
                "invalid type: null, expected struct Rig2dConfig",
            ),
            "engine.rig_2d missing settings field".into(),
        ),
        (
            KIT,
            "",
            12,
            "engine.spline_terrain_2d",
            json!({}),
            apply(
                "engine.spline_terrain_2d",
                "invalid type: null, expected struct SplineTerrain2dConfig",
            ),
            "engine.spline_terrain_2d missing settings field".into(),
        ),
    ]
}

/// Each is reported once, on its entity, as an error, word for word alike in both hosts; Play
/// and export refuse it as before; and validating writes nothing.
#[test]
fn a_component_that_does_not_apply_is_reported_alike_in_both_hosts() {
    for (file, entity, id, component, value, words, refused) in cases() {
        let (_p, root) = with_component(file, entity, component, value.clone());
        let (map, kit) = (
            std::fs::read(root.join(MAIN)).unwrap(),
            std::fs::read(root.join(KIT)).unwrap(),
        );
        let case = format!("{component} {value} in {file}#{entity}");
        let own = json!({"severity": "error", "entity": id.to_string(), "asset_ref": null, "message": words});
        let mut c = open(&root, true);
        assert_eq!(mcp_problems(&mut c), std::slice::from_ref(&own), "{case}");
        assert_eq!(
            export_error(&mut c),
            Some(refused.clone()),
            "{case}: export refuses as before"
        );
        drop(c);
        let s = studio(&root);
        assert_eq!(studio_problems(&s), std::slice::from_ref(&own), "{case}");
        assert_eq!(studio_preflight(&root), Some(refused), "{case}");
        assert_eq!(play(&root), Err(words), "{case}: Play refuses as before");
        assert_eq!(
            std::fs::read(root.join(MAIN)).unwrap(),
            map,
            "{case}: the map is untouched"
        );
        assert_eq!(
            std::fs::read(root.join(KIT)).unwrap(),
            kit,
            "{case}: the prefab is untouched"
        );
    }
}

/// A value its fields already refuse keeps the registry's problem alone, in its words: the
/// apply is not reached, so nothing is reported twice.
#[test]
fn a_value_its_fields_refuse_keeps_its_own_problem_alone() {
    let cases = [
        (
            "engine.particle_emitter_2d",
            json!({"lifetime_min_ticks": 0}),
            "Invalid value for `engine.particle_emitter_2d.lifetime_min_ticks`: value 0 is below minimum 1",
        ),
        (
            "engine.spline_terrain_2d",
            json!({"settings": {"points": []}}),
            "Invalid value for `engine.spline_terrain_2d.settings`: spline terrain requires 2..=128 control points",
        ),
        (
            "engine.visibility",
            json!({"visible": "x"}),
            "Invalid value for `engine.visibility.visible`: expected a boolean",
        ),
    ];
    for (component, value, words) in cases {
        let (_p, root) = with_component(MAIN, "2", component, value);
        let own = json!({"severity": "error", "entity": "2", "asset_ref": null, "message": words});
        let mut c = open(&root, true);
        assert_eq!(
            mcp_problems(&mut c),
            std::slice::from_ref(&own),
            "{component}"
        );
        drop(c);
        assert_eq!(studio_problems(&studio(&root)), [own], "{component}");
    }
}

/// Good, empty (every field defaults on a map entity) and absent components stay clean in both
/// hosts, and Play starts.
#[test]
fn good_empty_and_absent_components_stay_clean() {
    let cases = [
        ("engine.collider2d", Some(json!({"size": [8.0, 8.0]}))),
        ("engine.collider2d", Some(json!({}))),
        (
            "engine.audio_emitter_2d",
            Some(json!({"near_px": 10.0, "far_px": 500.0})),
        ),
        ("engine.particle_emitter_2d", Some(json!({}))),
        ("engine.rig_2d", Some(json!({}))),
        ("engine.collider2d", None),
    ];
    for (component, value) in cases {
        let (_p, root) = match &value {
            Some(v) => with_component(MAIN, "2", component, v.clone()),
            None => with_prefabs(),
        };
        let mut c = open(&root, true);
        assert_eq!(
            mcp_problems(&mut c),
            Vec::<Value>::new(),
            "{component} {value:?}"
        );
        drop(c);
        assert_eq!(
            studio_problems(&studio(&root)),
            Vec::<Value>::new(),
            "{component} {value:?}"
        );
        assert_eq!(play(&root), Ok(()), "{component} {value:?}");
    }
}

/// Fixing the component over MCP clears the problem in both hosts, and Play and export then go
/// through; undoing the fix brings the problem back.
#[test]
fn fixing_the_component_clears_the_problem_and_play_and_export_go_through() {
    let (_p, root) = with_component(
        MAIN,
        "2",
        "engine.audio_emitter_2d",
        json!({"near_px": 500.0, "far_px": 10.0}),
    );
    let words = apply(
        "engine.audio_emitter_2d",
        "far_px must be finite and strictly greater than near_px",
    );
    let own = json!({"severity": "error", "entity": "2", "asset_ref": null, "message": words});
    let mut c = open(&root, true);
    assert_eq!(mcp_problems(&mut c), std::slice::from_ref(&own));
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Hear the bell farther","dry_run":false,"edits":[{
            "op":"component.set","entity":"2","component":"engine.audio_emitter_2d","field":"far_px","value":900.0}]}),
        true,
    );
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    c.call("scene_save", json!({"expected_revision":"1"}), true);
    assert_eq!(studio_problems(&studio(&root)), Vec::<Value>::new());
    assert_eq!(play(&root), Ok(()));
    let receipt = export(&mut c, "1", false);
    assert_eq!(receipt["message"], Value::Null);
    assert_eq!(
        carried(&root, &receipt, "2", "engine.audio_emitter_2d")["far_px"],
        json!(900.0)
    );
    c.call("undo", json!({"expected_revision":"1"}), true);
    assert_eq!(mcp_problems(&mut c), [own]);
}
