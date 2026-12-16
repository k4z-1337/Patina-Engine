//! A reused parameter name is legal, but only its own stable ID addresses it.
#![forbid(unsafe_code)]

use engine_scene::{
    ComponentRegistry, PrefabRegistry, SceneDocument, SceneEntityId, ValidationProblem,
    preview::{ProblemSeverity, SCRIPT_PARAM_INVALID, SCRIPT_PARAM_UNKNOWN},
};
use engine_script::scene_play::{check_scripts, param_validation};
use serde_json::{Value, json};
use std::collections::BTreeMap;

const RENAMED: &str = r#"object Lamp
  @id("speed")
  param velocity: Int = 1
  @id("enabled")
  param speed: Bool = false
end
"#;

fn validate(source: &str, params: Option<Value>) -> Vec<ValidationProblem> {
    let sources = BTreeMap::from([("lamp.pscript".to_owned(), source.to_owned())]);
    validate_package(&sources, params)
}

fn validate_package(
    sources: &BTreeMap<String, String>,
    params: Option<Value>,
) -> Vec<ValidationProblem> {
    let compiled = check_scripts(sources).unwrap();
    let mut registry = ComponentRegistry::with_engine_defaults();
    let mut prefabs = PrefabRegistry::new();
    engine_script::register_authoring(&mut registry, &mut prefabs);
    let mut behavior = json!({"asset":"lamp.pscript"});
    if let Some(params) = params {
        behavior["params"] = params;
    }
    let doc: SceneDocument = serde_json::from_value(json!({
        "schema_version":1, "name":"Test", "tile_size":16, "next_entity_id":8,
        "tile_layers":[], "entities":{"7":{"id":7,"components":{"patina.behavior":behavior}}}
    }))
    .unwrap();
    let mut problems = Vec::new();
    param_validation(
        &doc,
        &registry,
        &prefabs,
        &|path| compiled.get(path),
        &mut problems,
    );
    problems
}

#[test]
fn validation_warns_when_a_parameter_name_selects_another_field() {
    for params in [
        Some(json!({"speed":7})),
        None,
        Some(Value::Null),
        Some(json!({})),
    ] {
        let problems = validate(RENAMED, params);
        assert_eq!(problems.len(), 1, "{problems:?}");
        let p = &problems[0];
        assert_eq!(p.severity, ProblemSeverity::Warning);
        assert_eq!(p.code, Some("scene.script_param_shadowed"));
        assert_eq!(p.asset_ref.as_deref(), Some("lamp.pscript"));
        assert_eq!(p.entity, Some(SceneEntityId(7)));
        assert_eq!(
            p.message,
            "In `lamp.pscript`, the override key `speed` selects `velocity` by stable ID. To override the parameter named `speed`, use its own stable ID `enabled`."
        );
    }
}

#[test]
fn a_parent_can_own_the_stable_id_even_when_the_child_changes_the_default() {
    let sources = BTreeMap::from([
        (
            "base.pscript".into(),
            r#"object Base
  @id("speed")
  param velocity: Int = 1
end
"#
            .into(),
        ),
        (
            "lamp.pscript".into(),
            r#"object Lamp extends Base
  override param velocity: Int = 2
  @id("enabled")
  param speed: Bool = false
end
"#
            .into(),
        ),
    ]);
    assert_eq!(validate_package(&sources, None), validate(RENAMED, None));
}

#[test]
fn ordinary_names_self_ids_and_state_ids_do_not_shadow_parameters() {
    let source = r#"object Lamp
  param speed: Int = 1
  @id("enabled")
  param enabled: Bool = true
  @id("brightness")
  state level: Int = 0
  @id("intensity")
  param brightness: Int = 2
end
"#;
    assert!(
        validate(
            source,
            Some(json!({"speed": 4, "enabled": false, "brightness":3}))
        )
        .is_empty()
    );
}

#[test]
fn refused_overrides_keep_their_error_without_a_shadow_warning() {
    for (params, code) in [
        (json!({"speed":true}), SCRIPT_PARAM_INVALID),
        (json!({"speed":7,"velocity":true}), SCRIPT_PARAM_INVALID),
        (json!({"missing":1}), SCRIPT_PARAM_UNKNOWN),
    ] {
        let problems = validate(RENAMED, Some(params));
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert_eq!(problems[0].severity, ProblemSeverity::Error);
        assert_eq!(problems[0].code, Some(code));
    }
}

#[test]
fn a_shared_script_warns_once_at_its_first_valid_attachment() {
    let compiled = check_scripts(&BTreeMap::from([(
        "lamp.pscript".to_owned(),
        RENAMED.to_owned(),
    )]))
    .unwrap();
    let mut registry = ComponentRegistry::with_engine_defaults();
    let mut prefabs = PrefabRegistry::new();
    engine_script::register_authoring(&mut registry, &mut prefabs);
    // Entity 3 is refused, so the warning belongs to 5, the first valid attachment, not 9.
    let lamp = |params: Value| json!({"patina.behavior":{"asset":"lamp.pscript","params":params}});
    let doc: SceneDocument = serde_json::from_value(json!({
        "schema_version":1, "name":"Test", "tile_size":16, "next_entity_id":10, "tile_layers":[],
        "entities":{
            "3":{"id":3,"components":lamp(json!({"speed":"fast"}))},
            "5":{"id":5,"components":lamp(json!({}))},
            "9":{"id":9,"components":lamp(json!({"enabled":true}))}
        }
    }))
    .unwrap();
    let mut problems = Vec::new();
    param_validation(
        &doc,
        &registry,
        &prefabs,
        &|path| compiled.get(path),
        &mut problems,
    );
    let shadowed: Vec<_> = problems
        .iter()
        .filter(|p| p.code == Some("scene.script_param_shadowed"))
        .map(|p| p.entity)
        .collect();
    assert_eq!(shadowed, [Some(SceneEntityId(5))], "{problems:?}");
    let refused: Vec<_> = problems
        .iter()
        .filter(|p| p.severity == ProblemSeverity::Error)
        .map(|p| (p.entity, p.code))
        .collect();
    assert_eq!(
        refused,
        [(Some(SceneEntityId(3)), Some(SCRIPT_PARAM_INVALID))],
        "{problems:?}"
    );
}
