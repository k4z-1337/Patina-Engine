//! Export judges every resolved registered component it carries by the registry's own
//! judgement (`ComponentDescriptor::validate_object`), the one validation reports and Studio's
//! Play and the exported game's player refuse by. A component the registry refuses is refused by
//! preflight (MCP `scene_export` with `dry_run`, and Studio's Export window) and the real export
//! alike, naming the entity and component, in the registry's words, before anything is written.
//! Export's own refusals come first, as before; audio, particle, rig and terrain settings it
//! judges in its entity loop are worded as Play words them (hub #2755).
use super::export_transforms::{export, studio_export};
use super::file_caps::edit_json;
use super::meadowbrook::open;
use super::preflight_files::studio_preflight;
use super::rename_prefab_references::{KIT, MAIN, with_prefabs};
use super::uncompilable_script::{export_error, mcp_problems, studio, studio_problems};
use serde_json::{Value, json};
use std::path::Path;

/// Meadowbrook with prefabs and `component` set to `value` in `file`: on entity `entity` of the
/// map, or in the guide kit's prefab file, which its instance (#12) resolves.
pub(super) fn with_component(
    file: &str,
    entity: &str,
    component: &str,
    value: Value,
) -> (tempfile::TempDir, std::path::PathBuf) {
    let (project, root) = with_prefabs();
    edit_json(&root, file, |m| {
        if file == KIT {
            m["components"][component] = value;
        } else {
            m["entities"][entity]["components"][component] = value;
        }
    });
    (project, root)
}

fn refusal(id: u64, component: &str, registry: &str) -> String {
    format!("Scene entity {id} component {component}: {registry}")
}

pub(super) fn play(root: &Path) -> Result<(), String> {
    studio(root)
        .start_play()
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// The game's copy of entity `id`'s `component`.
pub(super) fn carried(root: &Path, receipt: &Value, id: &str, component: &str) -> Value {
    let dir = root.join(receipt["directory"].as_str().unwrap());
    let game: Value =
        serde_json::from_slice(&std::fs::read(dir.join("assets/scene.json")).unwrap()).unwrap();
    game["scene"]["entities"][id]["components"][component].clone()
}

/// Wrong types, `null`, and unknown fields (which Play refuses through the same judgement) on
/// components export carries without a check of its own: on a map entity, in a prefab file
/// its instance resolves, and as an instance's override.
#[test]
fn a_component_the_registry_refuses_is_refused_before_anything_is_written() {
    let object =
        |c: &str| format!("Invalid value for `{c}.<root>`: component data must be a JSON object");
    let unknown = |f: &str, c: &str| format!("Unknown property `{f}` on component `{c}`");
    let cases: Vec<(&str, &str, u64, &str, Value, String)> = vec![
        (
            MAIN,
            "2",
            2,
            "engine.visibility",
            json!({"visible": "x"}),
            "Invalid value for `engine.visibility.visible`: expected a boolean".into(),
        ),
        (
            MAIN,
            "2",
            2,
            "engine.visibility",
            Value::Null,
            object("engine.visibility"),
        ),
        (
            MAIN,
            "2",
            2,
            "engine.visibility",
            json!({"wat": 1}),
            unknown("wat", "engine.visibility"),
        ),
        (
            MAIN,
            "2",
            2,
            "engine.name",
            json!({"value": 5}),
            "Invalid value for `engine.name.value`: expected a string".into(),
        ),
        (
            MAIN,
            "2",
            2,
            "sample.npc",
            json!({"display_name": 5}),
            "Invalid value for `sample.npc.display_name`: expected a string".into(),
        ),
        (
            MAIN,
            "2",
            2,
            "sample.npc",
            json!({"x_mood": 0.25}),
            unknown("x_mood", "sample.npc"),
        ),
        (
            MAIN,
            "2",
            2,
            "engine.render_layer",
            json!({"layer": "x"}),
            "Invalid value for `engine.render_layer.layer`: expected an integer".into(),
        ),
        (
            MAIN,
            "2",
            2,
            "engine.ysort",
            Value::Null,
            object("engine.ysort"),
        ),
        (
            MAIN,
            "2",
            2,
            "engine.point_light2d",
            json!({"radius": "x"}),
            "Invalid value for `engine.point_light2d.radius`: expected a number".into(),
        ),
        (
            MAIN,
            "2",
            2,
            "patina.behavior",
            json!({"asset": "behaviors/guide.pscript", "wat": 1}),
            unknown("wat", "patina.behavior"),
        ),
        (
            MAIN,
            "2",
            2,
            "engine.tweens",
            json!({"clips": {}, "wat": 1}),
            unknown("wat", "engine.tweens"),
        ),
        (
            MAIN,
            "2",
            2,
            "engine.audio_emitter_2d",
            json!({"wat": 1}),
            unknown("wat", "engine.audio_emitter_2d"),
        ),
        (
            KIT,
            "",
            12,
            "engine.name",
            json!({"value": 5}),
            "Invalid value for `engine.name.value`: expected a string".into(),
        ),
        (
            KIT,
            "",
            12,
            "engine.visibility",
            json!({"visible": "x"}),
            "Invalid value for `engine.visibility.visible`: expected a boolean".into(),
        ),
        (
            MAIN,
            "12",
            12,
            "engine.visibility",
            Value::Null,
            object("engine.visibility"),
        ),
        (
            MAIN,
            "12",
            12,
            "engine.name",
            json!({"value": 5}),
            "Invalid value for `engine.name.value`: expected a string".into(),
        ),
    ];
    for (file, entity, id, component, value, words) in cases {
        let (_p, root) = with_component(file, entity, component, value.clone());
        let (map, kit) = (
            std::fs::read(root.join(MAIN)).unwrap(),
            std::fs::read(root.join(KIT)).unwrap(),
        );
        let want = refusal(id, component, &words);
        let case = format!("{component} {value} on #{id}");
        let mut c = open(&root, true);
        assert_eq!(export_error(&mut c), Some(want.clone()), "{case}");
        assert_eq!(export(&mut c, "0", false)["message"], json!(want), "{case}");
        // Validation reports it as before: the registry's words, uncoded, alike in both hosts.
        let own = json!({"severity": "error", "entity": id.to_string(), "asset_ref": null, "message": words});
        let mcp = mcp_problems(&mut c);
        assert_eq!(mcp, std::slice::from_ref(&own), "{case}");
        drop(c);
        assert_eq!(studio_preflight(&root), Some(want.clone()), "{case}");
        assert_eq!(studio_export(&root), Err(want), "{case}");
        assert_eq!(studio_problems(&studio(&root)), mcp, "{case}");
        assert_eq!(
            play(&root),
            Err(words.clone()),
            "{case}: Play refuses as before"
        );
        assert!(
            !root.join("exports").exists(),
            "{case}: nothing is exported"
        );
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

/// Export's own refusals of a component keep their words, and come first: a behavior's
/// `params` that is not an object, tween clips that do not read, and an invalid transform, each
/// beside another entity's component the registry refuses.
#[test]
fn exports_own_refusals_come_first_in_their_own_words() {
    let cases = [
        (
            "patina.behavior",
            json!({"asset": "behaviors/guide.pscript", "params": "x"}),
            "Entity 2: Invalid value for `patina.behavior.params`: expected an object, got a string",
        ),
        (
            "engine.tweens",
            json!({"clips": "x"}),
            "Scene entity 2 has tween clips the game cannot play: Invalid value for `engine.tweens.clips`: invalid type: string \"x\", expected a map",
        ),
        (
            "engine.transform",
            json!({"xy": "bad"}),
            "Scene entity 2 has an engine.transform the game cannot place: Invalid value for `engine.transform.xy`: expected [x, y] float array",
        ),
    ];
    for (component, value, want) in cases {
        let (_p, root) = with_component(MAIN, "2", component, value);
        edit_json(&root, MAIN, |m| {
            m["entities"]["1"]["components"]["engine.visibility"] = json!({"visible": "x"})
        });
        let mut c = open(&root, true);
        assert_eq!(export_error(&mut c), Some(want.to_owned()), "{component}");
        assert_eq!(
            export(&mut c, "0", false)["message"],
            json!(want),
            "{component}"
        );
        drop(c);
        assert_eq!(
            studio_preflight(&root),
            Some(want.to_owned()),
            "{component}"
        );
    }
}

/// Good and empty components (every field defaults) and absent ones export as before in both
/// hosts, the game carrying the resolved component, and Play starts.
#[test]
fn good_empty_and_absent_components_export_as_before() {
    let cases = [
        (Some(json!({"visible": false})), json!({"visible": false})),
        (Some(json!({})), json!({"visible": true})),
        (None, Value::Null),
    ];
    for (value, game) in cases {
        let (_p, root) = with_prefabs();
        if let Some(v) = &value {
            edit_json(&root, MAIN, |m| {
                m["entities"]["2"]["components"]["engine.visibility"] = v.clone()
            });
        }
        let mut c = open(&root, true);
        assert_eq!(export_error(&mut c), None, "{value:?}");
        assert_eq!(mcp_problems(&mut c), Vec::<Value>::new(), "{value:?}");
        let receipt = export(&mut c, "0", false);
        assert_eq!(receipt["message"], Value::Null, "{value:?}");
        assert_eq!(
            carried(&root, &receipt, "2", "engine.visibility"),
            game,
            "{value:?}"
        );
        drop(c);
        assert_eq!(studio_preflight(&root), None, "{value:?}");
        let receipt = studio_export(&root).unwrap();
        assert_eq!(
            carried(&root, &receipt, "2", "engine.visibility"),
            game,
            "{value:?}"
        );
        assert_eq!(play(&root), Ok(()), "{value:?}");
    }
}

/// Fixing the component over MCP lets preflight pass and the export go through; undoing the
/// fix brings the refusal back.
#[test]
fn fixing_the_component_lets_the_export_go_through() {
    let (_p, root) = with_component(MAIN, "2", "engine.visibility", json!({"visible": "x"}));
    let mut c = open(&root, true);
    let want = refusal(
        2,
        "engine.visibility",
        "Invalid value for `engine.visibility.visible`: expected a boolean",
    );
    assert_eq!(export_error(&mut c), Some(want.clone()));
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Show Rowan","dry_run":false,"edits":[{
            "op":"component.set","entity":"2","component":"engine.visibility","field":"visible","value":true}]}),
        true,
    );
    assert_eq!(export(&mut c, "1", true)["message"], Value::Null);
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    let receipt = export(&mut c, "1", false);
    assert_eq!(receipt["message"], Value::Null);
    assert_eq!(
        carried(&root, &receipt, "2", "engine.visibility"),
        json!({"visible": true})
    );
    c.call("undo", json!({"expected_revision":"1"}), true);
    assert_eq!(export(&mut c, "2", true)["message"], json!(want));
}
