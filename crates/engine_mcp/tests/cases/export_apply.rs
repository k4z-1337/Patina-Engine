//! Export attaches every resolved registered component it carries as Studio's Play and the
//! exported game's player load it (`ComponentDescriptor::attach`, from
//! `SceneDocument::instantiate`), into a scratch world it drops. A component that validates but
//! does not apply — a collider with no positive size inside the world's coordinate range — is
//! refused by preflight and the real export alike, in Play's words, before anything is written.
//! Validation reports it in Play's words, alike in both hosts (item 88). Audio, particle, rig
//! and terrain settings export judges in its entity loop are refused there in the same words
//! (hub #2755).
use super::export_components::{carried, play, with_component};
use super::export_transforms::{export, studio_export};
use super::file_caps::edit_json;
use super::meadowbrook::open;
use super::preflight_files::studio_preflight;
use super::rename_prefab_references::{KIT, MAIN, with_prefabs};
use super::uncompilable_script::{export_error, mcp_problems, studio, studio_problems};
use serde_json::{Value, json};

const COLLIDER: &str = "engine.collider2d";
const NO_SIZE: &str = "Invalid value for `engine.collider2d.<apply>`: Expected a positive width and height within the world coordinate range";

fn refusal(id: u64) -> String {
    format!("Scene entity {id} component {COLLIDER}: {NO_SIZE}")
}

/// A zero, negative or out-of-range collider on a map entity, in a prefab file its instance
/// resolves, and as an instance's override.
#[test]
fn a_component_that_validates_but_does_not_apply_is_refused_before_anything_is_written() {
    let cases = [
        (MAIN, "2", 2, json!({"size": [0.0, 16.0]})),
        (MAIN, "2", 2, json!({"size": [-4.0, 16.0]})),
        (MAIN, "2", 2, json!({"offset": [1e30, 0.0]})),
        (KIT, "", 12, json!({"size": [0.0, 16.0]})),
        (MAIN, "12", 12, json!({"size": [16.0, 0.0]})),
    ];
    for (file, entity, id, value) in cases {
        let (_p, root) = with_component(file, entity, COLLIDER, value.clone());
        let (map, kit) = (
            std::fs::read(root.join(MAIN)).unwrap(),
            std::fs::read(root.join(KIT)).unwrap(),
        );
        let case = format!("{value} on #{id}");
        let mut c = open(&root, true);
        assert_eq!(export_error(&mut c), Some(refusal(id)), "{case}");
        assert_eq!(
            export(&mut c, "0", false)["message"],
            json!(refusal(id)),
            "{case}"
        );
        // Validation reports it in Play's words, alike in both hosts (item 88).
        let own = json!({"severity": "error", "entity": id.to_string(), "asset_ref": null,
            "message": NO_SIZE});
        assert_eq!(mcp_problems(&mut c), std::slice::from_ref(&own), "{case}");
        drop(c);
        assert_eq!(studio_preflight(&root), Some(refusal(id)), "{case}");
        assert_eq!(studio_export(&root), Err(refusal(id)), "{case}");
        assert_eq!(
            studio_problems(&studio(&root)),
            std::slice::from_ref(&own),
            "{case}"
        );
        assert_eq!(
            play(&root),
            Err(NO_SIZE.to_owned()),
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

/// Settings export judges in its entity loop (`component_files`: audio, particle, rig and
/// terrain) are refused there, as before, so they still come first beside another entity's
/// collider that does not apply, which the final pass refuses. They are refused in Play's
/// words after export's entity and component, as the collider is (hub #2755), so MCP's failure
/// points at the entity. Nothing is exported and the map is untouched.
#[test]
fn settings_export_judges_first_are_refused_first_in_plays_words() {
    let cases = [
        (
            "engine.audio_emitter_2d",
            json!({"near_px": 500.0, "far_px": 10.0}),
            "Invalid value for `engine.audio_emitter_2d.<apply>`: far_px must be finite and strictly greater than near_px",
        ),
        (
            "engine.particle_emitter_2d",
            json!({"lifetime_min_ticks": 30, "lifetime_max_ticks": 10}),
            "Invalid value for `engine.particle_emitter_2d.<apply>`: lifetime_max_ticks must be >= lifetime_min_ticks",
        ),
    ];
    for (component, value, play_words) in cases {
        let (_p, root) = with_component(MAIN, "2", component, value);
        edit_json(&root, MAIN, |m| {
            m["entities"]["1"]["components"][COLLIDER] = json!({"size": [0.0, 16.0]})
        });
        let map = std::fs::read(root.join(MAIN)).unwrap();
        let want = format!("Scene entity 2 component {component}: {play_words}");
        let mut c = open(&root, true);
        assert_eq!(export_error(&mut c), Some(want.clone()), "{component}");
        let refused = super::export_issues::refusal(&root, &mut c, "export_component_invalid");
        assert_eq!(refused["message"], want, "{component}");
        assert_eq!(refused["entity"], "2", "{component}");
        assert_eq!(refused["component"], component);
        assert!(refused["asset"].is_null());
        drop(c);
        assert_eq!(studio_preflight(&root), Some(want.clone()), "{component}");
        assert_eq!(studio_export(&root), Err(want), "{component}");
        assert!(
            !root.join("exports").exists(),
            "{component}: nothing exported"
        );
        assert_eq!(std::fs::read(root.join(MAIN)).unwrap(), map, "{component}");
    }
}

/// A value the fields of an audio, particle, rig or terrain component refuse, on a map entity
/// or in a prefab file, and a prefab file's rig or terrain with no settings: preflight and
/// export refuse it, in Studio and over MCP, in the words validation and Play give it, after
/// export's entity and component, where they gave `component_files`' own words before
/// (hub #2755). Nothing is
/// exported, and the map and prefab are untouched.
#[test]
fn values_their_fields_refuse_are_refused_by_export_in_plays_words() {
    let cases = [
        (
            MAIN,
            "2",
            2,
            "engine.particle_emitter_2d",
            json!({"lifetime_min_ticks": 0}),
            "Invalid value for `engine.particle_emitter_2d.lifetime_min_ticks`: value 0 is below minimum 1",
        ),
        (
            MAIN,
            "2",
            2,
            "engine.spline_terrain_2d",
            json!({"settings": {"points": []}}),
            "Invalid value for `engine.spline_terrain_2d.settings`: spline terrain requires 2..=128 control points",
        ),
        // Past the f32 range (3D-1 #14, review 3-16.7): refused by its field, not by apply.
        (
            MAIN,
            "2",
            2,
            COLLIDER,
            json!({"offset": [1e39, 0.0]}),
            "Invalid value for `engine.collider2d.offset`: item 0: value 1e+39 does not fit in an f32 (it would round to infinity)",
        ),
        (
            MAIN,
            "2",
            2,
            "engine.audio_emitter_2d",
            json!({"near_px": "x"}),
            "Invalid value for `engine.audio_emitter_2d.near_px`: expected a number",
        ),
        (
            KIT,
            "",
            12,
            "engine.audio_emitter_2d",
            json!({"near_px": "x"}),
            "Invalid value for `engine.audio_emitter_2d.near_px`: expected a number",
        ),
        (
            MAIN,
            "2",
            2,
            "engine.rig_2d",
            json!({"settings": {"bones": "x"}}),
            "Invalid value for `engine.rig_2d.settings`: invalid type: string \"x\", expected a sequence",
        ),
        // A prefab file's component is not filled with defaults: no settings reach the apply.
        (
            KIT,
            "",
            12,
            "engine.rig_2d",
            json!({}),
            "Invalid value for `engine.rig_2d.<apply>`: invalid type: null, expected struct Rig2dConfig",
        ),
        (
            KIT,
            "",
            12,
            "engine.spline_terrain_2d",
            json!({}),
            "Invalid value for `engine.spline_terrain_2d.<apply>`: invalid type: null, expected struct SplineTerrain2dConfig",
        ),
    ];
    for (file, entity, id, component, value, words) in cases {
        let (_p, root) = with_component(file, entity, component, value.clone());
        let (map, kit) = (
            std::fs::read(root.join(MAIN)).unwrap(),
            std::fs::read(root.join(KIT)).unwrap(),
        );
        let case = format!("{component} {value} in {file}#{entity}");
        let want = format!("Scene entity {id} component {component}: {words}");
        let mut own = json!({"severity": "error", "entity": id.to_string(), "asset_ref": null, "message": words});
        // A typed field refusal also carries its stable code.
        if words.contains("does not fit in an f32") {
            own["code"] = json!("f32_overflow");
        }
        let mut c = open(&root, true);
        assert_eq!(mcp_problems(&mut c), std::slice::from_ref(&own), "{case}");
        assert_eq!(export_error(&mut c), Some(want.clone()), "{case}");
        let refused = export(&mut c, "0", false);
        assert_eq!(
            (&refused["message"], &refused["path"]),
            (&json!(want), &json!(format!("scene/entities/{id}"))),
            "{case}"
        );
        drop(c);
        assert_eq!(studio_problems(&studio(&root)), [own], "{case}");
        assert_eq!(studio_preflight(&root), Some(want.clone()), "{case}");
        assert_eq!(studio_export(&root), Err(want), "{case}");
        assert_eq!(play(&root), Err(words.to_owned()), "{case}: Play's words");
        assert!(!root.join("exports").exists(), "{case}: nothing exported");
        assert_eq!(std::fs::read(root.join(MAIN)).unwrap(), map, "{case}");
        assert_eq!(std::fs::read(root.join(KIT)).unwrap(), kit, "{case}");
    }
}

/// Good and empty colliders (every field defaults) and absent ones export as before in both
/// hosts, the game carrying the resolved collider, and Play starts.
#[test]
fn good_empty_and_absent_colliders_export_as_before() {
    let cases = [
        (
            Some(json!({"size": [8.0, 8.0]})),
            json!({"offset": [0, 0], "sensor": false, "size": [8.0, 8.0]}),
        ),
        (
            Some(json!({})),
            json!({"offset": [0, 0], "sensor": false, "size": [16, 16]}),
        ),
        (None, Value::Null),
    ];
    for (value, game) in cases {
        let (_p, root) = with_prefabs();
        if let Some(v) = &value {
            edit_json(&root, MAIN, |m| {
                m["entities"]["2"]["components"][COLLIDER] = v.clone()
            });
        }
        let mut c = open(&root, true);
        assert_eq!(export_error(&mut c), None, "{value:?}");
        let receipt = export(&mut c, "0", false);
        assert_eq!(receipt["message"], Value::Null, "{value:?}");
        assert_eq!(carried(&root, &receipt, "2", COLLIDER), game, "{value:?}");
        drop(c);
        assert_eq!(studio_preflight(&root), None, "{value:?}");
        let receipt = studio_export(&root).unwrap();
        assert_eq!(carried(&root, &receipt, "2", COLLIDER), game, "{value:?}");
        assert_eq!(play(&root), Ok(()), "{value:?}");
    }
}

/// Fixing the collider over MCP lets preflight pass and the export go through; undoing the fix
/// brings the refusal back.
#[test]
fn fixing_the_collider_lets_the_export_go_through() {
    let (_p, root) = with_component(MAIN, "2", COLLIDER, json!({"size": [0.0, 16.0]}));
    let mut c = open(&root, true);
    assert_eq!(export_error(&mut c), Some(refusal(2)));
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Size the collider","dry_run":false,"edits":[{
            "op":"component.set","entity":"2","component":COLLIDER,"field":"size","value":[8.0, 16.0]}]}),
        true,
    );
    assert_eq!(export(&mut c, "1", true)["message"], Value::Null);
    let receipt = export(&mut c, "1", false);
    assert_eq!(receipt["message"], Value::Null);
    assert_eq!(
        carried(&root, &receipt, "2", COLLIDER)["size"],
        json!([8.0, 16.0])
    );
    c.call("undo", json!({"expected_revision":"1"}), true);
    assert_eq!(export(&mut c, "2", true)["message"], json!(refusal(2)));
}
