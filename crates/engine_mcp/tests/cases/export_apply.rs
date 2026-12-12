//! Export attaches every resolved registered component it carries as Studio's Play and the
//! exported game's player load it (`ComponentDescriptor::attach`, from
//! `SceneDocument::instantiate`), into a scratch world it drops. A component that validates but
//! does not apply — a collider with no positive size inside the world's coordinate range — is
//! refused by preflight and the real export alike, in Play's words, before anything is written.
//! Validation reports it in Play's words, alike in both hosts (item 88).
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
        (MAIN, "2", 2, json!({"offset": [1e39, 0.0]})),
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

/// Settings export already judges through `component_files` keep export's own words, which
/// come first, beside another entity's collider that does not apply.
#[test]
fn exports_own_judgement_of_settings_comes_first_in_its_own_words() {
    let cases = [
        (
            "engine.audio_emitter_2d",
            json!({"near_px": 500.0, "far_px": 10.0}),
            "far_px must be finite and strictly greater than near_px",
        ),
        (
            "engine.particle_emitter_2d",
            json!({"lifetime_min_ticks": 30, "lifetime_max_ticks": 10}),
            "lifetime_max_ticks must be >= lifetime_min_ticks",
        ),
    ];
    for (component, value, want) in cases {
        let (_p, root) = with_component(MAIN, "2", component, value);
        edit_json(&root, MAIN, |m| {
            m["entities"]["1"]["components"][COLLIDER] = json!({"size": [0.0, 16.0]})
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
