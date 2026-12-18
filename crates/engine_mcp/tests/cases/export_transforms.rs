//! Export judges each entity's resolved `engine.transform` by the registry's own judgement, the
//! one validation reports and Studio's Play and the exported game's player refuse by. A
//! transform that is there but invalid, or `null`, is refused by preflight (MCP `scene_export`
//! with `dry_run`, and Studio's Export window) and the real export alike, in the registry's
//! words, before anything is written. Good transforms, and entities with none, export as before.
use super::destruction::stub_players;
use super::file_caps::edit_json;
use super::meadowbrook::open;
use super::preflight_files::studio_preflight;
use super::rename_prefab_references::{MAIN, with_prefabs};
use super::uncompilable_script::{export_error, mcp_problems, studio, studio_problems};
use engine_sprite::project::export::{ExportTarget, export_scene};
use serde_json::{Value, json};
use std::path::Path;

const TRANSFORM: &str = "engine.transform";

/// Meadowbrook with prefabs, entity `entity`'s own transform set to `value` (`None` removes it).
fn with_transform(entity: &str, value: Option<Value>) -> (tempfile::TempDir, std::path::PathBuf) {
    let (project, root) = with_prefabs();
    edit_json(&root, MAIN, |m| {
        let comps = m["entities"][entity]["components"].as_object_mut().unwrap();
        match value {
            Some(v) => comps.insert(TRANSFORM.into(), v),
            None => comps.remove(TRANSFORM),
        };
    });
    (project, root)
}

pub(super) fn export(c: &mut super::Client, revision: &str, dry_run: bool) -> Value {
    c.rpc(
        "tools/call",
        json!({"name":"scene_export","arguments":
            {"expected_revision": revision, "target": "web", "dry_run": dry_run}}),
    )["result"]["structuredContent"]
        .clone()
}

/// Studio's real export of its open scene, as its Export window runs it, with a stand-in player.
pub(super) fn studio_export(root: &Path) -> Result<Value, String> {
    let players = tempfile::tempdir().unwrap();
    let env = stub_players(players.path());
    let web = &env
        .iter()
        .find(|(k, _)| *k == "PATINA_WEB_PLAYER")
        .unwrap()
        .1;
    let s = studio(root);
    export_scene(
        root,
        Some(""),
        &s.doc,
        &s.registry,
        &s.prefabs,
        ExportTarget::Web,
        web,
    )
    .map_err(|e| e.message)
}

/// Studio's real export of its open scene from the map's own folder, as its Export window runs
/// it (`StudioState::scene_folder`), with a stand-in player.
pub(super) fn studio_export_in_folder(root: &Path) -> Result<Value, String> {
    let players = tempfile::tempdir().unwrap();
    let env = stub_players(players.path());
    let web = &env
        .iter()
        .find(|(k, _)| *k == "PATINA_WEB_PLAYER")
        .unwrap()
        .1;
    let s = studio(root);
    export_scene(
        root,
        s.scene_folder().as_deref(),
        &s.doc,
        &s.registry,
        &s.prefabs,
        ExportTarget::Web,
        web,
    )
    .map_err(|e| e.message)
}

/// The transform the exported game carries for each of `ids`.
fn exported(root: &Path, receipt: &Value, ids: &[&str]) -> Vec<Value> {
    let dir = root.join(receipt["directory"].as_str().unwrap());
    let game: Value =
        serde_json::from_slice(&std::fs::read(dir.join("assets/scene.json")).unwrap()).unwrap();
    ids.iter()
        .map(|id| game["scene"]["entities"][id]["components"][TRANSFORM].clone())
        .collect()
}

fn refusal(id: u64, registry: &str) -> String {
    format!("Scene entity {id} has an engine.transform the game cannot place: {registry}")
}

/// Every transform the registry refuses, on an entity of its own and as a prefab instance's
/// override, with the registry's words for it.
fn invalid() -> Vec<(&'static str, u64, Value, &'static str)> {
    let root = "Invalid value for `engine.transform.<root>`: component data must be a JSON object";
    vec![
        (
            "2",
            2,
            json!({"xy": "bad"}),
            "Invalid value for `engine.transform.xy`: expected [x, y] float array",
        ),
        ("2", 2, Value::Null, root),
        ("2", 2, json!("here"), root),
        ("2", 2, json!([1.0, 2.0]), root),
        (
            "2",
            2,
            json!({"xy": [1.0]}),
            "Invalid value for `engine.transform.xy`: expected exactly 2 finite numbers [x, y]",
        ),
        (
            "2",
            2,
            json!({"scale_xy": [1.0, 1.0, 1.0]}),
            "Invalid value for `engine.transform.scale_xy`: expected exactly 2 finite numbers [x, y]",
        ),
        (
            "2",
            2,
            json!({"z": "up"}),
            "Invalid value for `engine.transform.z`: expected a number",
        ),
        (
            "2",
            2,
            json!({"rotation_deg": null}),
            "Invalid value for `engine.transform.rotation_deg`: expected a number",
        ),
        (
            "2",
            2,
            json!({"wat": 1}),
            "Unknown property `wat` on component `engine.transform`",
        ),
        ("12", 12, Value::Null, root),
        (
            "12",
            12,
            json!({"xy": "bad"}),
            "Invalid value for `engine.transform.xy`: expected [x, y] float array",
        ),
    ]
}

/// An invalid or null transform is refused by preflight and the real export in both hosts, in
/// the registry's words, and nothing is written: no export, and the map is as it was.
/// Validation reports it as before, alike in both hosts, and Studio's Play refuses it as before.
#[test]
fn an_invalid_or_null_transform_is_refused_before_anything_is_written() {
    for (entity, id, value, words) in invalid() {
        let (_p, root) = with_transform(entity, Some(value.clone()));
        let map = std::fs::read(root.join(MAIN)).unwrap();
        let want = refusal(id, words);
        let mut c = open(&root, true);
        assert_eq!(export_error(&mut c), Some(want.clone()), "{value}");
        assert_eq!(
            export(&mut c, "0", false)["message"],
            json!(want),
            "{value}"
        );
        let own = json!({"severity": "error", "entity": id.to_string(), "asset_ref": null,
            "message": words});
        let mcp = mcp_problems(&mut c);
        assert_eq!(mcp, std::slice::from_ref(&own), "{value}");
        drop(c);
        assert_eq!(studio_preflight(&root), Some(want.clone()), "{value}");
        assert_eq!(studio_export(&root), Err(want), "{value}");
        let mut s = studio(&root);
        assert_eq!(studio_problems(&s), mcp, "{value}");
        assert_eq!(
            s.start_play().map(|_| ()).map_err(|e| e.to_string()),
            Err(words.to_owned())
        );
        assert!(
            !root.join("exports").exists(),
            "{value}: nothing is exported"
        );
        assert_eq!(
            std::fs::read(root.join(MAIN)).unwrap(),
            map,
            "{value}: the map is untouched"
        );
    }
}

/// A position past the f32 range, which the game would hold as infinity, is refused by
/// preflight, export and Play in the registry's words, and validation reports it as an error
/// (3D-1 #14, review 3-16.7); nothing is written. Validation's bounds check still warns of the
/// infinite position as well.
#[test]
fn a_position_past_the_f32_range_is_refused_before_anything_is_written() {
    let words = "Invalid value for `engine.transform.xy`: item 0: value 1e+308 does not fit in an f32 (it would round to infinity)";
    let (_p, root) = with_transform("2", Some(json!({"xy": [1e308, 1e308]})));
    let map = std::fs::read(root.join(MAIN)).unwrap();
    let want = refusal(2, words);
    let mut c = open(&root, true);
    assert_eq!(export_error(&mut c), Some(want.clone()));
    assert_eq!(export(&mut c, "0", false)["message"], json!(want));
    let own = json!({"severity": "error", "entity": "2", "asset_ref": null, "message": words, "code": "f32_overflow"});
    let mcp = mcp_problems(&mut c);
    assert!(mcp.contains(&own), "{mcp:?}");
    drop(c);
    assert_eq!(studio_preflight(&root), Some(want.clone()));
    assert_eq!(studio_export(&root), Err(want));
    let mut s = studio(&root);
    assert_eq!(studio_problems(&s), mcp);
    assert_eq!(
        s.start_play().map(|_| ()).map_err(|e| e.to_string()),
        Err(words.to_owned())
    );
    assert!(!root.join("exports").exists());
    assert_eq!(std::fs::read(root.join(MAIN)).unwrap(), map);
}

/// A good transform, an empty one (every field defaults), and none at all export as before in
/// both hosts, the game carrying the resolved transform; a far-off position stays validation's
/// warning alone. Play starts.
#[test]
fn good_empty_and_absent_transforms_export_as_before() {
    let full = |x: f64, y: f64| json!({"xy": [x, y], "z": 0.0, "rotation_deg": 0.0, "scale_xy": [1.0, 1.0]});
    let cases = [
        (Some(json!({"xy": [1.0, 2.0]})), full(1.0, 2.0), Vec::new()),
        (Some(json!({})), full(0.0, 0.0), Vec::new()),
        (None, full(0.0, 0.0), Vec::new()),
        (
            Some(json!({"xy": [1e30, 1e30]})),
            full(1e30, 1e30),
            vec![json!(
                "Rowan (#2) is at (1000000015047466219876688855040, 1000000015047466219876688855040), outside map bounds (±1024 px)."
            )],
        ),
    ];
    for (value, game, messages) in cases {
        let (_p, root) = with_transform("2", value.clone());
        let mut c = open(&root, true);
        assert_eq!(export_error(&mut c), None, "{value:?}");
        let got: Vec<Value> = mcp_problems(&mut c)
            .iter()
            .map(|p| p["message"].clone())
            .collect();
        assert_eq!(got, messages, "{value:?}");
        let receipt = export(&mut c, "0", false);
        assert_eq!(receipt["message"], Value::Null, "{value:?}");
        let instance =
            json!({"xy": [-96.0, 32.0], "z": 0.0, "rotation_deg": 0.0, "scale_xy": [1.0, 1.0]});
        assert_eq!(
            exported(&root, &receipt, &["2", "12"]),
            [game.clone(), instance],
            "{value:?}"
        );
        drop(c);
        assert_eq!(studio_preflight(&root), None, "{value:?}");
        let receipt = studio_export(&root).unwrap();
        assert_eq!(exported(&root, &receipt, &["2"]), [game], "{value:?}");
        assert!(studio(&root).start_play().is_ok(), "{value:?}");
    }
}

/// Fixing the transform over MCP lets preflight pass and the export go through; undoing the fix
/// brings the refusal back.
#[test]
fn fixing_the_transform_lets_the_export_go_through() {
    let (_p, root) = with_transform("2", Some(json!({"xy": "bad"})));
    let mut c = open(&root, true);
    let want = refusal(
        2,
        "Invalid value for `engine.transform.xy`: expected [x, y] float array",
    );
    assert_eq!(export_error(&mut c), Some(want.clone()));
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","label":"Place Rowan","dry_run":false,"edits":[{
            "op":"component.set","entity":"2","component":TRANSFORM,"field":"xy","value":[8.0, 16.0]}]}),
        true,
    );
    assert_eq!(export(&mut c, "1", true)["message"], Value::Null);
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    let receipt = export(&mut c, "1", false);
    assert_eq!(receipt["message"], Value::Null);
    assert_eq!(
        exported(&root, &receipt, &["2"])[0]["xy"],
        json!([8.0, 16.0])
    );
    c.call("undo", json!({"expected_revision":"1"}), true);
    assert_eq!(export(&mut c, "2", true)["message"], json!(want));
}
