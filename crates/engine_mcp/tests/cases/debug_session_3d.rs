//! `debug_session` on a 3D map, over a real stdio server: the game Studio Play runs.
use super::renderer3d_controls::test_glb;
use super::{Client, Value, command, json};
use engine_scene::{
    ComponentRegistry, EntityRecord, PrefabRegistry, SceneDocument, SceneEntityId,
    prepare_play_scene_3d,
};
use std::path::Path;

pub(super) const YARD: &str = "yard.scene.json";
pub(super) const CRATE: &str = "models/crate.glb";
const NAME: &str = "engine.name";
const PLACE: &str = "engine.transform";
const MOTION: &str = "engine.linear_motion3d";

/// A camera (1), a light (2), a box that moves 6 m in 60 ticks (3), a crate (4), and an entity
/// that is nowhere (10).
pub(super) fn yard() -> SceneDocument {
    let mut doc = SceneDocument::new_3d("Yard");
    let turned =
        json!({"xy":[2.5, 4.0],"z":2.0,"rotation_xyzw":[0.0, 0.707_106_77, 0.0, 0.707_106_77]});
    for (id, components) in [
        (10, json!({NAME:{"value":"Note"}})),
        (
            1,
            json!({PLACE:{"xy":[0.0, 1.5],"z":5.0},"engine.camera3d":{}}),
        ),
        (2, json!({PLACE:turned,"engine.light3d":{}})),
        (
            3,
            json!({PLACE:{"xy":[0.0, 0.5],"z":0.0},"engine.mesh3d":{"source":"box"},
                   MOTION:{"delta_m":[6.0, 0.0, 0.0],"duration_ticks":60}}),
        ),
        (
            4,
            json!({PLACE:{"xy":[-2.0, 0.0],"z":0.0},"engine.mesh3d":{"source":"glb","glb":CRATE}}),
        ),
    ] {
        let id = SceneEntityId(id);
        let record = EntityRecord {
            id,
            prefab: None,
            components: serde_json::from_value(components).unwrap(),
            extra: Default::default(),
        };
        doc.entities.insert(id, record);
    }
    doc.next_entity_id = 11;
    doc
}

/// A project of `doc`, whose crate is drawn from `models/crate.glb`.
pub(super) fn project(doc: &SceneDocument) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    doc.save_to_path(&dir.path().join(YARD)).unwrap();
    std::fs::create_dir_all(dir.path().join("models")).unwrap();
    std::fs::write(dir.path().join(CRATE), test_glb(|_| {})).unwrap();
    dir
}

/// A server that may write and execute, whose journals would go to `data`.
pub(super) fn debugger(root: &Path, data: &Path, env: &[(&str, &str)]) -> Client {
    let mut cmd = command(root, YARD, true);
    cmd.arg("--execute").env("PATINA_DEBUG_DATA_ROOT", data);
    for (key, value) in env {
        cmd.env(key, value);
    }
    Client::launch(cmd)
}

fn run(c: &mut Client, args: Value) -> Value {
    c.call("debug_session", args, true)
}

fn refused(c: &mut Client, args: Value, code: &str, path: &str) -> Value {
    let error = c.call("debug_session", args.clone(), false);
    assert_eq!(
        (&error["code"], &error["path"]),
        (&json!(code), &json!(path)),
        "{args}: {error}"
    );
    for key in ["message", "expected", "got", "hint"] {
        assert!(!error[key].is_null(), "{args} lacks {key}: {error}");
    }
    error
}

fn digest(reply: &Value) -> String {
    let digest = reply["state_digest"].as_str().unwrap();
    assert_eq!(digest.len(), 64, "{reply}");
    digest.to_owned()
}

/// The digest at each of the first ticks of the map saved in `root`, from the engine itself.
fn digests(root: &Path, ticks: usize) -> Vec<String> {
    let registry = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::new();
    let doc = SceneDocument::load_from_path(&root.join(YARD)).unwrap();
    let ready = prepare_play_scene_3d(&doc, &registry, &prefabs, Some(root)).unwrap();
    let (mut preview, mut run) = ready.into_run();
    let mut all = vec![run.digest(&preview).unwrap()];
    for _ in 0..ticks {
        run.step(&mut preview).unwrap();
        all.push(run.digest(&preview).unwrap());
    }
    all
}

#[test]
fn a_3d_session_steps_scrubs_and_inspects_the_game_play_runs() {
    let (dir, data) = (project(&yard()), tempfile::tempdir().unwrap());
    let expected = digests(dir.path(), 61);
    let mut c = debugger(dir.path(), data.path(), &[]);
    let start = run(&mut c, json!({"op":"start"}));
    for (key, value) in [
        ("tick", json!(0)),
        ("hz", json!(60)),
        ("space", json!("3d")),
        ("warnings", json!([])),
        ("entity_count", json!(5)),
        ("frozen", json!(false)),
    ] {
        assert_eq!(start[key], value, "{key}: {start}");
    }
    assert_eq!(digest(&start), expected[0]);

    let half = run(&mut c, json!({"op":"step","ticks":30,"movement":[0.0,0.0]}));
    assert_eq!(digest(&half), expected[30]);
    assert_eq!((&half["tick"], &half["max_tick"]), (&json!(30), &json!(30)));
    let end = run(&mut c, json!({"op":"step","ticks":31}));
    assert_eq!(digest(&end), expected[61]);

    // Back, forward over the same ticks, and to the start.
    let back = run(&mut c, json!({"op":"scrub","tick":30}));
    assert_eq!(digest(&back), expected[30]);
    assert_eq!(
        (&back["tick"], &back["max_tick"], &back["frozen"]),
        (&json!(30), &json!(61), &json!(true))
    );
    assert_eq!(back["entities"], half["entities"]);
    let again = run(&mut c, json!({"op":"step"}));
    assert_eq!(digest(&again), expected[31]);
    assert_eq!(again["max_tick"], 31);
    refused(
        &mut c,
        json!({"op":"scrub","tick":32}),
        "invalid_arguments",
        "tick",
    );
    refused(&mut c, json!({"op":"scrub"}), "invalid_arguments", "tick");
    run(&mut c, json!({"op":"scrub","tick":30}));

    // Entities in the order of their numbers, in three dimensions.
    let seen = run(&mut c, json!({"op":"inspect","entity":"2"}));
    assert_eq!(digest(&seen), expected[30]);
    let entities = seen["entities"].as_array().unwrap();
    let ids: Vec<_> = entities.iter().map(|e| e["entity"].as_str()).collect();
    assert_eq!(
        ids,
        [Some("1"), Some("2"), Some("3"), Some("4"), Some("10")]
    );
    assert_eq!(entities[0]["position"], json!([0.0, 1.5, 5.0]));
    let x = entities[2]["position"][0].as_f64().unwrap();
    assert!((x - 3.0).abs() < 1e-4, "{seen}");
    assert_eq!(
        (&entities[4]["position"], &entities[4]["rotation_xyzw"]),
        (&Value::Null, &Value::Null)
    );
    let detail = &seen["entity_detail"];
    let stored = c.call("entity_get", json!({"entity":"2"}), true);
    for key in ["xy", "z"] {
        let (live, authored) = (&detail["components"][PLACE], &stored["components"][PLACE]);
        assert_eq!(live[key], authored[key], "{detail}");
    }
    let yaw = &detail["euler_yxz_deg"][PLACE]["rotation_xyzw"][0];
    assert!((yaw.as_f64().unwrap() - 90.0).abs() < 1e-3, "{detail}");
    refused(
        &mut c,
        json!({"op":"inspect","entity":"99"}),
        "unknown_entity",
        "entity",
    );

    for (op, frozen) in [("resume", false), ("freeze", true)] {
        assert_eq!(run(&mut c, json!({"op":op}))["frozen"], frozen);
    }
    let stop = run(&mut c, json!({"op":"stop"}));
    assert_eq!(
        (&stop["stopped"], &stop["session_id"]),
        (&json!(true), &start["session_id"])
    );
    let error = c.call("debug_session", json!({"op":"step"}), false);
    assert_eq!(error["code"], "no_debug_session");
    // Nothing was journalled or pinned.
    assert_eq!(std::fs::read_dir(data.path()).unwrap().count(), 0);
}

/// What only a 2D map has is refused by the argument that asks for it, before a tick runs.
#[test]
fn a_3d_session_refuses_2d_input_before_it_steps() {
    let (dir, data) = (project(&yard()), tempfile::tempdir().unwrap());
    let mut c = debugger(dir.path(), data.path(), &[]);
    run(&mut c, json!({"op":"start","hz":60}));
    let at = digest(&run(&mut c, json!({"op":"step","ticks":2})));
    run(&mut c, json!({"op":"scrub","tick":1}));
    let before = run(&mut c, json!({"op":"inspect"}));
    let until = |condition: Value| json!({"op":"step_until","condition":condition});
    let info = c.call("session_info", json!({}), true);
    let calls = info["unavailable"]["calls"].as_array().unwrap();
    let mut named = calls.iter().filter_map(Value::as_str);
    let listed = named.find(|s| s.starts_with("debug_session ")).unwrap();
    for (args, code, path) in [
        (
            json!({"op":"step","movement":[1.0,0.0]}),
            "space_unsupported",
            "movement",
        ),
        (json!({"op":"step","speed":0}), "space_unsupported", "speed"),
        (
            json!({"op":"step","entity":"3"}),
            "space_unsupported",
            "entity",
        ),
        (
            json!({"op":"step_until","movement":[0.0,-1.0],"condition":{"kind":"tick","tick":9}}),
            "space_unsupported",
            "movement",
        ),
        (
            json!({"op":"hit","entity":"3","position":[0.0,0.0],"kind":"melee","amount":1.0}),
            "space_unsupported",
            "op",
        ),
        (
            json!({"op":"capture","position":[0.0,0.0]}),
            "space_unsupported",
            "position",
        ),
        (
            json!({"op":"capture","entity":"99"}),
            "unknown_entity",
            "entity",
        ),
        // This one stands nowhere, so there is nothing to turn to.
        (
            json!({"op":"capture","entity":"10"}),
            "invalid_arguments",
            "entity",
        ),
        (
            until(json!({"kind":"enter_region","entity":"3","min":[0.0,0.0],"max":[1.0,1.0]})),
            "space_unsupported",
            "condition.kind",
        ),
        (
            until(json!({"kind":"event"})),
            "space_unsupported",
            "condition.kind",
        ),
        (
            until(json!({"kind":"tick"})),
            "invalid_arguments",
            "condition.tick",
        ),
        (json!({"op":"step_until"}), "invalid_arguments", "condition"),
        (
            until(json!({"kind":"field_change","entity":"99","component":PLACE,"field":"xy"})),
            "unknown_entity",
            "condition.entity",
        ),
        (
            until(
                json!({"kind":"field_change","entity":"3","component":"engine.collider2d","field":"size"}),
            ),
            "invalid_arguments",
            "condition.component",
        ),
        (
            until(
                json!({"kind":"field_change","entity":"3","component":PLACE,"field":"rotation_deg"}),
            ),
            "invalid_arguments",
            "condition.field",
        ),
        (
            json!({"op":"step","ticks":601}),
            "invalid_arguments",
            "ticks",
        ),
    ] {
        if code == "space_unsupported" {
            let word = path.strip_prefix("condition.").unwrap_or(path);
            assert!(listed.contains(word), "{path} is not in {listed}");
        }
        refused(&mut c, args, code, path);
    }
    assert_eq!(run(&mut c, json!({"op":"inspect"})), before);
    // The tick recorded after this one is still there.
    assert_eq!(digest(&run(&mut c, json!({"op":"scrub","tick":2}))), at);

    // A start that is refused leaves the session there was.
    for hz in [20, 240] {
        let error = refused(
            &mut c,
            json!({"op":"start","hz":hz}),
            "invalid_arguments",
            "hz",
        );
        assert_eq!(
            (&error["expected"], &error["got"]),
            (&json!(60), &json!(hz))
        );
    }
    assert_eq!(digest(&run(&mut c, json!({"op":"inspect"}))), at);
}

#[test]
fn a_3d_session_runs_until_a_tick_or_a_change() {
    let (dir, data) = (project(&yard()), tempfile::tempdir().unwrap());
    let expected = digests(dir.path(), 61);
    let mut c = debugger(dir.path(), data.path(), &[]);
    run(&mut c, json!({"op":"start"}));
    let until = |condition: Value, most: u32| json!({"op":"step_until","max_ticks":most,"condition":condition});
    let moved = json!({"kind":"field_change","entity":"3","component":PLACE,"field":"xy"});
    let reply = run(&mut c, until(moved.clone(), 5));
    assert_eq!(
        (
            &reply["matched"],
            &reply["tick"],
            &reply["ticks_run"],
            &reply["frozen"]
        ),
        (&json!(true), &json!(1), &json!(1), &json!(true))
    );
    assert_eq!(digest(&reply), expected[1]);
    let reply = run(&mut c, until(json!({"kind":"tick","tick":61}), 600));
    assert_eq!(
        (&reply["matched"], &reply["ticks_run"]),
        (&json!(true), &json!(60))
    );
    assert_eq!(digest(&reply), expected[61]);
    // The box has arrived, so its place changes no more.
    let reply = run(&mut c, until(moved, 5));
    assert_eq!(
        (&reply["matched"], &reply["tick"]),
        (&json!(false), &json!(66))
    );
}

/// A map that does not play is refused as every 3D door refuses it, and one that only lacks
/// light starts with a warning.
#[test]
fn a_3d_session_starts_what_play_starts() {
    let data = tempfile::tempdir().unwrap();
    let mut doc = yard();
    doc.entities.remove(&SceneEntityId(2));
    let dir = project(&doc);
    let mut c = debugger(dir.path(), data.path(), &[]);
    let start = run(&mut c, json!({"op":"start"}));
    assert_eq!(start["warnings"][0]["code"], "no_active_light", "{start}");
    assert_eq!(
        run(&mut c, json!({"op":"inspect"}))["warnings"],
        start["warnings"]
    );

    // The map loses its camera. The session that runs is of the map as it was.
    let edit = json!({"expected_revision":"0","label":"No camera","dry_run":false,
        "edits":[{"op":"component.remove","entity":"1","component":"engine.camera3d"}]});
    c.call("transaction_apply", edit, true);
    let error = refused(
        &mut c,
        json!({"op":"start"}),
        "no_active_camera",
        "scene/entities",
    );
    let shared = engine_scene::Play3dRefusal::no_active_camera().wire();
    for (key, value) in shared.as_object().unwrap() {
        assert_eq!(error[key], *value, "{key}: {error}");
    }
    let step = run(&mut c, json!({"op":"step"}));
    assert_eq!(step["session_id"], start["session_id"]);
    let found = c.call("scene_validate", json!({}), true);
    assert!(found.to_string().contains("no_active_camera"), "{found}");
    assert_eq!(std::fs::read_dir(data.path()).unwrap().count(), 0);
}

/// A component that cannot start is refused by its own code, entity and field, and a typed
/// refusal keeps the detail its hint speaks of.
#[test]
fn a_3d_start_names_the_broken_component() {
    let data = tempfile::tempdir().unwrap();
    let camera = "engine.camera3d";
    for (id, component, value, code, field, detail) in [
        (3, PLACE, None, "missing_transform", "", None),
        (
            3,
            PLACE,
            Some(json!({"xy":[0.0, 0.5],"z":99999.0})),
            "scene_field_invalid",
            "/z",
            Some("out_of_range"),
        ),
        (
            1,
            camera,
            Some(json!({"msaa_samples":3})),
            "scene_field_invalid",
            "/msaa_samples",
            Some("not_one_of"),
        ),
        (
            3,
            "engine.collider2d",
            Some(json!({})),
            "scene_field_invalid",
            "",
            Some("space_unsupported"),
        ),
        (
            1,
            camera,
            Some(json!({"lens":1})),
            "unknown_field",
            "/lens",
            None,
        ),
    ] {
        let mut doc = yard();
        let components = &mut doc.entities.get_mut(&SceneEntityId(id)).unwrap().components;
        components.remove(component);
        components.extend(value.map(|value| (component.to_owned(), value)));
        let dir = project(&doc);
        let mut c = debugger(dir.path(), data.path(), &[]);
        let path = format!("scene/entities/{id}/components/{component}{field}");
        let error = refused(&mut c, json!({"op":"start"}), code, &path);
        assert_eq!(error["entity"], id.to_string(), "{error}");
        assert_eq!(error["mutated"], false, "{error}");
        assert_eq!(error["detail"]["code"].as_str(), detail, "{error}");
        if detail.is_some() {
            assert_eq!(error["component"], component, "{error}");
        }
        if detail == Some("not_one_of") {
            assert!(error["detail"]["allowed"].is_array(), "{error}");
            assert_eq!(error["got"], 3, "{error}");
        }
    }
}

/// A session keeps the map and the models it started with, whatever happens to them after.
#[test]
fn a_3d_session_keeps_the_files_it_started_with() {
    let (dir, data) = (project(&yard()), tempfile::tempdir().unwrap());
    let model = dir.path().join(CRATE);
    let mut c = debugger(dir.path(), data.path(), &[]);
    let first = digest(&run(&mut c, json!({"op":"start"})));
    let fifth = digest(&run(&mut c, json!({"op":"step","ticks":5})));

    std::fs::write(
        &model,
        test_glb(|doc| doc["nodes"][0]["name"] = json!("Other")),
    )
    .unwrap();
    assert_eq!(digest(&run(&mut c, json!({"op":"scrub","tick":0}))), first);
    assert_eq!(digest(&run(&mut c, json!({"op":"step","ticks":5}))), fifth);
    let changed = digest(&run(&mut c, json!({"op":"start"})));
    assert_ne!(changed, first);

    std::fs::remove_file(&model).unwrap();
    let error = c.call("debug_session", json!({"op":"start"}), false);
    assert_eq!(
        (
            &error["code"],
            &error["entity"],
            &error["asset"],
            &error["mutated"]
        ),
        (
            &json!("glb_not_found"),
            &json!("4"),
            &json!(CRATE),
            &json!(false)
        ),
        "{error}"
    );
    assert_eq!(digest(&run(&mut c, json!({"op":"step"}))).len(), 64);
}

/// Without a GPU a capture says so. It never falls back to the 2D schematic.
#[test]
fn a_3d_capture_without_a_gpu_is_refused_plainly() {
    let (dir, data) = (project(&yard()), tempfile::tempdir().unwrap());
    let none = [("WGPU_BACKEND", "browser-webgpu")];
    let mut c = debugger(dir.path(), data.path(), &none);
    run(&mut c, json!({"op":"start"}));
    let error = c.call("debug_session", json!({"op":"capture"}), false);
    assert_eq!(error["code"], "capture_3d_unavailable", "{error}");
    assert_eq!(run(&mut c, json!({"op":"step"}))["tick"], 1);
}

/// A 2D session checks its whole condition before it steps, too.
#[test]
fn a_2d_condition_is_checked_before_a_tick_runs() {
    let (dir, data) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    super::initial()
        .save_to_path(&dir.path().join(YARD))
        .unwrap();
    let mut c = debugger(dir.path(), data.path(), &[]);
    let start = digest(&run(&mut c, json!({"op":"start"})));
    for (condition, path) in [
        (
            json!({"kind":"enter_region","min":[0.0,0.0],"max":[1.0,1.0]}),
            "condition.entity",
        ),
        (
            json!({"kind":"enter_region","entity":"1","min":[0.0,0.0]}),
            "condition",
        ),
        (
            json!({"kind":"field_change","entity":"1","component":PLACE}),
            "condition.field",
        ),
        (json!({"kind":"tick"}), "condition.tick"),
    ] {
        let args = json!({"op":"step_until","condition":condition});
        let error = c.call("debug_session", args, false);
        assert_eq!(
            (&error["code"], &error["path"]),
            (&json!("invalid_arguments"), &json!(path)),
            "{error}"
        );
        let now = run(&mut c, json!({"op":"inspect"}));
        assert_eq!((&now["tick"], digest(&now)), (&json!(0), start.clone()));
    }
}
