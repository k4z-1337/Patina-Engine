#![cfg(not(target_family = "wasm"))]
use engine_mcp::Permissions;
use engine_scene::{
    ComponentDescriptor, ComponentRegistry, EntityRecord, FieldKind, FieldSpec, PrefabDocument,
    SceneDocument,
    registry::{EditPolicy, FieldDetail, Spaces},
};
use serde_json::{Value, json};
use std::path::Path;

/// This type belongs to the test game. The MCP server has no knowledge of its component or fields.
struct Charges(u8);
fn charges_descriptor() -> ComponentDescriptor {
    static FIELDS: &[FieldSpec] = &[FieldSpec {
        name: "remaining",
        label: "Remaining",
        tooltip: "Lantern charges before refilling.",
        category: "Equipment",
        default_value: || json!(4),
        step: Some(1.0),
        hidden: false,
        kind: FieldKind::Int {
            min: Some(0),
            max: Some(12),
        },
        ..FieldSpec::BASE
    }];
    ComponentDescriptor {
        stable_id: "fixture.charges",
        display_name: "Lantern charges",
        category: "Equipment",
        fields: FIELDS,
        default_json: || json!({"remaining":4}),
        serialize_entity: |world, entity| {
            world
                .get::<&Charges>(entity)
                .ok()
                .map(|c| json!({"remaining":c.0}))
        },
        apply_to_entity: |world, entity, object| {
            let count = object["remaining"]
                .as_u64()
                .and_then(|n| u8::try_from(n).ok())
                .ok_or("Invalid lantern charge count")?;
            world
                .insert_one(entity, Charges(count))
                .map_err(|e| e.to_string())
        },
        ..ComponentDescriptor::BASE
    }
}
#[test]
fn custom_game_type_flows_through_discovery_docs_validation_history_and_readback() {
    let temp = tempfile::tempdir().unwrap();
    let scene = Path::new("map.scene.json");
    let mut doc = SceneDocument::new_template("Cave", 16);
    let id = doc.allocate_entity_id();
    doc.entities.insert(
        id,
        EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            components: Default::default(),
        },
    );
    doc.save_to_path(&temp.path().join(scene)).unwrap();
    let mut registry = ComponentRegistry::with_engine_defaults();
    registry.register(charges_descriptor());
    let set = |value: u32, dry_run: bool| json!({"label":"Fill lantern","expected_revision":"0","dry_run":dry_run,"edits":[{"op":"component.set","entity":id.0.to_string(),"component":"fixture.charges","field":"remaining","value":value}]});
    let read = json!({"entity":id.0.to_string()});
    let params = [
        ("schema_describe", json!({})),
        ("schema_describe", json!({"component":"fixture.charges"})),
        ("docs_search", json!({"query":"lantern"})),
        ("transaction_apply", set(13, true)),
        ("transaction_apply", set(7, true)),
        ("entity_get", read.clone()),
        ("transaction_apply", set(7, false)),
        ("entity_get", read.clone()),
        ("undo", json!({"expected_revision":"1"})),
        ("entity_get", read),
        ("tool_search", json!({"name":"entity_get"})),
    ];
    let mut input = vec![
        json!({"jsonrpc":"2.0","method":"initialize","id":"init","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"test-game","version":"1"}}}),
        json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
    ];
    for (id, (name, args)) in params.into_iter().enumerate() {
        input.push(json!({"jsonrpc":"2.0","method":"tools/call","id":u32::try_from(id).unwrap(),"params":{"name":name,"arguments":args}}));
    }
    let stream = input.iter().map(|v| format!("{v}\n")).collect::<String>();
    let mut output = Vec::new();
    engine_mcp::serve_scene(
        temp.path(),
        scene,
        true,
        registry,
        stream.as_bytes(),
        &mut output,
    )
    .unwrap();
    let replies = std::str::from_utf8(&output)
        .unwrap()
        .lines()
        .skip(1)
        .map(|l| serde_json::from_str::<Value>(l).unwrap()["result"].clone())
        .collect::<Vec<_>>();
    let data = |i: usize| &replies[i]["structuredContent"];
    assert!(
        data(0)["components"]
            .as_array()
            .unwrap()
            .contains(&json!("fixture.charges"))
    );
    assert_eq!(
        data(1)["fields"][0]["schema"],
        json!({"type":"integer","minimum":0,"maximum":12})
    );
    assert_eq!(data(2)["matches"][0]["field"], "remaining");
    assert_eq!(replies[3]["isError"], true);
    assert_eq!(data(3)["expected"]["maximum"], 12);
    assert_eq!(data(3)["got"], 13);
    assert_eq!(data(3)["alternatives"], json!([{"minimum":0,"maximum":12}]));
    assert_eq!(
        data(3)["repair"],
        json!({"tool":"schema_describe","arguments":{"component":"fixture.charges"}})
    );
    assert_eq!(data(3)["mutated"], false);
    assert_eq!(data(4)["revision"], "0");
    assert!(data(4)["changes"][0].get("before").is_none());
    assert_eq!(data(5)["components"], json!({}));
    assert_eq!(data(6)["revision"], "1");
    assert_eq!(data(7)["components"]["fixture.charges"]["remaining"], 7);
    assert_eq!(data(8)["label"], "Fill lantern");
    assert_eq!(data(9)["components"], json!({}));
    assert_eq!(data(10)["matches"][0]["name"], "entity_get");
    assert_eq!(data(10)["matches"][0]["annotations"]["readOnlyHint"], true);
}

/// Runs `calls` (tool name, arguments) on one writable stdio session over `scene` in `root`,
/// returning each reply's `(isError, structuredContent)`.
/// Prefab draft revisions come from one counter for the whole process (engine_scene's
/// `drafts::prefab::NEXT_REVISION`), so the tests that open prefabs hold this lock and start
/// from [`next_prefab_revision`] instead of assuming the counter is fresh.
static PREFAB_DRAFTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The revision the next opened prefab draft gets: a throwaway read takes the one before it.
/// Call with [`PREFAB_DRAFTS`] held.
fn next_prefab_revision(
    root: &Path,
    scene: &Path,
    registry: ComponentRegistry,
    prefab: &str,
) -> impl Fn(u64) -> String {
    let probe = session(
        root,
        scene,
        registry,
        &[("prefab_read", json!({"path":prefab}))],
    );
    assert!(!probe[0].0, "{}", probe[0].1);
    let taken: u64 = probe[0].1["revision"].as_str().unwrap().parse().unwrap();
    move |k| taken.checked_add(k).unwrap().to_string()
}

fn session(
    root: &Path,
    scene: &Path,
    registry: ComponentRegistry,
    calls: &[(&str, Value)],
) -> Vec<(bool, Value)> {
    let write = Permissions {
        write: true,
        execute: false,
    };
    session_with(root, scene, write, registry, calls)
}

/// [`session`] with the owner's `permissions` (execute, for `debug_session`).
fn session_with(
    root: &Path,
    scene: &Path,
    permissions: Permissions,
    registry: ComponentRegistry,
    calls: &[(&str, Value)],
) -> Vec<(bool, Value)> {
    let mut input = vec![
        json!({"jsonrpc":"2.0","method":"initialize","id":"init","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"test-game","version":"1"}}}),
        json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
    ];
    for (id, (name, args)) in calls.iter().enumerate() {
        input.push(json!({"jsonrpc":"2.0","method":"tools/call","id":u32::try_from(id).unwrap(),"params":{"name":name,"arguments":args}}));
    }
    let stream = input.iter().map(|v| format!("{v}\n")).collect::<String>();
    let mut output = Vec::new();
    engine_mcp::serve_with_permissions(
        root,
        scene,
        permissions,
        registry,
        stream.as_bytes(),
        &mut output,
    )
    .unwrap();
    std::str::from_utf8(&output)
        .unwrap()
        .lines()
        .skip(1)
        .map(|l| {
            let reply = serde_json::from_str::<Value>(l).unwrap()["result"].clone();
            (reply["isError"] == true, reply["structuredContent"].clone())
        })
        .collect()
}

/// A test game's 3D-style component: fields of each 3D-1 kind, bounded and not. The MCP server
/// has no knowledge of it.
fn flight_descriptor() -> ComponentDescriptor {
    static FIELDS: &[FieldSpec] = &[
        FieldSpec {
            name: "offset",
            label: "Offset",
            tooltip: "Glider offset from its perch.",
            category: "Flight",
            default_value: || json!([0.0, 0.0]),
            step: Some(1.0),
            hidden: false,
            kind: FieldKind::BoundedVec2 {
                min: Some(-100.0),
                max: Some(100.0),
            },
            ..FieldSpec::BASE
        },
        FieldSpec {
            name: "velocity",
            label: "Velocity",
            tooltip: "Glider velocity in metres per second.",
            category: "Flight",
            default_value: || json!([0.0, 0.0, 0.0]),
            step: Some(0.1),
            hidden: false,
            kind: FieldKind::Vec3 {
                min: Some(-50.0),
                max: Some(50.0),
            },
            ..FieldSpec::BASE
        },
        FieldSpec {
            name: "heading",
            label: "Heading",
            tooltip: "Glider heading as a unit quaternion.",
            category: "Flight",
            default_value: || json!([0.0, 0.0, 0.0, 1.0]),
            step: None,
            hidden: false,
            kind: FieldKind::Quat,
            ..FieldSpec::BASE
        },
        FieldSpec {
            name: "drift",
            label: "Drift",
            tooltip: "Unbounded glider drift.",
            category: "Flight",
            default_value: || json!([0.0, 0.0]),
            step: None,
            hidden: false,
            kind: FieldKind::Vec2,
            ..FieldSpec::BASE
        },
        FieldSpec {
            name: "gust",
            label: "Gust",
            tooltip: "Unbounded wind gust on the glider.",
            category: "Flight",
            default_value: || json!([0.0, 0.0, 0.0]),
            step: None,
            hidden: false,
            kind: FieldKind::Vec3 {
                min: None,
                max: None,
            },
            ..FieldSpec::BASE
        },
    ];
    ComponentDescriptor {
        stable_id: "fixture.flight",
        display_name: "Glider flight",
        category: "Flight",
        fields: FIELDS,
        default_json: || json!({"offset":[0.0,0.0],"velocity":[0.0,0.0,0.0],"heading":[0.0,0.0,0.0,1.0],"drift":[0.0,0.0],"gust":[0.0,0.0,0.0]}),
        serialize_entity: |_, _| None,
        apply_to_entity: |_, _, _| Ok(()),
        ..ComponentDescriptor::BASE
    }
}

/// BoundedVec2, Vec3 and Quat fields of a game component are discoverable, settable, previewed,
/// read back and undone over MCP, and refused with typed detail (code, path to the axis,
/// expected schema, the JSON sent), changing nothing, with zero MCP code for the component.
#[test]
fn three_d_field_kinds_flow_through_discovery_validation_history_and_readback() {
    let temp = tempfile::tempdir().unwrap();
    let scene = Path::new("map.scene.json");
    let mut doc = SceneDocument::new_template("Sky", 16);
    let id = doc.allocate_entity_id();
    doc.entities.insert(
        id,
        EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            components: Default::default(),
        },
    );
    doc.save_to_path(&temp.path().join(scene)).unwrap();
    let mut registry = ComponentRegistry::with_engine_defaults();
    registry.register(flight_descriptor());
    let e = id.0.to_string();
    let set = |rev: &str, dry_run: bool, edits: Value| json!({"label":"Trim glider","expected_revision":rev,"dry_run":dry_run,"edits":edits});
    let edit = |field: &str, value: Value| json!({"op":"component.set","entity":e,"component":"fixture.flight","field":field,"value":value});
    let good = json!([
        edit("offset", json!([-100.0, 100.0])),
        edit("velocity", json!([1.5, -2.0, 50.0])),
        edit("heading", json!([0.0, 0.0, -0.6, 0.8])),
    ]);
    let read = json!({"entity":e});
    let calls = [
        ("schema_describe", json!({"component":"fixture.flight"})),
        ("docs_search", json!({"query":"glider heading"})),
        (
            "transaction_apply",
            set(
                "0",
                true,
                json!([edit("velocity", json!([0.0, 0.0, 60.0]))]),
            ),
        ),
        (
            "transaction_apply",
            set(
                "0",
                true,
                json!([edit("heading", json!([0.0, 0.0, 0.0, 2.0]))]),
            ),
        ),
        (
            "transaction_apply",
            set("0", true, json!([edit("drift", json!([1e39, 0.0]))])),
        ),
        (
            "transaction_apply",
            set("0", true, json!([edit("offset", json!([1.0, 2.0, 3.0]))])),
        ),
        ("transaction_apply", set("0", true, good.clone())),
        ("entity_get", read.clone()),
        ("transaction_apply", set("0", false, good)),
        ("entity_get", read.clone()),
        ("undo", json!({"expected_revision":"1"})),
        ("entity_get", read.clone()),
        ("redo", json!({"expected_revision":"2"})),
        ("entity_get", read),
        (
            "transaction_apply",
            set(
                "3",
                true,
                json!([{"op":"entity.spawn","position":[0.0,0.0],
            "components":{"fixture.flight":{"velocity":[0.0, 0.0, -99.0]}}}]),
            ),
        ),
    ];
    let replies = session(temp.path(), scene, registry, &calls);
    let data = |i: usize| &replies[i].1;
    // Discover: each kind's schema form.
    let fields = data(0)["fields"].as_array().unwrap();
    let schema = |key: &str| fields.iter().find(|f| f["key"] == key).unwrap()["schema"].clone();
    assert_eq!(
        schema("offset"),
        json!({"type":"array","items":{"type":"number","minimum":-100.0,"maximum":100.0},"minItems":2,"maxItems":2})
    );
    assert_eq!(
        schema("velocity"),
        json!({"type":"array","items":{"type":"number","minimum":-50.0,"maximum":50.0},"minItems":3,"maxItems":3})
    );
    assert_eq!(
        schema("heading"),
        json!({"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4,
            "x-patina-quat":{"order":"xyzw","squared_norm_tolerance":0.0001}})
    );
    assert_eq!(
        schema("drift"),
        json!({"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2})
    );
    assert!(
        data(1)["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["field"] == "heading"),
        "{}",
        data(1)
    );
    // Validate: typed refusals, each pointing at the axis the agent sent, nothing changed.
    for (i, code, path, axis, got) in [
        (
            2,
            "out_of_range",
            "edits[0].fixture.flight.velocity[2]",
            json!(2),
            json!(60.0),
        ),
        (
            3,
            "quat_not_unit",
            "edits[0].fixture.flight.heading",
            Value::Null,
            json!([0.0, 0.0, 0.0, 2.0]),
        ),
        (
            4,
            "f32_overflow",
            "edits[0].fixture.flight.drift[0]",
            json!(0),
            json!(1e39),
        ),
    ] {
        let (is_error, d) = &replies[i];
        assert!(is_error, "{d}");
        assert_eq!(d["code"], "invalid_edit", "{d}");
        assert_eq!(d["detail"]["code"], code, "{d}");
        assert_eq!(d["path"], path, "{d}");
        assert_eq!(d["axis"], axis, "{d}");
        assert_eq!(d["got"], got, "{d}");
        assert_eq!(d["component"], "fixture.flight", "{d}");
        assert!(d["expected"].is_object(), "{d}");
        assert!(!d["hint"].as_str().unwrap().is_empty(), "{d}");
        assert_eq!(d["mutated"], false, "{d}");
    }
    assert_eq!(
        data(2)["detail"],
        json!({"code":"out_of_range","min":-50.0,"max":50.0})
    );
    assert_eq!(data(2)["expected"], schema("velocity"));
    assert_eq!(data(3)["detail"]["after_f32"], false);
    assert_eq!(data(3)["detail"]["squared_norm"], 4.0);
    // A wrong shape stays the legacy refusal, with the field's schema as expected.
    assert!(replies[5].0);
    assert_eq!(data(5)["path"], "edits[0].fixture.flight.offset");
    assert_eq!(data(5)["expected"], schema("offset"));
    assert!(data(5).get("detail").is_none());
    // Dry run, write, read back, undo, redo.
    assert!(!replies[6].0, "{}", data(6));
    assert_eq!(data(6)["revision"], "0");
    assert_eq!(data(7)["components"], json!({}));
    assert_eq!(data(8)["revision"], "1");
    let flight = json!({"offset":[-100.0, 100.0],"velocity":[1.5, -2.0, 50.0],"heading":[0.0, 0.0, -0.6, 0.8]});
    assert_eq!(data(9)["components"]["fixture.flight"], flight);
    assert!(!replies[10].0, "{}", data(10));
    assert_eq!(data(11)["components"], json!({}));
    assert!(!replies[12].0, "{}", data(12));
    assert_eq!(data(13)["components"]["fixture.flight"], flight);
    // A spawn's refused component data is pointed at inside the spawn edit.
    let (is_error, d) = &replies[14];
    assert!(is_error, "{d}");
    assert_eq!(
        d["path"], "edits[0].components.fixture.flight.velocity[2]",
        "{d}"
    );
    assert_eq!(d["got"], -99.0, "{d}");
    assert_eq!(d["detail"]["code"], "out_of_range", "{d}");
}

/// The constructed `f32-overflow-v3` fixture's files.
const FAR_FILES: [&str; 2] = ["scenes/far.scene.json", "prefabs/far_beacon.prefab.json"];

/// The bytes of the fixture's file `rel`, as committed.
fn far_fixture(rel: &str) -> Vec<u8> {
    std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/upgrade/constructed/f32-overflow-v3")
            .join(rel),
    )
    .unwrap()
}

/// Copies the constructed `f32-overflow-v3` project (a map entity at xy 1e39 and a prefab at
/// -1e39) to a temporary project with a manifest.
fn far_project() -> tempfile::TempDir {
    let temp = tempfile::tempdir().unwrap();
    for rel in FAR_FILES {
        std::fs::create_dir_all(temp.path().join(rel).parent().unwrap()).unwrap();
        std::fs::write(temp.path().join(rel), far_fixture(rel)).unwrap();
    }
    std::fs::write(
        temp.path().join("patina.project.json"),
        r#"{"default_scene":"scenes/far.scene.json","format_version":1}"#,
    )
    .unwrap();
    temp
}

/// 3D-1 #14: a map and a prefab whose positions round to f32 infinity still open over MCP and
/// are never rewritten. First, on an untouched copy, project_upgrade's status (inspect) and
/// dry run neither refuse nor change either file. Then validation, export and Play
/// (`debug_session` start) refuse them with f32_overflow, naming the map entity and, once that
/// is fixed, the prefab instance (entity 2); a move of the stored entity keeps the code, with
/// the stored field as its cause, and one whose result overflows is non_finite. Last, prefab
/// edit and save refuse with typed detail and the save's Unset advice, and prefab_edit fixes
/// the prefab.
#[test]
fn positions_past_the_f32_range_open_are_refused_and_are_fixed_over_mcp() {
    let temp = far_project();
    let root = temp.path();
    let scene = Path::new("scenes/far.scene.json");
    let registry = ComponentRegistry::with_engine_defaults;
    // Only the space steps apply: inspecting and a dry run neither refuse nor change the files.
    let read = Permissions {
        write: false,
        execute: false,
    };
    let upgrade = session_with(
        root,
        scene,
        read,
        registry(),
        &[
            ("project_upgrade", json!({"operation":"status"})),
            ("project_upgrade", json!({"operation":"dry_run"})),
        ],
    );
    for (is_error, d) in &upgrade {
        assert!(!is_error, "{d}");
    }
    let (status, dry) = (&upgrade[0].1, &upgrade[1].1);
    assert_eq!(status["status"], "ready", "{status}");
    assert_eq!(dry["plan"]["status"], "ready", "{dry}");
    for counts in [&status["counts"], &dry["plan"]["counts"]] {
        assert_eq!(counts["upgrade"], 2, "{counts}");
        assert_eq!(counts["blocked"], 0, "{counts}");
    }
    for rel in FAR_FILES {
        assert_eq!(
            std::fs::read(root.join(rel)).unwrap(),
            far_fixture(rel),
            "{rel}"
        );
    }

    let map = std::fs::read(root.join(scene)).unwrap();
    let prefab = "prefabs/far_beacon.prefab.json";
    let xy = |rev: &str, dry: bool, value: Value| {
        json!({"label":"Place","expected_revision":rev,"dry_run":dry,"edits":[
            {"op":"component.set","entity":"1","component":"engine.transform","field":"xy","value":value}]})
    };
    let mv = |rev: &str, delta: Value| {
        json!({"label":"Move","expected_revision":rev,"dry_run":true,"edits":[
            {"op":"entities.move","entities":["1"],"delta":delta}]})
    };
    let pe = |rev: &str, extra: Value| {
        let mut args = json!({"path":prefab,"expected_revision":rev,"dry_run":false});
        args.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        args
    };
    let export = |rev: &str| json!({"expected_revision":rev,"target":"web","dry_run":true});
    let play = json!({"op":"start"});
    let _drafts = PREFAB_DRAFTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let draft = next_prefab_revision(root, scene, registry(), prefab);
    let calls = [
        ("scene_validate", json!({})),
        ("scene_export", export("0")),
        ("debug_session", play.clone()),
        ("transaction_apply", xy("0", true, json!([1e39, 0.0]))),
        ("transaction_apply", mv("0", json!([1.0, 0.0]))),
        ("transaction_apply", xy("0", false, json!([3.0e38, 0.0]))),
        ("scene_export", export("1")),
        ("debug_session", play),
        ("transaction_apply", mv("1", json!([3.0e38, 0.0]))),
        ("prefab_read", json!({"path":prefab})),
        (
            "prefab_edit",
            pe(&draft(1), json!({"op":"display_name","text":"Farther"})),
        ),
        ("prefab_edit", pe(&draft(2), json!({"op":"save"}))),
        (
            "prefab_edit",
            pe(
                &draft(2),
                json!({"op":"field","component":"engine.transform","field":"xy","value":[0.0, -1e39]}),
            ),
        ),
        (
            "prefab_edit",
            pe(
                &draft(2),
                json!({"op":"field","component":"engine.transform","field":"xy","value":[0.0, 5.0]}),
            ),
        ),
        ("prefab_edit", pe(&draft(3), json!({"op":"save"}))),
        ("scene_validate", json!({})),
    ];
    let play_and_write = Permissions {
        write: true,
        execute: true,
    };
    let replies = session_with(root, scene, play_and_write, registry(), &calls);
    let data = |i: usize| &replies[i].1;
    let overflow_errors = |i: usize| {
        data(i)["problems"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["severity"] == "error" && p["code"] == "f32_overflow")
            .map(|p| {
                let message = p["message"].as_str().unwrap();
                assert!(message.contains("does not fit in an f32"), "{p}");
                p["entity"].as_str().unwrap().to_owned()
            })
            .collect::<Vec<_>>()
    };
    // Export refuses in its own words and carries the typed refusal: the entity, the field,
    // the axis and the stored number.
    let exported = |i: usize, entity: &str, axis: u32, got: f64| {
        let (is_error, d) = &replies[i];
        assert!(is_error, "{d}");
        assert_eq!(d["code"], "export_component_invalid", "{d}");
        assert_eq!(d["entity"], entity, "{d}");
        assert_eq!(d["component"], "engine.transform", "{d}");
        assert_eq!(d["path"], format!("scene/entities/{entity}"), "{d}");
        let words = format!(
            "Scene entity {entity} has an engine.transform the game cannot place: Invalid value for `engine.transform.xy`: item {axis}: value "
        );
        assert!(d["message"].as_str().unwrap().starts_with(&words), "{d}");
        let r = &d["refusal"];
        assert_eq!(r["detail"], json!({"code":"f32_overflow"}), "{d}");
        assert_eq!(
            (&r["component"], &r["field"]),
            (&json!("engine.transform"), &json!("xy")),
            "{d}"
        );
        assert_eq!((&r["axis"], &r["got"]), (&json!(axis), &json!(got)), "{d}");
        assert!(r["hint"].as_str().unwrap().contains("component.set"), "{d}");
    };
    // Play refuses in the words it always gave, with the same refusal and the entity.
    let played = |i: usize, entity: &str, axis: u32, got: f64| {
        let (is_error, d) = &replies[i];
        assert!(is_error, "{d}");
        assert_eq!(d["code"], "debug_session_error", "{d}");
        let words = format!("Invalid value for `engine.transform.xy`: item {axis}: value ");
        assert!(d["message"].as_str().unwrap().starts_with(&words), "{d}");
        assert_eq!(d["entity"], entity, "{d}");
        let r = &d["refusal"];
        assert_eq!(r["detail"]["code"], "f32_overflow", "{d}");
        assert_eq!((&r["axis"], &r["got"]), (&json!(axis), &json!(got)), "{d}");
    };
    // Opened, and validation refuses both the entity's own position and the prefab's.
    assert_eq!(overflow_errors(0), ["1", "2"], "{}", data(0));
    exported(1, "1", 0, 1e39);
    played(2, "1", 0, 1e39);
    // component.set of the same value is refused with the axis and the original number.
    let (is_error, d) = &replies[3];
    assert!(is_error, "{d}");
    assert_eq!(d["detail"]["code"], "f32_overflow", "{d}");
    assert_eq!(d["path"], "edits[0].engine.transform.xy[0]", "{d}");
    assert_eq!((&d["axis"], &d["got"]), (&json!(0), &json!(1e39)), "{d}");
    assert_eq!(
        d["expected"],
        json!({"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2}),
        "{d}"
    );
    // Moving the stored entity names it, keeps the stored field's code and names that field as
    // the cause; expected stays what the listed entity must be.
    let moved = "an entity whose transform stays valid once moved by delta";
    let (is_error, d) = &replies[4];
    assert!(is_error, "{d}");
    assert_eq!(d["path"], "edits[0].entities[0]", "{d}");
    assert_eq!(d["detail"], json!({"code":"f32_overflow"}), "{d}");
    assert_eq!((&d["axis"], &d["got"]), (&json!(0), &json!("1")), "{d}");
    assert_eq!(d["expected"], moved, "{d}");
    let cause = &d["cause"];
    assert_eq!(
        (&cause["component"], &cause["field"]),
        (&json!("engine.transform"), &json!("xy")),
        "{d}"
    );
    assert_eq!(
        (&cause["axis"], &cause["got"]),
        (&json!(0), &json!(1e39)),
        "{d}"
    );
    assert!(cause["expected"].is_object(), "{d}");
    assert!(
        d["message"]
            .as_str()
            .unwrap()
            .starts_with("Invalid value for `entities.move.entities[0]`: entity 1: Invalid value for `engine.transform.xy`: item 0: value "),
        "{d}"
    );
    // component.set fixes it; export and Play then refuse the prefab instance, entity 2.
    assert!(!replies[5].0, "{}", data(5));
    assert_eq!(data(5)["revision"], "1");
    exported(6, "2", 1, -1e39);
    played(7, "2", 1, -1e39);
    // A move whose result overflows is non_finite on that axis.
    let (is_error, d) = &replies[8];
    assert!(is_error, "{d}");
    assert_eq!(d["detail"], json!({"code":"non_finite"}), "{d}");
    assert_eq!(d["path"], "edits[0].entities[0]", "{d}");
    assert_eq!((&d["axis"], &d["got"]), (&json!(0), &json!("1")), "{d}");
    assert_eq!(d["component"], "entities.move", "{d}");
    assert_eq!(d["expected"], moved, "{d}");
    assert!(d.get("cause").is_none(), "{d}");
    // The prefab opens; its save is refused at the field, with the schema as expected and the
    // save's Unset advice after the detail's hint, as Studio shows it.
    assert!(!replies[9].0, "{}", data(9));
    assert_eq!(data(9)["revision"], draft(1), "{}", data(9));
    assert!(!replies[10].0, "{}", data(10));
    let (is_error, d) = &replies[11];
    assert!(is_error, "{d}");
    assert_eq!(d["code"], "prefab_field_invalid", "{d}");
    assert_eq!(d["detail"]["code"], "f32_overflow", "{d}");
    assert_eq!(d["path"], "/components/engine.transform/xy/1", "{d}");
    assert_eq!((&d["axis"], &d["got"]), (&json!(1), &json!(-1e39)), "{d}");
    assert!(d["expected"].is_object(), "{d}");
    let hint = d["hint"].as_str().unwrap();
    assert!(hint.starts_with("Send a finite number"), "{d}");
    assert!(
        hint.ends_with(
            "Fix the value or use Unset (unset_field) on the named field before saving."
        ),
        "{d}"
    );
    // An edit to the same value is refused at the value's axis; actual stays a string.
    let (is_error, d) = &replies[12];
    assert!(is_error, "{d}");
    assert_eq!(d["path"], "value[1]", "{d}");
    assert_eq!(d["actual"], "[0.0,-1e+39]", "{d}");
    assert!(d["expected"].is_object(), "{d}");
    // prefab_edit fixes it and saves.
    assert!(!replies[13].0, "{}", data(13));
    assert!(!replies[14].0, "{}", data(14));
    assert_eq!(data(14)["saved_as"], "written", "{}", data(14));
    assert!(overflow_errors(15).is_empty(), "{}", data(15));
    // Never rewritten: the map on disk is the fixture's bytes (it was not saved).
    assert_eq!(std::fs::read(root.join(scene)).unwrap(), map);
    assert_eq!(map, far_fixture(FAR_FILES[0]));
}

/// A saved map in `root` at `scene` with one entity and no components; that entity's ID.
fn empty_map(root: &Path, scene: &Path) -> String {
    let mut doc = SceneDocument::new_template("Sky", 16);
    let id = doc.allocate_entity_id();
    doc.entities.insert(
        id,
        EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            components: Default::default(),
        },
    );
    doc.save_to_path(&root.join(scene)).unwrap();
    id.0.to_string()
}

/// The 3D-1 kinds' typed refusals over component.set that the discovery test leaves out: a
/// BoundedVec2 axis out of range, a Vec3 and a Quat component past the f32 range, and a
/// quaternion that is a unit as sent but not once rounded to f32. Each names the axis, keeps
/// the JSON sent and changes nothing; a near-unit quaternion that stays one is accepted.
#[test]
fn three_d_field_kinds_refuse_each_typed_code_over_component_set() {
    let temp = tempfile::tempdir().unwrap();
    let scene = Path::new("map.scene.json");
    let e = empty_map(temp.path(), scene);
    let mut registry = ComponentRegistry::with_engine_defaults();
    registry.register(flight_descriptor());
    let set = |field: &str, value: Value| {
        json!({"label":"Trim glider","expected_revision":"0","dry_run":true,"edits":[
            {"op":"component.set","entity":e,"component":"fixture.flight","field":field,"value":value}]})
    };
    // Python's struct packing gives the same numbers as Rust's f32 rounding (ties to even):
    // [0, 0, 0.5, 0.866083136] has f64 squared norm ((x*x + y*y) + z*z) + w*w =
    // 1.0000999984635945, within 1e-4 of 1. Rounded to f32, 0.5 stays and 0.866083136 is
    // 0.8660831451416016, so the squared norm is 1.0001000142983685, past 1 + 1e-4: refused
    // with after_f32. [0, 0, 0.6, 0.80006] has squared norm 1.0000960036 as sent and
    // 1.0000959909168508 once rounded: accepted.
    let after_f32 = json!([0.0, 0.0, 0.5, 0.866_083_136]);
    let calls = [
        ("transaction_apply", set("offset", json!([-100.5, 0.0]))),
        ("transaction_apply", set("gust", json!([0.0, 1e39, 0.0]))),
        (
            "transaction_apply",
            set("heading", json!([1e39, 0.0, 0.0, 1.0])),
        ),
        ("transaction_apply", set("heading", after_f32.clone())),
        (
            "transaction_apply",
            set("heading", json!([0.0, 0.0, 0.6, 0.800_06])),
        ),
        ("entity_get", json!({"entity":e})),
        ("docs_search", json!({"query":"squared_norm"})),
    ];
    let replies = session(temp.path(), scene, registry, &calls);
    let data = |i: usize| &replies[i].1;
    for (i, code, path, axis, got) in [
        (
            0,
            "out_of_range",
            "edits[0].fixture.flight.offset[0]",
            json!(0),
            json!(-100.5),
        ),
        (
            1,
            "f32_overflow",
            "edits[0].fixture.flight.gust[1]",
            json!(1),
            json!(1e39),
        ),
        (
            2,
            "f32_overflow",
            "edits[0].fixture.flight.heading[0]",
            json!(0),
            json!(1e39),
        ),
        (
            3,
            "quat_not_unit",
            "edits[0].fixture.flight.heading",
            Value::Null,
            after_f32.clone(),
        ),
    ] {
        let (is_error, d) = &replies[i];
        assert!(is_error, "{d}");
        assert_eq!(d["code"], "invalid_edit", "{d}");
        assert_eq!(d["detail"]["code"], code, "{d}");
        assert_eq!(d["path"], path, "{d}");
        assert_eq!(d["axis"], axis, "{d}");
        assert_eq!(d["got"], got, "{d}");
        assert_eq!(d["component"], "fixture.flight", "{d}");
        assert!(d["expected"].is_object(), "{d}");
        assert!(!d["hint"].as_str().unwrap().is_empty(), "{d}");
        assert_eq!(d["mutated"], false, "{d}");
    }
    assert_eq!(
        data(0)["detail"],
        json!({"code":"out_of_range","min":-100.0,"max":100.0})
    );
    assert_eq!(
        data(0)["expected"]["items"],
        json!({"type":"number","minimum":-100.0,"maximum":100.0})
    );
    assert_eq!(
        data(1)["expected"],
        json!({"type":"array","items":{"type":"number"},"minItems":3,"maxItems":3})
    );
    assert_eq!(data(2)["expected"]["x-patina-quat"]["order"], "xyzw");
    let detail = &data(3)["detail"];
    assert_eq!(detail["after_f32"], true, "{detail}");
    assert_eq!(detail["tolerance"], 0.0001, "{detail}");
    assert_eq!(detail["squared_norm"], 1.000_100_014_298_368_5, "{detail}");
    assert!(!replies[4].0, "{}", data(4));
    assert_eq!(data(4)["revision"], "0");
    assert_eq!(data(5)["components"], json!({}));
    // The detail's parameters are documented where an agent searches for them.
    let docs = data(6)["matches"].as_array().unwrap();
    assert!(
        docs.iter().any(|m| m["tool"] == "transaction_apply"
            && m["output"] == "detail"
            && m["description"]
                .as_str()
                .unwrap()
                .contains("quat_not_unit (squared_norm, tolerance, after_f32")),
        "{}",
        data(6)
    );
}

/// A game's choice of integers and direction over MCP, with no MCP code of their own: the
/// schema says what each takes, a value outside it is refused by code, and an edit is previewed,
/// applied, read back and undone.
#[test]
fn a_choice_of_integers_and_a_direction_flow_through_discovery_edit_and_undo() {
    static FIELDS: &[FieldSpec] = &[
        FieldSpec {
            name: "samples",
            tooltip: "Lamp samples per pixel.",
            kind: FieldKind::IntOneOf(&[1, 4]),
            default_value: || json!(1),
            ..FieldSpec::BASE
        },
        FieldSpec {
            name: "aim",
            tooltip: "Lamp direction.",
            kind: FieldKind::UnitVec3,
            default_value: || json!([0.0, 1.0, 0.0]),
            ..FieldSpec::BASE
        },
    ];
    const LAMP: &str = "fixture.lamp";
    let temp = tempfile::tempdir().unwrap();
    let scene = Path::new("map.scene.json");
    let e = empty_map(temp.path(), scene);
    let mut registry = ComponentRegistry::with_engine_defaults();
    registry.register(ComponentDescriptor {
        stable_id: LAMP,
        display_name: "Lamp",
        category: "Game",
        fields: FIELDS,
        default_json: || json!({"samples": 1, "aim": [0.0, 1.0, 0.0]}),
        apply_to_entity: |_, _, _| Ok(()),
        ..ComponentDescriptor::BASE
    });
    let set = |dry_run: bool, edits: &[(&str, Value)]| {
        let edits: Vec<Value> = edits
            .iter()
            .map(|(field, value)| json!({"op":"component.set","entity":e,"component":LAMP,"field":field,"value":value}))
            .collect();
        (
            "transaction_apply",
            json!({"label":"Aim lamp","expected_revision":"0","dry_run":dry_run,"edits":edits}),
        )
    };
    let read = ("entity_get", json!({"entity":e}));
    let good = [("samples", json!(4)), ("aim", json!([0.6, 0.0, -0.8]))];
    let calls = [
        ("schema_describe", json!({"component":LAMP})),
        ("docs_search", json!({"query":"Lamp direction"})),
        set(true, &[("samples", json!(2))]),
        set(false, &[("aim", json!([0.0, 0.0, 0.0]))]),
        set(true, &good),
        read.clone(),
        set(false, &good),
        read.clone(),
        ("undo", json!({"expected_revision":"1"})),
        read,
        ("docs_search", json!({"query":"vec3_not_unit"})),
        ("docs_search", json!({"query":"not_one_of"})),
    ];
    let replies = session(temp.path(), scene, registry, &calls);
    let data = |i: usize| &replies[i].1;
    let whole = json!({"type":"integer","enum":[1,4]});
    let direction = json!({"type":"array","items":{"type":"number"},"minItems":3,"maxItems":3,
        "x-patina-unit-vector":{"squared_norm_tolerance":1e-4}});
    assert_eq!(data(0)["fields"][0]["schema"], whole, "{}", data(0));
    assert_eq!(data(0)["fields"][1]["schema"], direction, "{}", data(0));
    let hits = data(1)["matches"].as_array().unwrap();
    assert!(
        hits.iter()
            .any(|m| m["component"] == LAMP && m["field"] == "aim"),
        "{}",
        data(1)
    );
    for (i, field, detail, expected) in [
        (
            2,
            "samples",
            json!({"code":"not_one_of","allowed":[1,4]}),
            whole,
        ),
        (
            3,
            "aim",
            json!({"code":"vec3_not_unit","squared_norm":0.0,"tolerance":1e-4,"after_f32":false}),
            direction,
        ),
    ] {
        let (is_error, d) = &replies[i];
        assert!(is_error, "{d}");
        assert_eq!(d["detail"], detail, "{d}");
        assert_eq!(d["expected"], expected, "{d}");
        assert_eq!(d["path"], format!("edits[0].{LAMP}.{field}"), "{d}");
        assert_eq!(d["mutated"], false, "{d}");
        assert!(!d["hint"].as_str().unwrap().is_empty(), "{d}");
    }
    for i in [4, 6, 8] {
        assert!(!replies[i].0, "{}", data(i));
    }
    assert_eq!(data(5)["components"], json!({}));
    let stored = &data(7)["components"][LAMP];
    assert_eq!(stored["samples"], 4, "{stored}");
    assert_eq!(stored["aim"], json!([0.6, 0.0, -0.8]), "{stored}");
    assert_eq!(data(9)["components"], json!({}));
    // An agent that meets a code can look it up.
    for i in [10, 11] {
        let hits = data(i)["matches"].as_array().unwrap();
        assert!(
            hits.iter()
                .any(|m| m["tool"] == "transaction_apply" && m["output"] == "detail"),
            "{}",
            data(i)
        );
    }
}

/// scene_validate reports a stored value of each 3D-1 kind that its check refuses as an error
/// carrying the refusal's stable code: a BoundedVec2 and a Vec3 axis out of range, a Vec3 and a
/// Quat component past the f32 range, and a quaternion that is not a unit. The map opens and
/// is not rewritten.
#[test]
fn scene_validate_reports_stored_three_d_values_with_their_codes() {
    let temp = tempfile::tempdir().unwrap();
    let scene = Path::new("map.scene.json");
    let mut doc = SceneDocument::new_template("Sky", 16);
    let stored = [
        (json!({"offset": [200.0, 0.0]}), "out_of_range"),
        (json!({"velocity": [0.0, 0.0, 60.0]}), "out_of_range"),
        (json!({"gust": [0.0, 1e39, 0.0]}), "f32_overflow"),
        (json!({"heading": [1e39, 0.0, 0.0, 1.0]}), "f32_overflow"),
        (json!({"heading": [0.0, 0.0, 0.0, 2.0]}), "quat_not_unit"),
    ];
    let mut want = Vec::new();
    for (flight, code) in &stored {
        let id = doc.allocate_entity_id();
        doc.entities.insert(
            id,
            EntityRecord {
                extra: Default::default(),
                id,
                prefab: None,
                components: [("fixture.flight".to_owned(), flight.clone())]
                    .into_iter()
                    .collect(),
            },
        );
        want.push((id.0.to_string(), *code));
    }
    doc.save_to_path(&temp.path().join(scene)).unwrap();
    let map = std::fs::read(temp.path().join(scene)).unwrap();
    let mut registry = ComponentRegistry::with_engine_defaults();
    registry.register(flight_descriptor());
    let replies = session(
        temp.path(),
        scene,
        registry,
        &[("scene_validate", json!({}))],
    );
    let (is_error, d) = &replies[0];
    assert!(!is_error, "{d}");
    let problems = d["problems"].as_array().unwrap();
    for (entity, code) in &want {
        assert!(
            problems.iter().any(|p| p["entity"] == entity.as_str()
                && p["severity"] == "error"
                && p["code"] == *code
                && p["message"]
                    .as_str()
                    .unwrap()
                    .starts_with("Invalid value for `fixture.flight.")),
            "entity {entity}, {code}: {d}"
        );
    }
    assert_eq!(std::fs::read(temp.path().join(scene)).unwrap(), map);
}

/// prefab_edit on a game prefab: each 3D-1 kind's typed refusal of a field edit, at the value's
/// axis, with the field's schema as expected; a save of a stored value its check refuses is
/// refused at the field's JSON pointer, its hint the detail's and then the save's Unset advice,
/// as Studio shows it; fixed, the prefab saves.
#[test]
fn prefab_edit_refuses_three_d_kinds_and_its_save_keeps_the_unset_advice() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let scene = Path::new("scenes/sky.scene.json");
    let prefab = "prefabs/glider.prefab.json";
    for dir in ["scenes", "prefabs"] {
        std::fs::create_dir_all(root.join(dir)).unwrap();
    }
    SceneDocument::new_template("Sky", 16)
        .save_to_path(&root.join(scene))
        .unwrap();
    let glider = PrefabDocument::new("prop.glider", "Glider", "Props")
        .with_component("fixture.flight", json!({"offset": [0.0, 500.0]}));
    std::fs::write(root.join(prefab), glider.to_json_pretty().unwrap()).unwrap();
    std::fs::write(
        root.join("patina.project.json"),
        r#"{"default_scene":"scenes/sky.scene.json","format_version":1}"#,
    )
    .unwrap();
    let mut registry = ComponentRegistry::with_engine_defaults();
    registry.register(flight_descriptor());
    let pe = |rev: &str, extra: Value| {
        let mut args = json!({"path":prefab,"expected_revision":rev,"dry_run":false});
        args.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        args
    };
    let field = |name: &str, value: Value| json!({"op":"field","component":"fixture.flight","field":name,"value":value});
    let _drafts = PREFAB_DRAFTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let draft = next_prefab_revision(root, scene, registry.clone(), prefab);
    // Unit as sent, not once rounded to f32 (the numbers are in the component.set test).
    let after_f32 = json!([0.0, 0.0, 0.5, 0.866_083_136]);
    let calls = [
        ("prefab_read", json!({"path":prefab})),
        (
            "prefab_edit",
            pe(&draft(1), field("heading", after_f32.clone())),
        ),
        (
            "prefab_edit",
            pe(&draft(1), field("gust", json!([1e39, 0.0, 0.0]))),
        ),
        (
            "prefab_edit",
            pe(&draft(1), field("velocity", json!([0.0, 0.0, -50.5]))),
        ),
        (
            "prefab_edit",
            pe(&draft(1), json!({"op":"display_name","text":"Glider two"})),
        ),
        ("prefab_edit", pe(&draft(2), json!({"op":"save"}))),
        (
            "prefab_edit",
            pe(&draft(2), field("offset", json!([0.0, 50.0]))),
        ),
        ("prefab_edit", pe(&draft(3), json!({"op":"save"}))),
    ];
    let replies = session(root, scene, registry, &calls);
    let data = |i: usize| &replies[i].1;
    assert!(!replies[0].0, "{}", data(0));
    assert_eq!(data(0)["revision"], draft(1), "{}", data(0));
    for (i, code, path, axis) in [
        (1, "quat_not_unit", "value", Value::Null),
        (2, "f32_overflow", "value[0]", json!(0)),
        (3, "out_of_range", "value[2]", json!(2)),
    ] {
        let (is_error, d) = &replies[i];
        assert!(is_error, "{d}");
        assert_eq!(d["code"], "prefab_field_invalid", "{d}");
        assert_eq!(d["detail"]["code"], code, "{d}");
        assert_eq!((&d["path"], &d["axis"]), (&json!(path), &axis), "{d}");
        assert_eq!(d["component"], "fixture.flight", "{d}");
        assert!(d["expected"].is_object(), "{d}");
        assert!(d["actual"].is_string(), "{d}");
    }
    assert_eq!(data(1)["detail"]["after_f32"], true, "{}", data(1));
    assert_eq!(
        data(1)["detail"]["squared_norm"],
        1.000_100_014_298_368_5,
        "{}",
        data(1)
    );
    assert_eq!(data(1)["got"], after_f32);
    assert_eq!(data(2)["got"], json!(1e39));
    assert_eq!(
        (&data(3)["got"], &data(3)["detail"]),
        (
            &json!(-50.5),
            &json!({"code":"out_of_range","min":-50.0,"max":50.0})
        )
    );
    assert!(!replies[4].0, "{}", data(4));
    let (is_error, d) = &replies[5];
    assert!(is_error, "{d}");
    assert_eq!(d["code"], "prefab_field_invalid", "{d}");
    assert_eq!(d["path"], "/components/fixture.flight/offset/1", "{d}");
    assert_eq!((&d["axis"], &d["got"]), (&json!(1), &json!(500.0)), "{d}");
    assert_eq!(d["detail"]["code"], "out_of_range", "{d}");
    let hint = d["hint"].as_str().unwrap();
    assert!(
        hint.starts_with("Send a number within the field's minimum and maximum"),
        "{d}"
    );
    assert!(
        hint.ends_with(
            "Fix the value or use Unset (unset_field) on the named field before saving."
        ),
        "{d}"
    );
    assert!(!replies[6].0, "{}", data(6));
    assert!(!replies[7].0, "{}", data(7));
    assert_eq!(data(7)["saved_as"], "written", "{}", data(7));
    let saved =
        PrefabDocument::from_json(&std::fs::read_to_string(root.join(prefab)).unwrap()).unwrap();
    assert_eq!(
        saved.components["fixture.flight"]["offset"],
        json!([0.0, 50.0])
    );
}

/// A game component with a creation-only field, and a creation-only marker, over MCP with no
/// MCP code of their own: discovered as read-only, chosen by entity.spawn, refused by every
/// later component.set and component.remove with the field, code and repair, and undoable.
#[test]
fn creation_only_fields_are_chosen_at_spawn_and_refused_afterwards() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let scene = Path::new("scenes/map.scene.json");
    let prefab = "prefabs/guard.prefab.json";
    for dir in ["scenes", "prefabs"] {
        std::fs::create_dir_all(root.join(dir)).unwrap();
    }
    let bare = empty_map(root, scene);
    let spawned = (bare.parse::<u64>().unwrap() + 1).to_string();
    let guard = PrefabDocument::new("game.guard", "Guard", "Game")
        .with_component("fixture.badge", json!({"team": 2, "rank": 1}));
    std::fs::write(root.join(prefab), guard.to_json_pretty().unwrap()).unwrap();
    std::fs::write(
        root.join("patina.project.json"),
        r#"{"default_scene":"scenes/map.scene.json","format_version":1}"#,
    )
    .unwrap();
    let registry = || {
        let mut registry = ComponentRegistry::with_engine_defaults();
        registry.register(badge_descriptor());
        registry.register(ComponentDescriptor {
            stable_id: "fixture.marker",
            fields: &[],
            edit: EditPolicy::CreationOnly(FieldDetail::ComponentCreationOnly),
            ..badge_descriptor()
        });
        registry
    };
    let apply = |rev: &str, dry_run: bool, edit: Value| {
        (
            "transaction_apply",
            json!({"label":"Edit","expected_revision":rev,"dry_run":dry_run,"edits":[edit]}),
        )
    };
    let set = |entity: &str, field: &str, value: i32| json!({"op":"component.set","entity":entity,"component":"fixture.badge","field":field,"value":value});
    let remove =
        |component: &str| json!({"op":"component.remove","entity":spawned,"component":component});
    let _drafts = PREFAB_DRAFTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let draft = next_prefab_revision(root, scene, registry(), prefab);
    let edit_prefab = |extra: Value| {
        let mut args = json!({"path":prefab,"expected_revision":draft(1),"dry_run":false});
        args.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        ("prefab_edit", args)
    };
    let calls = [
        ("schema_describe", json!({"component":"fixture.badge"})),
        ("schema_describe", json!({"component":"fixture.marker"})),
        ("docs_search", json!({"query":"field_creation_only"})),
        apply(
            "0",
            false,
            json!({"op":"entity.spawn","position":[0.0,0.0],"components":{
                "fixture.badge":{"team":7,"rank":3},"fixture.marker":{}}}),
        ),
        ("entity_get", json!({"entity":spawned})),
        // Refused: changed, unchanged, on an entity without the component, and by removal.
        apply("1", true, set(&spawned, "team", 4)),
        apply("1", false, set(&spawned, "team", 4)),
        apply("1", false, set(&spawned, "team", 7)),
        apply("1", false, set(&bare, "team", 4)),
        apply("1", false, remove("fixture.badge")),
        apply("1", false, remove("fixture.marker")),
        // The other field stays editable; the history undoes it, then the spawn.
        apply("1", false, set(&spawned, "rank", 5)),
        ("undo", json!({"expected_revision":"2"})),
        ("entity_get", json!({"entity":spawned})),
        ("prefab_read", json!({"path":prefab})),
        edit_prefab(json!({"op":"field","component":"fixture.badge","field":"team","value":4})),
        edit_prefab(json!({"op":"unset_field","component":"fixture.badge","field":"team"})),
        edit_prefab(json!({"op":"remove_component","component":"fixture.badge"})),
        edit_prefab(json!({"op":"add_component","component":"fixture.marker"})),
    ];
    let replies = session(root, scene, registry(), &calls);
    let data = |i: usize| &replies[i].1;
    let marked = json!({"type":"integer","minimum":0,"maximum":9,"readOnly":true,"x-patina-creation-only":true});
    assert_eq!(data(0)["fields"][0]["schema"], marked, "{}", data(0));
    assert!(data(0)["fields"][1]["schema"].get("readOnly").is_none());
    assert_eq!(data(1)["readOnly"], true, "{}", data(1));
    assert!(
        data(2)["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| { m["tool"] == "transaction_apply" && m["output"] == "expected.readOnly" }),
        "{}",
        data(2)
    );
    assert!(!replies[3].0, "{}", data(3));
    let chosen = json!({"team":7,"rank":3});
    assert_eq!(
        data(4)["components"]["fixture.badge"],
        chosen,
        "{}",
        data(4)
    );
    for (i, path, got) in [
        (5, "edits[0].fixture.badge.team", json!(4)),
        (6, "edits[0].fixture.badge.team", json!(4)),
        (7, "edits[0].fixture.badge.team", json!(7)),
        (8, "edits[0].fixture.badge.team", json!(4)),
        (9, "edits[0].fixture.badge.team", Value::Null),
        (15, "value", json!(4)),
        (16, "/components/fixture.badge/team", Value::Null),
        (17, "/components/fixture.badge/team", Value::Null),
    ] {
        let (is_error, d) = &replies[i];
        assert!(is_error, "{i}: {d}");
        let code = if i < 15 {
            "invalid_edit"
        } else {
            "prefab_field_invalid"
        };
        assert_eq!(d["code"], code, "{i}: {d}");
        assert_eq!(
            d["detail"],
            json!({"code":"field_creation_only"}),
            "{i}: {d}"
        );
        assert_eq!(d["path"], path, "{i}: {d}");
        assert_eq!(d["component"], "fixture.badge", "{i}: {d}");
        assert_eq!(d["field"], "team", "{i}: {d}");
        assert_eq!(d["got"], got, "{i}: {d}");
        assert_eq!(d["expected"], marked, "{i}: {d}");
        assert_eq!(d["alternatives"], json!([]), "{i}: {d}");
        assert!(
            d["hint"].as_str().unwrap().contains("create a new"),
            "{i}: {d}"
        );
        assert_eq!(d["mutated"], false, "{i}: {d}");
    }
    for (i, path) in [
        (10, "edits[0].fixture.marker"),
        (18, "/components/fixture.marker"),
    ] {
        let (is_error, d) = &replies[i];
        assert!(is_error, "{i}: {d}");
        assert_eq!(d["detail"]["code"], "component_creation_only", "{i}: {d}");
        assert_eq!(d["path"], path, "{i}: {d}");
        assert!(d.get("field").is_none(), "{i}: {d}");
    }
    assert!(!replies[11].0, "{}", data(11));
    assert!(!replies[12].0, "{}", data(12));
    assert_eq!(
        data(13)["components"]["fixture.badge"],
        chosen,
        "{}",
        data(13)
    );
}

/// entities.move of an entity whose position a game made creation-only: refused at the entity,
/// with where it is as the cause, and nothing that suggests another delta.
#[test]
fn a_move_of_a_creation_only_position_is_refused_at_the_entity() {
    let temp = tempfile::tempdir().unwrap();
    let scene = Path::new("map.scene.json");
    let mut doc = SceneDocument::new_template("Sky", 16);
    let id = doc.allocate_entity_id();
    let xy = json!([12.0, 34.0]);
    doc.entities.insert(
        id,
        EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            components: [("engine.transform".to_owned(), json!({"xy": xy}))]
                .into_iter()
                .collect(),
        },
    );
    doc.save_to_path(&temp.path().join(scene)).unwrap();
    static FIELDS: &[FieldSpec] = &[FieldSpec {
        name: "xy",
        kind: FieldKind::Vec2,
        default_value: || json!([0.0, 0.0]),
        edit: EditPolicy::CreationOnly(FieldDetail::FieldCreationOnly),
        ..FieldSpec::BASE
    }];
    let mut registry = ComponentRegistry::with_engine_defaults();
    registry.register(ComponentDescriptor {
        stable_id: "engine.transform",
        fields: FIELDS,
        default_json: || json!({"xy": [0.0, 0.0]}),
        ..ComponentDescriptor::BASE
    });
    let entity = id.0.to_string();
    let call = (
        "transaction_apply",
        json!({"label":"Move","expected_revision":"0","dry_run":true,"edits":[
            {"op":"entities.move","entities":[entity],"delta":[8.0,0.0]}]}),
    );
    let replies = session(temp.path(), scene, registry, &[call]);
    let (is_error, d) = &replies[0];
    assert!(is_error, "{d}");
    assert_eq!(d["code"], "invalid_edit", "{d}");
    assert_eq!(d["path"], "edits[0].entities[0]", "{d}");
    assert_eq!(d["got"], entity.as_str(), "{d}");
    assert_eq!(
        d["expected"], "an entity whose position may be edited",
        "{d}"
    );
    assert_eq!(d["alternatives"], json!([]), "{d}");
    assert_eq!(d["detail"]["code"], "field_creation_only", "{d}");
    assert_eq!(d["cause"]["component"], "engine.transform", "{d}");
    assert_eq!(d["cause"]["field"], "xy", "{d}");
    assert_eq!(d["cause"]["got"], xy, "{d}");
    assert_eq!(d["cause"]["expected"]["readOnly"], true, "{d}");
}

/// A component with a creation-only `team` and an editable `rank`.
fn badge_descriptor() -> ComponentDescriptor {
    const TEAM: FieldSpec = FieldSpec {
        name: "team",
        kind: FieldKind::Int {
            min: Some(0),
            max: Some(9),
        },
        default_value: || json!(0),
        edit: EditPolicy::CreationOnly(FieldDetail::FieldCreationOnly),
        ..FieldSpec::BASE
    };
    static FIELDS: &[FieldSpec] = &[
        TEAM,
        FieldSpec {
            name: "rank",
            edit: EditPolicy::Editable,
            ..TEAM
        },
    ];
    ComponentDescriptor {
        stable_id: "fixture.badge",
        display_name: "Badge",
        category: "Game",
        fields: FIELDS,
        default_json: || json!({"team": 0, "rank": 0}),
        apply_to_entity: |_, _, _| Ok(()),
        ..ComponentDescriptor::BASE
    }
}

/// A game component with a field only 3D documents use and one with a 3D kind, and a component
/// only 3D documents use, over MCP with no MCP code of their own: discovery says where each is
/// used, a 2D map and prefab refuse them by path and code, validation reports a stored one, and
/// removing it repairs the map and can be undone.
#[test]
fn what_only_3d_documents_use_is_marked_refused_reported_and_removable_in_a_2d_map() {
    const PATH: &str = "prefabs/guard.prefab.json";
    let registry = || {
        let mut registry = ComponentRegistry::with_engine_defaults();
        registry.register(ComponentDescriptor {
            field_spaces: &[("velocity", Spaces::ThreeD)],
            kinds_3d: &[(
                "offset",
                FieldKind::BoundedVec2 {
                    min: Some(-1.0),
                    max: Some(1.0),
                },
            )],
            ..flight_descriptor()
        });
        registry.register(ComponentDescriptor {
            stable_id: "fixture.beacon",
            spaces: Spaces::ThreeD,
            ..charges_descriptor()
        });
        registry
    };
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let scene = Path::new("scenes/map.scene.json");
    for dir in ["scenes", "prefabs"] {
        std::fs::create_dir_all(root.join(dir)).unwrap();
    }
    let mut doc = SceneDocument::new_template("Sky", 16);
    let id = doc.allocate_entity_id();
    doc.entities.insert(
        id,
        EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            components: [("fixture.beacon".to_owned(), json!({"remaining": 3}))]
                .into_iter()
                .collect(),
        },
    );
    doc.save_to_path(&root.join(scene)).unwrap();
    let entity = id.0.to_string();
    let guard = PrefabDocument::new("game.guard", "Guard", "Game");
    std::fs::write(root.join(PATH), guard.to_json_pretty().unwrap()).unwrap();
    std::fs::write(
        root.join("patina.project.json"),
        r#"{"default_scene":"scenes/map.scene.json","format_version":1}"#,
    )
    .unwrap();
    let apply = |rev: &str, dry_run: bool, edit: Value| {
        (
            "transaction_apply",
            json!({"label":"Edit","expected_revision":rev,"dry_run":dry_run,"edits":[edit]}),
        )
    };
    let set = |component: &str, field: &str, value: Value| json!({"op":"component.set","entity":entity,"component":component,"field":field,"value":value});
    let spawn = |components: Value| json!({"op":"entity.spawn","position":[0.0,0.0],"components":components});
    let remove = json!({"op":"component.remove","entity":entity,"component":"fixture.beacon"});
    let velocity = json!([1.0, 0.0, 0.0]);
    let _drafts = PREFAB_DRAFTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let draft = next_prefab_revision(root, scene, registry(), PATH);
    let calls = [
        ("schema_describe", json!({"component":"fixture.flight"})),
        ("schema_describe", json!({"component":"fixture.beacon"})),
        ("docs_search", json!({"query":"3d","kind":"schema"})),
        ("docs_search", json!({"query":"Glider velocity"})),
        ("scene_validate", json!({})),
        apply(
            "0",
            true,
            set("fixture.flight", "velocity", velocity.clone()),
        ),
        apply(
            "0",
            false,
            set("fixture.flight", "velocity", velocity.clone()),
        ),
        apply("0", false, set("fixture.beacon", "remaining", json!(2))),
        apply(
            "0",
            false,
            spawn(json!({"fixture.flight":{"velocity":velocity}})),
        ),
        apply("0", false, spawn(json!({"fixture.beacon":{"remaining":2}}))),
        ("prefab_read", json!({"path":PATH})),
        (
            "prefab_edit",
            json!({"path":PATH,"expected_revision":draft(1),"dry_run":false,"op":"add_component","component":"fixture.beacon"}),
        ),
        apply("0", true, remove.clone()),
        apply("0", false, remove),
        ("scene_validate", json!({})),
        ("undo", json!({"expected_revision":"1"})),
        ("entity_get", json!({"entity":entity})),
    ];
    let replies = session(root, scene, registry(), &calls);
    let data = |i: usize| &replies[i].1;
    let fields = data(0)["fields"].as_array().unwrap();
    assert!(data(0).get("space").is_none(), "{}", data(0));
    let vec2 = |axis: Value| json!({"type":"array","items":axis,"minItems":2,"maxItems":2});
    assert_eq!(fields[0]["key"], "offset");
    assert_eq!(
        fields[0]["schema_3d"],
        vec2(json!({"type":"number","minimum":-1.0,"maximum":1.0}))
    );
    assert!(fields[0].get("space").is_none(), "{}", fields[0]);
    assert_eq!(fields[1]["key"], "velocity");
    assert_eq!(fields[1]["space"], "3d", "{}", fields[1]);
    assert!(fields[1].get("schema_3d").is_none(), "{}", fields[1]);
    assert!(fields[2].get("space").is_none() && fields[2].get("schema_3d").is_none());
    assert_eq!(data(1)["space"], "3d", "{}", data(1));
    assert_eq!(data(1)["fields"][0]["space"], "3d", "{}", data(1));
    let hits = |i: usize| data(i)["matches"].as_array().unwrap();
    let first = &hits(2)[0];
    assert_eq!(first["used_in"], "3d", "{}", data(2));
    assert_eq!(first["schema"], json!({"space":"3d"}), "{}", data(2));
    let hit = |m: &&Value| m["component"] == "fixture.flight" && m["field"] == "velocity";
    assert_eq!(hits(3).iter().find(hit).unwrap()["space"], "3d");
    let reported = |i: usize| {
        let problems = data(i)["problems"].as_array().unwrap();
        problems
            .iter()
            .any(|p| p["entity"] == entity.as_str() && p["code"] == "space_unsupported")
    };
    assert!(reported(4), "{}", data(4));
    for (i, path, field, got) in [
        (5, "edits[0].fixture.flight.velocity", "velocity", &velocity),
        (6, "edits[0].fixture.flight.velocity", "velocity", &velocity),
        (7, "edits[0].fixture.beacon", "", &json!(2)),
        (
            8,
            "edits[0].components.fixture.flight.velocity",
            "velocity",
            &velocity,
        ),
        (
            9,
            "edits[0].components.fixture.beacon",
            "",
            &json!({"remaining":2}),
        ),
        (11, "/components/fixture.beacon", "", &Value::Null),
    ] {
        let (is_error, d) = &replies[i];
        assert!(is_error, "{i}: {d}");
        let detail = json!({"code":"space_unsupported","space":"2d","supported":"3d"});
        assert_eq!(d["detail"], detail, "{i}: {d}");
        assert_eq!(d["path"], path, "{i}: {d}");
        assert_eq!(d.get("field").is_none(), field.is_empty(), "{i}: {d}");
        assert_eq!(d["expected"], json!({"space":"3d"}), "{i}: {d}");
        assert_eq!(d["alternatives"], json!([]), "{i}: {d}");
        assert_eq!(&d["got"], got, "{i}: {d}");
        let hint = d["hint"].as_str().unwrap();
        assert!(hint.contains("remove it if it is stored"), "{i}: {d}");
        assert_eq!(d["mutated"], false, "{i}: {d}");
    }
    for i in [12, 13, 15] {
        assert!(!replies[i].0, "{i}: {}", data(i));
    }
    assert!(!reported(14), "{}", data(14));
    let restored = &data(16)["components"]["fixture.beacon"];
    assert_eq!(*restored, json!({"remaining":3}), "{}", data(16));
}

/// A quaternion as the document keeps it. Reading its JSON text can move the last `f64` bit.
fn as_f32(q: &Value) -> [f32; 4] {
    serde_json::from_value(q.clone()).unwrap()
}

/// A rotation is set and read in degrees over MCP: discoverable, previewed, written as the
/// quaternion Studio's degree fields write, read back as angles and undone. A field that is not
/// a rotation is refused at the argument that names it.
#[test]
fn a_rotation_is_set_and_read_in_degrees() {
    use engine_scene::rotation::write_euler_yxz_deg;
    let temp = tempfile::tempdir().unwrap();
    let (root, scene) = (temp.path(), Path::new("map.scene.json"));
    let mut doc = SceneDocument::new_template("Sky", 16);
    let id = doc.allocate_entity_id();
    doc.entities.insert(
        id,
        EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            components: Default::default(),
        },
    );
    doc.save_to_path(&root.join(scene)).unwrap();
    let mut registry = ComponentRegistry::with_engine_defaults();
    registry.register(flight_descriptor());
    let e = id.0.to_string();
    let turn = |rev: &str, dry_run: bool, component: &str, field: &str, angles: Value| {
        json!({"label":"Turn glider","expected_revision":rev,"dry_run":dry_run,"edits":[
            {"op":"component.set_euler_yxz_deg","entity":e,"component":component,"field":field,
             "value":angles}]})
    };
    let read = json!({"entity":e});
    let flight = "fixture.flight";
    let angles = json!([30.0, 20.0, 10.0]);
    let calls = [
        ("docs_search", json!({"query":"euler_yxz_deg"})),
        ("tool_search", json!({"name":"transaction_apply"})),
        ("entity_get", read.clone()),
        (
            "transaction_apply",
            turn("0", true, flight, "heading", angles.clone()),
        ),
        ("entity_get", read.clone()),
        (
            "transaction_apply",
            turn("0", false, flight, "heading", angles.clone()),
        ),
        ("entity_get", read.clone()),
        (
            "transaction_apply",
            turn("1", true, flight, "gust", angles.clone()),
        ),
        (
            "transaction_apply",
            turn("1", true, flight, "altitude", angles.clone()),
        ),
        (
            "transaction_apply",
            turn("1", true, "fixture.kite", "heading", angles),
        ),
        (
            "transaction_apply",
            turn("1", true, flight, "heading", json!([30.0, 20.0])),
        ),
        ("undo", json!({"expected_revision":"1"})),
        ("entity_get", read),
    ];
    let replies = session(root, scene, registry, &calls);
    let data = |i: usize| &replies[i].1;
    let found = data(0)["matches"].as_array().unwrap();
    assert!(
        found
            .iter()
            .any(|m| m.to_string().contains("component.set_euler_yxz_deg")),
        "{}",
        data(0)
    );
    assert!(
        data(1).to_string().contains("component.set_euler_yxz_deg"),
        "{}",
        data(1)
    );
    assert!(data(2).get("euler_yxz_deg").is_none(), "{}", data(2));
    assert!(!replies[3].0, "{}", data(3));
    assert_eq!(data(4), data(2), "a preview changes nothing");
    assert!(!replies[5].0, "{}", data(5));
    let want = write_euler_yxz_deg([0.0, 0.0, 0.0, 1.0], [30.0, 20.0, 10.0]).unwrap();
    assert_eq!(
        as_f32(&data(6)["components"][flight]["heading"]),
        as_f32(&json!(want))
    );
    let shown = data(6)["euler_yxz_deg"][flight]["heading"]
        .as_array()
        .unwrap();
    for (got, want) in shown.iter().zip([30.0, 20.0, 10.0]) {
        assert!((got.as_f64().unwrap() - want).abs() < 1e-4, "{shown:?}");
    }
    for (i, field) in [(7, "gust"), (8, "altitude")] {
        let (is_error, d) = &replies[i];
        assert!(is_error, "{d}");
        assert_eq!(d["code"], "invalid_edit", "{d}");
        assert_eq!(
            (&d["path"], &d["got"]),
            (&json!("edits[0].field"), &json!(field)),
            "{d}"
        );
        assert!(
            d["expected"].as_str().unwrap().contains("x-patina-quat"),
            "{d}"
        );
        assert_eq!(d["mutated"], false, "{d}");
    }
    assert!(replies[9].0 && replies[10].0, "{} {}", data(9), data(10));
    assert!(!replies[11].0, "{}", data(11));
    assert_eq!(data(12)["components"], json!({}));
}

/// `prefab_edit` sets a prefab's rotation in degrees as `component.set_euler_yxz_deg` does, and both
/// prefab tools read the angles back.
#[test]
fn a_prefab_rotation_is_set_and_read_in_degrees() {
    use engine_scene::rotation::write_euler_yxz_deg;
    let temp = tempfile::tempdir().unwrap();
    let (root, scene) = (temp.path(), Path::new("map.scene.json"));
    SceneDocument::new_template("Sky", 16)
        .save_to_path(&root.join(scene))
        .unwrap();
    let prefab = "prefabs/kite.prefab.json";
    std::fs::create_dir_all(root.join("prefabs")).unwrap();
    let kite = engine_scene::PrefabDocument::new("fixture.kite", "Kite", "Test")
        .with_component("fixture.flight", json!({"heading": [0.0, 0.0, 0.0, -1.0]}));
    std::fs::write(root.join(prefab), serde_json::to_vec(&kite).unwrap()).unwrap();
    let registry = || {
        let mut registry = ComponentRegistry::with_engine_defaults();
        registry.register(flight_descriptor());
        registry
    };
    let _drafts = PREFAB_DRAFTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let draft = next_prefab_revision(root, scene, registry(), prefab);
    let turn = |rev: String, dry_run: bool, field: &str, angles: Value| {
        let mut args = json!({"path":prefab,"expected_revision":rev,"dry_run":dry_run,
            "op":"field_euler_yxz_deg","component":"fixture.flight","field":field});
        if !angles.is_null() {
            args["value"] = angles;
        }
        args
    };
    // The read takes the first revision and the preview the second.
    let angles = json!([30.0, 20.0, 10.0]);
    let calls = [
        ("prefab_read", json!({"path":prefab})),
        (
            "prefab_edit",
            turn(draft(1), true, "heading", angles.clone()),
        ),
        (
            "prefab_edit",
            turn(draft(1), false, "heading", angles.clone()),
        ),
        ("prefab_edit", turn(draft(3), true, "gust", angles)),
        ("prefab_edit", turn(draft(3), true, "heading", Value::Null)),
        (
            "prefab_edit",
            turn(draft(3), true, "heading", json!([0.0, 0.0, 0.0, 1.0])),
        ),
        (
            "prefab_edit",
            json!({"path":prefab,"expected_revision":draft(3),"dry_run":false,"op":"undo"}),
        ),
    ];
    let replies = session(root, scene, registry(), &calls);
    let data = |i: usize| &replies[i].1;
    let heading = |i: usize| &data(i)["definition"]["components"]["fixture.flight"]["heading"];
    let shown = |i: usize| &data(i)["euler_yxz_deg"]["fixture.flight"]["heading"];
    let want = write_euler_yxz_deg([0.0, 0.0, 0.0, -1.0], [30.0, 20.0, 10.0]).unwrap();
    assert!(want[3] < 0.0);
    for i in [0, 6] {
        assert!(!replies[i].0, "{}", data(i));
        assert_eq!(heading(i), &json!([0.0, 0.0, 0.0, -1.0]), "{}", data(i));
        for angle in shown(i).as_array().unwrap() {
            assert!(angle.as_f64().unwrap().abs() < 1e-9, "{}", data(i));
        }
    }
    for i in [1, 2] {
        assert!(!replies[i].0, "{}", data(i));
        assert_eq!(as_f32(heading(i)), as_f32(&json!(want)), "{}", data(i));
        for (got, want) in shown(i).as_array().unwrap().iter().zip([30.0, 20.0, 10.0]) {
            assert!((got.as_f64().unwrap() - want).abs() < 1e-4, "{}", data(i));
        }
    }
    assert!(replies[3].0, "{}", data(3));
    assert_eq!(
        (&data(3)["code"], &data(3)["path"]),
        (&json!("prefab_field_invalid"), &json!("field"))
    );
    assert!(replies[4].0, "{}", data(4));
    assert_eq!(
        (&data(4)["code"], &data(4)["path"]),
        (&json!("invalid_arguments"), &json!("value"))
    );
    assert!(replies[5].0, "{}", data(5));
    assert_eq!(data(5)["code"], "prefab_field_invalid", "{}", data(5));
    assert_eq!(
        (&data(5)["path"], &data(5)["got"]),
        (&json!("value"), &json!([0.0, 0.0, 0.0, 1.0]))
    );
}
