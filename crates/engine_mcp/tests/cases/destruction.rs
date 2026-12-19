use super::*;
use engine_scene::destruction::{inspect, preview};

const FOUR: &str = "four_pillars.structure.json";
const ONE: &str = "one_pillar.structure.json";

fn set(rev: u32, entity: &str, edits: &[(&str, Value)], dry_run: bool) -> Value {
    let edits: Vec<_> = edits
        .iter()
        .map(|(field, value)| json!({"op":"component.set","entity":entity,"component":"engine.destructible","field":field,"value":value}))
        .collect();
    json!({"expected_revision":rev.to_string(),"label":"Destructible","dry_run":dry_run,"edits":edits})
}

fn codes(findings: &Value) -> Vec<String> {
    findings
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["code"].as_str().unwrap().to_owned())
        .collect()
}

#[test]
fn destructible_component_and_checks_discover_edit_validate_undo_over_stdio_and_match_studio() {
    let root = tempfile::tempdir().unwrap();
    for (name, raw) in [
        (
            FOUR,
            include_str!("../../../../testdata/destruction/four_pillars.structure.json"),
        ),
        (
            ONE,
            include_str!("../../../../testdata/destruction/one_pillar.structure.json"),
        ),
    ] {
        fs::write(root.path().join(name), raw).unwrap();
    }
    let mut baseline = SceneDocument::new_template("House", 16);
    let house = baseline.allocate_entity_id();
    let crate_id = baseline.allocate_entity_id();
    for id in [house, crate_id] {
        baseline.entities.insert(
            id,
            EntityRecord {
                extra: Default::default(),
                id,
                prefab: None,
                // Placed, so its structure is what is judged: without a transform the one
                // finding is that it has nowhere to stand.
                components: [("engine.transform".to_owned(), json!({"xy": [0.0, 0.0]}))].into(),
            },
        );
    }
    let path = root.path().join("map.scene.json");
    baseline.save_to_path(&path).unwrap();
    let h = house.0.to_string();

    // Discover and read without write access: the component by registration, the checks
    // as read tools.
    let mut ro = Client::new(root.path(), false);
    let tools = ro.rpc("tools/list", json!({}));
    assert!(
        tools.to_string().len() < 32768,
        "{}",
        tools.to_string().len()
    );
    let names: Vec<_> = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_owned())
        .collect();
    // One tool for every destruction read keeps tools/list inside its budget.
    assert_eq!(
        names
            .iter()
            .filter(|n| n.starts_with("destruction"))
            .count(),
        1
    );
    assert!(names.contains(&"destruction".to_owned()));
    let docs = ro.call("docs_search", json!({"query":"destruction"}), true);
    assert!(
        docs["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["component"] == "engine.destructible"),
        "{docs}"
    );
    let schema = ro.call(
        "schema_describe",
        json!({"component":"engine.destructible"}),
        true,
    );
    let fields = schema["fields"].as_array().unwrap();
    assert_eq!(fields.len(), 4);
    assert!(fields[3]["schema"]["oneOf"].is_array());
    assert!(
        fields[0]["schema"]["enum"]
            .as_array()
            .unwrap()
            .contains(&json!("multiplayer_safe"))
    );
    assert_eq!(
        fields[2]["schema"]["x-patina-asset"],
        "destruction_structure"
    );
    let none = ro.call("destruction", json!({"operation":"validate",}), true);
    assert_eq!(none["ok"], true);
    assert_eq!(none["destructibles"], 0);
    assert_eq!(
        ro.call(
            "destruction",
            json!({"operation":"report","entity":h}),
            false
        )["code"],
        "not_destructible"
    );
    assert_eq!(
        ro.call(
            "destruction",
            json!({"operation":"report","entity":"999999"}),
            false
        )["code"],
        "unknown_entity"
    );
    assert_eq!(
        ro.call(
            "destruction",
            json!({"operation":"validate","entity":"01"}),
            false
        )["code"],
        "invalid_id"
    );
    assert_eq!(
        ro.call(
            "destruction",
            json!({"operation":"validate","scene":"x"}),
            false
        )["code"],
        "invalid_arguments"
    );
    let denied = ro.call(
        "transaction_apply",
        set(0, &h, &[("preset", json!("structural"))], false),
        false,
    );
    assert_eq!(denied["code"], "permission_denied");
    drop(ro);

    let mut c = Client::new(root.path(), true);
    // Invalid values are refused before anything applies.
    c.call(
        "transaction_apply",
        set(0, &h, &[("preset", json!("everything"))], false),
        false,
    );
    c.call(
        "transaction_apply",
        set(
            0,
            &h,
            &[("structure", json!("../outside.structure.json"))],
            false,
        ),
        false,
    );
    // A dry run changes nothing.
    let make = [("preset", json!("structural")), ("structure", json!(FOUR))];
    assert_eq!(
        c.call("transaction_apply", set(0, &h, &make, true), true)["revision"],
        "0"
    );
    assert!(
        c.call("entity_get", json!({"entity":h}), true)["components"]
            .get("engine.destructible")
            .is_none()
    );
    assert_eq!(
        c.call("destruction", json!({"operation":"validate",}), true)["destructibles"],
        0
    );

    // Make it destructible on four pillars: it holds, with the support numbers to show for it,
    // but its pieces have no shapes, so it cannot stand in a world (item 94).
    c.call("transaction_apply", set(0, &h, &make, false), true);
    let got = c.call("entity_get", json!({"entity":h}), true)["components"]["engine.destructible"]
        .clone();
    assert_eq!(got["structure"], FOUR);
    let four = c.call("destruction", json!({"operation":"validate",}), true);
    assert_eq!(
        (
            four["ok"].clone(),
            four["destructibles"].clone(),
            four["errors"].clone()
        ),
        (json!(false), json!(1), json!(1)),
        "{four}"
    );
    assert_eq!(codes(&four["findings"]), ["destruction.shapeless_piece"]);
    let report = c.call(
        "destruction",
        json!({"operation":"report","entity":h}),
        true,
    );
    let a = &report["structures"][0]["analysis"];
    assert_eq!(
        (&a["pieces"], &a["anchors"], &a["bonds"], &a["overloaded"]),
        (&json!(6), &json!(1), &json!(8), &json!(0)),
        "{report}"
    );
    assert_eq!(a["unsupported"], json!([]));
    assert_eq!(a["cooked_hash"].as_str().unwrap().len(), 16);
    assert!(a["weak_points"].as_array().unwrap().len() <= 8);
    assert_eq!(a["budgets_3d"]["active_bodies"], 512);
    assert_eq!(a["budgets_3d_weak"]["active_bodies"], 256);

    // One corner pillar does not hold the floor: an authoring error pointing into the file.
    c.call(
        "transaction_apply",
        set(1, &h, &[("structure", json!(ONE))], false),
        true,
    );
    let bad = c.call(
        "destruction",
        json!({"operation":"validate","entity":h}),
        true,
    );
    assert_eq!(bad["ok"], false);
    let f = &bad["findings"][0];
    assert_eq!(f["code"], "destruction.overloaded_at_rest", "{bad}");
    assert_eq!(f["severity"], "error");
    assert_eq!(f["entity"], h);
    assert!(
        f["path"]
            .as_str()
            .unwrap()
            .starts_with("one_pillar.structure.json#")
    );
    assert!(!f["hint"].as_str().unwrap().is_empty());

    // Undo and redo move the check with the scene.
    c.call("undo", revision(2), true);
    assert_eq!(
        codes(&c.call("destruction", json!({"operation":"validate",}), true)["findings"]),
        ["destruction.shapeless_piece"]
    );
    c.call("redo", revision(3), true);
    assert_eq!(
        codes(&c.call("destruction", json!({"operation":"validate",}), true)["findings"]),
        ["destruction.overloaded_at_rest"]
    );

    // A missing file and an uncooked destructible are distinct, structured findings.
    c.call(
        "transaction_apply",
        set(4, &h, &[("structure", json!("gone.structure.json"))], false),
        true,
    );
    let missing = c.call("destruction", json!({"operation":"validate",}), true);
    assert_eq!(
        codes(&missing["findings"]),
        ["destruction.structure_missing"]
    );
    assert_eq!(
        missing["findings"][0]["path"],
        format!("scene/entities/{h}/components/engine.destructible/structure")
    );
    c.call(
        "transaction_apply",
        set(5, &h, &[("structure", json!(""))], false),
        true,
    );
    let uncooked = c.call("destruction", json!({"operation":"validate",}), true);
    assert_eq!(codes(&uncooked["findings"]), ["destruction.not_cooked"]);
    assert_eq!(
        (&uncooked["ok"], &uncooked["errors"], &uncooked["warnings"]),
        (&json!(false), &json!(1), &json!(0))
    );
    c.call(
        "transaction_apply",
        set(6, &h, &[("structure", json!(FOUR))], false),
        true,
    );
    c.call("scene_save", revision(7), true);
    let committed = SceneDocument::load_from_path(&path).unwrap();
    let mcp_report = c.call("destruction", json!({"operation":"report",}), true);
    // Exporting a cooked-file destructible is covered by
    // `a_cooked_structure_file_travels_with_the_export_from_studio_and_mcp_alike`.

    // Studio makes the same edits through its inspector path and sees the same report.
    let mut studio = StudioState::new_with_sample();
    studio.doc = baseline;
    studio.files.project_root = Some(root.path().to_owned());
    for (field, value) in make {
        studio
            .set_entity_property(house, "engine.destructible", field, value, None)
            .unwrap();
    }
    assert_eq!(studio.doc, committed);
    let studio_report = inspect(
        studio.files.project_root.as_deref(),
        &studio.doc,
        &studio.registry,
        &studio.prefabs,
        None,
    )
    .unwrap();
    // Compared as the text an agent receives, parsed the same way.
    let studio_text = serde_json::to_value(&studio_report).unwrap().to_string();
    assert_eq!(
        serde_json::from_str::<Value>(&studio_text).unwrap(),
        mcp_report["structures"]
    );
}

#[test]
fn a_recipe_cooks_a_wall_and_a_sledgehammer_preview_makes_a_hole_without_changing_the_scene() {
    let root = tempfile::tempdir().unwrap();
    let mut doc = SceneDocument::new_template("Yard", 16);
    let id = doc.allocate_entity_id();
    doc.entities.insert(
        id,
        EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            // Placed, so its structure is what is judged: without a transform the one
            // finding is that it has nowhere to stand.
            components: [("engine.transform".to_owned(), json!({"xy": [0.0, 0.0]}))].into(),
        },
    );
    doc.save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    let e = id.0.to_string();
    let wall = json!({"shape":"brick_wall","size_m":[4.0,2.0,0.2],"brick_m":[0.4,0.1]});
    let mut c = Client::new(root.path(), true);
    // A recipe the cooker refuses is refused as an edit.
    let mut tiny = wall.clone();
    tiny["brick_m"] = json!([0.001, 0.1]);
    c.call(
        "transaction_apply",
        set(0, &e, &[("recipe", tiny)], false),
        false,
    );
    assert_eq!(
        c.call(
            "transaction_apply",
            set(0, &e, &[("recipe", wall.clone())], true),
            true
        )["revision"],
        "0"
    );
    c.call(
        "transaction_apply",
        set(0, &e, &[("recipe", wall.clone())], false),
        true,
    );
    let report = c.call(
        "destruction",
        json!({"operation":"report","entity":e}),
        true,
    );
    assert_eq!(report["ok"], true, "{report}");
    let a = &report["structures"][0]["analysis"];
    assert_eq!(a["pieces"], 211);
    let centre = a["centre_m"].clone();

    // Five sledgehammer blows at the centre, in a sandbox.
    let blow = json!({"kind":"melee","amount":400.0,"position":centre,"direction":[0,0,-1]});
    let hits = json!({"operation":"preview","entity":e,"hits":[blow.clone(),blow.clone(),blow.clone(),blow.clone(),blow]});
    let before = c.call("entity_get", json!({"entity":e}), true);
    let history = c.call("history_list", json!({}), true);
    let out = c.call("destruction", hits.clone(), true);
    assert!(out["bonds_broken"].as_u64().unwrap() > 0, "{out}");
    assert!(out["pieces_loose"].as_u64().unwrap() > 0, "{out}");
    assert_eq!(out["events"][0]["event"], "damage");
    assert_eq!(out["events"][0]["tick"], 1);
    assert_eq!(
        out["analysis"]["overloaded"], 0,
        "the rest of the wall stands"
    );
    assert_eq!(c.call("entity_get", json!({"entity":e}), true), before);
    assert_eq!(c.call("history_list", json!({}), true), history);
    // Read-only sessions can preview the saved scene and get the same answer, but not edit.
    c.call("scene_save", revision(1), true);
    let mut ro = Client::new(root.path(), false);
    assert_eq!(ro.call("destruction", hits, true), out);
    ro.call(
        "transaction_apply",
        set(1, &e, &[("preset", json!("cover"))], false),
        false,
    );
    drop(ro);
    // Studio's Test calls the same preview.
    let mut studio = StudioState::new_with_sample();
    studio.doc = doc.clone();
    studio.files.project_root = Some(root.path().to_owned());
    studio
        .set_entity_property(id, "engine.destructible", "recipe", wall, None)
        .unwrap();
    let blows: Vec<engine_destruction::Hit> = (0..5)
        .map(|_| engine_destruction::Hit {
            piece: engine_destruction::PieceId(0),
            kind: engine_destruction::journal::DamageKind::Melee,
            amount: 400.0,
            position: serde_json::from_value(centre.clone()).unwrap(),
            direction: [0.0, 0.0, -1.0],
            source: 0,
        })
        .collect();
    let studio_preview = preview(
        studio.files.project_root.as_deref(),
        &studio.doc,
        &studio.registry,
        &studio.prefabs,
        id,
        &blows,
    )
    .unwrap();
    // Through the same value-then-text path the server sends.
    let text = serde_json::to_value(&studio_preview).unwrap().to_string();
    assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), out);

    // Refusals: a recipe and a file at once, unknown entities, too many hits, bad hits.
    c.call(
        "transaction_apply",
        set(1, &e, &[("structure", json!("wall.structure.json"))], false),
        true,
    );
    let both = c.call("destruction", json!({"operation":"validate",}), true);
    assert_eq!(both["findings"][0]["code"], "destruction.source_conflict");
    c.call("undo", revision(2), true);
    let many: Vec<_> = (0..65)
        .map(|_| json!({"kind":"melee","amount":1.0,"position":[0,0,0]}))
        .collect();
    assert_eq!(
        c.call(
            "destruction",
            json!({"operation":"preview","entity":e,"hits":many}),
            false
        )["code"],
        "too_many_hits"
    );
    let typo = json!({"operation":"preview","entity":e,"hits":[{"kind":"melee","amount":1.0,"position":[0,0,0],"energy":5}]});
    c.call("destruction", typo, false);
    for bad in [
        json!({"operation":"preview","hits":[]}),
        json!({"operation":"preview","entity":e}),
        json!({"operation":"validate","hits":[]}),
    ] {
        assert_eq!(
            c.call("destruction", bad, false)["code"],
            "invalid_arguments"
        );
    }
    assert_eq!(
        c.call(
            "destruction",
            json!({"operation":"preview","entity":"424242","hits":[]}),
            false
        )["code"],
        "unknown_entity"
    );
    let far = json!({"operation":"preview","entity":e,"hits":[{"kind":"melee","amount":1.0,"position":[0,0,0],"piece":99999}]});
    assert_eq!(
        c.call("destruction", far, false)["code"],
        "destruction.unknown_piece"
    );
    // Undoing the recipe leaves an uncooked destructible.
    c.call("undo", revision(3), true);
    let none = c.call("destruction", json!({"operation":"validate",}), true);
    assert_eq!(none["destructibles"], 0, "{none}");
}

/// Pixels of `rgba` in a debug capture.
fn capture_pixels(cap: &Value, rgba: [u8; 4]) -> usize {
    use base64::Engine as _;
    let png_bytes = base64::engine::general_purpose::STANDARD
        .decode(cap["image"]["data"].as_str().unwrap())
        .unwrap();
    let mut reader = png::Decoder::new(std::io::Cursor::new(png_bytes))
        .read_info()
        .unwrap();
    let mut pixels = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut pixels).unwrap();
    pixels[..info.buffer_size()]
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| **px == rgba)
        .count()
}

#[test]
fn a_debug_session_hit_knocks_bricks_loose_that_fall_are_drawn_and_replay_from_a_pin() {
    let root = tempfile::tempdir().unwrap();
    let data_root = tempfile::tempdir().unwrap();
    let mut doc = SceneDocument::new_template("Yard", 16);
    let id = doc.allocate_entity_id();
    let mut components = std::collections::BTreeMap::new();
    components.insert("engine.transform".to_owned(), json!({"xy": [160.0, 120.0]}));
    components.insert(
        "engine.destructible".to_owned(),
        json!({"preset":"structural","material":"brick","structure":"",
            "recipe":{"shape":"brick_wall","size_m":[4.0,2.0,0.2],"brick_m":[0.4,0.1]}}),
    );
    doc.entities.insert(
        id,
        EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            components,
        },
    );
    let other = doc.allocate_entity_id();
    doc.entities.insert(
        other,
        EntityRecord {
            extra: Default::default(),
            id: other,
            prefab: None,
            components: Default::default(),
        },
    );
    // A runner on the ground, left of the wall (its face is at x 96).
    let runner = doc.allocate_entity_id();
    let mut legs = std::collections::BTreeMap::new();
    legs.insert("engine.transform".to_owned(), json!({"xy": [60.0, 100.0]}));
    doc.entities.insert(
        runner,
        EntityRecord {
            extra: Default::default(),
            id: runner,
            prefab: None,
            components: legs,
        },
    );
    doc.save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    let e = id.0.to_string();
    let mut cmd = command(root.path(), "map.scene.json", true);
    cmd.arg("--execute")
        .env("PATINA_DEBUG_DATA_ROOT", data_root.path());
    let mut c = Client::launch(cmd);
    let tools = c.rpc("tools/list", json!({}));
    let debug = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "debug_session")
        .unwrap()
        .clone();
    let ops = &debug["inputSchema"]["properties"]["op"]["enum"];
    assert!(ops.as_array().unwrap().iter().any(|o| o == "hit"), "{ops}");
    assert!(tools.to_string().len() < 32768);
    let before = c.call("entity_get", json!({"entity":e}), true);
    let history = c.call("history_list", json!({}), true);

    // Before a session, and with arguments missing or wrong, a hit is refused and explained.
    let err = c.call("debug_session", json!({"op":"hit"}), false);
    assert_eq!(err["code"], "no_debug_session", "{err}");
    c.call("debug_session", json!({"op":"start","hz":60}), true);
    let inspect = c.call("debug_session", json!({"op":"inspect"}), true);
    let wall = &inspect["destruction"]["structures"][0];
    assert_eq!(wall["entity"], e);
    assert_eq!(wall["intact"], 210, "{inspect}");
    assert!(
        wall["max_stress"].as_f64().unwrap() < 1.0,
        "a standing wall holds"
    );
    assert_eq!(wall["sagging"], 0);
    assert_eq!(inspect["destruction"]["skipped"], json!([]));
    let blow = json!({"op":"hit","entity":e,"position":[160.0,88.0],"kind":"melee","amount":400.0});
    let mut partial = blow.clone();
    partial.as_object_mut().unwrap().remove("kind");
    let err = c.call("debug_session", partial, false);
    assert_eq!(
        (err["code"].as_str(), err["path"].as_str()),
        (Some("invalid_arguments"), Some("kind")),
        "{err}"
    );
    let mut stranger = blow.clone();
    stranger["entity"] = json!(other.0.to_string());
    let err = c.call("debug_session", stranger, false);
    assert_eq!(err["code"], "destruction.unknown_structure", "{err}");
    let mut wild = blow.clone();
    wild["amount"] = json!(-1.0);
    let err = c.call("debug_session", wild, false);
    assert_eq!(err["code"], "destruction.hit_invalid", "{err}");
    let mut typo = blow.clone();
    typo["kind"] = json!("hammer");
    c.call("debug_session", typo, false);
    assert_eq!(
        c.call("debug_session", json!({"op":"inspect"}), true)["tick"],
        0,
        "refused hits step nothing"
    );

    // Three sledgehammer blows at the middle of the wall, 1 m up, then let it fall.
    let mut kinds = Vec::new();
    for _ in 0..3 {
        let out = c.call("debug_session", blow.clone(), true);
        for ev in out["events"].as_array().unwrap() {
            if ev["kind"] != "destruction" {
                continue;
            }
            kinds.push(ev["event"]["event"].as_str().unwrap().to_owned());
        }
    }
    assert_eq!(
        kinds.iter().filter(|k| *k == "damage").count(),
        3,
        "{kinds:?}"
    );
    assert!(kinds.iter().any(|k| k == "bond_broken"), "{kinds:?}");
    let falling = c.call("debug_session", json!({"op":"step","ticks":5}), true);
    let detached = falling["events"]
        .as_array()
        .unwrap()
        .iter()
        .any(|ev| ev["event"]["event"] == "detached");
    let inspect = c.call("debug_session", json!({"op":"inspect"}), true);
    let mid_fall = inspect["destruction"]["digest"]
        .as_str()
        .unwrap()
        .to_owned();
    let wall = &inspect["destruction"]["structures"][0];
    assert!(
        detached || wall["falling"].as_u64().unwrap() > 0,
        "{falling}"
    );
    assert!(wall["intact"].as_u64().unwrap() < 210, "{inspect}");
    let cap = c.call("debug_session", json!({"op":"capture","entity":e}), true);
    assert!(
        capture_pixels(&cap, [168, 168, 160, 255]) > 0,
        "intact bricks drawn"
    );
    assert!(
        capture_pixels(&cap, [250, 120, 40, 255]) + capture_pixels(&cap, [130, 96, 64, 255]) > 0,
        "loose bricks drawn"
    );
    let settled = c.call("debug_session", json!({"op":"step","ticks":600}), true);
    let digest = settled["state_digest"].as_str().unwrap().to_owned();
    let inspect = c.call("debug_session", json!({"op":"inspect"}), true);
    let wall = &inspect["destruction"]["structures"][0];
    assert_eq!(
        (wall["falling"].as_u64(), wall["waiting"].as_u64()),
        (Some(0), Some(0)),
        "{inspect}"
    );
    assert!(wall["rubble"].as_u64().unwrap() > 0, "{inspect}");

    // Studio's Play runs the same runtime: the same blows on the same ticks of its 60 Hz
    // solver give the same destruction digest, and its Play journal replays them.
    let mut studio = StudioState::new_with_sample();
    studio.doc = doc.clone();
    studio.files.project_root = Some(root.path().to_owned());
    let refused = studio
        .queue_hit_in_play(engine_editor::replay::PlayHit {
            target: id,
            kind: engine_destruction::journal::DamageKind::Melee,
            amount: 400.0,
            position: [160.0, 88.0],
        })
        .unwrap_err();
    assert_eq!(refused.code, "destruction.not_playing");
    studio.start_play().unwrap();
    let hit = engine_editor::replay::PlayHit {
        target: id,
        kind: engine_destruction::journal::DamageKind::Melee,
        amount: 400.0,
        position: [160.0, 88.0],
    };
    let mut stranger = hit.clone();
    stranger.target = other;
    assert_eq!(
        studio.queue_hit_in_play(stranger).unwrap_err().code,
        "destruction.unknown_structure"
    );
    for _ in 0..3 {
        studio.hit_in_play(&hit).unwrap();
        studio.step_play(1.0 / 60.0, glam::Vec2::ZERO);
    }
    for _ in 0..5 {
        studio.step_play(1.0 / 60.0, glam::Vec2::ZERO);
    }
    let (d, sim) = studio.play_destruction().unwrap();
    assert_eq!(format!("{:016x}", d.digest(sim)), mid_fall, "mid-fall");
    for _ in 0..600 {
        studio.step_play(1.0 / 60.0, glam::Vec2::ZERO);
    }
    let (d, sim) = studio.play_destruction().unwrap();
    assert_eq!(
        format!("{:016x}", d.digest(sim)),
        inspect["destruction"]["digest"].as_str().unwrap(),
        "Studio's Play and MCP's debug_session break the wall the same way"
    );
    studio.stop_play();

    // Scrubbing replays the hits from the rolling journal, digest-checked every tick.
    let back = c.call("debug_session", json!({"op":"scrub","tick":2}), true);
    assert_ne!(back["state_digest"], digest);
    let again = c.call("debug_session", json!({"op":"scrub","tick":608}), true);
    assert_eq!(again["state_digest"], digest);

    // A pin replays the session from disk to the same digest.
    let pin = c.call(
        "debug_pins",
        json!({"op":"create","note":"Wall comes down after three blows","entity":e,"category":"gameplay"}),
        true,
    );
    let pin_id = pin["id"].as_str().unwrap().to_owned();
    let verified = c.call(
        "debug_pins",
        json!({"op":"verify_replay","id":pin_id}),
        true,
    );
    assert_eq!(verified["verified"], true, "{verified}");
    assert_eq!(verified["state_digest"], digest);

    // The standing wall blocks characters: the runner walks right and stops at its face.
    let run = c.call(
        "debug_session",
        json!({"op":"step","ticks":30,"entity":runner.0.to_string(),"movement":[1.0,0.0]}),
        true,
    );
    let blocked = run["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|ev| ev["kind"] == "collision_blocked")
        .unwrap_or_else(|| panic!("{run}"));
    assert_eq!(blocked["blocked_x"], true);
    let x = blocked["position"][0].as_f64().unwrap();
    assert!(
        (x + 14.0 - 96.0).abs() < 0.5,
        "stopped at the face: {blocked}"
    );

    // None of it touched the authored scene: the debugger's actions are audited, not undoable.
    c.call("debug_session", json!({"op":"stop"}), true);
    assert_eq!(c.call("entity_get", json!({"entity":e}), true), before);
    let after = c.call("history_list", json!({}), true);
    for key in ["revision", "undo_count", "redo_count"] {
        assert_eq!(after[key], history[key], "{key}");
    }
    assert!(
        after["actions"]
            .as_array()
            .unwrap()
            .iter()
            .all(|a| a["revision"] == "0")
    );
}

#[test]
fn a_cut_dollhouse_sags_over_mcp_before_it_gives_way() {
    let root = tempfile::tempdir().unwrap();
    let data_root = tempfile::tempdir().unwrap();
    fs::write(
        root.path().join("dollhouse.structure.json"),
        include_str!("../../../../testdata/destruction/dollhouse.structure.json"),
    )
    .unwrap();
    let mut doc = SceneDocument::new_template("Street", 16);
    let id = doc.allocate_entity_id();
    let mut components = std::collections::BTreeMap::new();
    components.insert("engine.transform".to_owned(), json!({"xy": [400.0, 300.0]}));
    components.insert(
        "engine.destructible".to_owned(),
        json!({"preset":"structural","material":"concrete",
            "structure":"dollhouse.structure.json","recipe":null}),
    );
    doc.entities.insert(
        id,
        EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            components,
        },
    );
    doc.save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    let e = id.0.to_string();
    let mut cmd = command(root.path(), "map.scene.json", true);
    cmd.arg("--execute")
        .env("PATINA_DEBUG_DATA_ROOT", data_root.path());
    let mut c = Client::launch(cmd);
    c.call("debug_session", json!({"op":"start","hz":60}), true);
    let inspect = c.call("debug_session", json!({"op":"inspect"}), true);
    assert_eq!(inspect["destruction"]["skipped"], json!([]), "{inspect}");
    let house = &inspect["destruction"]["structures"][0];
    assert_eq!(
        (house["entity"].as_str(), house["intact"].as_u64()),
        (Some(e.as_str()), Some(26))
    );
    assert_eq!(house["sagging"], 0);

    // A sledgehammer through the left ground-floor column's middle joint, 1 m up.
    c.call(
        "debug_session",
        json!({"op":"hit","entity":e,"position":[400.0 - 2.2 * 32.0, 300.0 - 32.0],"kind":"melee","amount":400.0}),
        true,
    );
    c.call("debug_session", json!({"op":"step","ticks":40}), true);
    let inspect = c.call("debug_session", json!({"op":"inspect"}), true);
    let house = &inspect["destruction"]["structures"][0];
    assert_eq!(house["intact"], 26, "still standing: {inspect}");
    assert!(
        house["sagging"].as_u64().unwrap() > 0,
        "but sagging: {inspect}"
    );
    assert!(house["max_stress"].as_f64().unwrap() > 1.0, "{inspect}");

    // Then it gives way.
    let later = c.call("debug_session", json!({"op":"step","ticks":200}), true);
    let kinds: Vec<&str> = later["events"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|ev| ev["kind"] == "destruction")
        .map(|ev| ev["event"]["event"].as_str().unwrap())
        .collect();
    assert!(
        kinds.contains(&"bond_broken") && kinds.contains(&"detached"),
        "{kinds:?}"
    );
    let inspect = c.call("debug_session", json!({"op":"inspect"}), true);
    assert_eq!(
        inspect["destruction"]["structures"][0]["intact"], 12,
        "{inspect}"
    );
}

/// The wall art: 128 by 64, each pixel's red and green telling where in the art it is.
fn wall_texel(x: u32, y: u32) -> [u8; 4] {
    let x = u8::try_from(x).unwrap();
    let y = u8::try_from(y).unwrap();
    [40 + x, 30 + 2 * y, 200, 255]
}

/// A project whose brick wall at (160, 120) wears its own 128 by 64 sprite, pivot at the foot
/// centre, and a second wall turned 30 degrees, which cannot be cut. Returns the scene and the
/// two walls' IDs.
fn walled_project(root: &Path) -> (SceneDocument, SceneEntityId, SceneEntityId) {
    std::fs::create_dir_all(root.join("art")).unwrap();
    let mut px = Vec::new();
    for y in 0..64 {
        for x in 0..128 {
            px.extend(wall_texel(x, y));
        }
    }
    let mut png_bytes = Vec::new();
    let mut enc = png::Encoder::new(&mut png_bytes, 128, 64);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().unwrap().write_image_data(&px).unwrap();
    std::fs::write(root.join("art/wall.png"), png_bytes).unwrap();
    std::fs::write(
        root.join("art/wall.sprite.json"),
        json!({"version":1,"id":"wall","name":"Wall","pivot":[64,64],
            "sources":[{"id":"wall","path":"art/wall.png"}],"layout":{"kind":"images"}})
        .to_string(),
    )
    .unwrap();
    let mut doc = SceneDocument::new_template("Yard", 16);
    let wall = |doc: &mut SceneDocument, xy: [f32; 2], rotation_deg: f32| {
        let id = doc.allocate_entity_id();
        let mut components = std::collections::BTreeMap::new();
        components.insert(
            "engine.transform".to_owned(),
            json!({"xy": xy, "rotation_deg": rotation_deg}),
        );
        components.insert(
            "engine.destructible".to_owned(),
            json!({"preset":"structural","material":"brick","structure":"",
                "recipe":{"shape":"brick_wall","size_m":[4.0,2.0,0.2],"brick_m":[0.4,0.1]}}),
        );
        components.insert(
            "engine.sprite_source".to_owned(),
            json!({"source":"art/wall.sprite.json","sheet":"merged","clip":"default"}),
        );
        doc.entities.insert(
            id,
            EntityRecord {
                extra: Default::default(),
                id,
                prefab: None,
                components,
            },
        );
        id
    };
    let upright = wall(&mut doc, [160.0, 120.0], 0.0);
    let turned = wall(&mut doc, [900.0, 120.0], 30.0);
    doc.save_to_path(&root.join("map.scene.json")).unwrap();
    (doc, upright, turned)
}

/// A debug capture's pixels.
fn capture_rgba(cap: &Value) -> Vec<u8> {
    use base64::Engine as _;
    let png_bytes = base64::engine::general_purpose::STANDARD
        .decode(cap["image"]["data"].as_str().unwrap())
        .unwrap();
    let mut reader = png::Decoder::new(std::io::Cursor::new(png_bytes))
        .read_info()
        .unwrap();
    let mut pixels = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut pixels).unwrap();
    assert_eq!((info.width, info.height), (320, 180));
    pixels.truncate(info.buffer_size());
    pixels
}

/// Studio's Play destruction drawn from its art the way MCP's capture draws it, on a clear
/// 320 by 180 canvas centred on `focus`.
fn studio_art(studio: &StudioState, focus: [f32; 2]) -> Vec<u8> {
    let (d, sim) = studio.play_destruction().unwrap();
    let art = studio.play_destruction_art().unwrap();
    let mut canvas = vec![0u8; 320 * 180 * 4];
    let origin = [focus[0] - 160.0, focus[1] - 90.0];
    art.rasterize(&art.quads(d, sim), &mut canvas, 320, 180, origin);
    canvas
}

/// Studio's own Play frame, rendered by its GPU viewport at the game camera centred on
/// `focus`, or `None` without `gpu`: the test probes it once with `headless_gpu`, which fails
/// closed when a GPU is required and otherwise prints its one skip line.
fn studio_frame(
    studio: &mut StudioState,
    gpu: Option<&engine_render::GpuContext>,
    focus: [f32; 2],
) -> Option<Vec<u8>> {
    use engine_editor::viewport_gpu::{StudioAtlasData, WgpuViewportRenderer};
    let gpu = gpu?;
    studio.set_camera_center(glam::Vec2::from(focus)).unwrap();
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let texture = renderer.render_game_frame_to_texture(&gpu.device, &gpu.queue, studio, 320, 180);
    Some(engine_render::read_texture_rgba8(gpu, &texture).unwrap())
}

/// Every opaque pixel of `art` whose neighbours are opaque too (away from crop edges, where
/// GPU and CPU rasterizing rules may differ by a pixel), and how many of them `frame` shows
/// within one pixel and two levels per channel.
fn interior_matches(art: &[u8], frame: &[u8]) -> (usize, usize) {
    let px = |img: &[u8], x: i32, y: i32| -> Option<[u8; 4]> {
        if !(0..320).contains(&x) || !(0..180).contains(&y) {
            return None;
        }
        let i = usize::try_from((y * 320 + x) * 4).unwrap();
        Some(img[i..i + 4].try_into().unwrap())
    };
    let near = |a: [u8; 4], b: [u8; 4]| (0..3).all(|k| a[k].abs_diff(b[k]) <= 2);
    let (mut interior, mut shown) = (0, 0);
    for y in 0..180 {
        for x in 0..320 {
            let around = (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (x + dx, y + dy)));
            if !around
                .clone()
                .all(|(ax, ay)| px(art, ax, ay).is_some_and(|p| p[3] == 255))
            {
                continue;
            }
            interior += 1;
            let want = px(art, x, y).unwrap();
            if around
                .clone()
                .any(|(ax, ay)| px(frame, ax, ay).is_some_and(|f| near(f, want)))
            {
                shown += 1;
            }
        }
    }
    (interior, shown)
}

#[test]
fn studio_play_and_mcp_capture_draw_a_breaking_wall_from_its_own_art() {
    let _gpu_guard = super::hold_headless_gpu();
    let gpu = super::headless_gpu();
    let root = tempfile::tempdir().unwrap();
    let data_root = tempfile::tempdir().unwrap();
    let (doc, wall, turned) = walled_project(root.path());
    let e = wall.0.to_string();
    let mut cmd = command(root.path(), "map.scene.json", true);
    cmd.arg("--execute")
        .env("PATINA_DEBUG_DATA_ROOT", data_root.path());
    let mut c = Client::launch(cmd);
    c.call("debug_session", json!({"op":"start","hz":60}), true);

    // The turned wall stands, but its art cannot be cut: it is drawn as boxes, and says why.
    let inspect = c.call("debug_session", json!({"op":"inspect"}), true);
    let fallback = &inspect["destruction"]["art_fallback"];
    assert_eq!(fallback.as_array().unwrap().len(), 1, "{inspect}");
    assert_eq!(fallback[0]["code"], "destruction.sprite_not_cut");
    assert_eq!(
        fallback[0]["path"],
        format!("entities[{}].engine.sprite_source", turned.0)
    );
    assert_eq!(
        inspect["destruction"]["structures"]
            .as_array()
            .unwrap()
            .len(),
        2
    );

    // Standing, the upright wall is its whole art, every pixel where the art puts it: art
    // pixel (x, y) at world (96 + x, 56 + y), which this capture shows at (96 + x, 116 + y).
    let focus = [160.0, 30.0];
    let capture = |c: &mut Client| {
        capture_rgba(&c.call(
            "debug_session",
            json!({"op":"capture","entity":e,"position":focus}),
            true,
        ))
    };
    let at = |img: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = usize::try_from((y * 320 + x) * 4).unwrap();
        img[i..i + 4].try_into().unwrap()
    };
    let standing = capture(&mut c);
    let mut home = 0;
    for y in 0..64 {
        for x in 0..128 {
            if at(&standing, 96 + x, 116 + y) == wall_texel(x, y) {
                home += 1;
            }
        }
    }
    assert_eq!(
        home,
        128 * 64,
        "the standing wall is its art, pixel for pixel"
    );

    // Three blows at the middle, then half a second of falling.
    let blow = json!({"op":"hit","entity":e,"position":[160.0,88.0],"kind":"melee","amount":400.0});
    for _ in 0..3 {
        c.call("debug_session", blow.clone(), true);
    }
    c.call("debug_session", json!({"op":"step","ticks":30}), true);
    let falling = capture(&mut c);
    // The bricks knocked loose settle as rubble, still drawn from their own art: nothing in
    // view is drawn as boxes (the turned wall is far out of view).
    let now = c.call("debug_session", json!({"op":"inspect"}), true);
    assert!(
        now["destruction"]["structures"][0]["rubble"]
            .as_u64()
            .unwrap()
            > 0,
        "{now}"
    );
    let cap = c.call(
        "debug_session",
        json!({"op":"capture","entity":e,"position":focus}),
        true,
    );
    for (state, colour) in [
        ("intact", [168, 168, 160, 255]),
        ("falling", [250, 120, 40, 255]),
        ("rubble", [130, 96, 64, 255]),
    ] {
        assert_eq!(
            capture_pixels(&cap, colour),
            0,
            "no {state} boxes over the art"
        );
    }
    // Studio's Play, given the same blows on the same ticks, draws exactly the same pieces.
    let mut studio = StudioState::new_with_sample();
    studio.doc = doc.clone();
    studio.files.project_root = Some(root.path().to_owned());
    studio.start_play().unwrap();
    assert!(
        studio
            .play_destruction_art()
            .unwrap()
            .get(engine_destruction::StructureId(wall.0))
            .is_some()
    );
    assert_eq!(
        studio.play_destruction_art().unwrap().issues()[0].code,
        "destruction.sprite_not_cut"
    );
    let compare = |studio: &mut StudioState, capture: &[u8], when: &str| {
        let art = studio_art(studio, focus);
        let mut drawn = 0;
        for (s, m) in art
            .as_chunks::<4>()
            .0
            .iter()
            .zip(capture.as_chunks::<4>().0)
        {
            if s[3] == 255 {
                drawn += 1;
                assert_eq!(s, m, "{when}: MCP's capture shows Studio's pieces");
            }
        }
        assert!(drawn >= 128 * 64 / 2, "{when}: {drawn}");
        // And Studio's GPU viewport puts the same art in the same places.
        if let Some(frame) = studio_frame(studio, gpu.as_ref(), focus) {
            let (interior, shown) = interior_matches(&art, &frame);
            assert!(interior > 4000, "{when}: {interior}");
            assert!(
                shown * 100 >= interior * 99,
                "{when}: {shown} of {interior}"
            );
        }
    };
    compare(&mut studio, &standing, "standing");
    let hit = engine_editor::replay::PlayHit {
        target: wall,
        kind: engine_destruction::journal::DamageKind::Melee,
        amount: 400.0,
        position: [160.0, 88.0],
    };
    for _ in 0..3 {
        studio.hit_in_play(&hit).unwrap();
        studio.step_play(1.0 / 60.0, glam::Vec2::ZERO);
    }
    for _ in 0..30 {
        studio.step_play(1.0 / 60.0, glam::Vec2::ZERO);
    }
    let inspect = c.call("debug_session", json!({"op":"inspect"}), true);
    let (d, sim) = studio.play_destruction().unwrap();
    assert_eq!(
        format!("{:016x}", d.digest(sim)),
        inspect["destruction"]["digest"].as_str().unwrap()
    );
    compare(&mut studio, &falling, "after the blows");
    // Every piece, rubble included, is drawn from the art.
    let (d, sim) = studio.play_destruction().unwrap();
    let quads = studio.play_destruction_art().unwrap().quads(d, sim);
    let boxes: usize = d
        .bodies_of(engine_destruction::StructureId(wall.0), sim)
        .iter()
        .map(|b| b.boxes.len())
        .sum();
    assert_eq!((quads.len(), boxes), (210, 210));

    // A charge in the wall's left end: the engine's blast push throws the bricks it frees,
    // turning as they fly. Mid-flight, both still draw the same pieces, turned the same way.
    let charge =
        json!({"op":"hit","entity":e,"position":[104.0,104.0],"kind":"explosive","amount":60000.0});
    c.call("debug_session", charge, true);
    c.call("debug_session", json!({"op":"step","ticks":12}), true);
    let flying = capture(&mut c);
    studio
        .hit_in_play(&engine_editor::replay::PlayHit {
            target: wall,
            kind: engine_destruction::journal::DamageKind::Explosive,
            amount: 60000.0,
            position: [104.0, 104.0],
        })
        .unwrap();
    for _ in 0..13 {
        studio.step_play(1.0 / 60.0, glam::Vec2::ZERO);
    }
    let inspect = c.call("debug_session", json!({"op":"inspect"}), true);
    let (d, sim) = studio.play_destruction().unwrap();
    assert_eq!(
        format!("{:016x}", d.digest(sim)),
        inspect["destruction"]["digest"].as_str().unwrap(),
        "the same push in Studio and over MCP"
    );
    let quads = studio.play_destruction_art().unwrap().quads(d, sim);
    let turned = quads.iter().filter(|q| q.rotation.abs() > 0.05).count();
    assert!(turned > 0, "thrown bricks turn as they fly");
    let mut moved = 0;
    for y in 0..180 {
        for x in 0..320 {
            let p = at(&flying, x, y);
            if p[2] == 200 && p[3] == 255 && (40..168).contains(&p[0]) {
                let (tx, ty) = (u32::from(p[0] - 40), u32::from(p[1].saturating_sub(30) / 2));
                moved += u32::from((96 + tx, 116 + ty) != (x, y));
            }
        }
    }
    assert!(
        moved > 100,
        "thrown bricks are drawn from their own art: {moved}"
    );
    compare(&mut studio, &flying, "mid-flight");
    // The turned bricks alone: Studio's GPU turns them the way MCP's capture does.
    let art = studio.play_destruction_art().unwrap();
    let tilted: Vec<_> = quads
        .iter()
        .filter(|q| q.rotation.abs() > 0.3)
        .cloned()
        .collect();
    let mut mask = vec![0u8; 320 * 180 * 4];
    art.rasterize(
        &tilted,
        &mut mask,
        320,
        180,
        [focus[0] - 160.0, focus[1] - 90.0],
    );
    let full = studio_art(&studio, focus);
    if let Some(frame) = studio_frame(&mut studio, gpu.as_ref(), focus) {
        // Each tilted pixel as the full drawing shows it (other bricks may cover it).
        let mut want = vec![0u8; 320 * 180 * 4];
        for (i, m) in mask.as_chunks::<4>().0.iter().enumerate() {
            if m[3] == 255 {
                want[i * 4..i * 4 + 4].copy_from_slice(&full[i * 4..i * 4 + 4]);
            }
        }
        let (interior, shown) = interior_matches(&want, &frame);
        assert!(interior > 40, "tilted: {interior}");
        assert!(
            shown * 100 >= interior * 95,
            "tilted: {shown} of {interior}"
        );
    }
    studio.stop_play();
}

/// Stub players in `dir`: the plain web player and native player, and the ones built with
/// dynamics and with destruction. Returns the environment that points export at them.
pub(super) fn stub_players(dir: &Path) -> Vec<(&'static str, std::path::PathBuf)> {
    let web = |name: &str, bytes: &[u8]| {
        let d = dir.join(name);
        fs::create_dir_all(&d).unwrap();
        fs::write(
            d.join("index.html"),
            format!("<script src={name}.js></script>"),
        )
        .unwrap();
        fs::write(d.join(format!("{name}.js")), "export default function(){};").unwrap();
        fs::write(
            d.join(format!("{name}_bg.wasm")),
            [b"\0asm\x01\0\0\0", bytes].concat(),
        )
        .unwrap();
        for icon in ["icon-192.png", "icon-512.png"] {
            fs::write(d.join(icon), b"png").unwrap();
        }
        fs::write(d.join("manifest.webmanifest"), "{}").unwrap();
        d
    };
    let native = |name: &str| {
        let p = dir.join(name);
        let magic: &[u8] = if cfg!(target_os = "windows") {
            b"MZ\x90\0"
        } else if cfg!(target_os = "macos") {
            b"\xCF\xFA\xED\xFE"
        } else {
            b"\x7fELF"
        };
        fs::write(&p, [magic, name.as_bytes()].concat()).unwrap();
        p
    };
    vec![
        ("PATINA_WEB_PLAYER", web("authored_scene", b"plain")),
        (
            "PATINA_WEB_PLAYER_DESTRUCTION",
            web("authored_scene_destruction", b"with destruction, larger"),
        ),
        (
            "PATINA_WEB_PLAYER_DYNAMICS",
            web("authored_scene_dynamics", b"with dynamics"),
        ),
        ("PATINA_NATIVE_PLAYER", native("patina-player")),
        (
            "PATINA_NATIVE_PLAYER_DYNAMICS",
            native("patina-player-dynamics"),
        ),
        (
            "PATINA_NATIVE_PLAYER_DESTRUCTION",
            native("patina-player-destruction"),
        ),
    ]
}

/// Every file under `dir`, relative, for checking that a refusal wrote nothing.
pub(super) fn tree(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p.clone());
            }
            out.push(p.strip_prefix(dir).unwrap().display().to_string());
        }
    }
    out.sort();
    out
}

#[test]
fn a_destructible_scene_exports_with_the_destruction_player_from_studio_and_mcp_alike() {
    use engine_sprite::project::export::{
        ExportTarget, export_scene, player_for_scene, preflight_export,
    };
    let root = tempfile::tempdir().unwrap();
    let players = tempfile::tempdir().unwrap();
    let env = stub_players(players.path());
    let player = |name: &str| env.iter().find(|(k, _)| *k == name).unwrap().1.clone();
    let (doc, _, _) = walled_project(root.path());
    let mut cmd = command(root.path(), "map.scene.json", true);
    for (k, v) in &env {
        cmd.env(k, v);
    }
    let mut c = Client::launch(cmd);

    // The dry run counts the destruction player's bytes and is ready.
    let plan = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"0","dry_run":true}),
        true,
    );
    assert_eq!(
        (plan["ready"].as_bool(), &plan["warnings"]),
        (Some(true), &json!([])),
        "{plan}"
    );
    let with = player("PATINA_WEB_PLAYER_DESTRUCTION");
    let shell: u64 = fs::read_dir(&with)
        .unwrap()
        .map(|e| e.unwrap().metadata().unwrap().len())
        .sum();
    assert!(plan["estimated_bytes"].as_u64().unwrap() > shell, "{plan}");

    // MCP's export carries the destruction player and not the plain one.
    let mcp = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"0"}),
        true,
    );
    let files = mcp["files"].as_object().unwrap();
    assert!(
        files.contains_key("authored_scene_destruction_bg.wasm"),
        "{mcp}"
    );
    assert!(files.contains_key("authored_scene_destruction.js"));
    assert!(!files.contains_key("authored_scene_bg.wasm"));
    assert!(files.contains_key("assets/art/wall.png"));

    // Studio's Export window picks the player with Studio's own registry and prefabs (its
    // Check and Export call `template_for_scene`, which locates the player this names), then
    // calls the same export with it: the same game.
    let studio = StudioState::new_with_sample();
    assert_eq!(
        player_for_scene(&doc, &studio.registry, &studio.prefabs),
        "authored_scene_destruction"
    );
    let receipt = export_scene(
        root.path(),
        Some(""),
        &doc,
        &studio.registry,
        &studio.prefabs,
        ExportTarget::Web,
        &with,
    )
    .unwrap();
    assert_eq!(receipt, mcp, "Studio and MCP export the same game");
    let studio_plan = preflight_export(
        root.path(),
        Some(""),
        &doc,
        &studio.registry,
        &studio.prefabs,
        ExportTarget::Web,
        Ok(&with),
    )
    .unwrap();
    let mut mcp_plan = plan.clone();
    mcp_plan.as_object_mut().unwrap().remove("dry_run");
    assert_eq!(serde_json::to_value(studio_plan).unwrap(), mcp_plan);

    // Refusals change nothing.
    let before = tree(root.path());
    // A destructible scene in the plain player would stand unrun.
    let e = export_scene(
        root.path(),
        Some(""),
        &doc,
        &studio.registry,
        &studio.prefabs,
        ExportTarget::Web,
        &player("PATINA_WEB_PLAYER"),
    )
    .unwrap_err();
    assert!(e.message.contains("authored_scene_destruction"), "{e}");
    // A scene without destructibles never carries the destruction player.
    let mut plain = doc.clone();
    for record in plain.entities.values_mut() {
        record.components.remove("engine.destructible");
    }
    let e = export_scene(
        root.path(),
        Some(""),
        &plain,
        &studio.registry,
        &studio.prefabs,
        ExportTarget::Web,
        &with,
    )
    .unwrap_err();
    assert!(e.message.contains("no destructibles"), "{e}");
    assert_eq!(
        player_for_scene(&plain, &studio.registry, &studio.prefabs),
        "authored_scene"
    );
    // A destructible the game could not stand would export unrun: refused with the check
    // Studio's inspector and Play use. Uncooked (the component's defaults), a recipe that does
    // not cook, and one with nowhere to stand.
    let first = *doc.entities.keys().next().unwrap();
    let unstandable = |edit: &dyn Fn(&mut std::collections::BTreeMap<String, Value>)| {
        let mut d = doc.clone();
        edit(&mut d.entities.get_mut(&first).unwrap().components);
        d
    };
    for (scene, want) in [
        (
            unstandable(&|c| {
                c.insert(
                    "engine.destructible".into(),
                    json!({"preset":"structural","material":"concrete","structure":"","recipe":null}),
                );
            }),
            "destruction.not_cooked",
        ),
        (
            unstandable(&|c| {
                c.insert(
                    "engine.destructible".into(),
                    json!({"preset":"structural","material":"brick","structure":"",
                        "recipe":{"shape":"grid","size_m":[4.0,2.0,0.2],"cells":[0,1,1]}}),
                );
            }),
            "recipe.cells",
        ),
        (
            unstandable(&|c| {
                c.remove("engine.transform");
            }),
            "no engine.transform",
        ),
    ] {
        for e in [
            export_scene(
                root.path(),
                Some(""),
                &scene,
                &studio.registry,
                &studio.prefabs,
                ExportTarget::Web,
                &with,
            )
            .unwrap_err(),
            preflight_export(
                root.path(),
                Some(""),
                &scene,
                &studio.registry,
                &studio.prefabs,
                ExportTarget::Web,
                Ok(&with),
            )
            .unwrap_err(),
        ] {
            assert!(e.message.contains(want), "{want}: {e}");
            if want == "no engine.transform" {
                let finding = engine_scene::destruction::no_place(first.0);
                assert_eq!(e.code, finding.code);
                assert_eq!(e.path, finding.path);
                assert_eq!(e.entity.as_deref(), Some(finding.entity.as_str()));
            }
        }
    }
    if let Some(desktop) = ExportTarget::host_desktop() {
        let e = export_scene(
            root.path(),
            Some(""),
            &doc,
            &studio.registry,
            &studio.prefabs,
            desktop,
            &player("PATINA_NATIVE_PLAYER"),
        )
        .unwrap_err();
        assert!(e.message.contains("authored_scene_destruction"), "{e}");
    }
    // Over MCP too, the uncooked destructible is refused before anything is written.
    let mut uncooked = doc.clone();
    uncooked
        .entities
        .get_mut(&first)
        .unwrap()
        .components
        .insert(
            "engine.destructible".to_owned(),
            json!({"preset":"structural","material":"concrete","structure":"","recipe":null}),
        );
    uncooked
        .save_to_path(&root.path().join("uncooked.scene.json"))
        .unwrap();
    let mut cmd = command(root.path(), "uncooked.scene.json", true);
    for (k, v) in &env {
        cmd.env(k, v);
    }
    drop(c);
    let mut c = Client::launch(cmd);
    for dry_run in [true, false] {
        let refused = c.call(
            "scene_export",
            json!({"target":"web","expected_revision":"0","dry_run":dry_run}),
            false,
        );
        assert!(
            refused["message"]
                .as_str()
                .unwrap()
                .contains("destruction.not_cooked"),
            "{refused}"
        );
    }
    drop(c);
    fs::remove_file(root.path().join("uncooked.scene.json")).unwrap();
    let mut after = tree(root.path());
    after.retain(|p| !p.ends_with(".lock"));
    let mut expected = before.clone();
    expected.retain(|p| !p.ends_with(".lock"));
    assert_eq!(after, expected, "refusals wrote nothing");
}

#[test]
fn a_cooked_structure_file_travels_with_the_export_from_studio_and_mcp_alike() {
    use engine_scene::destruction::MAX_STRUCTURE_BYTES;
    use engine_sprite::project::export::{ExportTarget, export_scene, preflight_export};
    const HOUSE: &str = include_str!("../../../../testdata/destruction/dollhouse.structure.json");
    const ONE_PILLAR: &str =
        include_str!("../../../../testdata/destruction/one_pillar.structure.json");
    let root = tempfile::tempdir().unwrap();
    let players = tempfile::tempdir().unwrap();
    let env = stub_players(players.path());
    let player = |name: &str| env.iter().find(|(k, _)| *k == name).unwrap().1.clone();
    let with = player("PATINA_WEB_PLAYER_DESTRUCTION");
    let (mut doc, house, _) = walled_project(root.path());
    fs::create_dir_all(root.path().join("structures")).unwrap();
    fs::write(
        root.path().join("structures/dollhouse.structure.json"),
        HOUSE,
    )
    .unwrap();
    let cooked = |structure: &str| json!({"preset":"structural","material":"concrete","structure":structure,"recipe":null});
    doc.entities.get_mut(&house).unwrap().components.insert(
        "engine.destructible".into(),
        cooked("structures/dollhouse.structure.json"),
    );
    doc.save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    let mut cmd = command(root.path(), "map.scene.json", true);
    for (k, v) in &env {
        cmd.env(k, v);
    }
    let mut c = Client::launch(cmd);

    // The dry run is ready, and the export carries the cooked file byte for byte.
    let plan = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"0","dry_run":true}),
        true,
    );
    assert_eq!(
        (plan["ready"].as_bool(), &plan["warnings"]),
        (Some(true), &json!([])),
        "{plan}"
    );
    let mcp = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"0"}),
        true,
    );
    let carried = "assets/structures/dollhouse.structure.json";
    assert_eq!(
        mcp["files"][carried].as_str(),
        Some(engine_core::digest::sha256_hex(HOUSE.as_bytes()).as_str()),
        "{mcp}"
    );
    let dir = root.path().join(mcp["directory"].as_str().unwrap());
    assert_eq!(fs::read_to_string(dir.join(carried)).unwrap(), HOUSE);
    let scene: Value =
        serde_json::from_slice(&fs::read(dir.join("assets/scene.json")).unwrap()).unwrap();
    assert!(
        scene["manifest"]["files"]["structures/dollhouse.structure.json"].is_string(),
        "the game's manifest enrolls the structure"
    );

    // Studio's export of the same scene is the same game.
    let studio = StudioState::new_with_sample();
    let receipt = export_scene(
        root.path(),
        Some(""),
        &doc,
        &studio.registry,
        &studio.prefabs,
        ExportTarget::Web,
        &with,
    )
    .unwrap();
    assert_eq!(receipt, mcp, "Studio and MCP export the same game");
    let studio_plan = preflight_export(
        root.path(),
        Some(""),
        &doc,
        &studio.registry,
        &studio.prefabs,
        ExportTarget::Web,
        Ok(&with),
    )
    .unwrap();
    let mut mcp_plan = plan.clone();
    mcp_plan.as_object_mut().unwrap().remove("dry_run");
    assert_eq!(serde_json::to_value(studio_plan).unwrap(), mcp_plan);

    // Refusals, with the inspector's codes, before anything is written.
    fs::write(root.path().join("structures/bad.structure.json"), "{}").unwrap();
    fs::write(
        root.path().join("structures/one_pillar.structure.json"),
        ONE_PILLAR,
    )
    .unwrap();
    fs::write(root.path().join("structures/dollhouse.json"), HOUSE).unwrap();
    fs::File::create(root.path().join("structures/huge.structure.json"))
        .unwrap()
        .set_len(MAX_STRUCTURE_BYTES + 1)
        .unwrap();
    let outside = tempfile::tempdir().unwrap();
    fs::write(outside.path().join("out.structure.json"), HOUSE).unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(
            outside.path().join("out.structure.json"),
            root.path().join("structures/out.structure.json"),
        )
        .unwrap();
        std::os::unix::fs::symlink(
            root.path().join("structures/dollhouse.structure.json"),
            root.path().join("structures/inside.structure.json"),
        )
        .unwrap();
    }
    let before = tree(root.path());
    let mut cases = vec![
        (
            cooked("structures/missing.structure.json"),
            "destruction.structure_missing",
        ),
        (
            cooked("structures/bad.structure.json"),
            "destruction.structure_invalid",
        ),
        (
            cooked("structures/one_pillar.structure.json"),
            "destruction.overloaded_at_rest",
        ),
        (
            cooked("structures/dollhouse.json"),
            "destruction.structure_path",
        ),
        (
            cooked("../outside.structure.json"),
            "destruction.structure_path",
        ),
        (
            cooked("structures/huge.structure.json"),
            "destruction.structure_too_large",
        ),
        (
            json!({"preset":"structural","material":"concrete",
                "structure":"structures/dollhouse.structure.json",
                "recipe":{"shape":"brick_wall","size_m":[4.0,2.0,0.2],"brick_m":[0.4,0.1]}}),
            "destruction.source_conflict",
        ),
    ];
    if cfg!(unix) {
        // A link out of the project fails the inspector's check; export reads no links at all.
        cases.push((
            cooked("structures/out.structure.json"),
            "destruction.structure_path",
        ));
        cases.push((cooked("structures/inside.structure.json"), "symlinks"));
    }
    for (component, want) in cases {
        let mut scene = doc.clone();
        scene
            .entities
            .get_mut(&house)
            .unwrap()
            .components
            .insert("engine.destructible".into(), component);
        for e in [
            export_scene(
                root.path(),
                Some(""),
                &scene,
                &studio.registry,
                &studio.prefabs,
                ExportTarget::Web,
                &with,
            )
            .unwrap_err(),
            preflight_export(
                root.path(),
                Some(""),
                &scene,
                &studio.registry,
                &studio.prefabs,
                ExportTarget::Web,
                Ok(&with),
            )
            .unwrap_err(),
        ] {
            assert!(e.message.contains(want), "{want}: {e}");
        }
    }
    // The plain player would stand it unrun.
    let e = export_scene(
        root.path(),
        Some(""),
        &doc,
        &studio.registry,
        &studio.prefabs,
        ExportTarget::Web,
        &player("PATINA_WEB_PLAYER"),
    )
    .unwrap_err();
    assert!(e.message.contains("authored_scene_destruction"), "{e}");
    // Over MCP, a missing file is refused alike, dry run and export.
    let mut missing = doc.clone();
    missing.entities.get_mut(&house).unwrap().components.insert(
        "engine.destructible".into(),
        cooked("structures/missing.structure.json"),
    );
    missing
        .save_to_path(&root.path().join("missing.scene.json"))
        .unwrap();
    let mut cmd = command(root.path(), "missing.scene.json", true);
    for (k, v) in &env {
        cmd.env(k, v);
    }
    drop(c);
    let mut c = Client::launch(cmd);
    for dry_run in [true, false] {
        let refused = c.call(
            "scene_export",
            json!({"target":"web","expected_revision":"0","dry_run":dry_run}),
            false,
        );
        assert!(
            refused["message"]
                .as_str()
                .unwrap()
                .contains("destruction.structure_missing"),
            "{refused}"
        );
    }
    drop(c);
    fs::remove_file(root.path().join("missing.scene.json")).unwrap();
    let mut after = tree(root.path());
    after.retain(|p| !p.ends_with(".lock"));
    let mut expected = before;
    expected.retain(|p| !p.ends_with(".lock"));
    assert_eq!(after, expected, "refusals wrote nothing");
}

/// A scene whose script hits its destructible (`patina.destruction_damage`) exports from
/// Studio and MCP alike, carrying the script; a hit with the wrong argument types is refused
/// by the script compiler before anything is written; `docs_search` finds the action as
/// Studio's script manual shows it. MCP runs no scene scripts, so landing
/// the hit is proven in Studio's Play and the exported game (docs/destruction.md).
#[test]
fn a_scene_whose_script_hits_its_destructible_exports_from_studio_and_mcp_alike() {
    use engine_sprite::project::export::{ExportTarget, export_scene, preflight_export};
    let root = tempfile::tempdir().unwrap();
    let players = tempfile::tempdir().unwrap();
    let env = stub_players(players.path());
    let with = env
        .iter()
        .find(|(k, _)| *k == "PATINA_WEB_PLAYER_DESTRUCTION")
        .unwrap()
        .1
        .clone();
    let (mut doc, wall, _) = walled_project(root.path());
    fs::create_dir_all(root.path().join("behaviors")).unwrap();
    let script = |args: &str| {
        format!(
            "object Wall\n  on interact(player)\n    do patina.destruction_damage(entity: self, {args})\n  end\nend\n"
        )
    };
    let good = script("x: 160, y: 88, kind: \"explosive\", amount: 60000");
    fs::write(root.path().join("behaviors/wall.pscript"), &good).unwrap();
    doc.entities.get_mut(&wall).unwrap().components.insert(
        "patina.behavior".into(),
        json!({"asset":"behaviors/wall.pscript"}),
    );
    doc.save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    let mut cmd = command(root.path(), "map.scene.json", true);
    for (k, v) in &env {
        cmd.env(k, v);
    }
    let mut c = Client::launch(cmd);
    // An agent finds the action as Studio's script manual shows it.
    let docs = c.call("docs_search", json!({"query":"destruction_damage"}), true);
    let action = docs["matches"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["script"] == "patina.destruction_damage")
        .unwrap_or_else(|| panic!("{docs}"));
    assert_eq!(action["kind"], "Action");
    assert!(
        action["example"]
            .as_str()
            .unwrap()
            .contains("do patina.destruction_damage(entity: self"),
        "{action}"
    );
    let plan = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"0","dry_run":true}),
        true,
    );
    assert_eq!(plan["ready"].as_bool(), Some(true), "{plan}");
    let mcp = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"0"}),
        true,
    );
    let dir = root.path().join(mcp["directory"].as_str().unwrap());
    let game: Value =
        serde_json::from_slice(&fs::read(dir.join("assets/scene.json")).unwrap()).unwrap();
    assert_eq!(
        game["scripts"]["behaviors/wall.pscript"].as_str(),
        Some(good.as_str())
    );
    let studio = StudioState::new_with_sample();
    let receipt = export_scene(
        root.path(),
        Some(""),
        &doc,
        &studio.registry,
        &studio.prefabs,
        ExportTarget::Web,
        &with,
    )
    .unwrap();
    assert_eq!(receipt, mcp, "Studio and MCP export the same game");
    let studio_plan = preflight_export(
        root.path(),
        Some(""),
        &doc,
        &studio.registry,
        &studio.prefabs,
        ExportTarget::Web,
        Ok(&with),
    )
    .unwrap();
    let mut mcp_plan = plan.clone();
    mcp_plan.as_object_mut().unwrap().remove("dry_run");
    assert_eq!(serde_json::to_value(studio_plan).unwrap(), mcp_plan);

    // Wrong argument types do not compile: refused in Studio and over MCP, nothing written.
    drop(c);
    let before = tree(root.path());
    for bad in [
        "x: \"160\", y: 88, kind: \"explosive\", amount: 60000",
        "x: 160, y: 88, kind: 3, amount: 60000",
        "x: 160, y: 88, kind: \"explosive\"",
    ] {
        fs::write(root.path().join("behaviors/wall.pscript"), script(bad)).unwrap();
        for e in [
            export_scene(
                root.path(),
                Some(""),
                &doc,
                &studio.registry,
                &studio.prefabs,
                ExportTarget::Web,
                &with,
            )
            .unwrap_err(),
            preflight_export(
                root.path(),
                Some(""),
                &doc,
                &studio.registry,
                &studio.prefabs,
                ExportTarget::Web,
                Ok(&with),
            )
            .unwrap_err(),
        ] {
            assert!(
                e.message.contains("behaviors/wall.pscript") && e.message.contains("PS0"),
                "{bad}: {e}"
            );
        }
        let mut cmd = command(root.path(), "map.scene.json", true);
        for (k, v) in &env {
            cmd.env(k, v);
        }
        let mut c = Client::launch(cmd);
        for dry_run in [true, false] {
            let refused = c.call(
                "scene_export",
                json!({"target":"web","expected_revision":"0","dry_run":dry_run}),
                false,
            );
            assert!(
                refused["message"].as_str().unwrap().contains("PS0"),
                "{bad}: {refused}"
            );
        }
    }
    fs::write(root.path().join("behaviors/wall.pscript"), &good).unwrap();
    let mut after = tree(root.path());
    after.retain(|p| !p.ends_with(".lock"));
    let mut expected = before;
    expected.retain(|p| !p.ends_with(".lock"));
    assert_eq!(after, expected, "refusals wrote nothing");
}

/// Play on a GPU that allows textures of at most 2048 pixels a side, as a GLES 3.0 adapter
/// Studio accepts may, draws a wall whose art is 2100 pixels wide without panicking: the art
/// is refused with a warning and none of it is drawn, from its own texture or any other.
#[test]
fn studio_play_draws_a_wall_whose_art_is_wider_than_the_gpu_allows() {
    use engine_editor::viewport_gpu::{StudioAtlasData, WgpuViewportRenderer};
    use engine_render::wgpu;
    let _gpu_guard = super::hold_headless_gpu();
    let Some(gpu) = super::headless_gpu() else {
        return;
    };
    let root = tempfile::tempdir().unwrap();
    let (doc, wall, _) = walled_project(root.path());
    let colour = [90, 60, 220, 255];
    let mut png_bytes = Vec::new();
    let mut enc = png::Encoder::new(&mut png_bytes, 2100, 64);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()
        .unwrap()
        .write_image_data(&colour.repeat(2100 * 64))
        .unwrap();
    std::fs::write(root.path().join("art/wall.png"), png_bytes).unwrap();

    let mut studio = StudioState::new_with_sample();
    studio.doc = doc;
    studio.files.project_root = Some(root.path().to_owned());
    studio.start_play().unwrap();
    let structure = engine_destruction::StructureId(wall.0);
    let art = studio.play_destruction_art().unwrap();
    assert_eq!(art.get(structure).map(|a| a.width), Some(2100));

    let (device, queue) = pollster::block_on(gpu.adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: wgpu::Limits {
            max_texture_dimension_2d: 2048,
            ..gpu.adapter.limits()
        },
        ..Default::default()
    }))
    .unwrap();
    let small = engine_render::GpuContext {
        instance: gpu.instance.clone(),
        adapter: gpu.adapter.clone(),
        device,
        queue,
    };
    studio
        .set_camera_center(glam::Vec2::new(160.0, 120.0))
        .unwrap();
    let mut renderer =
        WgpuViewportRenderer::new(&small.device, &small.queue, &StudioAtlasData::build());
    for _ in 0..2 {
        let texture =
            renderer.render_game_frame_to_texture(&small.device, &small.queue, &studio, 320, 180);
        let frame = engine_render::read_texture_rgba8(&small, &texture).unwrap();
        let near = |p: &[u8]| (0..3).all(|k| p[k].abs_diff(colour[k]) <= 2);
        assert!(!frame.as_chunks::<4>().0.iter().any(|p| near(p)));
    }
}
