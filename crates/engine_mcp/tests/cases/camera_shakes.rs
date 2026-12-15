//! The scene's named camera shakes are a registered scene property: an agent discovers, previews,
//! writes and undoes them through the generic scene tools, checked as Studio's Inspector checks
//! them, with no camera-specific MCP code.
use super::*;

#[test]
fn an_agent_authors_the_scene_s_camera_shakes_as_studio_does() {
    let tmp = tempfile::tempdir().unwrap();
    initial()
        .save_to_path(&tmp.path().join("map.scene.json"))
        .unwrap();
    let mut c = Client::new(tmp.path(), true);
    let read = c.call("scene_properties", json!({}), true);
    let field = read["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["key"] == "camera_shakes")
        .expect("camera_shakes is discoverable")
        .clone();
    assert_eq!(field["schema"]["maxProperties"], 32);
    assert!(
        field["description"]
            .as_str()
            .unwrap()
            .contains("patina.camera_shake")
    );
    let tx = |value: &Value, preview: bool| {
        json!({"label": "Camera shakes", "expected_revision": "0", "dry_run": preview,
               "edits": [{"op": "scene.property.set", "field": "camera_shakes", "value": value}]})
    };
    let shakes = json!({
        "tremor": {"kind": "rumble", "trauma": 1.0, "max_offset_px": [3.0, 2.0],
                   "decay_per_tick": 0.05, "step_ticks": 4},
        "bump": {"kind": "kick", "x": [2, -1], "hold_ticks": 2}});
    // A value the shake would clamp is refused with the shake and field named; nothing changes.
    let mut clamped = shakes.clone();
    clamped["bump"]["hold_ticks"] = json!(1);
    let refused = c.call("transaction_apply", tx(&clamped, false), false);
    assert_eq!(refused["code"], "invalid_edit", "{refused}");
    let text = refused.to_string();
    assert!(text.contains("camera_shakes"), "{text}");
    assert!(
        text.contains(r#"shake \"bump\": hold_ticks is 1; expected at least 2"#),
        "{text}"
    );
    // So is an unknown field, rather than dropped.
    let mut typo = shakes.clone();
    typo["bump"]["hold_tick"] = json!(2);
    let refused = c.call("transaction_apply", tx(&typo, false), false);
    assert!(refused.to_string().contains("hold_tick"), "{refused}");
    // A dry run checks without writing.
    c.call("transaction_apply", tx(&shakes, true), true);
    let read = c.call("scene_properties", json!({}), true);
    assert!(read["properties"].get("camera_shakes").is_none());
    assert_eq!(read["revision"], "0");
    c.call("transaction_apply", tx(&shakes, false), true);
    let read = c.call("scene_properties", json!({}), true);
    // Studio's Inspector writes the same value through the same check.
    let mut studio = StudioState::new_with_sample();
    studio.doc = initial();
    studio
        .set_scene_property("camera_shakes", Some(shakes.clone()))
        .unwrap();
    assert_eq!(
        read["properties"]["camera_shakes"],
        studio.doc.properties["camera_shakes"]
    );
    assert!(
        studio
            .set_scene_property("camera_shakes", Some(clamped))
            .is_err()
    );
    // What both players play from it.
    let profile = engine_scene::camera_shakes::profile(&studio.doc).unwrap();
    assert_eq!(profile.0.len(), 2);
    c.call("undo", revision(1), true);
    let read = c.call("scene_properties", json!({}), true);
    assert!(read["properties"].get("camera_shakes").is_none());
}

/// A script that shakes the camera with a written preset the scene lacks is a warning in
/// `scene_validate` and in Studio's Problems list alike, until the scene names it.
#[test]
fn validation_names_a_shake_preset_the_scene_lacks_in_both_hosts() {
    let project = super::meadowbrook::meadowbrook_copy();
    let root = project.path();
    let guide = root.join("behaviors/guide.pscript");
    let source = std::fs::read_to_string(&guide).unwrap().replace(
        "  on interact(player)\n",
        "  on interact(player)\n    do patina.camera_shake(to: player, preset: \"quake\")\n",
    );
    std::fs::write(&guide, source).unwrap();
    let shakes = |c: &mut Client| -> Vec<Value> {
        c.call("scene_validate", json!({}), true)["problems"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["code"] == "scene.camera_shake_unknown")
            .cloned()
            .collect()
    };
    let mut c = super::meadowbrook::open(root, true);
    let warned = shakes(&mut c);
    assert_eq!(warned.len(), 1, "{warned:?}");
    assert_eq!(warned[0]["severity"], "warning");
    assert_eq!(warned[0]["asset_ref"], "behaviors/guide.pscript");
    let message = warned[0]["message"].as_str().unwrap();
    assert!(
        message.contains("preset \"quake\" at line 6, which is not one of this scene's camera shakes (it has none)"),
        "{message}"
    );
    let studio = super::uncompilable_script::studio(root);
    let in_studio: Vec<Value> = super::uncompilable_script::studio_problems(&studio)
        .into_iter()
        .filter(|p| p["code"] == "scene.camera_shake_unknown")
        .collect();
    assert_eq!(in_studio, warned, "Studio's Problems list says the same");
    // Once the scene names it, neither host warns.
    c.call(
        "transaction_apply",
        json!({"label": "Quake", "expected_revision": "0", "dry_run": false,
               "edits": [{"op": "scene.property.set", "field": "camera_shakes",
                          "value": {"quake": {"kind": "kick", "x": [2], "hold_ticks": 2}}}]}),
        true,
    );
    assert_eq!(shakes(&mut c), Vec::<Value>::new());
}
