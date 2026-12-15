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
