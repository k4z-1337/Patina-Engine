use super::*;

#[test]
fn brush_paints_terrain_intent_undoes_and_rebuilds_atlas_on_reopen() {
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("map.scene.json");
    let doc = SceneDocument::new_template("Yard", 8);
    doc.save_to_path(&file).unwrap();
    let mut client = Client::new(temp.path(), true);
    let schema = client.call("scene_properties", json!({}), true);
    assert!(
        schema["fields"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f["key"] == "autotiles" && f["schema"]["$defs"]["terrain"].is_object())
    );
    let set: Value =
        serde_json::from_str(include_str!("../../../../testdata/terrain/yard.json")).unwrap();
    let mut tx = json!({"expected_revision":"0","label":"Plant wall","dry_run":true,"edits":[
        {"op":"scene.property.set","field":"autotiles","value":{"Collision":{"seed":"42","display":"Ground","set":set}}},
        {"op":"terrain.paint","layer":"Collision","cell":[-1,0],"terrain":1}
    ]});
    let tile = |client: &mut Client, layer: &str| {
        client.call("tile_get", json!({"layer":layer,"cell":[-1,0]}), true)["tile"].clone()
    };
    // Each refusal names the field the agent sent, with its value.
    let mut bad = tx.clone();
    bad["edits"][1]["terrain"] = json!(99);
    let refused = client.call("transaction_apply", bad, false);
    assert!(refused.to_string().contains("unknown terrain ID"));
    assert_eq!(
        (&refused["path"], &refused["got"]),
        (&json!("edits[1].terrain"), &json!(99))
    );
    let mut bad = tx.clone();
    bad["edits"][1]["layer"] = json!("Ground");
    let refused = client.call("transaction_apply", bad, false);
    assert!(refused.to_string().contains("authoritative terrain layer"));
    assert_eq!(
        (&refused["path"], &refused["got"]),
        (&json!("edits[1].layer"), &json!("Ground"))
    );
    // A fill reaches the terrain brush too, and is refused the same way.
    let mut bad = tx.clone();
    bad["edits"][1] = json!({"op":"tile.fill","layer":"Collision","cell":[-1,0],"tile":99});
    let refused = client.call("transaction_apply", bad, false);
    assert_eq!(
        (&refused["path"], &refused["got"]),
        (&json!("edits[1].tile"), &json!(99)),
        "{refused}"
    );
    client.call("transaction_apply", tx.clone(), true);
    assert_eq!(tile(&mut client, "Ground"), 0);
    tx["dry_run"] = json!(false);
    client.call("transaction_apply", tx.clone(), true);
    let atlas = tile(&mut client, "Ground");
    assert!(atlas.as_i64().unwrap() > 0);
    assert_eq!(tile(&mut client, "Collision"), 1);
    client.call("undo", revision(1), true);
    assert_eq!(tile(&mut client, "Ground"), 0);
    client.call("redo", revision(2), true);
    client.call("scene_save", revision(3), true);
    let saved = SceneDocument::load_from_path(&file).unwrap();
    let mut studio = StudioState::default();
    studio.doc = doc;
    studio
        .set_scene_property("autotiles", Some(tx["edits"][0]["value"].clone()))
        .unwrap();
    studio
        .paint_specific_tile_at("Collision", (-1, 0).into(), 1, None)
        .unwrap();
    assert_eq!(studio.doc, saved);
    drop(client);
    assert_eq!(tile(&mut Client::new(temp.path(), false), "Ground"), atlas);
}
