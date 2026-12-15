use super::*;

#[test]
fn author_preview_undo_and_redo_an_animated_gate() {
    let project = tempfile::tempdir().unwrap();
    let file = project.path().join("map.scene.json");
    let mut document = SceneDocument::new_template("Tween authoring", 16);
    let id = document.allocate_entity_id();
    document.entities.insert(
        id,
        EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            components: [("engine.transform".to_owned(), json!({"xy":[0,0]}))].into(),
        },
    );
    document.save_to_path(&file).unwrap();
    let mut client = Client::new(project.path(), true);
    let description = client.call(
        "schema_describe",
        json!({"component":"engine.tweens"}),
        true,
    );
    let schema = &description["fields"][0]["schema"];
    assert_eq!(
        schema["$defs"]["clip"]["properties"]["span"]["type"],
        "object"
    );
    let get = json!({"entity":id.0.to_string()});
    let original = client.call("entity_get", get.clone(), true)["components"].clone();
    let span = json!({"open":{"span":{
        "target":{"component":"engine.transform","field":"xy"},
        "from":[0,0],"to":[0,16],"ticks":6,"ease":{"in":"sine"}
    }}});
    let mut transaction = json!({
        "label":"Animate gate", "expected_revision":"0", "dry_run":true,
        "edits":[{"op":"component.set","entity":id.0.to_string(),"component":"engine.tweens","field":"clips","value":span}]
    });
    let mut invalid = transaction.clone();
    invalid["edits"][0]["value"]["open"]["span"]["ticks"] = json!(0);
    client.call("transaction_apply", invalid, false);
    let preview = client.call("transaction_apply", transaction.clone(), true);
    assert_eq!(preview["revision"], "0");
    assert_eq!(
        client.call("entity_get", get.clone(), true)["components"],
        original
    );
    transaction["dry_run"] = json!(false);
    assert_eq!(
        client.call("transaction_apply", transaction, true)["revision"],
        "1"
    );
    assert_eq!(
        client.call("entity_get", get.clone(), true)["components"]["engine.tweens"]["clips"],
        span
    );
    client.call("undo", revision(1), true);
    assert_eq!(
        client.call("entity_get", get.clone(), true)["components"],
        original
    );
    client.call("redo", revision(2), true);
    client.call("scene_save", revision(3), true);
    assert_eq!(
        SceneDocument::load_from_path(&file).unwrap().entities[&id].components["engine.tweens"]["clips"],
        span
    );
}

/// A scene whose script plays a tween exports with its clips from Studio and MCP alike (it was
/// refused before), and clips the game cannot play are refused by both with nothing written.
/// The tween's play is proven in `engine_editor`'s script host tests and the exported game.
#[test]
fn a_scene_with_tween_clips_exports_from_studio_and_mcp_alike() {
    use super::destruction::{stub_players, tree};
    use engine_sprite::project::export::{ExportTarget, export_scene, preflight_export};
    let root = tempfile::tempdir().unwrap();
    let players = tempfile::tempdir().unwrap();
    let env = stub_players(players.path());
    let plain = env
        .iter()
        .find(|(k, _)| *k == "PATINA_WEB_PLAYER")
        .unwrap()
        .1
        .clone();
    let studio = StudioState::new_with_sample();
    let mut doc = studio.doc.clone();
    for (path, script) in &studio.scripts.drafts.documents {
        let file = root.path().join(path);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, &script.source).unwrap();
    }
    fs::write(
        root.path().join("behaviors/bell.pscript"),
        "object Bell\n  on interact(player)\n    do patina.play_tween(clip: \"swing\")\n  end\nend\n",
    )
    .unwrap();
    let id = doc.allocate_entity_id();
    let clips = |ticks: u32| {
        json!({"clips": {"swing": {"span": {
            "target": {"component": "engine.transform", "field": "xy"},
            "from": [32, 96], "to": [32, 32], "ticks": ticks, "ease": "linear"}}}})
    };
    doc.entities.insert(
        id,
        EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            components: [
                ("engine.transform".to_owned(), json!({"xy": [32.0, 96.0]})),
                ("engine.tweens".to_owned(), clips(20)),
                (
                    "patina.behavior".to_owned(),
                    json!({"asset": "behaviors/bell.pscript"}),
                ),
            ]
            .into(),
        },
    );
    doc.save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    let launch = || {
        let mut cmd = command(root.path(), "map.scene.json", true);
        for (k, v) in &env {
            cmd.env(k, v);
        }
        Client::launch(cmd)
    };
    let mut c = launch();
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
        game["scene"]["entities"][id.0.to_string()]["components"]["engine.tweens"],
        clips(20)
    );
    let receipt = export_scene(
        root.path(),
        Some(""),
        &doc,
        &studio.registry,
        &studio.prefabs,
        ExportTarget::Web,
        &plain,
    )
    .unwrap();
    assert_eq!(receipt, mcp, "Studio and MCP export the same game");
    drop(c);

    // A clip of 0 ticks: refused by Studio and MCP, dry run and export, nothing written.
    doc.entities
        .get_mut(&id)
        .unwrap()
        .components
        .insert("engine.tweens".to_owned(), clips(0));
    doc.save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    let before = tree(root.path());
    for e in [
        export_scene(
            root.path(),
            Some(""),
            &doc,
            &studio.registry,
            &studio.prefabs,
            ExportTarget::Web,
            &plain,
        )
        .unwrap_err(),
        preflight_export(
            root.path(),
            Some(""),
            &doc,
            &studio.registry,
            &studio.prefabs,
            ExportTarget::Web,
            Ok(&plain),
        )
        .unwrap_err(),
    ] {
        assert!(
            e.message.contains("tween clips the game cannot play"),
            "{e}"
        );
    }
    let mut c = launch();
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
                .contains("tween clips the game cannot play"),
            "{refused}"
        );
    }
    let mut after = tree(root.path());
    after.retain(|p| !p.ends_with(".lock"));
    let mut expected = before;
    expected.retain(|p| !p.ends_with(".lock"));
    assert_eq!(after, expected, "refusals wrote nothing");
}
