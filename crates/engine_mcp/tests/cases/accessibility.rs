use super::*;
#[test]
fn menu_semantics_ime_caption_navigation_and_palette_are_shared_with_studio() {
    let tmp = tempfile::tempdir().unwrap();
    initial()
        .save_to_path(&tmp.path().join("map.scene.json"))
        .unwrap();
    let menu: Value =
        serde_json::from_str(include_str!("../../../../testdata/accessibility/menu.json")).unwrap();
    let mut c = Client::new(tmp.path(), true);
    let schema = c.call("scene_properties", json!({}), true);
    assert!(
        schema["fields"].as_array().unwrap().iter().any(
            |f| f["key"] == "accessible_menu" && f["schema"]["properties"]["pages"].is_object()
        )
    );
    let tx = |m: &Value, preview: bool| json!({"label":"Harbor office menu","expected_revision":"0","dry_run":preview,"edits":[{"op":"scene.property.set","field":"accessible_menu","value":m}]});
    let mut invalid = menu.clone();
    invalid["pages"]["ferry"]["items"][0]["text"] = json!("");
    assert_eq!(
        c.call("transaction_apply", tx(&invalid, true), false)["code"],
        "invalid_edit"
    );
    c.call("transaction_apply", tx(&menu, true), true);
    assert_eq!(
        c.call("ui_accessibility", json!({}), false)["code"],
        "ui_accessibility_error"
    );
    c.call("transaction_apply", tx(&menu, false), true);
    let mut studio = StudioState::new_with_sample();
    studio.doc = initial();
    studio
        .set_scene_property("accessible_menu", Some(menu))
        .unwrap();
    let inspect = json!({"reduced_motion":true,"text_scale":2,"actions":[{"target":"name","input":{"action":"focus"}},{"target":"name","input":{"action":"preedit","text":"か"}},{"target":"name","input":{"action":"commit","text":"海"}}]});
    let actual = c.call("ui_accessibility", inspect.clone(), true);
    let shared = engine_ui::accessibility::menu::preview(
        serde_json::from_value(studio.doc.properties["accessible_menu"].clone()).unwrap(),
        &serde_json::from_value::<Vec<_>>(inspect["actions"].clone()).unwrap(),
        &engine_ui::UiSettings {
            reduced_motion: true,
            text_scale: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let mut wire = actual.clone();
    let mut reference = shared;
    let ratio = |v: &mut Value| {
        v.as_object_mut()
            .unwrap()
            .remove("contrast_ratio")
            .unwrap()
            .as_f64()
            .unwrap()
    };
    assert!((ratio(&mut wire) - ratio(&mut reference)).abs() < 1e-12);
    assert_eq!(wire, reference);
    assert_eq!(actual["missing_control_labels"], json!([]));
    assert_eq!(actual["normal_text_contrast_pass"], true);
    assert_eq!(actual["button_flash_allowed"], false);
    assert!(
        actual["tree"]["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n["role"] == "text_input" && n["value"] == "Ari海")
    );
    let next = c.call(
        "ui_accessibility",
        json!({"actions":[{"target":"speak","input":{"action":"activate"}}]}),
        true,
    );
    assert_eq!(next["page"], "ferry");
    assert!(
        next["tree"]["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n["role"] == "status" && n["label"] == "Harbor bell: Two bells ring.")
    );
    c.call("undo", revision(1), true);
    assert_eq!(
        c.call("ui_accessibility", json!({}), false)["code"],
        "ui_accessibility_error"
    );
}

#[test]
fn menu_cue_sounds_are_authored_and_undone_like_other_scene_properties() {
    let project = tempfile::tempdir().unwrap();
    initial()
        .save_to_path(&project.path().join("map.scene.json"))
        .unwrap();
    let mut c = Client::new(project.path(), true);
    let field = "menu_cue_sounds";
    let read = c.call("scene_properties", json!({}), true);
    let schema = &read["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["key"] == field)
        .expect("menu cue sounds are discoverable")["schema"];
    assert_eq!(schema["additionalProperties"]["type"], "string");
    let tx = |value: &Value, preview: bool| {
        json!({
            "label":"Harbor bell","expected_revision":"0","dry_run":preview,
            "edits":[{"op":"scene.property.set","field":field,"value":value}]
        })
    };
    let docs = c.call("docs_search", json!({"query":field}), true);
    assert!(
        docs["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|hit| hit["component"] == "scene.properties" && hit["field"] == field)
    );
    let outside = json!({"bell":"../bell.wav"});
    let error = c.call("transaction_apply", tx(&outside, false), false);
    assert_eq!(error["code"], "invalid_edit");
    assert!(error.to_string().contains("bell"), "{error}");
    let sounds = json!({"bell":"sounds/bell.wav"});
    c.call("transaction_apply", tx(&sounds, true), true);
    assert_eq!(c.call("scene_properties", json!({}), true), read);
    c.call("transaction_apply", tx(&sounds, false), true);
    let saved = c.call("scene_properties", json!({}), true);
    assert_eq!(saved["properties"][field], sounds);
    let mut studio = StudioState::new_with_sample();
    studio.doc = initial();
    assert!(studio.set_scene_property(field, Some(outside)).is_err());
    studio.set_scene_property(field, Some(sounds)).unwrap();
    assert_eq!(studio.doc.properties[field], saved["properties"][field]);
    studio.undo().unwrap();
    c.call("undo", revision(1), true);
    assert!(!studio.doc.properties.contains_key(field));
    assert!(
        c.call("scene_properties", json!({}), true)["properties"]
            .get(field)
            .is_none()
    );
}

#[test]
fn menu_cue_sound_validation_names_the_cue_and_rechecks_the_recording() {
    use super::uncompilable_script::{mcp_problems, studio, studio_problems};
    let project = super::meadowbrook::meadowbrook_copy();
    let root = project.path();
    let scene = root.join(super::rename_prefab_references::MAIN);
    let mut doc = SceneDocument::load_from_path(&scene).unwrap();
    doc.properties.insert(
        "accessible_menu".into(),
        serde_json::from_str(include_str!("../../../../testdata/accessibility/menu.json")).unwrap(),
    );
    doc.properties.get_mut("accessible_menu").unwrap()["pages"]["ferry"]["items"][1]["cue"] =
        json!("second");
    doc.properties.insert(
        "menu_cue_sounds".into(),
        json!({"bell":"bell.wav", "second":"bell.wav"}),
    );
    doc.save_to_path(&scene).unwrap();
    let mut c = super::meadowbrook::open(root, false);
    let problems = |all: Vec<Value>| {
        all.into_iter()
            .filter(|p| p["code"] == "scene.menu_sound_unusable")
            .collect::<Vec<_>>()
    };
    for broken in [false, true] {
        if broken {
            std::fs::write(root.join("bell.wav"), b"bad recording").unwrap();
        }
        let issues = problems(mcp_problems(&mut c));
        assert_eq!(issues.len(), 2, "{issues:?}");
        assert_eq!(issues, problems(studio_problems(&studio(root))));
        for (problem, cue) in issues.iter().zip(["bell", "second"]) {
            assert_eq!(
                problem["finding"]["path"],
                format!("scene/properties/menu_cue_sounds/{cue}")
            );
            assert!(
                problem["message"]
                    .as_str()
                    .unwrap()
                    .contains(&format!("{cue:?}"))
            );
        }
        assert_eq!(issues[0]["asset_ref"], "bell.wav");
        assert_eq!(issues[0]["severity"], "error");
        let message = issues[0]["message"].as_str().unwrap();
        if broken {
            assert!(message.contains("WAV decode error"), "{message}");
        }
    }
    std::fs::write(root.join("bell.wav"), super::sound_loop::wav(8)).unwrap();
    assert!(problems(mcp_problems(&mut c)).is_empty());

    let sidecar = root.join("bell.wav.meta.json");
    std::fs::write(&sidecar, "{").unwrap();
    let mut play = studio(root);
    let issues = problems(mcp_problems(&mut c));
    assert_eq!(issues, problems(studio_problems(&play)));
    assert_eq!(issues.len(), 2);
    let reason = "bell.wav.meta.json: EOF while parsing an object at line 1 column 1";
    play.start_play().unwrap();
    play.game_menu_key().unwrap();
    play.game_menu_act("speak", engine_ui::accessibility::Input::Activate)
        .unwrap();
    for (issue, cue) in issues.iter().zip(["bell", "second"]) {
        assert!(issue["message"].as_str().unwrap().contains(reason));
        assert!(play.console.iter().any(|entry| {
            entry.text.contains(&format!("cue {cue:?} on page ferry"))
                && entry.text.contains(reason)
        }));
    }
    play.stop_play();
    std::fs::write(sidecar, r#"{"extra":true}"#).unwrap();
    assert!(problems(mcp_problems(&mut c)).is_empty());
    assert!(problems(studio_problems(&studio(root))).is_empty());
}
