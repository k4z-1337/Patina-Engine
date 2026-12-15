use super::*;
use engine_scene::project::{EmptyProject, ProjectDraft};

fn cold(root: &Path, write: bool) -> Client {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_patina-mcp"));
    cmd.arg("--stdio").arg("--project").arg(root);
    if write {
        cmd.arg("--write");
    }
    Client::launch(cmd)
}
fn create(dry_run: bool) -> Value {
    json!({"expected_revision":"0","project":{"name":"Paper town","tile_size":12},"dry_run":dry_run})
}
fn tools(client: &mut Client) -> Vec<String> {
    client.rpc("tools/list", json!({}))["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_owned())
        .collect()
}

#[test]
fn cold_creation_has_read_only_preview_guarded_history_and_identical_studio_files() {
    let parent = tempfile::tempdir().unwrap();
    let root = parent.path().join("Game");
    let mut reader = cold(&root, false);
    assert!(tools(&mut reader).contains(&"project_create".into()));
    assert!(!tools(&mut reader).contains(&"project_history".into()));
    reader.call("project_create", create(true), true);
    assert_eq!(
        reader.call("project_create", create(false), false)["code"],
        "permission_denied"
    );
    drop(reader);
    assert!(!root.exists());
    let mut c = cold(&root, true);
    let found = c.call("docs_search", json!({"query":"project"}), true);
    assert!(found["hits"].as_array().unwrap().len() >= 3);
    let mut invalid = create(false);
    invalid["project"]["tile_size"] = json!(0);
    c.call("project_create", invalid, false);
    let receipt = c.call("project_create", create(false), true);
    assert_eq!(receipt["audit"][0]["actor"], "stdio:test-studio");
    assert_eq!(receipt["revision"], "1");
    assert!(
        c.call(
            "project_history",
            json!({"expected_revision":"1","operation":"undo"}),
            true
        )["project"]
            .is_null()
    );
    c.call(
        "project_history",
        json!({"expected_revision":"1","operation":"redo"}),
        false,
    );
    c.call(
        "project_history",
        json!({"expected_revision":"2","operation":"redo"}),
        true,
    );
    std::fs::create_dir(&root).unwrap();
    let user_file = root.join("my-source.png");
    std::fs::write(&user_file, b"user data").unwrap();
    c.call(
        "project_history",
        json!({"expected_revision":"3","operation":"persist"}),
        false,
    );
    assert_eq!(std::fs::read(&user_file).unwrap(), b"user data");
    assert!(!root.join("scenes").exists());
    std::fs::remove_file(user_file).unwrap();
    c.call(
        "project_history",
        json!({"expected_revision":"3","operation":"persist"}),
        true,
    );
    let mut change = String::new();
    c.output.read_line(&mut change).unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&change).unwrap()["method"],
        "notifications/tools/list_changed"
    );
    assert!(tools(&mut c).contains(&"scene_summary".into()));
    assert_eq!(
        c.call("scene_summary", json!({}), true)["layers"],
        json!(["Ground", "Decor", "Collision"])
    );
    assert_eq!(c.call("scene_summary", json!({}), true)["entity_count"], 0);
    drop(c);
    let mut again = cold(&root, false);
    assert_eq!(
        again.call("session_info", json!({}), true)["scene"],
        "scenes/main.scene.json"
    );

    let studio_root = parent.path().join("StudioGame");
    let mut draft = ProjectDraft::default();
    draft
        .create(
            0,
            EmptyProject {
                name: "Paper town".into(),
                tile_size: 12,
            },
            false,
            "rust",
        )
        .unwrap();
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_staged_project(&studio_root, &draft).unwrap();
    assert!(studio.doc.entities.is_empty());
    assert_eq!(studio.files.project_name, "Paper town");
    assert_eq!(
        studio.files.entries.keys().collect::<Vec<_>>(),
        ["scenes/main.scene.json"]
    );
    // The starter prefabs resolve, as in every project, but Place offers none of them here.
    assert!(!studio.place_offers_starter);
    studio.place_category_filter = "All".into();
    assert!(studio.place_listed_prefabs().is_empty());
    assert!(studio.problems.is_empty());
    assert_eq!(studio.doc.next_entity_id, 1);
    assert!(studio.doc.tile_layers.iter().all(|l| l.chunks.is_empty()));
    for path in ["patina.project.json", "scenes/main.scene.json"] {
        assert_eq!(
            std::fs::read(root.join(path)).unwrap(),
            std::fs::read(studio_root.join(path)).unwrap()
        );
    }
    studio.open_project_directory(&root).unwrap();
    assert_eq!(studio.doc.tile_size, 12);
    assert_eq!(studio.files.entries.len(), 1);
    studio.open_sample_scene();
    assert!(studio.prefabs.get("npc.ranger").is_some());
    assert!(studio.place_offers_starter, "the person picked the sample");
    assert!(!studio.doc.entities.is_empty());
}

#[test]
fn competing_creators_never_mix_project_documents_or_overwrite_originals() {
    let parent = tempfile::tempdir().unwrap();
    let root = parent.path().join("shared");
    let gate = std::sync::Barrier::new(8);
    let winner = std::thread::scope(|scope| {
        let threads = (1..=8)
            .map(|n| {
                let (root, gate) = (&root, &gate);
                scope.spawn(move || {
                    let mut draft = ProjectDraft::default();
                    draft
                        .create(
                            0,
                            EmptyProject {
                                name: n.to_string(),
                                tile_size: n,
                            },
                            false,
                            "test",
                        )
                        .unwrap();
                    gate.wait();
                    draft.persist(1, root).is_ok().then_some(n)
                })
            })
            .collect::<Vec<_>>();
        threads
            .into_iter()
            .filter_map(|t| t.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert_eq!(winner.len(), 1);
    let v: Value =
        serde_json::from_slice(&std::fs::read(root.join("patina.project.json")).unwrap()).unwrap();
    assert_eq!(v["name"], winner[0].to_string());
    assert_eq!(
        SceneDocument::load_from_path(&root.join("scenes/main.scene.json"))
            .unwrap()
            .tile_size,
        winner[0]
    );
}

#[cfg(unix)]
#[test]
fn selecting_a_linked_destination_does_not_initialize_its_target() {
    use engine_scene::project::{check_destination, manifest_scene};
    use std::os::unix::fs::symlink;
    let parent = tempfile::tempdir().unwrap();
    let existing = parent.path().join("real");
    fs::create_dir(&existing).unwrap();
    let alias = parent.path().join("alias");
    symlink(&existing, &alias).unwrap();
    assert!(check_destination(&alias).is_err());
    let manifest = parent.path().join("settings.json");
    fs::write(&manifest, br#"{"default_scene":"../outside.scene.json"}"#).unwrap();
    symlink(&manifest, existing.join("patina.project.json")).unwrap();
    assert!(manifest_scene(&existing).is_err());
    fs::remove_file(existing.join("patina.project.json")).unwrap();
    fs::copy(manifest, existing.join("patina.project.json")).unwrap();
    assert!(manifest_scene(&existing).is_err());
}

/// A project whose manifest a newer Patina wrote is refused at start, with or without
/// `--scene`, and nothing in it is opened or written.
#[test]
fn a_project_from_a_newer_patina_is_refused_with_or_without_a_scene() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir_all(root.join("scenes")).unwrap();
    let map = SceneDocument::new_template("Main", 16)
        .to_json_pretty()
        .unwrap();
    fs::write(root.join("scenes/main.scene.json"), &map).unwrap();
    let manifest = r#"{"format_version": 2, "default_scene": "scenes/main.scene.json"}"#;
    fs::write(root.join("patina.project.json"), manifest).unwrap();
    for scene in [None, Some("scenes/main.scene.json")] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_patina-mcp"));
        cmd.arg("--stdio").arg("--project").arg(root).arg("--write");
        if let Some(s) = scene {
            cmd.arg("--scene").arg(s);
        }
        let out = cmd.stdin(Stdio::null()).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{scene:?}");
        assert!(
            err.contains("made by a newer Patina (project format 2"),
            "{scene:?}: {err}"
        );
    }
    assert_eq!(
        fs::read_to_string(root.join("patina.project.json")).unwrap(),
        manifest
    );
    assert_eq!(
        fs::read_to_string(root.join("scenes/main.scene.json")).unwrap(),
        map
    );
}
