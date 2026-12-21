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
    let reader_listed = reader.rpc("tools/list", json!({}))["result"]["tools"]
        .as_array()
        .unwrap()
        .clone();
    assert!(tools(&mut reader).contains(&"project_create".into()));
    assert!(tools(&mut reader).contains(&"project_history".into()));
    let reader_hist_tool = reader_listed
        .iter()
        .find(|t| t["name"] == "project_history")
        .unwrap();
    assert_eq!(reader_hist_tool["annotations"]["readOnlyHint"], true);
    let preview_create = reader.call("project_create", create(true), true);
    assert_eq!(preview_create["tier"], "write");
    assert_eq!(preview_create["dry_run"], true);
    assert_eq!(
        reader.call(
            "project_history",
            json!({"expected_revision":"0","operation":"undo","dry_run":true}),
            false
        )["code"],
        "project_error"
    );
    assert_eq!(
        reader.call(
            "project_history",
            json!({"expected_revision":"0","operation":"persist","dry_run":true}),
            false
        )["code"],
        "project_error"
    );
    let denied_hist = reader.call(
        "project_history",
        json!({"expected_revision":"0","operation":"persist"}),
        false,
    );
    assert_eq!(denied_hist["code"], "permission_denied");
    assert_eq!(denied_hist["alternatives"], json!([{"dry_run": true}]));
    assert_eq!(
        reader.call("project_create", create(false), false)["code"],
        "permission_denied"
    );
    drop(reader);
    assert!(!root.exists());
    let mut c = cold(&root, true);
    let writer_listed = c.rpc("tools/list", json!({}))["result"]["tools"]
        .as_array()
        .unwrap()
        .clone();
    let writer_hist_tool = writer_listed
        .iter()
        .find(|t| t["name"] == "project_history")
        .unwrap();
    assert_eq!(writer_hist_tool["annotations"]["destructiveHint"], false);
    let found = c.call("docs_search", json!({"query":"project"}), true);
    assert!(found["hits"].as_array().unwrap().len() >= 3);
    let mut invalid = create(false);
    invalid["project"]["tile_size"] = json!(0);
    c.call("project_create", invalid, false);
    let receipt = c.call("project_create", create(false), true);
    assert_eq!(receipt["tier"], "write");
    assert_eq!(receipt["dry_run"], false);
    assert_eq!(receipt["audit"][0]["actor"], "stdio:test-studio");
    assert_eq!(receipt["audit"][0]["tier"], "write");
    assert_eq!(receipt["revision"], "1");
    let undo_preview = c.call(
        "project_history",
        json!({"expected_revision":"1","operation":"undo","dry_run":true}),
        true,
    );
    assert_eq!(undo_preview["dry_run"], true);
    assert_eq!(undo_preview["tier"], "write");
    assert_eq!(undo_preview["revision"], "1");
    assert!(undo_preview["project"].is_null());
    assert_eq!(
        c.call("project_info", json!({}), true)["project"]["name"],
        "Paper town"
    );
    let persist_preview = c.call(
        "project_history",
        json!({"expected_revision":"1","operation":"persist","dry_run":true}),
        true,
    );
    assert_eq!(persist_preview["dry_run"], true);
    assert_eq!(persist_preview["tier"], "write");
    assert_eq!(
        persist_preview["files"],
        json!(["scenes/main.scene.json", "patina.project.json"])
    );
    assert!(!root.exists(), "dry_run persist writes nothing to disk");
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
    let redo_preview = c.call(
        "project_history",
        json!({"expected_revision":"2","operation":"redo","dry_run":true}),
        true,
    );
    assert_eq!(redo_preview["dry_run"], true);
    assert_eq!(redo_preview["tier"], "write");
    assert_eq!(redo_preview["project"]["name"], "Paper town");
    assert!(
        c.call("project_info", json!({}), true)["project"].is_null(),
        "dry_run redo mutates nothing"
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
        json!({"expected_revision":"3","operation":"persist","dry_run":true}),
        false,
    );
    c.call(
        "project_history",
        json!({"expected_revision":"3","operation":"persist"}),
        false,
    );
    assert_eq!(std::fs::read(&user_file).unwrap(), b"user data");
    assert!(!root.join("scenes").exists());
    std::fs::remove_file(user_file).unwrap();
    let persisted = c.call(
        "project_history",
        json!({"expected_revision":"3","operation":"persist"}),
        true,
    );
    assert_eq!(persisted["tier"], "write");
    assert_eq!(persisted["dry_run"], false);
    assert_eq!(
        persisted["files"],
        json!(["scenes/main.scene.json", "patina.project.json"])
    );
    let mut change = String::new();
    c.output.read_line(&mut change).unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&change).unwrap()["method"],
        "notifications/tools/list_changed"
    );
    assert!(tools(&mut c).contains(&"scene_summary".into()));
    let actions = c.call("history_list", json!({}), true)["actions"]
        .as_array()
        .unwrap()
        .clone();
    let summary: Vec<_> = actions
        .iter()
        .map(|a| {
            (
                a["command"].as_str().unwrap(),
                a["tier"].as_str().unwrap(),
                a["revision"].clone(),
                a["draft_revision"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        summary,
        vec![
            ("project_create", "write", Value::Null, "1"),
            ("project_undo", "write", Value::Null, "2"),
            ("project_redo", "write", Value::Null, "3"),
            ("project_persist", "write", json!("0"), "3"),
        ]
    );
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
                start: Default::default(),
            },
            false,
            "rust",
        )
        .unwrap();
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_staged_project(&studio_root, &draft).unwrap();
    assert!(studio.doc.entities.is_empty());
    assert_eq!(studio.files.project_name, "Paper town");
    // Every project lists the built-in behaviors, to copy one in; nothing else is listed.
    assert_eq!(
        studio.files.entries.keys().collect::<Vec<_>>(),
        [
            engine_scene::project_files::BUILT_IN_LIBRARY,
            "scenes/main.scene.json"
        ]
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
    assert_eq!(studio.files.entries.len(), 2);
    studio.open_sample_scene();
    assert!(studio.prefabs.get("npc.ranger").is_some());
    assert!(studio.place_offers_starter, "the person picked the sample");
    assert!(!studio.doc.entities.is_empty());
}

/// The guided first game: an agent's playable start over MCP and a person's in Studio share
/// one reviewed command, write the same files and open a map that Play accepts.
#[test]
fn a_playable_start_is_the_same_first_game_over_mcp_and_in_studio() {
    let parent = tempfile::tempdir().unwrap();
    let root = parent.path().join("First game");
    let project = json!({"name":"First game","tile_size":32,"start":"playable"});
    let args =
        |rev: &str, dry_run| json!({"expected_revision":rev,"project":project,"dry_run":dry_run});
    let mut c = cold(&root, true);
    let found = c.call("docs_search", json!({"query":"playable"}), true);
    assert!(
        found["hits"]
            .as_array()
            .unwrap()
            .iter()
            .any(|h| h.to_string().contains("project_create"))
    );
    // Validation: an unknown start and tiles too small for the starter art change nothing.
    let mut unknown = args("0", false);
    unknown["project"]["start"] = json!("platformer");
    c.call("project_create", unknown, false);
    let mut small = args("0", false);
    small["project"]["tile_size"] = json!(8);
    let refused = c.call("project_create", small, false);
    assert!(refused.to_string().contains("16 to 256"), "{refused}");
    // Dry run, then stage, undo and redo, all in memory.
    let preview = c.call("project_create", args("0", true), true);
    assert_eq!(
        (&preview["dry_run"], &preview["project"]["start"]),
        (&json!(true), &json!("playable"))
    );
    assert_eq!(
        c.call("project_info", json!({}), true)["project"],
        Value::Null
    );
    c.call("project_create", args("0", false), true);
    let undone = c.call(
        "project_history",
        json!({"expected_revision":"1","operation":"undo"}),
        true,
    );
    assert_eq!(undone["project"], Value::Null);
    let redone = c.call(
        "project_history",
        json!({"expected_revision":"2","operation":"redo"}),
        true,
    );
    assert_eq!(redone["project"]["start"], "playable");
    assert!(!root.exists());
    c.call(
        "project_history",
        json!({"expected_revision":"3","operation":"persist"}),
        true,
    );
    let mut change = String::new();
    c.output.read_line(&mut change).unwrap();
    let files: Vec<Vec<u8>> = ["patina.project.json", "scenes/main.scene.json"]
        .iter()
        .map(|path| std::fs::read(root.join(path)).unwrap())
        .collect();

    // The opened map has one authored player and no problems, so Play can start.
    assert_eq!(c.call("scene_summary", json!({}), true)["entity_count"], 1);
    let journey = json!({"seed":"0","steps":[{"op":"check","name":"spawn","cell":[0,0]},
        {"op":"advance","ticks":4,"movement":[1,0]}]});
    let check = c.call("scene_validate", json!({"journey":journey}), true);
    assert_eq!(check["errors"], 0, "{check}");
    assert!(check["journey"]["player"].is_string(), "{check}");
    // Both doors give the same next step before anything is painted.
    const PAINT: &str = "No terrain tiles painted yet — select Brush (B) and paint on Ground.";
    let hints: Vec<_> = check["problems"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["message"].clone())
        .collect();
    assert_eq!(hints, [json!(PAINT)], "{check}");
    // The starter tiles are offered, previewed, applied and undone like any edit.
    let paint = |dry_run| {
        json!({"expected_revision":"0","dry_run":dry_run,"label":"Paint a path",
        "edits":[{"op":"tile.paint","layer":"Ground","cell":[0,0],"tile":1},
                 {"op":"tile.paint","layer":"Ground","cell":[1,0],"tile":1}]})
    };
    assert_eq!(
        c.call("transaction_apply", paint(true), true)["revision"],
        "0"
    );
    assert_eq!(
        c.call("tile_get", json!({"layer":"Ground","cell":[1,0]}), true)["tile"],
        0
    );
    assert_eq!(
        c.call("transaction_apply", paint(false), true)["revision"],
        "1"
    );
    assert_eq!(
        c.call("tile_get", json!({"layer":"Ground","cell":[1,0]}), true)["tile"],
        1
    );
    c.call("undo", json!({"expected_revision":"1"}), true);
    assert_eq!(
        c.call("tile_get", json!({"layer":"Ground","cell":[1,0]}), true)["tile"],
        0
    );
    drop(c);

    // Studio's Save and open publishes the same command's documents byte for byte.
    let studio_root = parent.path().join("Studio first game");
    let mut draft = ProjectDraft::default();
    draft
        .create(
            0,
            serde_json::from_value(project.clone()).unwrap(),
            false,
            "rust",
        )
        .unwrap();
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_staged_project(&studio_root, &draft).unwrap();
    for (path, agent) in ["patina.project.json", "scenes/main.scene.json"]
        .iter()
        .zip(&files)
    {
        assert_eq!(
            &std::fs::read(studio_root.join(path)).unwrap(),
            agent,
            "{path}"
        );
    }
    assert!(studio.place_offers_starter);
    studio.place_category_filter = "All".into();
    assert!(!studio.place_listed_prefabs().is_empty());
    let hints: Vec<_> = studio.problems.iter().map(|p| p.message.as_str()).collect();
    assert_eq!(hints, [PAINT]);
    studio.start_play().unwrap();
    let player = |s: &engine_editor::StudioState| {
        let pie = s.pie.as_ref().unwrap();
        pie.session
            .world()
            .get::<&engine_core::Transform>(pie.player_entity)
            .unwrap()
            .position
    };
    let start = player(&studio);
    for _ in 0..10 {
        studio.step_play(0.05, glam::Vec2::X);
    }
    assert!(player(&studio).x > start.x);
}

/// Every file under `root`, by `/`-separated path, with its bytes; not a host's lock files
/// (`.patina-mcp.lock`, `.patina-studio.lock`), which are no part of the project's content.
fn tree(root: &Path) -> Vec<(String, Vec<u8>)> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let rel = path.strip_prefix(root).unwrap().to_str().unwrap();
            if path.is_dir() {
                stack.push(path);
            } else if !rel.starts_with(".patina-") || !rel.ends_with(".lock") {
                files.push((rel.replace('\\', "/"), std::fs::read(&path).unwrap()));
            }
        }
    }
    files.sort();
    files
}

/// An agent copies a bundled template into its own folder, edits and saves the copy, and the
/// bundled template stays byte for byte. Studio's Welcome copy is the same command and bytes.
#[test]
fn a_template_copy_over_mcp_is_the_persons_own_and_leaves_the_bundled_template_untouched() {
    let bundled_root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/distribution/templates");
    let bundled = tree(&bundled_root);
    for (template, folder, map) in [
        (
            "meadowbrook",
            "Meadowbrook",
            "scenes/meadowbrook.scene.json",
        ),
        (
            "firefly_crossing",
            "FireflyCrossing",
            "scenes/main.scene.json",
        ),
    ] {
        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join(format!("My {folder}"));
        let args = |rev: &str, dry_run| json!({"expected_revision":rev,"template":template,"dry_run":dry_run});
        let mut c = cold(&root, true);
        let found = c.call("docs_search", json!({"query":"template"}), true);
        assert!(found.to_string().contains("project_create"), "{found}");
        // Exactly one of project, template or sample; an unknown template changes nothing.
        let mut both = args("0", false);
        both["project"] = json!({"name":"x","tile_size":16});
        let refused = c.call("project_create", both, false);
        assert!(refused.to_string().contains("got both"), "{refused}");
        assert_eq!(refused["path"], "project/template");
        assert_eq!(
            refused["expected"],
            "exactly one of project, template or sample"
        );
        assert_eq!(refused["got"], json!(["project", "template"]));
        assert_eq!(
            refused["alternatives"],
            json!(["project", "template", "sample"])
        );
        let tpl_and_sample = json!({
            "expected_revision": "0",
            "template": template,
            "sample": "trial_courtyard",
            "dry_run": false
        });
        let refused = c.call("project_create", tpl_and_sample, false);
        assert_eq!(refused["path"], "template/sample");
        assert_eq!(refused["got"], json!(["template", "sample"]));
        let all_three = json!({
            "expected_revision": "0",
            "project": {"name": "x", "tile_size": 16},
            "template": template,
            "sample": "trial_courtyard",
            "dry_run": false
        });
        let refused = c.call("project_create", all_three, false);
        assert!(refused.to_string().contains("got all three"), "{refused}");
        assert_eq!(refused["path"], "project/template/sample");
        assert_eq!(refused["got"], json!(["project", "template", "sample"]));
        let neither = json!({"expected_revision":"0","dry_run":false});
        let refused = c.call("project_create", neither, false);
        assert!(refused.to_string().contains("got neither"), "{refused}");
        assert_eq!(refused["path"], "arguments");
        assert_eq!(refused["got"], json!([]));
        let mut unknown = args("0", false);
        unknown["template"] = json!("castle");
        c.call("project_create", unknown, false);
        let preview = c.call("project_create", args("0", true), true);
        assert_eq!(preview["dry_run"], true);
        assert_eq!(preview["scene"], map);
        assert_eq!(preview["template"]["tile_size"], 32);
        assert_eq!(
            c.call("project_info", json!({}), true)["template"],
            Value::Null
        );
        c.call("project_create", args("0", false), true);
        let undone = c.call(
            "project_history",
            json!({"expected_revision":"1","operation":"undo"}),
            true,
        );
        assert_eq!(undone["template"], Value::Null);
        let redone = c.call(
            "project_history",
            json!({"expected_revision":"2","operation":"redo"}),
            true,
        );
        assert_eq!(redone["template"]["template"], template);
        assert!(!root.exists(), "nothing is written before persist");
        let opened = c.call(
            "project_history",
            json!({"expected_revision":"3","operation":"persist"}),
            true,
        );
        assert_eq!(opened["scene"], map);
        let mut change = String::new();
        c.output.read_line(&mut change).unwrap();
        let prefix = format!("{folder}/");
        let template_files: Vec<_> = bundled
            .iter()
            .filter_map(|(p, b)| p.strip_prefix(&prefix).map(|p| (p.to_owned(), b.clone())))
            .collect();
        assert_eq!(
            tree(&root),
            template_files,
            "the copy is the template, byte for byte"
        );

        // The agent edits and saves its copy: the copy changes, the bundled template does not.
        let cell = json!({"layer":"Ground","cell":[0,0]});
        let old = c.call("tile_get", cell.clone(), true)["tile"]
            .as_u64()
            .unwrap();
        let tile = if old == 1 { 2 } else { 1 };
        c.call(
            "transaction_apply",
            json!({"expected_revision":"0","dry_run":false,"label":"Paint my copy",
                "edits":[{"op":"tile.paint","layer":"Ground","cell":[0,0],"tile":tile}]}),
            true,
        );
        c.call("scene_save", json!({"expected_revision":"1"}), true);
        drop(c);
        let saved = std::fs::read(root.join(map)).unwrap();
        let original = &template_files.iter().find(|(p, _)| p == map).unwrap().1;
        assert_ne!(&saved, original, "the copy took the edit");
        assert_eq!(
            tree(&bundled_root),
            bundled,
            "the bundled templates are untouched"
        );

        // Studio's Save and open of the same staged copy writes the same bytes.
        let studio_root = parent.path().join("Studio copy");
        let mut draft = ProjectDraft::default();
        draft
            .copy_template(
                0,
                serde_json::from_value(json!(template)).unwrap(),
                false,
                "rust",
            )
            .unwrap();
        let mut studio = engine_editor::StudioState::new_with_sample();
        studio.open_staged_project(&studio_root, &draft).unwrap();
        assert_eq!(tree(&studio_root), template_files);
        assert_eq!(studio.scene_path, studio_root.join(map));
    }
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
                    // Odd creators copy Meadowbrook, whose several files and folders race the
                    // blank creators' scene folder.
                    if n % 2 == 1 {
                        let meadowbrook = engine_scene::project::Template::Meadowbrook;
                        draft.copy_template(0, meadowbrook, false, "test").unwrap();
                    } else {
                        draft
                            .create(
                                0,
                                EmptyProject {
                                    name: n.to_string(),
                                    tile_size: n,
                                    start: Default::default(),
                                },
                                false,
                                "test",
                            )
                            .unwrap();
                    }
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
    if winner[0] % 2 == 1 {
        // A template won: the folder is the template's files alone, and no loser left any.
        let bundled = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/distribution/templates/Meadowbrook");
        assert_eq!(tree(&root), tree(&bundled));
        return;
    }
    assert!(
        !root.join("behaviors").exists(),
        "a losing copy left nothing"
    );
    let names: Vec<_> = tree(&root).into_iter().map(|(p, _)| p).collect();
    assert_eq!(names, ["patina.project.json", "scenes/main.scene.json"]);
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

#[test]
fn cold_mcp_and_studio_refuse_nonempty_destinations_and_stage_recipe_samples_identically() {
    let parent = tempfile::tempdir().unwrap();
    let occupied = parent.path().join("occupied");
    fs::create_dir(&occupied).unwrap();
    fs::write(occupied.join("notes.txt"), b"keep").unwrap();

    let mut mcp_cmd = Command::new(env!("CARGO_BIN_EXE_patina-mcp"));
    mcp_cmd
        .arg("--stdio")
        .arg("--project")
        .arg(&occupied)
        .arg("--write");
    let mcp_out = mcp_cmd.stdin(Stdio::null()).output().unwrap();
    let mcp_err = String::from_utf8_lossy(&mcp_out.stderr);
    assert!(!mcp_out.status.success());
    assert!(
        mcp_err.contains("Choose a new or empty project directory."),
        "{mcp_err}"
    );

    let mut studio = engine_editor::StudioState::new_with_sample();
    let studio_err = studio
        .bootstrap_and_open_sample_project(&occupied)
        .unwrap_err()
        .to_string();
    assert!(
        studio_err.contains("Choose a new or empty project directory."),
        "{studio_err}"
    );
    assert_eq!(
        tree(&occupied),
        vec![("notes.txt".into(), b"keep".to_vec())]
    );

    let mcp_root = parent.path().join("mcp_trial");
    let mut c = cold(&mcp_root, true);
    let hits = c.call("docs_search", json!({"query": "sample"}), true);
    assert!(hits.to_string().contains("project_create"), "{hits}");
    let args = |rev: &str, dry_run| json!({"expected_revision": rev, "sample": "trial_courtyard", "dry_run": dry_run});
    let preview = c.call("project_create", args("0", true), true);
    assert_eq!(preview["dry_run"], true);
    assert_eq!(preview["scene"], "scenes/trial_courtyard.scene.json");
    assert_eq!(
        c.call("project_info", json!({}), true)["sample"],
        Value::Null
    );
    c.call("project_create", args("0", false), true);
    let undone = c.call(
        "project_history",
        json!({"expected_revision": "1", "operation": "undo"}),
        true,
    );
    assert_eq!(undone["sample"], Value::Null);
    let redone = c.call(
        "project_history",
        json!({"expected_revision": "2", "operation": "redo"}),
        true,
    );
    assert_eq!(redone["sample"]["sample"], "trial_courtyard");
    assert!(!mcp_root.exists());
    let opened = c.call(
        "project_history",
        json!({"expected_revision": "3", "operation": "persist"}),
        true,
    );
    assert_eq!(opened["scene"], "scenes/trial_courtyard.scene.json");
    let mut change = String::new();
    c.output.read_line(&mut change).unwrap();
    assert_eq!(c.call("scene_validate", json!({}), true)["errors"], 0);
    drop(c);

    let files = tree(&mcp_root);
    let names: Vec<_> = files.iter().map(|(p, _)| p.as_str()).collect();
    assert_eq!(
        names,
        [
            "behaviors/milestone_ledger.pscript",
            "behaviors/steward_trial.pscript",
            "patina.project.json",
            "scenes/trial_courtyard.scene.json",
        ]
    );

    let studio_root = parent.path().join("studio_trial");
    let sample = engine_scene::starter::maps::Sample::TrialCourtyard;
    let mut draft = engine_scene::project::ProjectDraft::default();
    draft
        .create_sample(
            0,
            sample,
            engine_editor::StudioState::sample_project_scripts(sample),
            false,
            "rust",
        )
        .unwrap();
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_staged_project(&studio_root, &draft).unwrap();
    assert_eq!(
        tree(&studio_root),
        files,
        "Studio staged project and MCP publish byte-for-byte identical starter recipe projects"
    );
    assert_eq!(
        studio.files.project_root.as_deref(),
        Some(studio_root.as_path())
    );
    assert_eq!(
        studio.scene_path,
        studio_root.join("scenes/trial_courtyard.scene.json")
    );
}

#[test]
fn mixed_case_scene_suffixes_and_manifestless_nested_scenes_work_across_mcp_and_studio() {
    let base = tempfile::tempdir().unwrap();
    let seed = engine_scene::SceneDocument::new_template("Case Town", 32)
        .to_json_pretty()
        .unwrap();

    // 1. Item H: Mixed-case `scenes/Town.Scene.Json` in a manifestless folder is discovered by
    // `project_upgrade` (`fallback_scene`), recorded in `patina.project.json`, and opened by both
    // `patina-mcp` (via `default_scene` and via `--scene`) and Studio!
    let mixed_dir = base.path().join("mixed_case");
    std::fs::create_dir_all(mixed_dir.join("scenes")).unwrap();
    std::fs::write(mixed_dir.join("scenes/Town.Scene.Json"), &seed).unwrap();

    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(&mixed_dir).unwrap();
    assert_eq!(studio.scene_path, mixed_dir.join("scenes/Town.Scene.Json"));
    assert!(
        studio.project_upgrade_offer().is_some(),
        "manifestless mixed-case project offers manifest 0->1 upgrade in Studio"
    );
    drop(studio);

    let mut up = cold(&mixed_dir, true);
    let plan = up.call("project_upgrade", json!({"operation": "dry_run"}), true);
    let plan_id = plan["plan"]["plan_id"].as_str().unwrap().to_owned();
    let applied = up.call(
        "project_upgrade",
        json!({"operation": "apply", "plan_id": plan_id}),
        true,
    );
    assert_eq!(
        (applied["workspace"].as_str(), applied["scene"].as_str()),
        (Some("scene"), Some("scenes/Town.Scene.Json"))
    );
    let mut change = String::new();
    up.output.read_line(&mut change).unwrap();
    let info = up.call("session_info", json!({}), true);
    assert_eq!(info["scene"], "scenes/Town.Scene.Json");
    drop(up);

    let mut explicit =
        super::Client::launch(super::command(&mixed_dir, "scenes/Town.Scene.Json", false));
    assert_eq!(
        explicit.call("session_info", json!({}), true)["scene"],
        "scenes/Town.Scene.Json"
    );
    drop(explicit);

    // 2. Item I: Manifestless nested `scenes/act1/opening.scene.json` starts `patina-mcp --project`
    // in upgrade-only mode (and opens directly when `--scene scenes/act1/opening.scene.json` is passed),
    // while Studio opens the discovered nested map editable with a `Project upgrade` offer.
    let nested_dir = base.path().join("nested_manifestless");
    std::fs::create_dir_all(nested_dir.join("scenes/act1")).unwrap();
    std::fs::write(nested_dir.join("scenes/act1/opening.scene.json"), &seed).unwrap();

    let mut studio_nested = engine_editor::StudioState::new_with_sample();
    studio_nested.open_project_directory(&nested_dir).unwrap();
    assert_eq!(
        studio_nested.scene_path,
        nested_dir.join("scenes/act1/opening.scene.json")
    );
    assert!(studio_nested.project_upgrade_offer().is_some());
    drop(studio_nested);

    let mut mcp_upgrade = cold(&nested_dir, false);
    assert_eq!(tools(&mut mcp_upgrade), ["project_upgrade", "docs_search"]);
    let upgrade_refusal = mcp_upgrade.rpc(
        "tools/call",
        json!({"name": "scene_summary", "arguments": {}}),
    );
    assert_eq!(upgrade_refusal["error"]["message"], "Unknown tool name");
    drop(mcp_upgrade);

    let mut mcp_explicit = super::Client::launch(super::command(
        &nested_dir,
        "scenes/act1/opening.scene.json",
        false,
    ));
    assert_eq!(
        mcp_explicit.call("session_info", json!({}), true)["scene"],
        "scenes/act1/opening.scene.json"
    );
}

#[test]
fn studio_created_projects_carry_creation_audit_into_shared_history_list() {
    use engine_editor::StudioState;
    use engine_scene::actor::STUDIO;
    use engine_scene::project::{EmptyProject, ProjectDraft, ProjectHistory};
    use std::sync::Arc;

    let parent = tempfile::tempdir().unwrap();
    let sessions = parent.path().join("sessions");
    let studio_root = parent.path().join("StudioAudit");
    let mut draft = ProjectDraft::default();
    let empty: EmptyProject =
        serde_json::from_value(json!({"name": "Studio Audit", "tile_size": 16})).unwrap();
    draft.create(0, empty, false, STUDIO).unwrap();
    draft.history(1, ProjectHistory::Undo, STUDIO).unwrap();
    draft.history(2, ProjectHistory::Redo, STUDIO).unwrap();

    let mut studio = StudioState::new_with_sample();
    studio.open_staged_project(&studio_root, &draft).unwrap();
    studio
        .start_sharing(Some(&sessions), Arc::new(|| {}))
        .unwrap();

    let read_history = |studio: &mut StudioState, project_root: &Path| -> Value {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_patina-mcp"));
        cmd.arg("--stdio")
            .arg("--project")
            .arg(project_root)
            .env("PATINA_SESSION_DIR", &sessions);
        let (tx, rx) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            let mut client = super::Client::launch(cmd);
            let out = client.call("history_list", json!({}), true);
            drop(client);
            tx.send(out).unwrap();
        });
        loop {
            studio.pump_shared_session();
            if let Ok(out) = rx.try_recv() {
                reader.join().unwrap();
                studio.pump_shared_session();
                return out;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    };

    let history = read_history(&mut studio, &studio_root);
    let opened_rev = history["revision"].as_str().unwrap().to_owned();
    assert!(opened_rev.parse::<u64>().is_ok());
    let actions = history["actions"].as_array().unwrap().clone();
    let expected = vec![
        ("studio", "project_create", "write", Value::Null, "1"),
        ("studio", "project_undo", "write", Value::Null, "2"),
        ("studio", "project_redo", "write", Value::Null, "3"),
        ("studio", "project_persist", "write", json!(opened_rev), "3"),
    ];
    let summary: Vec<_> = actions
        .iter()
        .map(|a| {
            (
                a["actor"].as_str().unwrap(),
                a["command"].as_str().unwrap(),
                a["tier"].as_str().unwrap(),
                a["revision"].clone(),
                a["draft_revision"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(summary, expected);
    assert_eq!(actions[3]["scene"], "scenes/main.scene.json");

    // Stopping and restarting sharing on the same project preserves the carried creation
    // provenance without duplicating entries.
    studio.stop_sharing();
    studio
        .start_sharing(Some(&sessions), Arc::new(|| {}))
        .unwrap();
    let reshared = read_history(&mut studio, &studio_root)["actions"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(reshared, actions);
    studio.stop_sharing();

    // Opening a pre-existing project from disk clears any carried creation audit from the prior
    // project so it never leaks across projects.
    let disk_root = parent.path().join("ExistingDisk");
    let mut disk_draft = ProjectDraft::default();
    let disk_empty: EmptyProject =
        serde_json::from_value(json!({"name": "Existing Disk", "tile_size": 16})).unwrap();
    disk_draft.create(0, disk_empty, false, STUDIO).unwrap();
    disk_draft.persist(1, &disk_root).unwrap();
    studio.open_project_directory(&disk_root).unwrap();
    studio
        .start_sharing(Some(&sessions), Arc::new(|| {}))
        .unwrap();
    assert!(
        read_history(&mut studio, &disk_root)["actions"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    studio.stop_sharing();
}
