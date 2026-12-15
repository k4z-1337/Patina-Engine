//! Studio hosts the shared session for its open map (ADR-0014 Phase 2): a real
//! `patina-mcp --stdio --write` agent started on the project joins Studio, edits and saves
//! Studio's own map through Studio's own history, and is told when the person stops sharing.
use super::{Client, command};
use engine_editor::{StudioState, state::CommandAction};
use engine_session::SESSION_DIR_ENV;
use glam::IVec2;
use serde_json::{Value, json};
use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
    thread,
    time::Duration,
};

/// Runs `f` on a thread of its own while this thread pumps Studio's shared session, as
/// Studio's window does when woken.
fn pump_while<R: Send>(studio: &mut StudioState, f: impl FnOnce() -> R + Send) -> R {
    thread::scope(|s| {
        let running = s.spawn(f);
        while !running.is_finished() {
            studio.pump_shared_session();
            thread::sleep(Duration::from_millis(1));
        }
        running.join().unwrap()
    })
}

/// Runs the agent's `f` while Studio pumps.
fn agent<R: Send>(
    studio: &mut StudioState,
    mut client: Client,
    f: impl FnOnce(&mut Client) -> R + Send,
) -> (Client, R) {
    pump_while(studio, || {
        let r = f(&mut client);
        (client, r)
    })
}

fn revision(c: &mut Client) -> Value {
    c.call("history_list", json!({}), true)["revision"].clone()
}

fn paint(c: &mut Client, cell: [i32; 2], tile: i32, expected: &Value, ok: bool) -> Value {
    c.call(
        "transaction_apply",
        json!({"expected_revision": expected, "label": "Paint", "dry_run": false,
            "edits": [{"op": "tile.paint", "layer": "Ground", "cell": cell, "tile": tile}]}),
        ok,
    )
}

/// The registered components, the map's problems, and whether a starter prefab can be
/// placed, as one host's agent reads them.
fn registry_view(c: &mut Client) -> (Vec<String>, Value, Value) {
    let listed = c.call("schema_describe", json!({}), true)["components"].clone();
    let mut components: Vec<String> = serde_json::from_value(listed).unwrap();
    components.sort();
    let expected = revision(c);
    let placed = c.rpc(
        "tools/call",
        json!({"name": "transaction_apply", "arguments": {"expected_revision": expected,
            "label": "Place", "dry_run": true, "edits": [{"op": "entity.spawn",
            "position": [0.0, 0.0], "name": "Villager", "prefab": "npc.villager"}]}}),
    );
    let placed = &placed["result"];
    (
        components,
        c.call("scene_validate", json!({}), true)["problems"].clone(),
        json!([placed["isError"], placed["structuredContent"]["code"]]),
    )
}

fn tile(studio: &StudioState, cell: [i32; 2]) -> i32 {
    studio
        .doc
        .layer("Ground")
        .unwrap()
        .get_tile(IVec2::from(cell))
}

#[test]
fn an_agent_joins_studios_map_and_is_told_when_sharing_stops() {
    let project = tempfile::tempdir().unwrap();
    let sessions = tempfile::tempdir().unwrap();
    let sessions = sessions.path().join("s");
    let root = project.path().canonicalize().unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.bootstrap_and_open_sample_project(&root).unwrap();
    let map = studio.scene_path.canonicalize().unwrap();
    let relative = map
        .strip_prefix(&root)
        .unwrap()
        .to_string_lossy()
        .replace('\\', "/");
    let launch = |write: bool| {
        let mut cmd = command(&root, &relative, write);
        cmd.env(SESSION_DIR_ENV, &sessions);
        cmd
    };

    // What a headless agent reads of the project, before Studio shares it.
    let headless = registry_view(&mut Client::launch(launch(false)));

    let wakes = Arc::new(AtomicU32::new(0));
    let counted = Arc::clone(&wakes);
    let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        counted.fetch_add(1, Ordering::SeqCst);
    });
    studio
        .start_sharing(Some(&sessions), Arc::clone(&wake))
        .unwrap();
    assert_eq!(studio.sharing_status().unwrap().map, relative);
    // Sharing twice is refused, and changes nothing.
    let twice = studio
        .start_sharing(Some(&sessions), Arc::clone(&wake))
        .unwrap_err();
    assert!(twice.contains("already shares"), "{twice}");
    assert_eq!(studio.sharing_status().unwrap().map, relative);
    // Studio's own upgrade would rewrite the map agents edit: refused while it shares.
    let upgrade = studio.apply_project_upgrade("any").unwrap_err();
    assert!(upgrade.contains("Stop sharing"), "{upgrade}");
    let restore = studio.restore_project_upgrade(1).unwrap_err();
    assert!(restore.contains("Stop sharing"), "{restore}");
    // Another Studio window cannot share the project too: the first holds it for writing.
    let mut second = StudioState::new_with_sample();
    second.open_project_directory(&root).unwrap();
    let held = second
        .start_sharing(Some(&sessions), Arc::clone(&wake))
        .unwrap_err();
    assert!(held.contains("holds this project for writing"), "{held}");
    assert_eq!(second.sharing_status(), None);
    drop(second);

    // The agent joins Studio: it reads Studio's registries, built as the headless host builds
    // its own, and is told who hosts.
    let c = pump_while(&mut studio, || Client::launch(launch(true)));
    assert!(wakes.load(Ordering::SeqCst) > 0, "Studio was woken");
    let (c, (hosted, info)) = agent(&mut studio, c, |c| {
        (registry_view(c), c.call("session_info", json!({}), true))
    });
    assert_eq!(hosted, headless, "one registry construction for both hosts");
    assert_eq!(info["hosted_by"], "studio", "{info}");
    assert_eq!(info["scene"], relative.as_str());

    // The agent's edit is in Studio's map at once, under the agent's name, and in the Console.
    let (c, applied) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        paint(c, [-7, -7], 5, &expected, true)
    });
    assert_eq!(tile(&studio, [-7, -7]), 5);
    assert_eq!(applied["revision"], studio.undo.revision().to_string());
    let theirs = studio.undo.entries().last().unwrap();
    assert_eq!(theirs.actor, Some("stdio:test-studio"));
    assert!(
        studio
            .console
            .iter()
            .any(|e| e.text.starts_with("stdio:test-studio: ")),
        "{:?}",
        studio.console.iter().map(|e| &e.text).collect::<Vec<_>>()
    );

    // Studio's own edit is Studio's, and an agent revision it made stale is refused naming it.
    let stale = applied["revision"].clone();
    studio.selected_tile_id = 3;
    studio.paint_tile_at(IVec2::new(-8, -7), None).unwrap();
    assert_eq!(
        studio.undo.entries().last().unwrap().actor,
        Some(engine_scene::actor::STUDIO)
    );
    let (c, refused) = agent(&mut studio, c, |c| paint(c, [-9, -7], 6, &stale, false));
    assert_eq!(refused["code"], "revision_conflict", "{refused}");
    assert_eq!(
        refused["by"]["actor"],
        engine_scene::actor::STUDIO,
        "{refused}"
    );
    assert_eq!(tile(&studio, [-9, -7]), 0);

    // The agent's save is Studio's save: the map on disk has both edits, and Studio's next
    // save has nothing new to fear.
    let (c, _) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        c.call("scene_save", json!({"expected_revision": expected}), true)
    });
    let saved = engine_scene::SceneDocument::load_from_path(&map).unwrap();
    assert_eq!(
        saved.layer("Ground").unwrap().get_tile(IVec2::new(-7, -7)),
        5
    );
    assert_eq!(
        saved.layer("Ground").unwrap().get_tile(IVec2::new(-8, -7)),
        3
    );
    assert!(!studio.undo.is_dirty());
    studio.save_scene().unwrap();

    // The person stops sharing from the Command Palette: the agent is told the session has
    // gone, and the project is free for another writer.
    studio.execute_command_action(CommandAction::ToggleSharingWithAgents);
    assert_eq!(studio.sharing_status(), None);
    let mut c = c;
    let gone = c.rpc(
        "tools/call",
        json!({"name": "session_info", "arguments": {}}),
    );
    assert_eq!(gone["error"]["data"]["code"], "session_host_gone", "{gone}");
    drop(engine_scene::project::take_writer_lock(&root).unwrap());
}

/// A fresh project leaves out the sample assets. Both hosts still resolve the starter prefabs,
/// so a map that uses one opens alike in either, but Studio's Place does not offer them.
#[test]
fn both_hosts_build_a_fresh_projects_registries_alike() {
    let project = tempfile::tempdir().unwrap();
    let sessions = tempfile::tempdir().unwrap();
    let sessions = sessions.path().join("s");
    let root = project.path().canonicalize().unwrap();
    let first = engine_scene::project::FIRST_SCENE;
    std::fs::create_dir_all(root.join(first).parent().unwrap()).unwrap();
    engine_scene::SceneDocument::new_template("Main", 16)
        .save_to_path(&root.join(first))
        .unwrap();
    std::fs::write(
        root.join("patina.project.json"),
        json!({"name": "Fresh", "format_version": 1, "default_scene": first,
            "include_sample_assets": false})
        .to_string(),
    )
    .unwrap();
    let launch = |write: bool| {
        let mut cmd = command(&root, first, write);
        cmd.env(SESSION_DIR_ENV, &sessions);
        cmd
    };
    // The map uses a starter prefab, as a sample map Studio made there would.
    let mut writer = Client::launch(launch(true));
    let expected = revision(&mut writer);
    writer.call(
        "transaction_apply",
        json!({"expected_revision": expected, "label": "Place", "dry_run": false,
            "edits": [{"op": "entity.spawn", "position": [32.0, 32.0], "name": "Wren",
                "prefab": "npc.villager"}]}),
        true,
    );
    let expected = revision(&mut writer);
    writer.call("scene_save", json!({"expected_revision": expected}), true);
    drop(writer);
    let headless = registry_view(&mut Client::launch(launch(false)));
    assert_eq!(
        headless.2[0], false,
        "starter prefabs resolve: {headless:?}"
    );
    assert!(
        !headless.1.to_string().contains("npc.villager"),
        "{headless:?}"
    );

    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(&root).unwrap();
    let offered: Vec<String> = studio
        .place_listed_prefabs()
        .into_iter()
        .map(|(id, _, _)| id)
        .collect();
    assert!(
        !offered.iter().any(|id| id == "npc.villager"),
        "{offered:?}"
    );
    studio
        .start_sharing(Some(&sessions), Arc::new(|| {}))
        .unwrap();
    let c = pump_while(&mut studio, || Client::launch(launch(true)));
    let (_c, hosted) = agent(&mut studio, c, registry_view);
    assert_eq!(hosted, headless);
}

/// Sharing follows the map, not the window's active tab, and ends when Studio no longer holds
/// the map: saved under another name, the shared file is not Studio's to lend any more.
#[test]
fn sharing_ends_when_studio_no_longer_holds_the_map() {
    let project = tempfile::tempdir().unwrap();
    let sessions = tempfile::tempdir().unwrap();
    let sessions = sessions.path().join("s");
    let root = project.path().canonicalize().unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.bootstrap_and_open_sample_project(&root).unwrap();
    let map = studio.scene_path.canonicalize().unwrap();
    let relative = map
        .strip_prefix(&root)
        .unwrap()
        .to_string_lossy()
        .replace('\\', "/");
    studio
        .start_sharing(Some(&sessions), Arc::new(|| {}))
        .unwrap();
    let mut cmd = command(&root, &relative, true);
    cmd.env(SESSION_DIR_ENV, &sessions);
    let c = pump_while(&mut studio, || Client::launch(cmd));

    let elsewhere = root.join(Path::new(&relative).with_file_name("elsewhere.scene.json"));
    studio.save_scene_to(&elsewhere).unwrap();
    // An agent request arriving before the next frame finds the share already ended.
    assert!(studio.pump_shared_session().is_none());
    assert_eq!(studio.sharing_status(), None);
    let banner = studio.last_error_banner.clone().unwrap();
    assert!(banner.contains("no longer holds the map"), "{banner}");
    let mut c = c;
    let gone = c.rpc(
        "tools/call",
        json!({"name": "session_info", "arguments": {}}),
    );
    assert_eq!(gone["error"]["data"]["code"], "session_host_gone", "{gone}");

    // Shared again, the map follows into a tab: the agent's deletion lands in the parked map,
    // and the entity it deleted is not selected when the person comes back to it.
    let elsewhere_rel = format!(
        "{}/elsewhere.scene.json",
        relative.rsplit_once('/').unwrap().0
    );
    studio
        .start_sharing(Some(&sessions), Arc::new(|| {}))
        .unwrap();
    let mut cmd = command(&root, &elsewhere_rel, true);
    cmd.env(SESSION_DIR_ENV, &sessions);
    let c = pump_while(&mut studio, || Client::launch(cmd));
    let chosen = *studio.doc.entities.keys().next().unwrap();
    studio.selected_entity = Some(chosen);
    studio.open_project_file(&relative);
    assert_eq!(studio.scene_path.canonicalize().unwrap(), map);
    studio.end_sharing_if_map_gone();
    assert!(studio.sharing_status().is_some(), "held in its tab");
    let (c, _) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        c.call(
            "transaction_apply",
            json!({"expected_revision": expected, "label": "Delete", "dry_run": false,
                "edits": [{"op": "entity.delete", "entity": chosen.0.to_string()}]}),
            true,
        )
    });
    studio.open_project_file(&elsewhere_rel);
    assert_eq!(studio.scene_path.canonicalize().unwrap(), elsewhere);
    assert!(!studio.doc.entities.contains_key(&chosen));
    assert_eq!(studio.selected_entity, None);

    // Saved under another name, the map is not Studio's any more: sharing ends at the next
    // frame, with no agent request needed.
    let third = root.join(Path::new(&relative).with_file_name("third.scene.json"));
    studio.save_scene_to(&third).unwrap();
    studio.end_sharing_if_map_gone();
    assert_eq!(studio.sharing_status(), None);
    let banner = studio.last_error_banner.clone().unwrap();
    assert!(banner.contains("no longer holds the map"), "{banner}");
    let mut c = c;
    let gone = c.rpc(
        "tools/call",
        json!({"name": "session_info", "arguments": {}}),
    );
    assert_eq!(gone["error"]["data"]["code"], "session_host_gone", "{gone}");
}

/// What agents change reaches Studio's view: an entity deleted during Play is not selected
/// after Stop, and a cascade that undoes a whole-map recovery is adopted as one.
#[test]
fn studios_view_follows_what_agents_change() {
    let project = tempfile::tempdir().unwrap();
    let sessions = tempfile::tempdir().unwrap();
    let sessions = sessions.path().join("s");
    let root = project.path().canonicalize().unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.bootstrap_and_open_sample_project(&root).unwrap();
    let relative = studio
        .scene_path
        .canonicalize()
        .unwrap()
        .strip_prefix(&root)
        .unwrap()
        .to_string_lossy()
        .replace('\\', "/");
    studio
        .start_sharing(Some(&sessions), Arc::new(|| {}))
        .unwrap();
    let mut cmd = command(&root, &relative, true);
    cmd.env(SESSION_DIR_ENV, &sessions);
    let c = pump_while(&mut studio, || Client::launch(cmd));

    // Deleted during Play.
    let chosen = *studio.doc.entities.keys().next().unwrap();
    studio.selected_entity = Some(chosen);
    studio.start_play().unwrap();
    let (c, _) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        c.call(
            "transaction_apply",
            json!({"expected_revision": expected, "label": "Delete", "dry_run": false,
                "edits": [{"op": "entity.delete", "entity": chosen.0.to_string()}]}),
            true,
        )
    });
    studio.stop_play();
    assert!(!studio.doc.entities.contains_key(&chosen));
    assert_eq!(studio.selected_entity, None);

    // The agent paints; Studio recovers its crash copy on top, which builds on that paint;
    // the person hides Ground. The agent's cascaded undo takes both back: Studio adopts the
    // replaced map, every layer shown again as on opening.
    let (c, _) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        paint(c, [-11, -11], 4, &expected, true)
    });
    let painted = studio.undo.entries().last().unwrap().id;
    std::fs::write(
        engine_scene::document::autosave_path_for(&studio.scene_path),
        studio.doc.to_json_pretty().unwrap(),
    )
    .unwrap();
    studio.recover_autosave().unwrap();
    studio.layer_visibility.insert("Ground".into(), false);
    let (c, undone) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        c.call(
            "undo",
            json!({"expected_revision": expected, "entry": painted.to_string(), "cascade": true}),
            true,
        )
    });
    assert_eq!(
        undone["cascaded"].as_array().map(Vec::len),
        Some(1),
        "{undone}"
    );
    assert_eq!(studio.layer_visibility.get("Ground"), Some(&true));

    // Reloaded from disk, the map has a new history at the same path: agents were editing the
    // old one, so sharing ends.
    studio.save_scene().unwrap();
    let path = studio.scene_path.clone();
    studio.open_scene_from(&path).unwrap();
    assert_eq!(studio.scene_path, path);
    studio.end_sharing_if_map_gone();
    assert_eq!(studio.sharing_status(), None);
    let mut c = c;
    let gone = c.rpc(
        "tools/call",
        json!({"name": "session_info", "arguments": {}}),
    );
    assert_eq!(gone["error"]["data"]["code"], "session_host_gone", "{gone}");
}

/// A burst of agent requests wakes Studio's window once; Studio answers at most its per-frame
/// share each pump and says more is waiting, so a backlog drains over several frames rather
/// than holding one.
#[test]
fn a_backlog_of_agent_requests_drains_over_several_frames() {
    let project = tempfile::tempdir().unwrap();
    let sessions = tempfile::tempdir().unwrap();
    let sessions = sessions.path().join("s");
    let root = project.path().canonicalize().unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.bootstrap_and_open_sample_project(&root).unwrap();
    let relative = studio
        .scene_path
        .canonicalize()
        .unwrap()
        .strip_prefix(&root)
        .unwrap()
        .to_string_lossy()
        .replace('\\', "/");
    let wakes = Arc::new(AtomicU32::new(0));
    let counted = Arc::clone(&wakes);
    studio
        .start_sharing(
            Some(&sessions),
            Arc::new(move || {
                counted.fetch_add(1, Ordering::SeqCst);
            }),
        )
        .unwrap();
    let mut cmd = command(&root, &relative, true);
    cmd.env(SESSION_DIR_ENV, &sessions);
    let mut c = pump_while(&mut studio, || Client::launch(cmd));
    while studio.pump_shared_session().is_some_and(|r| r.answered > 0) {}
    wakes.store(0, Ordering::SeqCst);

    const SENT: u32 = 100;
    let first = c.id + 1;
    for _ in 0..SENT {
        c.id += 1;
        c.send(&json!({"jsonrpc": "2.0", "id": c.id, "method": "ping"}));
    }
    // Read the answers as they come, so the agent's pipe never fills.
    let reader = thread::spawn(move || {
        let ids: Vec<Value> = (0..SENT)
            .map(|_| {
                let mut line = String::new();
                std::io::BufRead::read_line(&mut c.output, &mut line).unwrap();
                serde_json::from_str::<Value>(&line).unwrap()["id"].clone()
            })
            .collect();
        (c, ids)
    });
    let waited = std::time::Instant::now();
    while wakes.load(Ordering::SeqCst) == 0 {
        assert!(waited.elapsed() < Duration::from_secs(10), "no wake");
        thread::sleep(Duration::from_millis(1));
    }
    // Let the whole burst arrive before Studio's next frame.
    thread::sleep(Duration::from_millis(300));
    assert_eq!(wakes.load(Ordering::SeqCst), 1, "one wake for the burst");

    let mut pumps = Vec::new();
    let mut answered = 0;
    while answered < SENT {
        assert!(waited.elapsed() < Duration::from_secs(20), "{pumps:?}");
        let report = studio.pump_shared_session().unwrap();
        answered += report.answered;
        pumps.push((
            report.answered,
            report.more,
            studio.shared_session_has_more(),
        ));
    }
    assert!(
        pumps.iter().all(|(n, ..)| *n <= 32),
        "a frame's share: {pumps:?}"
    );
    assert!(pumps.len() >= 4, "several frames: {pumps:?}");
    assert_eq!(pumps[0], (32, true, true), "more is waiting: {pumps:?}");
    // No further wake for the backlog: the window pumps again because more is waiting.
    assert_eq!(wakes.load(Ordering::SeqCst), 1);
    let (_c, ids) = reader.join().unwrap();
    let expected: Vec<Value> = (first..first + SENT).map(Value::from).collect();
    assert_eq!(ids, expected, "every request answered, in order");
}
