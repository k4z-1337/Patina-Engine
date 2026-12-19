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
pub(super) fn pump_while<R: Send>(studio: &mut StudioState, f: impl FnOnce() -> R + Send) -> R {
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
pub(super) fn agent<R: Send>(
    studio: &mut StudioState,
    mut client: Client,
    f: impl FnOnce(&mut Client) -> R + Send,
) -> (Client, R) {
    pump_while(studio, || {
        let r = f(&mut client);
        (client, r)
    })
}

pub(super) fn revision(c: &mut Client) -> Value {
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
    // the person hides Ground through the view. The agent's cascaded undo takes both back:
    // Studio adopts the replaced map, whose layer list is the same, so Ground stays hidden
    // until the person's own Undo view change shows it again.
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
    let ground = engine_scene::viewport::layers::layer_index(&studio.doc, "Ground").unwrap();
    let hidden = engine_scene::viewport::LayerSet::default()
        .with(ground, true)
        .unwrap();
    let hidden_layers = |studio: &StudioState| {
        studio
            .view_status()
            .unwrap()
            .studio_controls
            .unwrap()
            .hidden_layers
    };
    studio
        .apply_viewport(
            &[engine_scene::viewport::ViewportOp::Studio {
                controls: engine_scene::viewport::studio::StudioPatch {
                    hidden_layers: Some(hidden),
                    ..Default::default()
                },
            }],
            studio.view_revision(),
            false,
        )
        .unwrap();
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
    assert_eq!(hidden_layers(&studio), hidden);
    studio
        .apply_viewport(
            &[engine_scene::viewport::ViewportOp::Undo {}],
            studio.view_revision(),
            false,
        )
        .unwrap();
    assert!(hidden_layers(&studio).is_empty());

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
    // An empty pump cannot tell us whether notifications/initialized is still
    // in transit. A reply on the same stream proves Studio processed it.
    let launch = thread::spawn(move || {
        let mut c = Client::launch(cmd);
        assert_eq!(c.rpc("ping", json!({}))["result"], json!({}));
        c
    });
    let startup = std::time::Instant::now();
    while !launch.is_finished() || studio.shared_session_has_more() {
        assert!(
            startup.elapsed() < Duration::from_secs(20),
            "startup ping or drain stalled, wakes={}",
            wakes.load(Ordering::SeqCst),
        );
        studio.pump_shared_session().unwrap();
        thread::sleep(Duration::from_millis(1));
    }
    let mut c = launch.join().unwrap();
    wakes.store(0, Ordering::SeqCst);

    const SENT: u32 = 100;
    let first = c.id + 1;
    for _ in 0..SENT {
        c.id += 1;
        c.send(&json!({"jsonrpc": "2.0", "id": c.id, "method": "ping"}));
    }
    // Read the answers as they come, so the agent's pipe never fills.
    let replies = Arc::new(AtomicU32::new(0));
    let read = Arc::clone(&replies);
    let reader = thread::spawn(move || {
        let ids: Vec<Value> = (0..SENT)
            .map(|_| {
                let mut line = String::new();
                std::io::BufRead::read_line(&mut c.output, &mut line).unwrap();
                let reply: Value = serde_json::from_str(&line).unwrap();
                assert_eq!(reply["result"], json!({}), "{reply}");
                read.fetch_add(1, Ordering::SeqCst);
                reply["id"].clone()
            })
            .collect();
        (c, ids)
    });
    let waited = std::time::Instant::now();
    while wakes.load(Ordering::SeqCst) == 0 {
        assert!(waited.elapsed() < Duration::from_secs(10), "no wake");
        thread::sleep(Duration::from_millis(1));
    }
    // Let the burst fill the client's in-flight share before the first frame.
    thread::sleep(Duration::from_millis(300));
    assert_eq!(wakes.load(Ordering::SeqCst), 1, "one wake for the burst");

    // PumpReport counts notifications too. Only the reader can tell when
    // every ping has a reply. Joining sooner can strand the final request.
    let mut pumps = Vec::new();
    let mut frames = 0;
    while !reader.is_finished() {
        assert!(
            waited.elapsed() < Duration::from_secs(20),
            "frames={frames}, replies={}/{SENT}, wakes={}, nonempty pumps={pumps:?}",
            replies.load(Ordering::SeqCst),
            wakes.load(Ordering::SeqCst),
        );
        let report = studio.pump_shared_session().unwrap();
        if report.answered == 0 {
            thread::yield_now();
            continue;
        }
        frames += report.answered;
        pumps.push((
            report.answered,
            report.more,
            studio.shared_session_has_more(),
        ));
    }
    let (_c, ids) = reader.join().unwrap();
    assert_eq!(frames, SENT, "only the pings: {pumps:?}");
    assert!(
        pumps.iter().all(|(n, ..)| *n <= 32),
        "a frame's share: {pumps:?}"
    );
    assert!(pumps.len() >= 4, "several frames: {pumps:?}");
    // The first pump can hit its time budget before its request limit.
    assert!(pumps[0].1 && pumps[0].2, "initial backlog: {pumps:?}");
    assert!(
        pumps.contains(&(32, true, true)),
        "more is waiting: {pumps:?}"
    );
    let expected: Vec<Value> = (first..first + SENT).map(Value::from).collect();
    assert_eq!(ids, expected, "every request answered, in order");
}

const GUIDE: &str = "behaviors/guide.pscript";
const MENTOR: &str = "behaviors/mentor.pscript";
pub(super) const MAIN: &str = "scenes/meadowbrook.scene.json";
const NORTH: &str = "scenes/north.scene.json";
const DRAFT: &str = "-- Rowan's lines, being rewritten in Studio\n";

/// Meadowbrook, with North a copy of its map: Rowan (entity 2) uses `guide.pscript` in both.
/// Studio holds North in another tab and Meadowbrook active, shares Meadowbrook, and an agent
/// has joined.
pub(super) fn studio_sharing_meadowbrook() -> (
    tempfile::TempDir,
    tempfile::TempDir,
    std::path::PathBuf,
    StudioState,
    Client,
) {
    studio_sharing_meadowbrook_with(|_| {})
}

/// [`studio_sharing_meadowbrook`], with `prepare` adding to the project before Studio and the
/// agent open it.
pub(super) fn studio_sharing_meadowbrook_with(
    prepare: impl FnOnce(&std::path::Path),
) -> (
    tempfile::TempDir,
    tempfile::TempDir,
    std::path::PathBuf,
    StudioState,
    Client,
) {
    studio_sharing_meadowbrook_waking(prepare, Arc::new(|| {}))
}

/// [`studio_sharing_meadowbrook_with`], with Studio calling `wake` when agent requests arrive.
fn studio_sharing_meadowbrook_waking(
    prepare: impl FnOnce(&std::path::Path),
    wake: Arc<dyn Fn() + Send + Sync>,
) -> (
    tempfile::TempDir,
    tempfile::TempDir,
    std::path::PathBuf,
    StudioState,
    Client,
) {
    let project = super::meadowbrook::meadowbrook_copy();
    let root = project.path().canonicalize().unwrap();
    std::fs::copy(root.join(MAIN), root.join(NORTH)).unwrap();
    prepare(&root);
    let sessions = tempfile::tempdir().unwrap();
    let dir = sessions.path().join("s");
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(&root).unwrap();
    studio.open_project_file(NORTH);
    studio.open_project_file(MAIN);
    studio.start_sharing(Some(&dir), wake).unwrap();
    let mut cmd = command(&root, MAIN, true);
    cmd.env(SESSION_DIR_ENV, &dir);
    let c = pump_while(&mut studio, || Client::launch(cmd));
    (project, sessions, root, studio, c)
}

fn file_edit(c: &mut Client, op: Value, ok: bool) -> Value {
    let mut args = op;
    args["expected_revision"] = revision(c);
    args["dry_run"] = json!(false);
    c.call("project_file_edit", args, ok)
}

#[test]
fn hosted_viewport_rebinds_to_the_shared_map_after_rename_and_round_trip() {
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    let files = || [MAIN, NORTH].map(|path| std::fs::read(root.join(path)).unwrap());
    let disk = files();
    studio
        .set_camera_center(glam::Vec2::new(96., -32.))
        .unwrap();
    studio.execute_command_action(CommandAction::ToggleProjection);
    let doc = studio.doc.clone();
    let active = studio.files.active_tab;
    let (_c, ()) = agent(&mut studio, c, |c| {
        let read = |c: &mut Client| c.call("viewport", json!({}), true);
        let a = read(c);
        assert_eq!(a["scene"], MAIN);
        assert_eq!(a["center_world"], json!([64., 16.]));
        let stale = json!({"expected_revision":a["revision"],"expected_view_revision":a["view_revision"],
            "dry_run":false,"ops":[{"op":"viewport.undo"}]});
        file_edit(
            c,
            json!({"op":"rename","path":MAIN,"new_name":"town"}),
            true,
        );
        let renamed = read(c);
        assert_eq!(renamed["scene"], "scenes/town.scene.json");
        assert_eq!(renamed["audit"], a["audit"]);
        file_edit(c, json!({"op":"undo"}), true);
        assert_eq!(read(c)["scene"], MAIN);
        let north = file_edit(c, json!({"op":"open","path":NORTH}), true);
        let b = read(c);
        assert_eq!(b["scene"], NORTH);
        assert_eq!(b["revision"], north["revision"]);
        assert_eq!(b["projection"], "orthogonal");
        assert_eq!(b["view_revision"], "0");
        assert!(!b["display"].is_null());
        assert_eq!(
            c.call("viewport", stale.clone(), false)["code"],
            "revision_conflict"
        );
        assert_eq!(read(c), b);
        let back = file_edit(c, json!({"op":"open","path":MAIN}), true);
        let again = read(c);
        assert_eq!(again["revision"], back["revision"]);
        assert_ne!(again["revision"], a["revision"]);
        for key in [
            "scene",
            "origin",
            "projection",
            "logical_center",
            "center_world",
            "view_revision",
            "audit",
        ] {
            assert_eq!(again[key], a[key], "{key}");
        }
        assert_eq!(
            c.call("viewport", stale, false)["code"],
            "revision_conflict"
        );
        assert_eq!(read(c), again);
    });
    assert_eq!(studio.files.active_tab, active);
    assert_eq!(studio.camera_center(), glam::Vec2::new(96., -32.));
    assert_eq!(studio.view_revision(), 1);
    assert_eq!(studio.doc, doc);
    assert!(!studio.undo.is_dirty());
    assert_eq!(files(), disk);
}

#[test]
fn document_open_lends_the_parked_history_without_changing_the_viewport() {
    let (_p, sessions, root, mut studio, c) = studio_sharing_meadowbrook();
    studio.open_project_file(NORTH);
    let cell = [40, 40];
    for value in [3, 5] {
        studio
            .paint_specific_tile_at("Ground", IVec2::from(cell), value, None)
            .unwrap();
    }
    studio.undo().unwrap();
    let north = (studio.undo.origin(), studio.undo.revision());
    let recovery = studio.doc.write_autosave(&root.join(NORTH)).unwrap();
    let files =
        || [root.join(MAIN), root.join(NORTH), recovery.clone()].map(|p| std::fs::read(p).unwrap());
    let disk = files();
    studio.open_project_file(MAIN);
    let tabs = studio.files.open_tabs.clone();
    let active = studio.files.active_tab;
    let main = studio.undo.revision();
    let doc = studio.doc.clone();
    let (c, opened_revision) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        assert_eq!(expected, main.to_string());
        let open =
            |dry| json!({"op":"open","path":NORTH,"expected_revision":expected,"dry_run":dry});
        let preview = c.call("project_file_edit", open(true), true);
        assert_eq!(preview["dry_run"], true);
        assert_eq!(revision(c), expected);
        assert_eq!(c.call("session_info", json!({}), true)["scene"], MAIN);
        let opened = c.call("project_file_edit", open(false), true);
        assert_eq!(opened["scene"], NORTH);
        assert_eq!(opened["dirty"], true);
        assert_eq!(opened["changed"], true);
        assert_ne!(opened["revision"], north.1.to_string());
        assert_eq!(revision(c), opened["revision"]);
        assert_eq!(
            paint(c, cell, 7, &expected, false)["code"],
            "revision_conflict"
        );
        assert_eq!(
            paint(c, cell, 7, &json!(north.1.to_string()), false)["code"],
            "revision_conflict"
        );
        opened["revision"].clone()
    });
    assert_eq!(studio.sharing_status().unwrap().map, NORTH);
    assert_eq!(studio.files.open_tabs, tabs);
    assert_eq!(studio.files.active_tab, active);
    assert_eq!(studio.doc, doc);
    assert_eq!(studio.undo.revision(), main);
    assert_eq!(files(), disk);
    studio.open_project_file(NORTH);
    assert_eq!(studio.undo.origin(), north.0);
    assert_eq!(studio.undo.revision().to_string(), opened_revision);
    assert_eq!(tile(&studio, cell), 3);
    studio.redo().unwrap();
    assert_eq!(tile(&studio, cell), 5);
    let (_c, ()) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        paint(c, cell, 7, &expected, true);
    });
    assert_eq!(tile(&studio, cell), 7);
    let mut cmd = command(&root, NORTH, false);
    cmd.env(SESSION_DIR_ENV, sessions.path().join("s"));
    let joined = pump_while(&mut studio, || {
        Client::launch(cmd).call("session_info", json!({}), true)
    });
    assert_eq!(joined["hosted_by"], "studio");
    assert_eq!(joined["scene"], NORTH);
    assert_eq!(files(), disk);
}

#[test]
fn document_open_parks_a_new_map_and_fences_queued_requests() {
    use std::io::BufRead;
    const THIRD: &str = "scenes/third.scene.json";
    let (_p, _s, root, mut studio, mut c) = studio_sharing_meadowbrook_with(|root| {
        std::fs::copy(root.join(MAIN), root.join(THIRD)).unwrap();
    });
    let disk = std::fs::read(root.join(THIRD)).unwrap();
    let tabs = studio.files.open_tabs.clone();
    let before = studio.undo.revision();
    let doc = studio.doc.clone();
    let expected = before.to_string();
    let first = c.id + 1;
    for (tool, args) in [
        (
            "project_file_edit",
            json!({"op":"open","path":THIRD,"expected_revision":expected,"dry_run":false}),
        ),
        ("session_info", json!({})),
        ("history_list", json!({})),
        ("viewport", json!({})),
    ] {
        c.id += 1;
        c.send(&json!({"jsonrpc":"2.0","id":c.id,"method":"tools/call",
            "params":{"name":tool,"arguments":args}}));
    }
    let (c, replies) = agent(&mut studio, c, |c| {
        (first..=c.id)
            .map(|id| {
                let mut line = String::new();
                c.output.read_line(&mut line).unwrap();
                let reply: Value = serde_json::from_str(&line).unwrap();
                assert_eq!(reply["id"], id);
                if id != first && reply["error"]["data"]["code"] == "document_changed" {
                    return None;
                }
                let data = &reply["result"]["structuredContent"];
                if id != first && reply["result"]["isError"] == true {
                    assert_eq!(data["code"], "document_changed", "{reply}");
                    return None;
                }
                assert_eq!(reply["result"]["isError"], false, "{reply}");
                Some(data.clone())
            })
            .collect::<Vec<_>>()
    });
    let opened = replies[0].as_ref().unwrap();
    assert_eq!(opened["scene"], THIRD);
    // A frame may enter the host queue on either side of the switch. Frames
    // admitted under A must be refused, those admitted under B must see B.
    if let Some(info) = &replies[1] {
        assert_eq!(info["scene"], THIRD);
    }
    if let Some(history) = &replies[2] {
        assert_eq!(history["revision"], opened["revision"]);
    }
    if let Some(view) = &replies[3] {
        assert_eq!(view["scene"], THIRD);
        assert_eq!(view["revision"], opened["revision"]);
        assert_eq!(view["view_revision"], "0");
    }
    assert_ne!(opened["revision"], expected);
    assert_eq!(&studio.files.open_tabs[..tabs.len()], tabs.as_slice());
    assert_eq!(
        studio.files.open_tabs.last().unwrap().canonical_path(),
        THIRD
    );
    let (_c, _) = agent(&mut studio, c, |c| {
        assert_eq!(c.call("session_info", json!({}), true)["scene"], THIRD);
        assert_eq!(revision(c), opened["revision"]);
        paint(c, [40, 40], 5, &opened["revision"], true)
    });
    assert_eq!(studio.undo.revision(), before);
    assert_eq!(studio.doc, doc);
    assert_eq!(studio.scene_path, root.join(MAIN));
    assert_eq!(std::fs::read(root.join(THIRD)).unwrap(), disk);
    studio.open_project_file(THIRD);
    assert_eq!(tile(&studio, [40, 40]), 5);
}

/// Rowan's script in `map` as Studio holds it, and who made the map's newest entry; switches
/// tabs to read a map in another tab, and back.
fn rowan(studio: &mut StudioState, map: &str) -> (String, Option<String>) {
    studio.open_project_file(map);
    let asset = studio.doc.entities[&engine_scene::SceneEntityId(2)].components["patina.behavior"]
        ["asset"]
        .as_str()
        .unwrap()
        .to_owned();
    let actor = studio
        .undo
        .entries()
        .last()
        .and_then(|e| e.actor.map(str::to_owned));
    studio.open_project_file(MAIN);
    (asset, actor)
}

/// An agent's rename runs against Studio's own project, as its Files panel runs it: the map in
/// another tab and the unsaved script draft follow, under the agent's name, the person's view
/// and selection stay, and Studio's next saves find nothing changed behind its back.
#[test]
fn an_agents_rename_moves_what_studio_holds_as_its_files_panel_would() {
    let (_project, _sessions, root, mut studio, c) = studio_sharing_meadowbrook();
    let scripts = &mut studio.scripts;
    let draft = scripts
        .drafts
        .documents
        .get_mut(GUIDE)
        .expect("the map's script is held");
    draft.set_source(DRAFT.to_owned(), &scripts.drafts.behavior_registry);
    studio.files.selected_row_key = Some(format!("file:{NORTH}"));
    let on_disk = std::fs::read(root.join(GUIDE)).unwrap();

    let (c, out) = agent(&mut studio, c, |c| {
        file_edit(
            c,
            json!({"op": "rename", "path": GUIDE, "new_name": "mentor"}),
            true,
        )
    });
    assert_eq!(out["new_path"], MENTOR, "{out}");
    assert_eq!(out["references"], json!(["2"]), "Rowan in the shared map");
    let maps: Vec<(String, bool)> = out["maps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| (m["map"].as_str().unwrap().to_owned(), m["on_disk"] == true))
        .collect();
    assert!(
        maps.contains(&(NORTH.to_owned(), false)),
        "North is held: {out}"
    );
    assert!(maps.contains(&(MAIN.to_owned(), false)), "{out}");
    assert_eq!(out["warnings"], json!([]));
    assert_eq!(out["scene"], MAIN);

    // The draft moved with its script, unsaved; the file moved on disk.
    assert!(!studio.scripts.drafts.documents.contains_key(GUIDE));
    assert_eq!(studio.scripts.drafts.documents[MENTOR].source, DRAFT);
    assert!(studio.scripts.drafts.documents[MENTOR].is_dirty());
    assert_eq!(std::fs::read(root.join(MENTOR)).unwrap(), on_disk);
    assert!(!root.join(GUIDE).exists());
    // The person's view and selection are theirs.
    assert!(studio.scene_path.ends_with(MAIN));
    assert_eq!(
        studio.files.selected_row_key.as_deref(),
        Some(format!("file:{NORTH}").as_str())
    );
    // Both maps point at the new path, each an entry under the agent's name.
    let agent_actor = Some("stdio:test-studio".to_owned());
    assert_eq!(
        rowan(&mut studio, MAIN),
        (MENTOR.to_owned(), agent_actor.clone())
    );
    assert_eq!(rowan(&mut studio, NORTH), (MENTOR.to_owned(), agent_actor));
    // Studio's own next edits are Studio's again.
    studio.open_project_file(NORTH);
    let held = studio.undo.entries().count();
    studio.execute_command_action(engine_editor::state::CommandAction::Undo);
    assert_eq!(
        studio.undo.entries().count(),
        held,
        "Ctrl+Z does not take the agent's entry"
    );
    studio.open_project_file(MAIN);

    // Studio saves both maps and the draft: nothing changed behind its back.
    for map in [NORTH, MAIN] {
        studio.open_project_file(map);
        studio.save_scene().unwrap();
    }
    studio.open_project_file(MAIN);
    studio.execute_command_action(engine_editor::state::CommandAction::SaveAll);
    assert_eq!(studio.last_error_banner, None);
    assert_eq!(std::fs::read_to_string(root.join(MENTOR)).unwrap(), DRAFT);
    for map in [NORTH, MAIN] {
        let saved: Value =
            serde_json::from_str(&std::fs::read_to_string(root.join(map)).unwrap()).unwrap();
        assert_eq!(
            saved["entities"]["2"]["components"]["patina.behavior"]["asset"], MENTOR,
            "{map}"
        );
    }

    // The agent's Undo File Action takes it back in Studio too.
    let (_c, undone) = agent(&mut studio, c, |c| {
        file_edit(c, json!({"op": "undo"}), true)
    });
    assert!(undone["summary"].is_string(), "{undone}");
    assert!(root.join(GUIDE).exists());
    assert!(studio.scripts.drafts.documents.contains_key(GUIDE));
    assert_eq!(rowan(&mut studio, MAIN).0, GUIDE);
}

/// An agent renames the shared map: Studio's tab and the session follow it, the agent keeps
/// editing and saving it at its new path, Studio saves it there too, and a new agent joins it
/// by its new name. The shared map cannot be trashed by an agent; a script it creates is not
/// opened in front of the person.
#[test]
fn an_agent_renames_the_shared_map_and_the_session_follows() {
    let (_project, sessions, root, mut studio, c) = studio_sharing_meadowbrook();
    const TOWN: &str = "scenes/town.scene.json";
    let (c, out) = agent(&mut studio, c, |c| {
        let out = file_edit(
            c,
            json!({"op": "rename", "path": MAIN, "new_name": "town"}),
            true,
        );
        let info = c.call("session_info", json!({}), true);
        let expected = revision(c);
        paint(c, [40, 40], 3, &expected, true);
        let expected = revision(c);
        c.call("scene_save", json!({"expected_revision": expected}), true);
        (out, info)
    });
    let (out, info) = out;
    assert_eq!(out["new_path"], TOWN, "{out}");
    assert_eq!(out["scene"], TOWN, "{out}");
    assert_eq!(info["scene"], TOWN, "{info}");
    assert!(studio.scene_path.ends_with(TOWN));
    assert_eq!(studio.sharing_status().unwrap().map, TOWN);
    assert!(!root.join(MAIN).exists());
    let saved =
        engine_scene::SceneDocument::from_json(&std::fs::read_to_string(root.join(TOWN)).unwrap())
            .unwrap();
    assert_eq!(
        saved.layer("Ground").unwrap().get_tile(IVec2::new(40, 40)),
        3,
        "the agent saved at the new path"
    );
    assert_eq!(tile(&studio, [40, 40]), 3);
    // Studio's own save of it finds its own (and the agent's) save, nothing else.
    studio.save_scene().unwrap();
    // A new agent joins it by its new name.
    let mut cmd = command(&root, TOWN, false);
    cmd.env(SESSION_DIR_ENV, sessions.path().join("s"));
    let (_reader, joined) = pump_while(&mut studio, || {
        let mut reader = Client::launch(cmd);
        let info = reader.call("session_info", json!({}), true);
        (reader, info)
    });
    assert_eq!(joined["hosted_by"], "studio", "{joined}");
    assert_eq!(joined["scene"], TOWN);

    // With the shared map in another tab, an agent cannot trash it.
    studio.open_project_file(NORTH);
    let (c, trash) = agent(&mut studio, c, |c| {
        file_edit(c, json!({"op": "trash", "path": TOWN}), false)
    });
    assert_eq!(trash["code"], "file_is_shared_map", "{trash}");
    assert!(root.join(TOWN).exists());
    assert_eq!(studio.sharing_status().unwrap().map, TOWN);

    // A script an agent creates is on disk, not opened in front of the person, and the
    // person's selection in the Files panel stays theirs.
    let tabs = studio.files.open_tabs.len();
    studio.files.selected_row_key = Some(format!("file:{NORTH}"));
    let (_c, made) = agent(&mut studio, c, |c| {
        file_edit(
            c,
            json!({"op": "create", "path": "behaviors/lantern"}),
            true,
        )
    });
    assert!(root.join(made["path"].as_str().unwrap()).exists(), "{made}");
    assert_eq!(studio.files.open_tabs.len(), tabs);
    assert!(studio.scene_path.ends_with(NORTH));
    assert_eq!(
        studio.files.selected_row_key.as_deref(),
        Some(format!("file:{NORTH}").as_str())
    );
}

/// Undoing a rename of the shared map, the agent's or the person's, and the person's own
/// rename of it, all take the session with the map: sharing goes on, and agents keep editing
/// and saving it where it is.
#[test]
fn the_session_follows_the_shared_map_through_every_rename_and_undo() {
    let (_project, _sessions, root, mut studio, c) = studio_sharing_meadowbrook();
    const TOWN: &str = "scenes/town.scene.json";
    const VILLAGE: &str = "scenes/village.scene.json";
    let scene = |c: &mut Client| c.call("session_info", json!({}), true)["scene"].clone();

    // The agent renames it, then undoes that.
    let (c, scenes) = agent(&mut studio, c, |c| {
        file_edit(
            c,
            json!({"op": "rename", "path": MAIN, "new_name": "town"}),
            true,
        );
        let renamed = scene(c);
        file_edit(c, json!({"op": "undo"}), true);
        (renamed, scene(c))
    });
    assert_eq!(scenes, (json!(TOWN), json!(MAIN)));
    studio.end_sharing_if_map_gone();
    assert_eq!(studio.sharing_status().unwrap().map, MAIN);
    assert!(root.join(MAIN).exists());

    // The person renames it in the Files panel, then undoes that.
    studio.rename_project_file(MAIN, "village").unwrap();
    studio.end_sharing_if_map_gone();
    assert_eq!(studio.sharing_status().unwrap().map, VILLAGE);
    let (c, renamed) = agent(&mut studio, c, |c| {
        let renamed = scene(c);
        let expected = revision(c);
        paint(c, [41, 41], 5, &expected, true);
        let expected = revision(c);
        c.call("scene_save", json!({"expected_revision": expected}), true);
        renamed
    });
    assert_eq!(renamed, VILLAGE);
    let saved = engine_scene::SceneDocument::from_json(
        &std::fs::read_to_string(root.join(VILLAGE)).unwrap(),
    )
    .unwrap();
    assert_eq!(
        saved.layer("Ground").unwrap().get_tile(IVec2::new(41, 41)),
        5
    );
    studio.undo_file_operation().unwrap();
    studio.end_sharing_if_map_gone();
    assert_eq!(studio.sharing_status().unwrap().map, MAIN);
    let (_c, back) = agent(&mut studio, c, scene);
    assert_eq!(back, MAIN);
}

/// An agent cannot take out of the project what Studio holds open: a map in another tab, a
/// folder holding the shared map, or (by undoing its creation) a script open in a tab. The
/// person's unsaved work there stays.
#[test]
fn an_agent_cannot_remove_what_studio_holds_open() {
    let (_project, _sessions, root, mut studio, c) = studio_sharing_meadowbrook();
    let (c, refused) = agent(&mut studio, c, |c| {
        let north = file_edit(c, json!({"op": "trash", "path": NORTH}), false);
        let folder = file_edit(c, json!({"op": "trash", "path": "scenes"}), false);
        (north, folder)
    });
    assert_eq!(refused.0["code"], "file_open_in_studio", "{}", refused.0);
    assert_eq!(refused.1["code"], "file_is_shared_map", "{}", refused.1);
    assert!(root.join(NORTH).exists());

    // The agent creates a script; the person opens it and edits it; the agent's undo of the
    // creation is refused rather than closing the person's tab.
    let (c, made) = agent(&mut studio, c, |c| {
        file_edit(
            c,
            json!({"op": "create", "path": "behaviors/lantern"}),
            true,
        )
    });
    let made = made["path"].as_str().unwrap().to_owned();
    studio.open_project_file(&made);
    let scripts = &mut studio.scripts;
    let doc = scripts.drafts.documents.get_mut(&made).expect("opened");
    doc.set_source(DRAFT.to_owned(), &scripts.drafts.behavior_registry);
    let (_c, undo) = agent(&mut studio, c, |c| {
        file_edit(c, json!({"op": "undo"}), false)
    });
    assert_eq!(undo["code"], "file_open_in_studio", "{undo}");
    assert_eq!(studio.scripts.drafts.documents[&made].source, DRAFT);
    assert!(root.join(&made).exists());
}

#[test]
fn trash_refuses_a_dirty_map_open_in_studio() {
    let (_project, _sessions, root, mut studio, mut c) = studio_sharing_meadowbrook();
    // The shared map has its own refusal. Edit the person's other open map.
    studio.open_project_file(NORTH);
    studio
        .paint_specific_tile_at("Ground", IVec2::new(40, 40), 3, None)
        .unwrap();
    assert!(studio.is_project_path_dirty(NORTH));
    let recovery = studio.doc.write_autosave(&root.join(NORTH)).unwrap();
    let files =
        || [root.join(MAIN), root.join(NORTH), recovery.clone()].map(|p| std::fs::read(p).unwrap());
    let disk = files();
    let draft = studio.doc.clone();
    let history = (studio.undo.revision(), studio.undo.undo_len());
    let tabs = studio.files.open_tabs.clone();
    let active = studio.files.active_tab;

    for dry_run in [true, false] {
        (c, ()) = agent(&mut studio, c, |c| {
            let files = c.call("project_files", json!({}), true);
            let history = c.call("history_list", json!({}), true);
            let refused = c.call(
                "project_file_edit",
                json!({"op":"trash","path":NORTH,"expected_revision":files["revision"],
                    "dry_run":dry_run}),
                false,
            );
            assert_eq!(refused["code"], "file_open_in_studio", "{refused}");
            assert_eq!(refused["path"], "path");
            assert!(refused["message"].as_str().unwrap().contains(NORTH));
            assert_eq!(
                refused["hint"],
                "Ask the person to save and close that tab first, or choose another file."
            );
            assert!(refused.get("kind").is_none());
            assert_eq!(c.call("project_files", json!({}), true), files);
            assert_eq!(c.call("history_list", json!({}), true), history);
        });
        assert_eq!(studio.sharing_status().unwrap().map, MAIN);
        assert_eq!(studio.doc, draft);
        assert_eq!((studio.undo.revision(), studio.undo.undo_len()), history);
        assert!(studio.is_project_path_dirty(NORTH));
        assert_eq!(studio.files.open_tabs, tabs);
        assert_eq!(studio.files.active_tab, active);
        assert!(studio.files.file_undo_stack.is_empty());
        assert_eq!(files(), disk);
    }
}

#[test]
fn trash_refuses_an_unsaved_hosted_sound_loop_without_an_open_tab() {
    const TRACK: &str = "sounds/bell.wav";
    let wav = super::sound_loop::wav(8);
    let (_project, _sessions, root, mut studio, c) = studio_sharing_meadowbrook_with(|root| {
        std::fs::create_dir_all(root.join("sounds")).unwrap();
        std::fs::write(root.join(TRACK), &wav).unwrap();
    });
    let read = |c: &mut Client| c.call("sound_loop", json!({"op":"read","path":TRACK}), true);
    let (c, draft) = agent(&mut studio, c, |c| {
        let opened = read(c);
        c.call(
            "sound_loop",
            json!({"op":"set","path":TRACK,"loop":[1,6],
                "expected_revision":opened["revision"],"dry_run":false}),
            true,
        );
        read(c)
    });
    assert_eq!(draft["saved"], false);
    assert_eq!(draft["loop"], json!([1, 6]));
    assert!(
        studio
            .files
            .open_tabs
            .iter()
            .all(|t| t.canonical_path() != TRACK)
    );
    let (c, ()) = agent(&mut studio, c, |c| {
        let files = c.call("project_files", json!({}), true);
        let entry = files["entries"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["path"] == TRACK)
            .unwrap();
        assert_eq!(entry["kind"], "sound");
        let history = c.call("history_list", json!({}), true);
        for dry_run in [true, false] {
            let refused = c.call(
                "project_file_edit",
                json!({"op":"trash","path":TRACK,"expected_revision":files["revision"],
                    "dry_run":dry_run}),
                false,
            );
            assert_eq!(refused["code"], "file_has_unsaved_edits", "{refused}");
            assert_eq!(refused["path"], TRACK);
            assert_eq!(refused["kind"], entry["kind"]);
            assert!(refused["hint"].as_str().unwrap().contains("sound_loop"));
            assert!(!refused["message"].as_str().unwrap().contains("in its tab"));
            assert_eq!(read(c), draft);
            assert_eq!(c.call("project_files", json!({}), true), files);
            assert_eq!(c.call("history_list", json!({}), true), history);
        }
    });
    assert!(studio.is_project_path_dirty(TRACK));
    assert_eq!(studio.loop_drafts[TRACK].history(), (1, 0));
    assert!(studio.files.file_undo_stack.is_empty());
    assert_eq!(std::fs::read(root.join(TRACK)).unwrap(), wav);
    assert!(!root.join(TRACK).with_added_extension("meta.json").exists());

    // Follow the suggested remedy without opening a tab.
    agent(&mut studio, c, |c| {
        let saved = c.call(
            "sound_loop",
            json!({"op":"save","path":TRACK,"expected_revision":draft["revision"],"dry_run":false}),
            true,
        );
        assert_eq!(saved["saved"], true);
        let expected = revision(c);
        c.call(
            "project_file_edit",
            json!({"op":"trash","path":TRACK,"expected_revision":expected,"dry_run":true}),
            true,
        );
    });
}

#[test]
fn loop_discard_refuses_a_non_file_recovery() {
    check_unavailable_loop_recovery(false);
}

#[test]
fn loop_discard_refuses_an_unresolvable_recovery_parent() {
    check_unavailable_loop_recovery(true);
}

fn check_unavailable_loop_recovery(missing_parent: bool) {
    use std::fs;
    const TRACK: &str = "sounds/bell.wav";
    const COPY: &str = "sounds/bell.wav.meta.json.autosave.json";
    let wav = super::sound_loop::wav(8);
    let (_project, _sessions, root, mut studio, c) = studio_sharing_meadowbrook_with(|root| {
        fs::create_dir_all(root.join("sounds")).unwrap();
        fs::write(root.join(TRACK), &wav).unwrap();
        fs::write(root.join(TRACK).with_added_extension("meta.json"), "{}").unwrap();
    });
    let read = |c: &mut Client| c.call("sound_loop", json!({"op":"read","path":TRACK}), true);
    let (c, edited) = agent(&mut studio, c, |c| {
        let first = read(c);
        c.call(
            "sound_loop",
            json!({"op":"set","path":TRACK,"loop":[1,6],
            "expected_revision":first["revision"]}),
            true,
        );
        read(c)
    });
    studio.tick_autosave(61.0);
    let copy = root.join(COPY);
    let bytes = fs::read(&copy).unwrap();
    let moved = root.join("moved");
    let sounds = root.join("sounds");
    if missing_parent {
        fs::rename(&sounds, &moved).unwrap();
    } else {
        fs::rename(&copy, &moved).unwrap();
        fs::create_dir(&copy).unwrap();
    }
    let discard = |c: &mut Client, dry_run: bool, ok: bool| {
        c.call(
            "sound_loop",
            json!({"op":"discard","path":TRACK,
                "expected_revision":edited["revision"],"dry_run":dry_run}),
            ok,
        )
    };
    let (c, ()) = agent(&mut studio, c, |c| {
        let history = c.call("history_list", json!({}), true);
        for dry in [true, false] {
            let err = discard(c, dry, false);
            assert_eq!(err["code"], "sound_loop_recovery_unavailable", "{err}");
            assert_eq!(err["path"], COPY);
            assert_eq!(
                err["actual"],
                if missing_parent {
                    "missing_parent"
                } else {
                    "invalid_path"
                }
            );
            assert!(err["expected"].as_str().unwrap().contains("regular file"));
            assert!(err["hint"].as_str().unwrap().contains("recovery"));
        }
        assert_eq!(c.call("history_list", json!({}), true), history);
    });
    assert!(studio.is_project_path_dirty(TRACK));
    if missing_parent {
        assert!(!sounds.exists());
        fs::rename(&moved, &sounds).unwrap();
        assert_eq!(fs::read(&copy).unwrap(), bytes);
        fs::remove_file(&copy).unwrap();
    } else {
        fs::remove_dir(&copy).unwrap();
        assert_eq!(fs::read(&moved).unwrap(), bytes);
        fs::rename(&moved, &copy).unwrap();
    }
    agent(&mut studio, c, |c| {
        assert_eq!(read(c), edited);
        assert_eq!(discard(c, false, true)["discarded"], true);
    });
    assert_eq!(fs::read(root.join(TRACK)).unwrap(), wav);
    assert_eq!(
        fs::read(root.join(TRACK).with_added_extension("meta.json")).unwrap(),
        b"{}"
    );
    assert!(!copy.exists());
}

const BELL: &str = "sounds/bell.wav";

fn prepare_bell(root: &Path) {
    std::fs::create_dir_all(root.join("sounds")).unwrap();
    std::fs::write(root.join(BELL), super::sound_loop::wav(8)).unwrap();
}

fn read_bell(c: &mut Client) -> Value {
    c.call("sound_loop", json!({"op":"read","path":BELL}), true)
}

fn reload_bell(c: &mut Client, draft: &Value, dry_run: bool, ok: bool) -> Value {
    c.call(
        "sound_loop",
        json!({"op":"reload","path":BELL,"expected_revision":draft["revision"],"dry_run":dry_run}),
        ok,
    )
}

#[test]
fn hosted_loop_reports_only_committed_saves_and_reloads() {
    let (_p, _s, root, mut studio, mut c) = studio_sharing_meadowbrook_with(prepare_bell);
    let mut saves = Vec::new();
    let mut reloads = Vec::new();
    let (saved, loaded) = thread::scope(|scope| {
        let requests = scope.spawn(|| {
            let edit = |c: &mut Client, op: &str, draft: &Value, dry_run, ok| {
                let mut args = json!({"op":op,"path":BELL,"expected_revision":draft["revision"],"dry_run":dry_run});
                if op == "set" {
                    args["loop"] = json!([1,6]);
                }
                c.call("sound_loop", args, ok)
            };
            let initial = read_bell(&mut c);
            let changed = edit(&mut c, "set", &initial, false, true);
            edit(&mut c, "save", &initial, false, false);
            edit(&mut c, "save", &changed, true, true);
            let saved = edit(&mut c, "save", &changed, false, true);
            assert_eq!(reload_bell(&mut c, &saved, false, true)["changed"], false);

            // Undo a second edit to leave a playable Redo on a clean draft.
            let other = c.call("sound_loop", json!({"op":"set","path":BELL,"loop":[1,7],
                "expected_revision":saved["revision"],"dry_run":false}), true);
            let clean = edit(&mut c, "undo", &other, false, true);
            assert_eq!(clean["redo"], "1");
            std::fs::write(root.join(BELL).with_added_extension("meta.json"),
                r#"{"loop_start_samples":2,"loop_end_samples":7}"#).unwrap();
            reload_bell(&mut c, &clean, true, true);
            let loaded = reload_bell(&mut c, &clean, false, true);
            assert_eq!(loaded["redo"], "0");
            (saved, loaded)
        });
        while !requests.is_finished() {
            let report = studio.pump_shared_session().unwrap();
            saves.extend(report.loop_saves);
            reloads.extend(report.loop_reloads);
            thread::sleep(Duration::from_millis(1));
        }
        requests.join().unwrap()
    });
    let revision = |draft: &Value| draft["revision"].as_str().unwrap().parse::<u64>().unwrap();
    assert_eq!(saves, [(BELL.to_owned(), revision(&saved), [1, 6])]);
    assert_eq!(reloads, [(BELL.to_owned(), revision(&loaded), [2, 7])]);
}

#[test]
fn clean_tabless_loop_reloads_external_edits() {
    use std::fs;
    const META: &str = r#"{"loop_start_samples":2,"loop_end_samples":7,"volume_db":-2}"#;
    let (_project, sessions, root, mut studio, c) = studio_sharing_meadowbrook_with(prepare_bell);
    let side = root.join(BELL).with_added_extension("meta.json");
    let copy = engine_scene::document::autosave_path_for(&side);
    let (c, initial) = agent(&mut studio, c, |c| {
        let unopened = reload_bell(c, &json!({"revision":"0"}), true, false);
        assert_eq!(unopened["code"], "sound_loop_not_open");
        let initial = read_bell(c);
        let missing = c.call("sound_loop", json!({"op":"reload","path":BELL}), false);
        assert_eq!(missing["code"], "missing_argument");
        assert_eq!(missing["path"], "expected_revision");
        assert_eq!(initial["loop"], json!([0, 8]));
        fs::write(&side, META).unwrap();
        assert_eq!(read_bell(c), initial);
        let discard = c.call(
            "sound_loop",
            json!({"op":"discard","path":BELL,"expected_revision":initial["revision"]}),
            true,
        );
        assert_eq!(discard["changed"], false);
        assert_eq!(read_bell(c), initial);
        initial
    });

    // A valid recovery that appeared after opening belongs to somebody else.
    let other = r#"{"loop_start_samples":1,"loop_end_samples":3}"#;
    fs::write(&copy, other).unwrap();
    let mut cmd = command(&root, MAIN, false);
    cmd.env(SESSION_DIR_ENV, sessions.path().join("s"));
    pump_while(&mut studio, || {
        let mut reader = Client::launch(cmd);
        let preview = reload_bell(&mut reader, &initial, true, true);
        assert_eq!(preview["tier"], "write");
        assert_eq!(preview["dry_run"], true);
        assert_eq!(preview["changed"], true);
        assert_eq!(preview["revision"], initial["revision"]);
        assert_eq!(preview["before"], initial["loop"]);
        assert_eq!(preview["loop"], json!([2, 7]));
        assert_eq!(
            reload_bell(&mut reader, &initial, false, false)["code"],
            "permission_denied"
        );
        assert_eq!(read_bell(&mut reader), initial);
    });
    assert_eq!(fs::read_to_string(&copy).unwrap(), other);
    let (c, fresh) = agent(&mut studio, c, |c| {
        let reload = reload_bell(c, &initial, false, true);
        assert_eq!(reload["before"], initial["loop"]);
        assert_eq!(reload["loop"], json!([2, 7]));
        assert_eq!(reload["changed"], true);
        assert_eq!(reload["dry_run"], false);
        assert_eq!(reload["saved"], true);
        assert_eq!(reload["undo"], "1");
        assert_eq!(reload["redo"], "0");
        assert_ne!(reload["revision"], initial["revision"]);
        let fresh = read_bell(c);
        assert_eq!(fresh["loop"], reload["loop"]);
        assert_eq!(fresh["revision"], reload["revision"]);
        for dry in [true, false] {
            let stale = reload_bell(c, &initial, dry, false);
            assert_eq!(stale["code"], "revision_conflict");
            assert_eq!(stale["expected"], initial["revision"]);
            assert_eq!(stale["actual"], fresh["revision"]);
            assert_eq!(reload_bell(c, &fresh, dry, true)["changed"], false);
            assert_eq!(read_bell(c), fresh);
        }
        let history = c.call("history_list", json!({}), true);
        let actions = history["actions"].as_array().unwrap();
        assert_eq!(actions.len(), 1, "{history}");
        assert_eq!(actions[0]["tool"], "sound_loop");
        assert_eq!(actions[0]["tier"], "write");
        assert_eq!(actions[0]["label"], format!("Reload loop points · {BELL}"));
        assert_eq!(actions[0]["actor"], "stdio:test-studio");
        fresh
    });
    let messages: Vec<_> = studio
        .console
        .iter()
        .map(|e| e.text.as_str())
        .filter(|text| text.contains("loop points"))
        .collect();
    assert_eq!(
        messages,
        [
            "An agent opened loop points for `sounds/bell.wav`.",
            "An agent reloaded loop points for `sounds/bell.wav`.",
        ]
    );
    assert_eq!(studio.loop_drafts[BELL].range(), [2, 7]);
    assert!(!studio.loop_drafts[BELL].recovered());

    // The person can undo in the tab, and the agent can redo on the new saved baseline.
    studio.open_project_file(BELL);
    assert!(studio.undo().unwrap().is_some());
    agent(&mut studio, c, |c| {
        let undone = read_bell(c);
        assert_eq!(undone["loop"], initial["loop"]);
        assert_eq!(undone["saved"], false);
        assert_ne!(undone["revision"], fresh["revision"]);
        let redo = c.call(
            "sound_loop",
            json!({"op":"redo","path":BELL,"expected_revision":undone["revision"]}),
            true,
        );
        assert_eq!(redo["loop"], fresh["loop"]);
        assert_eq!(redo["saved"], true);
    });
    assert_eq!(fs::read_to_string(&side).unwrap(), META);
    assert_eq!(fs::read_to_string(&copy).unwrap(), other);
}

#[test]
fn loop_reload_refusals_keep_the_draft_history_and_recovery() {
    use std::fs;
    let (_project, _sessions, root, mut studio, c) = studio_sharing_meadowbrook_with(prepare_bell);
    let side = root.join(BELL).with_added_extension("meta.json");
    let copy = engine_scene::document::autosave_path_for(&side);
    let refused = |c: &mut Client, draft: &Value, code: &str, hint: &str| {
        let history = c.call("history_list", json!({}), true);
        for dry in [true, false] {
            let err = reload_bell(c, draft, dry, false);
            assert_eq!(err["code"], code, "{err}");
            let path = if code == "sound_loop_recovery_owned" {
                "sounds/bell.wav.meta.json.autosave.json"
            } else {
                BELL
            };
            assert_eq!(err["path"], path, "{err}");
            assert!(
                err["hint"].as_str().unwrap().to_lowercase().contains(hint),
                "{err}"
            );
            assert_ne!(err["expected"], err["actual"], "{err}");
            if code == "file_open_in_studio" {
                assert_eq!(err["expected"], "no open sound tab");
                assert_eq!(err["actual"], "open sound tab");
            }
        }
        assert_eq!(c.call("history_list", json!({}), true), history);
    };
    let (c, dirty) = agent(&mut studio, c, |c| {
        let clean = read_bell(c);
        fs::write(&side, "{ x").unwrap();
        refused(c, &clean, "sound_loop_refused", ".meta.json");
        fs::remove_file(&side).unwrap();
        assert_eq!(read_bell(c), clean);
        c.call(
            "sound_loop",
            json!({"op":"set","path":BELL,"loop":[1,6],"expected_revision":clean["revision"]}),
            true,
        );
        read_bell(c)
    });
    studio.tick_autosave(61.0);
    let bytes = fs::read(&copy).unwrap();
    fs::write(&side, r#"{"loop_end_samples":5,"loop_start_samples":2}"#).unwrap();
    let (c, clean) = agent(&mut studio, c, |c| {
        refused(c, &dirty, "sound_loop_dirty", "save");
        assert_eq!(read_bell(c), dirty);
        assert_eq!(fs::read(&copy).unwrap(), bytes);
        c.call(
            "sound_loop",
            json!({"op":"undo","path":BELL,"expected_revision":dirty["revision"]}),
            true,
        );
        read_bell(c)
    });
    assert!(!copy.exists());
    // A clean draft may still own a recovery through the shared draft API.
    studio
        .loop_drafts
        .get_mut(BELL)
        .unwrap()
        .write_recovery()
        .unwrap();
    let owned = fs::read(&copy).unwrap();
    let (c, ()) = agent(&mut studio, c, |c| {
        refused(c, &clean, "sound_loop_recovery_owned", "discard");
        assert_eq!(read_bell(c), clean);
    });
    assert_eq!(fs::read(&copy).unwrap(), owned);
    assert!(studio.loop_drafts[BELL].recovered());
    let (c, fresh) = agent(&mut studio, c, |c| {
        c.call(
            "sound_loop",
            json!({"op":"discard","path":BELL,"expected_revision":clean["revision"]}),
            true,
        );
        read_bell(c)
    });
    assert!(!copy.exists());
    studio.open_project_file(BELL);
    studio.open_project_file(MAIN);
    fs::remove_file(&side).unwrap();
    agent(&mut studio, c, |c| {
        refused(c, &fresh, "file_open_in_studio", "close");
        assert_eq!(read_bell(c), fresh);
    });
    assert!(
        !studio
            .console
            .iter()
            .any(|e| e.text.contains("reloaded loop points"))
    );
}

#[test]
fn clean_loop_discard_preserves_the_revision_history_and_audit() {
    const TRACK: &str = "sounds/bell.wav";
    let wav = super::sound_loop::wav(8);
    let (_project, sessions, root, mut studio, c) = studio_sharing_meadowbrook_with(|root| {
        std::fs::create_dir_all(root.join("sounds")).unwrap();
        std::fs::write(root.join(TRACK), &wav).unwrap();
    });
    let read = |c: &mut Client| c.call("sound_loop", json!({"op":"read","path":TRACK}), true);
    let (c, (stale, clean)) = agent(&mut studio, c, |c| {
        let first = read(c);
        let edit = c.call(
            "sound_loop",
            json!({"op":"set","path":TRACK,"loop":[1,6],"expected_revision":first["revision"]}),
            true,
        );
        c.call(
            "sound_loop",
            json!({"op":"undo","path":TRACK,"expected_revision":edit["revision"]}),
            true,
        );
        (edit, read(c))
    });
    assert_eq!(clean["saved"], true);
    assert_eq!(clean["redo"], "1");
    let discard = |c: &mut Client, d: &Value, dry_run: bool, ok: bool| {
        c.call(
            "sound_loop",
            json!({"op":"discard","path":TRACK,"expected_revision":d["revision"],"dry_run":dry_run}),
            ok,
        )
    };
    let check_noop = |c: &mut Client, dry_run: bool| {
        let history = c.call("history_list", json!({}), true);
        let reply = discard(c, &clean, dry_run, true);
        assert_eq!(reply["dry_run"], dry_run);
        assert_eq!(reply["changed"], false);
        assert_eq!(reply["discarded"], false);
        assert_eq!(reply["draft"], true);
        // Nothing is discarded, so the reply claims no destructive tier.
        assert_eq!(reply.get("tier"), None, "{reply}");
        assert_eq!(read(c), clean);
        assert_eq!(c.call("history_list", json!({}), true), history);
    };
    let mut cmd = command(&root, MAIN, false);
    cmd.env(SESSION_DIR_ENV, sessions.path().join("s"));
    pump_while(&mut studio, || {
        let mut reader = Client::launch(cmd);
        assert_eq!(
            discard(&mut reader, &clean, false, false)["code"],
            "permission_denied"
        );
        check_noop(&mut reader, true);
    });
    agent(&mut studio, c, |c| {
        for dry_run in [true, false] {
            let err = discard(c, &stale, dry_run, false);
            assert_eq!(err["code"], "revision_conflict");
            assert_eq!(err["actual"], clean["revision"]);
            check_noop(c, dry_run);
        }
        let redo = c.call(
            "sound_loop",
            json!({"op":"redo","path":TRACK,"expected_revision":clean["revision"]}),
            true,
        );
        assert_eq!(redo["loop"], json!([1, 6]));
        assert_eq!(redo["saved"], false);
        assert_eq!(discard(c, &redo, false, true)["discarded"], true);
    });
    assert_eq!(std::fs::read(root.join(TRACK)).unwrap(), wav);
    assert!(!root.join(TRACK).with_added_extension("meta.json").exists());
}

#[test]
fn hosted_loop_discard_checks_the_revision_and_leaves_saved_files_alone() {
    const TRACK: &str = "sounds/bell.wav";
    const META: &str = r#"{"volume_db":-2,"extra":42}"#;
    let wav = super::sound_loop::wav(8);
    let (_project, sessions, root, mut studio, c) = studio_sharing_meadowbrook_with(|root| {
        std::fs::create_dir_all(root.join("sounds")).unwrap();
        std::fs::write(root.join(TRACK), &wav).unwrap();
        std::fs::write(root.join(TRACK).with_added_extension("meta.json"), META).unwrap();
    });
    let side = root.join(TRACK).with_added_extension("meta.json");
    let copy = engine_scene::document::autosave_path_for(&side);
    let read = |c: &mut Client| c.call("sound_loop", json!({"op":"read","path":TRACK}), true);
    let discard = |c: &mut Client, d: &Value, dry_run: bool, ok: bool| {
        c.call(
            "sound_loop",
            json!({"op":"discard","path":TRACK,
            "expected_revision":d["revision"],"dry_run":dry_run}),
            ok,
        )
    };
    let (c, (opened, edited)) = agent(&mut studio, c, |c| {
        let opened = read(c);
        c.call(
            "sound_loop",
            json!({"op":"set","path":TRACK,"loop":[1,6],
            "expected_revision":opened["revision"],"dry_run":false}),
            true,
        );
        let edited = read(c);
        let expected = revision(c);
        let blocked = c.call(
            "project_file_edit",
            json!({"op":"trash","path":TRACK,
            "expected_revision":expected,"dry_run":true}),
            false,
        );
        assert_eq!(blocked["code"], "file_has_unsaved_edits");
        assert!(blocked["hint"].as_str().unwrap().contains("discard"));
        (opened, edited)
    });
    studio.tick_autosave(61.0);
    let bytes = std::fs::read(&copy).unwrap();
    let mut cmd = command(&root, MAIN, false);
    cmd.env(SESSION_DIR_ENV, sessions.path().join("s"));
    pump_while(&mut studio, || {
        let mut reader = Client::launch(cmd);
        assert_eq!(
            discard(&mut reader, &edited, true, true)["tier"],
            "destructive"
        );
        assert_eq!(
            discard(&mut reader, &edited, false, false)["code"],
            "permission_denied"
        );
    });
    let (c, ()) = agent(&mut studio, c, |c| {
        let history = c.call("history_list", json!({}), true);
        let missing = c.call("sound_loop", json!({"op":"discard","path":TRACK}), false);
        assert_eq!(missing["code"], "missing_argument");
        for dry in [true, false] {
            let stale = discard(c, &opened, dry, false);
            assert_eq!(stale["code"], "revision_conflict", "{stale}");
            assert_eq!(stale["actual"], edited["revision"]);
        }
        let preview = discard(c, &edited, true, true);
        assert_eq!(preview["dry_run"], true);
        assert_eq!(preview["tier"], "destructive");
        assert_eq!(preview["before"], json!([1, 6]));
        assert_eq!(read(c), edited);
        assert_eq!(c.call("history_list", json!({}), true), history);
    });
    assert_eq!(std::fs::read(&copy).unwrap(), bytes);
    assert!(studio.is_project_path_dirty(TRACK));
    // A different recovery at the same path belongs to someone else.
    std::fs::write(&copy, b"replacement").unwrap();
    let (c, ()) = agent(&mut studio, c, |c| {
        let history = c.call("history_list", json!({}), true);
        for dry in [true, false] {
            let err = discard(c, &edited, dry, false);
            assert_eq!(err["code"], "sound_loop_recovery_conflict");
            assert_eq!(err["path"], "sounds/bell.wav.meta.json.autosave.json");
            assert_eq!(err["expected"], engine_core::digest::sha256_hex(&bytes));
            assert_eq!(
                err["actual"],
                engine_core::digest::sha256_hex(b"replacement")
            );
            assert!(
                err["hint"]
                    .as_str()
                    .unwrap()
                    .contains("Preserve the replacement")
            );
        }
        assert_eq!(read(c), edited);
        assert_eq!(c.call("history_list", json!({}), true), history);
    });
    assert_eq!(std::fs::read(&copy).unwrap(), b"replacement");
    assert_eq!(std::fs::read(root.join(TRACK)).unwrap(), wav);
    assert_eq!(std::fs::read_to_string(&side).unwrap(), META);
    // Previews, a reader's refusal and recovery conflicts discarded nothing.
    assert!(!studio.console.iter().any(|e| e.text.contains("discarded")));
    std::fs::write(&copy, bytes).unwrap();
    let (c, ()) = agent(&mut studio, c, |c| {
        let result = discard(c, &edited, false, true);
        assert_eq!(result["changed"], true);
        assert_eq!(result["tier"], "destructive");
        assert_eq!(result["discarded"], true);
        for dry in [true, false] {
            assert_eq!(
                discard(c, &edited, dry, false)["code"],
                "sound_loop_not_open"
            );
        }
        assert_eq!(result["dry_run"], false);
        let history = c.call("history_list", json!({}), true);
        let action = history["actions"].as_array().unwrap().last().unwrap();
        assert_eq!(action["tool"], "sound_loop");
        assert_eq!(action["tier"], "destructive");
        assert!(action["label"].as_str().unwrap().contains("Discard"));
        assert!(action["actor"].is_string());
    });
    assert!(!studio.is_project_path_dirty(TRACK));
    let said = |studio: &StudioState, line: &str| studio.console.iter().any(|e| e.text == line);
    assert!(
        said(
            &studio,
            "An agent discarded loop points for `sounds/bell.wav`."
        ),
        "{:?}",
        studio.console.iter().map(|e| &e.text).collect::<Vec<_>>()
    );
    assert!(!copy.exists());
    assert_eq!(std::fs::read(root.join(TRACK)).unwrap(), wav);
    assert_eq!(std::fs::read_to_string(&side).unwrap(), META);
    let (c, ()) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        c.call(
            "project_file_edit",
            json!({"op":"trash","path":TRACK,
            "expected_revision":expected,"dry_run":true}),
            true,
        );
        let fresh = read(c);
        assert_eq!(fresh["loop"], json!([0, 8]));
        assert_eq!(fresh["saved"], true);
        assert_eq!(fresh["recovered"], false);
        assert_ne!(fresh["revision"], edited["revision"]);
        assert_eq!(
            discard(c, &edited, false, false)["code"],
            "revision_conflict"
        );
    });
    studio.open_project_file(TRACK);
    assert!(studio.undo().unwrap().is_some());
    assert_eq!(studio.loop_drafts[TRACK].range(), [1, 6]);
    agent(&mut studio, c, |c| {
        let rev = read(c);
        let redo = c.call(
            "sound_loop",
            json!({"op":"redo","path":TRACK,
            "expected_revision":rev["revision"],"dry_run":false}),
            true,
        );
        assert_eq!(redo["loop"], json!([0, 8]));
        assert_eq!(redo["saved"], true);
    });
}

/// Undoing an agent's rename after the person closed a map it re-pointed: that map is put
/// back on disk, and the agent is not warned about entities Studio no longer holds.
#[test]
fn an_undo_warns_only_about_maps_studio_still_holds() {
    let (_project, _sessions, root, mut studio, c) = studio_sharing_meadowbrook();
    let (c, _) = agent(&mut studio, c, |c| {
        file_edit(
            c,
            json!({"op": "rename", "path": GUIDE, "new_name": "mentor"}),
            true,
        )
    });
    studio.open_project_file(NORTH);
    studio.save_scene().unwrap();
    studio.open_project_file(MAIN);
    let north = studio
        .files
        .open_tabs
        .iter()
        .position(|t| t.canonical_path() == NORTH)
        .unwrap();
    studio.request_close_tab(north);
    assert!(
        !studio
            .files
            .open_tabs
            .iter()
            .any(|t| t.canonical_path() == NORTH)
    );
    let (_c, undone) = agent(&mut studio, c, |c| {
        file_edit(c, json!({"op": "undo"}), true)
    });
    assert_eq!(undone["warnings"], json!([]), "{undone}");
    let north: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join(NORTH)).unwrap()).unwrap();
    assert_eq!(
        north["entities"]["2"]["components"]["patina.behavior"]["asset"],
        GUIDE
    );
    assert_eq!(rowan(&mut studio, MAIN).0, GUIDE);
}

pub(super) fn xy(studio: &StudioState, id: u64) -> Value {
    studio
        .doc
        .get_effective_property(
            engine_scene::SceneEntityId(id),
            "engine.transform",
            "xy",
            &studio.registry,
            &studio.prefabs,
        )
        .unwrap()
        .unwrap_or(Value::Null)
}

fn set_xy(c: &mut Client, id: u64, to: [f64; 2]) -> Value {
    let expected = revision(c);
    c.call(
        "transaction_apply",
        json!({"expected_revision": expected, "label": "Move", "dry_run": false,
            "edits": [{"op": "component.set", "entity": id.to_string(),
                "component": "engine.transform", "field": "xy", "value": to}]}),
        true,
    )
}

/// Another of Meadowbrook's entities than Rowan (2).
fn other_entity(studio: &StudioState) -> u64 {
    studio
        .doc
        .entities
        .keys()
        .map(|e| e.0)
        .find(|&e| e != 2)
        .unwrap()
}

fn newest_actor(studio: &StudioState) -> Option<String> {
    studio
        .undo
        .entries()
        .last()
        .and_then(|e| e.actor.map(str::to_owned))
}

/// The person drags Rowan; an agent moves Rowan meanwhile. The drag's next frame is refused:
/// the agent's position and entry stay, the drag's earlier frames stay as the person's entry,
/// the refusal names the agent once, and the rest of the drag is refused too. A new drag moves
/// Rowan from where the agent put it.
#[test]
fn an_agents_move_during_the_persons_drag_stops_the_drag_there() {
    let (_p, sessions, root, mut studio, c) = studio_sharing_meadowbrook();
    let rowan = engine_scene::SceneEntityId(2);
    let drag = studio.start_gesture();
    studio
        .move_entity_to(rowan, glam::Vec2::new(96.0, 96.0), Some(drag))
        .unwrap();
    let dragged = xy(&studio, 2);
    let mine = studio.undo.entries().last().unwrap().id;
    let mut command = command(&root, MAIN, true);
    command.env(SESSION_DIR_ENV, sessions.path().join("s"));
    let other = pump_while(&mut studio, || Client::launch_as(command, "observer"));
    let notices =
        |c: &mut Client| c.call("session_info", json!({}), true)["gesture_notices"].clone();
    let (c, before) = agent(&mut studio, c, |c| {
        set_xy(c, 2, [480.0, 480.0]);
        notices(c)
    });
    assert_eq!(before, json!([]));
    let agents = newest_actor(&studio).unwrap();
    assert!(agents.starts_with("stdio:"), "{agents}");
    let entries = studio.undo.undo_len();

    let refused = studio
        .move_entity_to(rowan, glam::Vec2::new(128.0, 96.0), Some(drag))
        .unwrap_err();
    assert!(
        matches!(&refused, engine_scene::SceneSdkError::ChangedDuringGesture { by, path, .. }
            if *by == agents && path == "/entities/2/components/engine.transform/xy"),
        "{refused:?}"
    );
    assert_eq!(xy(&studio, 2), json!([480.0, 480.0]));
    assert_eq!(studio.undo.undo_len(), entries);
    assert_eq!(newest_actor(&studio), Some(agents.clone()));
    assert!(studio.undo.entries().any(|e| e.id == mine));
    let shown = studio.undo.take_gesture_refusal().unwrap().to_string();
    assert!(shown.starts_with(&format!("{agents} changed `")), "{shown}");
    assert!(studio.undo.take_gesture_refusal().is_none(), "shown once");
    assert!(
        studio
            .move_entity_to(rowan, glam::Vec2::new(160.0, 96.0), Some(drag))
            .is_err()
    );
    assert_eq!(xy(&studio, 2), json!([480.0, 480.0]));

    // The pointer released, a new drag.
    studio.undo.end_gesture(drag);
    let (c, seen) = agent(&mut studio, c, notices);
    let all = seen.as_array().unwrap();
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].as_object().unwrap().len(), 4);
    assert_eq!(
        all[0]["what"],
        "`/entities/2/components/engine.transform/xy`"
    );
    assert_eq!(all[0]["path"], "/entities/2/components/engine.transform/xy");
    assert!(all[0]["id"].as_str().unwrap().parse::<u64>().unwrap() > 0);
    assert!(
        all[0]["message"]
            .as_str()
            .unwrap()
            .contains("gesture stopped")
    );
    assert!(
        all[0]["message"]
            .as_str()
            .unwrap()
            .contains("your change was kept")
    );
    assert_eq!(agent(&mut studio, other, notices).1, json!([]));
    assert_eq!(agent(&mut studio, c, notices).1, seen);
    let again = studio.start_gesture();
    studio
        .move_entity_to(rowan, glam::Vec2::new(192.0, 96.0), Some(again))
        .unwrap();
    assert_ne!(xy(&studio, 2), json!([480.0, 480.0]));
    assert_ne!(xy(&studio, 2), dragged);
}

/// How many times [`a_name_reused_in_the_same_pump_inherits_no_gesture_notice`] builds its
/// scenario, waiting longer each time, before it fails.
const NAME_REUSE_BUILDS: usize = 4;

/// [`a_name_reused_in_the_same_pump_inherits_no_gesture_notice`]'s scenario, built up to and
/// including the pump meant to answer it all.
struct NameReused {
    _project: tempfile::TempDir,
    _sessions: tempfile::TempDir,
    studio: StudioState,
    drag: u64,
    /// The mover's name, which the newcomer should take.
    actor: Value,
    newcomer: Client,
}

/// During the person's drag, the agent moves Rowan and disconnects, and a newcomer connects
/// under its name; Studio pumps nothing until the move has woken it and the newcomer has had
/// `settle` to connect and send its initialize. Then Studio pumps once. `Err` says why that
/// pump did not answer both the move and the initialize; the newcomer then joined over the
/// pumps after it.
fn reuse_the_movers_name(settle: Duration) -> (NameReused, Result<(), String>) {
    let wakes = Arc::new(AtomicU32::new(0));
    let woken = Arc::clone(&wakes);
    let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        woken.fetch_add(1, Ordering::SeqCst);
    });
    let (project, sessions, root, mut studio, mover) =
        studio_sharing_meadowbrook_waking(|_| {}, wake);
    let rowan = engine_scene::SceneEntityId(2);
    let drag = studio.start_gesture();
    studio
        .move_entity_to(rowan, glam::Vec2::new(96.0, 96.0), Some(drag))
        .unwrap();
    let (mut mover, (expected, actor)) = agent(&mut studio, mover, |c| {
        let you = c.call("history_list", json!({}), true)["you"].clone();
        (revision(c), you)
    });
    // A pump that leaves nothing more found the queue empty, which arms the wake: the next
    // arrival wakes Studio.
    while studio.pump_shared_session().unwrap().more {}
    let armed = wakes.load(Ordering::SeqCst);

    // Nothing is pumped until all of it waits: the move, the mover's disconnect, and the
    // newcomer's connection and initialize under the same name.
    mover.send(
        &json!({"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {
        "name": "transaction_apply", "arguments": {"expected_revision": expected,
            "label": "Move", "dry_run": false, "edits": [{"op": "component.set",
            "entity": "2", "component": "engine.transform", "field": "xy",
            "value": [480.0, 480.0]}]}}}),
    );
    // The move waits in Studio's queue once it has woken Studio; the mover killed before then
    // could take the move with it.
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while wakes.load(Ordering::SeqCst) == armed {
        assert!(
            std::time::Instant::now() < deadline,
            "the mover's move never reached Studio"
        );
        thread::sleep(Duration::from_millis(1));
    }
    // Killed and waited for, so its connection ends after the move and before the newcomer,
    // a new process, can connect.
    drop(mover);
    let mut command = command(&root, MAIN, true);
    command.env(SESSION_DIR_ENV, sessions.path().join("s"));
    let joining = thread::spawn(move || Client::launch(command));
    // Nothing tells Studio the initialize waits short of answering it: the pump's report says
    // whether it did.
    thread::sleep(settle);
    let report = studio.pump_shared_session().unwrap();
    // Requests count, a connection and a disconnect do not: the move and the initialize.
    assert!(
        report.answered <= 2,
        "only two requests were sent: {report:?}"
    );
    let moved = report
        .foreign
        .iter()
        .any(|c| c.actor.as_deref() == actor.as_str());
    let one_pump = if moved && report.answered == 2 {
        Ok(())
    } else if report.more {
        Err(format!(
            "the pump's budget ran out (answered={}, more=true, moved={moved})",
            report.answered
        ))
    } else {
        Err(format!(
            "the move or the newcomer's initialize had not arrived after {settle:?} \
             (answered={}, more=false, moved={moved})",
            report.answered
        ))
    };
    // Answered in that pump, the initialize reaches the newcomer with no further pump.
    // Otherwise Studio pumps until the newcomer has joined.
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    while !joining.is_finished() {
        assert!(
            std::time::Instant::now() < deadline,
            "the newcomer's initialize was never answered ({one_pump:?})"
        );
        if one_pump.is_err() {
            studio.pump_shared_session();
        }
        thread::sleep(Duration::from_millis(1));
    }
    let newcomer = joining.join().unwrap();
    let built = NameReused {
        _project: project,
        _sessions: sessions,
        studio,
        drag,
        actor,
        newcomer,
    };
    (built, one_pump)
}

/// A name reused within one pump inherits no notice. During the person's drag, the agent moves
/// Rowan and disconnects, and a newcomer connects under the agent's name, all before Studio
/// pumps; one pump then answers it all. The drag's refusal notifies nobody: the mover is gone,
/// and the newcomer joined after the change. The newcomer's own move, during a later drag,
/// brings it exactly one notice.
#[test]
fn a_name_reused_in_the_same_pump_inherits_no_gesture_notice() {
    // When the other processes and threads deliver is not Studio's to decide, and a pump has
    // a time budget, so each build is checked, not assumed. A build that one pump did not
    // answer whole is built again, waiting longer. If none is, the test fails and names why
    // each build missed: a pass always reuses the name within one pump.
    let mut missed = Vec::new();
    let mut settle = Duration::from_millis(1500);
    let NameReused {
        _project: _p,
        _sessions: _s,
        mut studio,
        drag,
        actor,
        newcomer,
    } = loop {
        let (built, one_pump) = reuse_the_movers_name(settle);
        let Err(why) = one_pump else {
            break built;
        };
        missed.push(why);
        assert!(
            missed.len() < NAME_REUSE_BUILDS,
            "no pump answered the move, the disconnect and the initialize together in \
             {NAME_REUSE_BUILDS} builds, so the name was never reused within one pump: \
             {missed:?}"
        );
        settle *= 2;
    };
    let rowan = engine_scene::SceneEntityId(2);
    let notices =
        |c: &mut Client| c.call("session_info", json!({}), true)["gesture_notices"].clone();
    assert_eq!(
        xy(&studio, 2),
        json!([480.0, 480.0]),
        "the move was answered"
    );
    let (newcomer, you) = agent(&mut studio, newcomer, |c| {
        c.call("history_list", json!({}), true)["you"].clone()
    });
    assert_eq!(you, actor, "the newcomer took the mover's name");

    assert!(
        studio
            .move_entity_to(rowan, glam::Vec2::new(128.0, 96.0), Some(drag))
            .is_err()
    );
    assert!(studio.undo.take_gesture_refusal().is_some());
    studio.undo.end_gesture(drag);
    let (newcomer, seen) = agent(&mut studio, newcomer, notices);
    assert_eq!(seen, json!([]), "nothing inherited from the mover's change");

    // The newcomer's own move, during a new drag: exactly its one notice.
    let again = studio.start_gesture();
    studio
        .move_entity_to(rowan, glam::Vec2::new(192.0, 96.0), Some(again))
        .unwrap();
    let (newcomer, _) = agent(&mut studio, newcomer, |c| set_xy(c, 2, [320.0, 320.0]));
    assert!(
        studio
            .move_entity_to(rowan, glam::Vec2::new(224.0, 96.0), Some(again))
            .is_err()
    );
    studio.undo.end_gesture(again);
    let seen = agent(&mut studio, newcomer, notices).1;
    let all = seen.as_array().unwrap();
    assert_eq!(all.len(), 1, "{seen}");
    assert_eq!(all[0]["path"], "/entities/2/components/engine.transform/xy");
}

/// What an agent changes elsewhere does not stop the person's drag, however long: 600 frames,
/// with the agent moving another entity and painting meanwhile. The agent's entries split the
/// drag, and Ctrl+Z takes back only the person's part, leaving the agent's changes.
#[test]
fn a_long_drag_goes_on_while_an_agent_works_elsewhere() {
    let (_p, _s, _root, mut studio, c) = studio_sharing_meadowbrook();
    let rowan = engine_scene::SceneEntityId(2);
    let other = other_entity(&studio);
    let drag = studio.start_gesture();
    let mut c = Some(c);
    let mut frame_xy = Vec::new();
    for frame in 0..600_u16 {
        let x = f32::from(frame % 300) * 2.0;
        studio
            .move_entity_to(rowan, glam::Vec2::new(x, 32.0), Some(drag))
            .unwrap_or_else(|e| panic!("frame {frame}: {e}"));
        frame_xy.push(xy(&studio, 2));
        if frame % 150 == 75 {
            let n = f64::from(frame);
            let (back, _) = agent(&mut studio, c.take().unwrap(), |c| {
                set_xy(c, other, [n, n]);
                let expected = revision(c);
                paint(c, [-20, -20], 3, &expected, true)
            });
            c = Some(back);
        }
    }
    let last = frame_xy.last().unwrap().clone();
    assert_eq!(xy(&studio, 2), last);
    // The person's newest part of the drag began after the agent's last change, at frame 526.
    studio.undo().unwrap();
    assert_eq!(xy(&studio, 2), frame_xy[525]);
    assert_eq!(xy(&studio, other), json!([525.0, 525.0]));
    assert_eq!(tile(&studio, [-20, -20]), 3);
}

/// A brush stroke stops at a cell an agent painted during it: the cells stroked before stay
/// the person's, the agent's cell keeps the agent's tile, and nothing more of the stroke lands.
#[test]
fn a_stroke_stops_at_a_cell_an_agent_painted_during_it() {
    let (_p, _s, _root, mut studio, c) = studio_sharing_meadowbrook();
    studio.active_layer = "Ground".into();
    studio.brush_footprint = 1;
    studio.stamp_enabled = false;
    studio.selected_tile_id = 5;
    let stroke = studio.start_gesture();
    for x in 0..3 {
        studio
            .paint_tile_at(IVec2::new(x, 0), Some(stroke))
            .unwrap();
    }
    let (_c, _) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        paint(c, [3, 0], 9, &expected, true)
    });
    assert!(
        studio
            .paint_tile_at(IVec2::new(3, 0), Some(stroke))
            .is_err()
    );
    assert!(
        studio
            .paint_tile_at(IVec2::new(4, 0), Some(stroke))
            .is_err()
    );
    assert_eq!(
        (0..5).map(|x| tile(&studio, [x, 0])).collect::<Vec<_>>()[..4],
        [5, 5, 5, 9]
    );
    assert_ne!(tile(&studio, [4, 0]), 5);
}

/// An agent's rename re-points the shared map's references to the script under an entry of its
/// own, merged by a group of its own. That neither ends nor takes over the person's drag: the
/// drag's next frame over what the agent moved meanwhile is still refused.
#[test]
fn an_agents_rename_does_not_end_the_persons_drag() {
    let (_p, _s, _root, mut studio, c) = studio_sharing_meadowbrook();
    let rowan = engine_scene::SceneEntityId(2);
    let drag = studio.start_gesture();
    studio
        .move_entity_to(rowan, glam::Vec2::new(96.0, 96.0), Some(drag))
        .unwrap();
    let (_c, _) = agent(&mut studio, c, |c| {
        set_xy(c, 2, [480.0, 480.0]);
        file_edit(
            c,
            json!({"op": "rename", "path": GUIDE, "new_name": "mentor"}),
            true,
        )
    });
    assert_eq!(rowan_asset(&studio), MENTOR);
    assert!(
        studio
            .move_entity_to(rowan, glam::Vec2::new(128.0, 96.0), Some(drag))
            .is_err()
    );
    assert_eq!(xy(&studio, 2), json!([480.0, 480.0]));
}

fn rowan_asset(studio: &StudioState) -> String {
    studio.doc.entities[&engine_scene::SceneEntityId(2)].components["patina.behavior"]["asset"]
        .as_str()
        .unwrap()
        .to_owned()
}

/// Under Studio, `session_info.session` names Studio as the host and the person first, then
/// the agent.
#[test]
fn an_agent_sees_the_person_sharing_the_map() {
    let (_p, _s, _root, mut studio, c) = studio_sharing_meadowbrook();
    let (_c, info) = agent(&mut studio, c, |c| c.call("session_info", json!({}), true));
    let session = &info["session"];
    assert_eq!(session["host"], "studio", "{info}");
    let actors = session["actors"].as_array().unwrap();
    assert_eq!(actors.len(), 2, "{session}");
    assert_eq!(
        actors[0],
        json!({"actor": "studio", "kind": "person", "write": true, "execute": true})
    );
    assert_eq!(actors[1]["actor"], info["actor"]);
    assert_eq!(actors[1]["kind"], "agent");
    assert_eq!(actors[1]["write"], true);
}

#[test]
fn play_pair_follows_the_shared_map_and_crosses_the_studio_agent_undo_boundary() {
    use engine_scene::net::pair::PairOp;
    let (_project, sessions, root, mut studio, reader) = studio_sharing_meadowbrook();
    let map_revision = studio.undo.revision();
    assert!(studio.apply_pair(&[PairOp::Start]));
    let initial = studio.play_pair.status();
    let (_reader, _) = agent(&mut studio, reader, |c| {
        let status = c.call("net_preset", json!({"op":"pair_status"}), true);
        assert_eq!(status["digest"], initial.digest);
        assert_eq!(status["audit"][0]["actor"], engine_scene::actor::STUDIO);
        let denied = c.call(
            "net_preset",
            json!({"op":"pair","expected_revision":"1",
            "commands":[{"op":"stop"}]}),
            false,
        );
        assert_eq!(denied["code"], "permission_denied");
    });
    let mut cmd = command(&root, MAIN, false);
    cmd.arg("--execute")
        .env(SESSION_DIR_ENV, sessions.path().join("s"));
    let client = pump_while(&mut studio, || Client::launch(cmd));
    studio.open_project_file(NORTH);
    assert!(!studio.play_pair.status().running);
    let (client, moved) = agent(&mut studio, client, |c| {
        c.call(
            "net_preset",
            json!({"op":"pair","expected_revision":"1","commands":[
            {"op":"input","client":2,"axis":[0,-127]},{"op":"step","ticks":5}]}),
            true,
        )
    });
    assert!(!studio.play_pair.status().running);
    studio.open_project_file(MAIN);
    assert_eq!(studio.play_pair.status().digest, moved["digest"]);
    assert_ne!(initial.digest, moved["digest"]);
    assert!(studio.apply_pair(&[PairOp::Undo]));
    assert_eq!(studio.play_pair.status().digest, initial.digest);
    let (_, restored) = agent(&mut studio, client, |c| {
        let stop = c.call(
            "net_preset",
            json!({"op":"pair","expected_revision":"3",
            "commands":[{"op":"undo"}]}),
            true,
        );
        assert_eq!(stop["running"], false);
        c.call(
            "net_preset",
            json!({"op":"pair","expected_revision":"4",
            "commands":[{"op":"redo"}]}),
            true,
        )
    });
    assert_eq!(restored["digest"], initial.digest);
    assert_eq!(studio.play_pair.status().digest, initial.digest);
    assert_eq!(studio.undo.revision(), map_revision);
}

/// `session_info.host_gpu` names the GPU Studio's window draws with, once Studio knows it: in
/// the share running then and in every later share. A standalone session reports null.
#[test]
fn agents_read_the_gpu_studio_draws_with() {
    let (_project, sessions, root, mut studio, c) = studio_sharing_meadowbrook();
    let gpu = |c: &mut Client| c.call("session_info", json!({}), true)["host_gpu"].clone();
    let (c, before) = agent(&mut studio, c, gpu);
    assert_eq!(before, Value::Null, "Studio has not chosen a GPU yet");

    let fallback = json!({"backend": "gl", "adapter": "llvmpipe (LLVM 20.1.2, 256 bits)"});
    studio.set_host_gpu("gl", "llvmpipe (LLVM 20.1.2, 256 bits)");
    let (c, now) = agent(&mut studio, c, gpu);
    assert_eq!(now, fallback, "read in the share already running");
    drop(c);

    let dir = sessions.path().join("s");
    studio.stop_sharing();
    let mut alone = command(&root, MAIN, false);
    alone.env(SESSION_DIR_ENV, &dir);
    let mut alone = Client::launch(alone);
    assert_eq!(
        alone.call("session_info", json!({}), true)["hosted_by"],
        Value::Null
    );
    assert_eq!(gpu(&mut alone), Value::Null, "no Studio, no host GPU");
    drop(alone);

    studio.start_sharing(Some(&dir), Arc::new(|| {})).unwrap();
    let mut again = command(&root, MAIN, true);
    again.env(SESSION_DIR_ENV, &dir);
    let c = pump_while(&mut studio, || Client::launch(again));
    let (_c, later) = agent(&mut studio, c, gpu);
    assert_eq!(later, fallback, "carried into a later share");

    let hits = {
        let mut docs = command(&root, MAIN, false);
        docs.env(SESSION_DIR_ENV, sessions.path().join("none"));
        Client::launch(docs).call("docs_search", json!({"query": "host_gpu"}), true)["matches"]
            .clone()
    };
    assert!(
        hits.as_array()
            .unwrap()
            .iter()
            .any(|h| h["output"] == "host_gpu"),
        "{hits}"
    );
}
