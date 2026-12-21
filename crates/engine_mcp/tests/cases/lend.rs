//! A program that holds the map itself hosts the shared session (ADR-0014 Phase 2), as Studio
//! will: it lends its document, history, registries and disk tracker for each pump, and a real
//! `patina-mcp --stdio` agent edits, saves and is refused through it.
use super::{Client, command};
use engine_mcp::{
    Permissions,
    embed::{EmbeddedHost, LentMap, PumpReport},
};
use engine_scene::{
    ComponentRegistry, PaintTileCommand, PrefabRegistry, SceneDocument, UndoStack,
    document::{KnownMapFiles, MAP_CHANGED_ON_DISK, autosave_path_for},
};
use engine_session::SESSION_DIR_ENV;
use glam::IVec2;
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
    thread,
    time::Duration,
};

const MAP: &str = "map.scene.json";

/// What Studio holds for its map.
struct Lender {
    doc: SceneDocument,
    history: UndoStack,
    registry: ComponentRegistry,
    prefabs: PrefabRegistry,
    known: KnownMapFiles,
    materials: engine_scene::drafts::MaterialDrafts,
    sprites: engine_sprite::project::SpriteDrafts,
    scripts: engine_script::drafts::ScriptDrafts,
    prefab_drafts: engine_scene::drafts::PrefabDrafts,
    loop_drafts: engine_sprite::project::sound_loop::LoopDrafts,
    pins: engine_debug::debug_pins::history::PinHistory,
    play_pair: engine_scene::net::pair::PlayPair,
    path: PathBuf,
}

impl Lender {
    fn open(root: &Path) -> Self {
        let path = root.join(MAP);
        let mut known = KnownMapFiles::default();
        let doc = known.load(&path).unwrap();
        let (mut registry, mut prefabs) = (ComponentRegistry::new(), PrefabRegistry::new());
        engine_scene::starter::register_starter_pack(&mut registry, &mut prefabs);
        let mut history = UndoStack::new();
        history.set_actor(engine_scene::actor::STUDIO);
        Self {
            doc,
            history,
            registry,
            prefabs,
            known,
            materials: Default::default(),
            sprites: Default::default(),
            scripts: engine_script::drafts::ScriptDrafts::new(
                engine_script::scene_play::script_registry(),
            ),
            prefab_drafts: Default::default(),
            loop_drafts: Default::default(),
            pins: Default::default(),
            play_pair: Default::default(),
            path,
        }
    }
    fn lent(&mut self) -> LentMap<'_> {
        LentMap {
            doc: &mut self.doc,
            history: &mut self.history,
            registry: &mut self.registry,
            prefabs: &mut self.prefabs,
            known: &mut self.known,
            materials: &mut self.materials,
            sprites: &mut self.sprites,
            scripts: &mut self.scripts,
            prefab_drafts: &mut self.prefab_drafts,
            loop_drafts: &mut self.loop_drafts,
            pins: &mut self.pins,
            play_pair: &mut self.play_pair,
            scene_path: &self.path,
            locked_layers: Default::default(),
        }
    }
    fn paint(&mut self, x: i32, tile: i32) {
        self.history
            .execute(
                &mut self.doc,
                &self.registry,
                &self.prefabs,
                PaintTileCommand::single("Ground", IVec2::new(x, 0), tile, None),
            )
            .unwrap();
    }
    fn tile(&self, x: i32) -> i32 {
        self.doc.layer("Ground").unwrap().get_tile(IVec2::new(x, 0))
    }
}

/// Runs `f` on a thread of its own while this thread pumps, as Studio's UI thread does;
/// returns what `f` returned and the pumps that answered something.
fn pump_while<R: Send>(
    host: &mut EmbeddedHost,
    lender: &mut Lender,
    f: impl FnOnce() -> R + Send,
) -> (R, Vec<PumpReport>) {
    thread::scope(|s| {
        let running = s.spawn(f);
        let mut reports = Vec::new();
        while !running.is_finished() {
            let report = host.pump(lender.lent(), Duration::from_millis(4), 32);
            if report.answered > 0 {
                reports.push(report);
            }
            thread::sleep(Duration::from_millis(1));
        }
        (running.join().unwrap(), reports)
    })
}

/// Runs the agent's `f` while this thread pumps.
fn agent<R: Send>(
    host: &mut EmbeddedHost,
    lender: &mut Lender,
    mut client: Client,
    f: impl FnOnce(&mut Client) -> R + Send,
) -> (Client, R, Vec<PumpReport>) {
    let (r, reports) = pump_while(host, lender, || {
        let r = f(&mut client);
        (client, r)
    });
    (r.0, r.1, reports)
}

fn paint(x: i32, tile: i32, expected: &Value) -> Value {
    json!({"expected_revision": expected, "label": "Paint", "dry_run": false,
        "edits": [{"op": "tile.paint", "layer": "Ground", "cell": [x, 0], "tile": tile}]})
}

fn save(c: &mut Client, ok: bool) -> Value {
    let expected = revision(c);
    c.call("scene_save", json!({"expected_revision": expected}), ok)
}

fn revision(c: &mut Client) -> Value {
    c.call("history_list", json!({}), true)["revision"].clone()
}

#[test]
fn an_agent_edits_saves_and_is_refused_through_a_lent_map() {
    let project = tempfile::tempdir().unwrap();
    let sessions = tempfile::tempdir().unwrap();
    let sessions = sessions.path().join("s");
    let root = project.path().canonicalize().unwrap();
    SceneDocument::new_template("Lent", 16)
        .save_to_path(&root.join(MAP))
        .unwrap();
    let mut lender = Lender::open(&root);
    let writer = engine_scene::project::take_writer_lock(&root).unwrap();
    let wakes = Arc::new(AtomicU32::new(0));
    let counted = Arc::clone(&wakes);
    let mut host = EmbeddedHost::start(
        &root,
        Path::new(MAP),
        writer,
        Permissions {
            write: true,
            execute: false,
        },
        Some(&sessions),
        Arc::new(move || {
            counted.fetch_add(1, Ordering::SeqCst);
        }),
    )
    .map_err(|e| e.error)
    .unwrap();

    // The agent attaches to the program's session, not a copy of its own.
    let mut cmd = command(&root, MAP, true);
    cmd.env(SESSION_DIR_ENV, &sessions);
    // Launching initializes, which the program answers: launched while it pumps.
    let (c, _) = pump_while(&mut host, &mut lender, || Client::launch(cmd));
    assert!(wakes.load(Ordering::SeqCst) > 0, "the program was woken");

    // A plain pump lends one document only. A switch cannot leave that lender
    // answering requests about a different map or saving over the other file.
    let other = "second.scene.json";
    SceneDocument::new_template("Second", 16)
        .save_to_path(&root.join(other))
        .unwrap();
    let other_bytes = std::fs::read(root.join(other)).unwrap();
    let (c, (), _) = agent(&mut host, &mut lender, c, |c| {
        let expected = revision(c);
        let refused = c.call(
            "project_file_edit",
            json!({"op":"open","path":other,
            "expected_revision":expected,"dry_run":false}),
            false,
        );
        assert_eq!(refused["code"], "session_hosted_by_studio", "{refused}");
        assert_eq!(revision(c), expected);
        assert_eq!(c.call("session_info", json!({}), true)["scene"], MAP);
    });

    // This lender has no tab list. Never assume a held sound is tabless.
    std::fs::write(root.join("bell.wav"), super::sound_loop::wav(8)).unwrap();
    let (c, (), _) = agent(&mut host, &mut lender, c, |c| {
        let draft = c.call("sound_loop", json!({"op":"read","path":"bell.wav"}), true);
        for dry_run in [true, false] {
            let err = c.call(
                "sound_loop",
                json!({"op":"reload","path":"bell.wav","expected_revision":draft["revision"],"dry_run":dry_run}),
                false,
            );
            assert_eq!(err["code"], "sound_loop_tabs_unavailable", "{err}");
        }
    });

    // A bare map lender has no camera. Never fall back to a detached headless view.
    let original = lender.doc.clone();
    let saved = std::fs::read(&lender.path).unwrap();
    let (c, (), reports) = agent(&mut host, &mut lender, c, |c| {
        let set = |dry_run: bool| {
            json!({"expected_revision":"0","expected_view_revision":"0","dry_run":dry_run,
                "ops":[{"op":"viewport.set_projection","projection":"isometric_2_to_1"}]})
        };
        for args in [json!({}), set(true), set(false)] {
            let refused = c.call("viewport", args, false);
            assert_eq!(refused["code"], "viewport_unavailable", "{refused}");
        }
    });
    assert_eq!(lender.doc, original);
    assert_eq!(lender.history.revision(), 0);
    assert!(!lender.history.is_dirty());
    assert_eq!(std::fs::read(&lender.path).unwrap(), saved);
    assert!(
        reports
            .iter()
            .all(|r| !r.saved && r.foreign.is_empty() && r.touched.is_empty())
    );

    // 1. The agent's edit lands in the lender's own document and history.
    let before = lender.history.revision();
    let (c, (tools, applied), reports) = agent(&mut host, &mut lender, c, |c| {
        let tools = c.rpc("tools/list", json!({})).to_string().len();
        let expected = revision(c);
        (
            tools,
            c.call("transaction_apply", paint(2, 7, &expected), true),
        )
    });
    assert!(tools < 32768, "tools/list stays within its budget: {tools}");
    assert_eq!(lender.tile(2), 7);
    assert_eq!(std::fs::read(root.join(other)).unwrap(), other_bytes);
    assert_eq!(applied["revision"], lender.history.revision().to_string());
    let entry = lender.history.entries().last().unwrap();
    assert_eq!(entry.actor, Some("stdio:test-studio"));
    let entry = entry.id;
    let foreign: Vec<_> = reports.iter().flat_map(|r| r.foreign.clone()).collect();
    assert_eq!(foreign.len(), 1, "{reports:?}");
    assert_eq!(foreign[0].entry, entry);
    assert_eq!(foreign[0].touched, ["/tile_layers/Ground/cells/2,0"]);
    assert!(reports.iter().all(|r| r.revision_before >= before));

    // 2. Handed back, the history is the program's again: its next edit is its own entry.
    lender.paint(3, 5);
    let mine = lender.history.entries().last().unwrap();
    assert_eq!(mine.actor, Some(engine_scene::actor::STUDIO));
    assert_ne!(mine.id, entry);

    // A dry run changes nothing; the agent's undo of its own entry goes through the lent
    // history and leaves the program's later edit, and the pump names what it touched.
    let (c, (), reports) = agent(&mut host, &mut lender, c, |c| {
        let expected = revision(c);
        let mut dry = paint(8, 9, &expected);
        dry["dry_run"] = json!(true);
        c.call("transaction_apply", dry, true);
        let expected = revision(c);
        c.call(
            "undo",
            json!({"expected_revision": expected, "entry": entry.to_string()}),
            true,
        );
    });
    assert_eq!((lender.tile(8), lender.tile(2), lender.tile(3)), (0, 0, 5));
    let foreign: Vec<_> = reports.iter().flat_map(|r| r.foreign.clone()).collect();
    assert_eq!(foreign.len(), 1, "the dry run is no change: {foreign:?}");
    assert_eq!(
        (foreign[0].kind, foreign[0].entry),
        (engine_scene::ChangeKind::Undo, entry)
    );
    let touched: Vec<_> = reports.iter().flat_map(|r| r.touched.clone()).collect();
    assert_eq!(touched, ["/tile_layers/Ground/cells/2,0"]);

    // 3. The agent's save goes through the lender's tracker, so the lender's next save is not
    // refused, and the agent's save after that is not either.
    let (c, saved, reports) = agent(&mut host, &mut lender, c, |c| save(c, true));
    assert_eq!(saved["dirty"], false);
    assert!(reports.iter().any(|r| r.saved), "the pump says it saved");
    assert!(!lender.history.is_dirty());
    assert_eq!(
        SceneDocument::from_json(&std::fs::read_to_string(&lender.path).unwrap()).unwrap(),
        lender.doc
    );
    lender.paint(4, 6);
    lender.known.save(&lender.doc, &lender.path).unwrap();
    lender.history.mark_saved();
    let (c, (), _) = agent(&mut host, &mut lender, c, |c| {
        let expected = revision(c);
        c.call("transaction_apply", paint(5, 2, &expected), true);
        save(c, true);
    });
    assert_eq!(lender.tile(5), 2);

    // 4. A map another program saved since is refused, and the edits go to its recovery copy.
    let other = SceneDocument::new_template("Someone else's", 16);
    std::fs::write(&lender.path, other.to_json_pretty().unwrap()).unwrap();
    let (c, refused, _) = agent(&mut host, &mut lender, c, |c| {
        let expected = revision(c);
        c.call("transaction_apply", paint(6, 4, &expected), true);
        save(c, false)
    });
    assert_eq!(refused["code"], "external_change", "{refused}");
    assert!(
        refused["message"]
            .as_str()
            .unwrap_or_default()
            .contains("in its recovery copy"),
        "{refused}"
    );
    assert_eq!(
        refused["hint"],
        "Someone else saved the map since; the edits are kept in Studio and in its recovery copy. Ask the person in Studio to save them under another name.",
        "{refused}"
    );
    let copy = autosave_path_for(&lender.path);
    let kept = SceneDocument::from_json(&std::fs::read_to_string(&copy).unwrap()).unwrap();
    assert_eq!(
        kept, lender.doc,
        "the unsaved edits are in the recovery copy"
    );
    assert_eq!(
        SceneDocument::from_json(&std::fs::read_to_string(&lender.path).unwrap()).unwrap(),
        other,
        "the other map is not overwritten"
    );
    std::fs::remove_file(&copy).unwrap();

    // 5. A map over 32 MiB is still refused, and nothing is written.
    let on_disk = std::fs::read(&lender.path).unwrap();
    lender
        .doc
        .extra
        .insert("padding".into(), json!("x".repeat(33 * 1024 * 1024)));
    let (c, too_large, _) = agent(&mut host, &mut lender, c, |c| save(c, false));
    assert_eq!(too_large["code"], "scene_too_large");
    assert_eq!(std::fs::read(&lender.path).unwrap(), on_disk);
    assert!(!copy.exists(), "oversized map writes no recovery copy");
    lender.doc.extra.remove("padding");

    // 6a. A file the person made in the project since hosting started is listed.
    std::fs::create_dir(root.join("behaviors")).unwrap();
    std::fs::write(root.join("behaviors/later.pscript"), "on start {}\n").unwrap();
    let (c, listed, _) = agent(&mut host, &mut lender, c, |c| {
        c.call("project_files", json!({}), true)
    });
    assert!(
        listed["entries"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["path"] == "behaviors/later.pscript"),
        "{listed}"
    );

    // 6. Applying an upgrade, or a file action, would take the map from under the program:
    // refused. Reading the upgrade's plan is not.
    let doc = lender.doc.clone();
    let (c, (plan, upgrade, file), _) = agent(&mut host, &mut lender, c, |c| {
        let plan = c.call("project_upgrade", json!({"operation": "dry_run"}), true);
        let upgrade = c.call(
            "project_upgrade",
            json!({"operation": "apply", "plan_id": plan["plan_id"]}),
            false,
        );
        let file = c.call(
            "project_file_edit",
            json!({"operation": "create_script", "rel_path": "a.pscript", "dry_run": false}),
            false,
        );
        (plan, upgrade, file)
    });
    assert_eq!(plan["plan"]["status"], "ready", "{plan}");
    assert_eq!(upgrade["code"], "session_hosted_by_studio", "{upgrade}");
    assert_eq!(file["code"], "session_hosted_by_studio", "{file}");
    assert_eq!(lender.doc, doc, "nothing changed");

    // 7. The program now holds another map: nothing is lent or answered, so the agent's save
    // cannot write it over the hosted map's file, and the program is told to stop.
    let other_path = root.join("other.scene.json");
    SceneDocument::new_template("Other", 16)
        .save_to_path(&other_path)
        .unwrap();
    let hosted_bytes = std::fs::read(&lender.path).unwrap();
    lender.path = other_path;
    lender.paint(9, 1);
    let gone = thread::scope(|s| {
        let mut c = c;
        let asking = s.spawn(move || {
            c.rpc(
                "tools/call",
                json!({"name": "scene_save", "arguments": {"expected_revision": "0"}}),
            )
        });
        for _ in 0..20 {
            let report = host.pump(lender.lent(), Duration::from_millis(4), 32);
            assert!(report.closed && report.answered == 0, "{report:?}");
            thread::sleep(Duration::from_millis(5));
        }
        // 8. Stopping hands the writer lock back and tells the agent the session has gone.
        let writer = host.stop().expect("the writer lock comes back");
        drop(writer);
        asking.join().unwrap()
    });
    assert_eq!(gone["error"]["data"]["code"], "session_host_gone", "{gone}");
    assert_eq!(
        std::fs::read(root.join(MAP)).unwrap(),
        hosted_bytes,
        "the hosted map's file is untouched"
    );
}

/// While a program hosts the map, an agent's `script_read` and `script_edit` hold and edit the
/// program's own script drafts, lent with the map: the draft is in the program's store, edited
/// there and unsaved, and the file is untouched until a save.
#[test]
fn a_script_is_edited_in_the_host_s_own_drafts_while_it_lends_its_map() {
    let project = tempfile::tempdir().unwrap();
    let sessions = tempfile::tempdir().unwrap();
    let sessions = sessions.path().join("s");
    let root = project.path().canonicalize().unwrap();
    SceneDocument::new_template("Lent", 16)
        .save_to_path(&root.join(MAP))
        .unwrap();
    let script = "behaviors/guide.pscript";
    let text = "object Guide\nend\n";
    std::fs::create_dir_all(root.join("behaviors")).unwrap();
    std::fs::write(root.join(script), text).unwrap();
    let mut lender = Lender::open(&root);
    let writer = engine_scene::project::take_writer_lock(&root).unwrap();
    let mut host = EmbeddedHost::start(
        &root,
        Path::new(MAP),
        writer,
        Permissions {
            write: true,
            execute: false,
        },
        Some(&sessions),
        Arc::new(|| {}),
    )
    .map_err(|e| e.error)
    .unwrap();
    let mut cmd = command(&root, MAP, true);
    cmd.env(SESSION_DIR_ENV, &sessions);
    let (c, _) = pump_while(&mut host, &mut lender, || Client::launch(cmd));
    let edited = "object Guide\n  # the agent's\nend\n";
    let (_c, (read, out), _) = agent(&mut host, &mut lender, c, |c| {
        let read = c.call("script_read", json!({"path": script}), true);
        let out = c.call(
            "script_edit",
            json!({"path": script, "expected_revision": read["draft"]["revision"], "dry_run": false, "op": "text", "text": edited}),
            true,
        );
        (read, out)
    });
    assert_eq!(read["text"], text);
    let doc = &lender.scripts.documents[script];
    assert_eq!(doc.source, edited, "the program's own draft");
    assert!(doc.is_dirty());
    assert_eq!(out["revision"], doc.draft_rev.to_string());
    assert_eq!(std::fs::read_to_string(root.join(script)).unwrap(), text);
}

/// On an external on-disk map change during a Studio-hosted session, `scene_save` routes through
/// `KnownMapFiles::save_with_limit_reporting_recovery` and claims the edits are kept in the
/// recovery copy only when writing `<scene>.autosave.json` actually succeeded.
#[test]
fn lent_map_scene_save_reports_whether_recovery_copy_was_written() {
    use super::studio_hosts::{
        MAIN as STUDIO_MAIN, agent as studio_agent, revision as studio_revision,
        studio_sharing_meadowbrook,
    };

    let (_project, _sessions, root, mut studio, c) = studio_sharing_meadowbrook();
    let scene_path = root.join(STUDIO_MAIN);
    let copy = autosave_path_for(&scene_path);

    let mut external = SceneDocument::load_from_path(&scene_path).unwrap();
    external.name = "Someone else saved".into();
    external.write_snapshot_to(&scene_path).unwrap();
    let external_bytes = std::fs::read(&scene_path).unwrap();

    // 1. Directory obstacle at `<scene>.autosave.json` forces recovery write failure on every OS
    // and privilege level: the refusal hint must NOT claim the edits are in its recovery copy.
    std::fs::create_dir(&copy).unwrap();
    let (c, refused_dir) = studio_agent(&mut studio, c, |c| {
        let expected = studio_revision(c);
        c.call(
            "transaction_apply",
            json!({
                "expected_revision": expected,
                "label": "Rename guide",
                "dry_run": false,
                "edits": [{
                    "op": "component.set",
                    "entity": "2",
                    "component": "sample.npc",
                    "field": "display_name",
                    "value": "Rowan Unsaved"
                }]
            }),
            true,
        );
        let expected = studio_revision(c);
        c.call("scene_save", json!({"expected_revision": expected}), false)
    });
    assert_eq!(refused_dir["code"], "external_change", "{refused_dir}");
    assert_eq!(refused_dir["path"], "scene", "{refused_dir}");
    let dir_msg = refused_dir["message"].as_str().unwrap_or_default();
    assert!(
        dir_msg.contains(MAP_CHANGED_ON_DISK)
            && dir_msg.contains("recovery copy could not be written"),
        "{refused_dir}"
    );
    let dir_hint = refused_dir["hint"].as_str().unwrap_or_default();
    assert_eq!(
        dir_hint,
        "Someone else saved the map since; the edits are kept in Studio, but its recovery copy could not be written. Check the map's folder is writable and has space, and ask the person in Studio to save them under another name.",
        "{refused_dir}"
    );
    assert!(
        !dir_hint.contains("in its recovery copy"),
        "must not claim recovery copy exists when write failed: {refused_dir}"
    );
    assert_eq!(std::fs::read(&scene_path).unwrap(), external_bytes);
    assert!(copy.is_dir(), "directory obstacle untouched");
    assert!(studio.is_project_path_dirty(STUDIO_MAIN));
    std::fs::remove_dir(&copy).unwrap();

    // 2. Parked shared map tab with a pre-existing read-only foreign `.autosave.json`: when the
    // OS refuses overwriting the read-only file, the foreign sidecar stays intact and the hint
    // still tells the truth that this session's recovery copy could not be written.
    studio.open_project_file("scenes/north.scene.json");
    assert!(
        studio.scene_path.ends_with("scenes/north.scene.json"),
        "the shared map is parked: {}",
        studio.scene_path.display()
    );
    let mut foreign = SceneDocument::new_template("Foreign Recovery", 32);
    foreign.name = "Foreign Recovery".into();
    let (_, foreign_sha) = foreign.write_autosave_with_digest(&scene_path).unwrap();
    let foreign_bytes = std::fs::read(&copy).unwrap();

    let mut ro = std::fs::metadata(&copy).unwrap().permissions();
    ro.set_readonly(true);
    std::fs::set_permissions(&copy, ro).unwrap();
    let c = if std::fs::OpenOptions::new().write(true).open(&copy).is_err() {
        let (c, refused_ro) = studio_agent(&mut studio, c, |c| {
            let expected = studio_revision(c);
            c.call("scene_save", json!({"expected_revision": expected}), false)
        });
        assert_eq!(refused_ro["code"], "external_change", "{refused_ro}");
        assert!(
            refused_ro["message"]
                .as_str()
                .unwrap_or_default()
                .contains("recovery copy could not be written"),
            "{refused_ro}"
        );
        assert_eq!(
            refused_ro["hint"],
            "Someone else saved the map since; the edits are kept in Studio, but its recovery copy could not be written. Check the map's folder is writable and has space, and ask the person in Studio to save them under another name.",
            "{refused_ro}"
        );
        assert_eq!(std::fs::read(&copy).unwrap(), foreign_bytes);
        c
    } else {
        c
    };
    let mut rw = std::fs::metadata(&copy).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    rw.set_readonly(false);
    std::fs::set_permissions(&copy, rw).unwrap();

    // 3. Once writable, `scene_save` writes the shared map's unsaved edits to `<scene>.autosave.json`
    // and truthfully reports that the edits are kept in Studio and in its recovery copy.
    let (c, refused_ok) = studio_agent(&mut studio, c, |c| {
        let expected = studio_revision(c);
        c.call("scene_save", json!({"expected_revision": expected}), false)
    });
    assert_eq!(refused_ok["code"], "external_change", "{refused_ok}");
    assert_eq!(refused_ok["path"], "scene", "{refused_ok}");
    let ok_msg = refused_ok["message"].as_str().unwrap_or_default();
    assert!(
        ok_msg.contains(MAP_CHANGED_ON_DISK) && ok_msg.contains("in its recovery copy"),
        "{refused_ok}"
    );
    assert_eq!(
        refused_ok["hint"],
        "Someone else saved the map since; the edits are kept in Studio and in its recovery copy. Ask the person in Studio to save them under another name.",
        "{refused_ok}"
    );
    assert_eq!(std::fs::read(&scene_path).unwrap(), external_bytes);
    assert_ne!(
        engine_scene::document::map_recovery_digest(&scene_path),
        Some(foreign_sha)
    );
    let kept = std::fs::read_to_string(&copy).expect("recovery copy written");
    assert!(kept.contains("Rowan Unsaved"), "{kept}");
    assert!(studio.is_project_path_dirty(STUDIO_MAIN));

    // 4. `save_failed` (unreadable map file at the same canonical path) also tells the truth about
    // whether `<scene>.autosave.json` was written (`recovery.is_none()` vs `recovery.is_some()`).
    std::fs::remove_file(&copy).unwrap();
    std::fs::remove_file(&scene_path).unwrap();
    std::fs::create_dir(&scene_path).unwrap();
    std::fs::create_dir(&copy).unwrap();
    let (c, failed_no_recovery) = studio_agent(&mut studio, c, |c| {
        let expected = studio_revision(c);
        c.call("scene_save", json!({"expected_revision": expected}), false)
    });
    assert_eq!(
        failed_no_recovery["code"], "save_failed",
        "{failed_no_recovery}"
    );
    assert!(
        failed_no_recovery["message"]
            .as_str()
            .unwrap_or_default()
            .contains("recovery copy could not be written"),
        "{failed_no_recovery}"
    );
    assert_eq!(
        failed_no_recovery["hint"],
        "Check the map's folder is writable and has space; the edits are kept in Studio.",
        "{failed_no_recovery}"
    );
    std::fs::remove_dir(&copy).unwrap();

    let (_c, failed_with_recovery) = studio_agent(&mut studio, c, |c| {
        let expected = studio_revision(c);
        c.call("scene_save", json!({"expected_revision": expected}), false)
    });
    assert_eq!(
        failed_with_recovery["code"], "save_failed",
        "{failed_with_recovery}"
    );
    assert!(
        failed_with_recovery["message"]
            .as_str()
            .unwrap_or_default()
            .contains("in its recovery copy"),
        "{failed_with_recovery}"
    );
    assert_eq!(
        failed_with_recovery["hint"],
        "Check the map and its folder can be read and written and have space; the edits are kept in Studio and in its recovery copy.",
        "{failed_with_recovery}"
    );
    let kept_on_fail = std::fs::read_to_string(&copy).expect("recovery copy written");
    assert!(kept_on_fail.contains("Rowan Unsaved"), "{kept_on_fail}");

    std::fs::remove_dir(&scene_path).unwrap();
    std::fs::write(&scene_path, &external_bytes).unwrap();
}
