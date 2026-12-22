//! An agent monitors Studio's stats and interface state live through `viewport {}`
//! (`display.stats`, `display.studio`). The host produces both snapshots. MCP passes them
//! through unchanged, never invents a sample, and a read changes nothing.
use super::{Client, command};
use engine_mcp::{
    Permissions,
    embed::{EmbeddedHost, Lender, LentFiles, LentMap, LentView, ViewEdit},
};
use engine_scene::{
    ComponentRegistry, PrefabRegistry, SceneDocument, UndoStack,
    document::KnownMapFiles,
    file_ops::ProjectFileHost,
    project_files::{MapReferences, PrefabReferences, ProjectExplorerState, ProjectItemKind},
    viewport::{ViewError, Viewport, ViewportOp},
};
use engine_session::SESSION_DIR_ENV;
use glam::Vec2;
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    thread,
    time::Duration,
};

const MAP: &str = "map.scene.json";

/// A project file list with no file operations in flight.
struct Files(ProjectExplorerState);

impl ProjectFileHost for Files {
    fn files(&self) -> &ProjectExplorerState {
        &self.0
    }
    fn files_mut(&mut self) -> &mut ProjectExplorerState {
        &mut self.0
    }
    fn active_map(&self) -> String {
        MAP.to_owned()
    }
    fn script_source(&self, _rel: &str) -> Option<String> {
        None
    }
    fn has_dependents(&self, _rel: &str) -> bool {
        false
    }
    fn held_maps(&self, _script: &str) -> Vec<MapReferences> {
        Vec::new()
    }
    fn held_prefabs(&self, _script: &str) -> Vec<(String, bool)> {
        Vec::new()
    }
    fn relocated_prefabs(
        &mut self,
        _old: &str,
        _new: &str,
        _restrict: Option<&[PrefabReferences]>,
    ) -> Vec<String> {
        Vec::new()
    }
    fn prefab_registry(&mut self) -> Option<&mut engine_scene::PrefabRegistry> {
        None
    }
    fn held_prefab_users(&self, _id: &str) -> Vec<String> {
        Vec::new()
    }
    fn reload_prefabs(&mut self) {}
    fn refused(&mut self, _banner: String) {}
    fn created_script(&mut self, _rel: &str, _source: &str, _wrote_disk: bool) {}
    fn relocated(
        &mut self,
        _old: &str,
        _new: &str,
        _kind: ProjectItemKind,
        _restrict: Option<&[MapReferences]>,
    ) -> Vec<MapReferences> {
        Vec::new()
    }
    fn removed(&mut self, _rel: &str) {}
    fn restored(&mut self, _rel: &str, _script_source: Option<String>) {}
}

/// A display host, as Studio is, with whatever stats and interface snapshots it last produced.
struct Display {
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
    files: Files,
    view: Viewport,
    stats: Option<Value>,
    studio: Option<Value>,
}

impl Display {
    fn open(root: &Path) -> Self {
        let path = root.join(MAP);
        let mut known = KnownMapFiles::default();
        let doc = known.load(&path).unwrap();
        let (mut registry, mut prefabs) = (ComponentRegistry::new(), PrefabRegistry::new());
        engine_scene::starter::register_starter_pack(&mut registry, &mut prefabs);
        let mut history = UndoStack::new();
        history.set_actor(engine_scene::actor::STUDIO);
        let mut files = ProjectExplorerState::new_with_sample();
        files.entries.clear();
        files.project_root = Some(root.to_owned());
        Self {
            view: Viewport::new(doc.game_projection().unwrap()),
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
            files: Files(files),
            stats: None,
            studio: None,
        }
    }
}

impl LentFiles for Display {
    fn viewport(&mut self, edit: Option<ViewEdit<'_>>) -> Result<LentView<'_>, ViewError> {
        let projection = self.doc.game_projection().unwrap();
        self.view.follow_game_projection(projection);
        let status = match edit {
            Some(edit) => {
                self.view
                    .execute(edit.request(Vec2::ZERO), &self.registry, &self.prefabs)?
            }
            None => self.view.status(Vec2::ZERO)?,
        };
        Ok(LentView {
            document: &self.doc,
            game_projection: projection,
            history: &self.view,
            logical_center: Vec2::ZERO,
            display_center: status.center_world,
            status,
            shake: Vec2::ZERO,
            zoom: 1.0,
            scale: 2.0,
            playing: false,
            layers: None,
            tab_return: None,
        })
    }
    fn studio_stats(&self) -> Option<Value> {
        self.stats.clone()
    }
    fn studio_interface(&self) -> Option<Value> {
        self.studio.clone()
    }
    fn files(&mut self) -> &mut dyn ProjectFileHost {
        &mut self.files
    }
    fn history(&self) -> &UndoStack {
        &self.history
    }
    fn shared_map(&self) -> Option<String> {
        Some(MAP.to_owned())
    }
    fn set_actor(&mut self, actor: &str) {
        self.history.set_actor(actor);
    }
}

impl Lender for Display {
    fn lend(&mut self) -> LentMap<'_> {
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
}

/// Runs the agent's `f` on its own thread while this thread pumps the display.
fn agent<R: Send>(
    host: &mut EmbeddedHost,
    display: &mut Display,
    mut client: Client,
    f: impl FnOnce(&mut Client) -> R + Send,
) -> (Client, R) {
    thread::scope(|s| {
        let running = s.spawn(move || {
            let r = f(&mut client);
            (client, r)
        });
        while !running.is_finished() {
            host.pump_with(display, Duration::from_millis(4), 32);
            thread::sleep(Duration::from_millis(1));
        }
        running.join().unwrap()
    })
}

fn hosted(root: &Path, sessions: &Path) -> (Display, EmbeddedHost, Client) {
    SceneDocument::new_template("Stats", 16)
        .save_to_path(&root.join(MAP))
        .unwrap();
    let mut display = Display::open(root);
    let writer = engine_scene::project::take_writer_lock(root).unwrap();
    let mut host = EmbeddedHost::start(
        root,
        Path::new(MAP),
        writer,
        Permissions {
            write: true,
            execute: false,
        },
        Some(sessions),
        Arc::new(|| {}),
    )
    .map_err(|e| e.error)
    .unwrap();
    let mut cmd = command(root, MAP, true);
    cmd.env(SESSION_DIR_ENV, sessions);
    let client = thread::scope(|s| {
        let launching = s.spawn(|| Client::launch(cmd));
        while !launching.is_finished() {
            host.pump_with(&mut display, Duration::from_millis(4), 32);
            thread::sleep(Duration::from_millis(1));
        }
        launching.join().unwrap()
    });
    (display, host, client)
}

/// A v1 stats sample as Studio's producer would freeze it at a present.
fn stats_sample(frame_id: &str, root: &Path) -> Value {
    json!({
        "version":1, "frame_id":frame_id, "captured_unix_ms":"1797614874122", "scene":MAP,
        "playing":false,
        "adapter":{"name":"llvmpipe","driver":null,"driver_info":null,"backend":"Vulkan"},
        "resolution":{"window_px":[1280,720],"viewport_px":[960,540]},
        "frame":{"samples":120,"fps":59.94,"last_ms":16.7,"p95_ms":17.2},
        "cpu":{"frame_ms":4.1,"ui_ms":1.2,"acquire_ms":0.3,"encode_submit_ms":0.8},
        "gpu":{"frame_id":null,"viewport_ms":null,"ui_ms":null},
        "memory":{"resident_bytes":"18446744073709551615"},
        "render":{"viewport_draw_calls":12,"viewport_instances":340},
        "world":{"entities":4,"layers":2,"scenes":1},
        "network":{"source":"none","sample_unix_ms":null,"inputs_sent":null,
            "inputs_received":null,"bytes_per_input_packet":null,"median_rtt_ms":null},
        // The producer decides what log text holds; MCP must not rewrite or strip it.
        "log_text":format!("frame {frame_id} presented; project at {}", root.display()),
    })
}

fn studio_sample(frame_id: &str) -> Value {
    json!({
        "version":1, "frame_id":frame_id,
        "project":{"name":"Stats","scene":MAP,"path":MAP,"dirty":false},
        "selection":{"primary":"3","secondary":[],"tool":"select","layer":"Ground","tile_id":1,
            "prefab":null,"cursor_tile":[2,-1]},
        "workspace":{"layout":"simple","theme":"dark","compact":false,"focus":false,
            "surface":"map","split":false,"tabs":[MAP],"active_tab":MAP,
            "panels":["scenes","inspector","diagnostics"],"modal":null},
        "viewport":{"bounds_px":[240,48,960,540],"projection":"orthogonal",
            "center_world":[0.0,0.0],"scale":2.0,"zoom":1.0,"diagnostics_mode":"summary"},
        "play":{"playing":false,"tick":null},
        "window":{"title":"Patina Studio","size_px":[1280,720],"maximized":false,
            "minimized":null,"focused":true},
        "mcp":{"running":true,"transport":"stdio","shared_map":MAP,"agents":["test-studio"],
            "calls_served":"7","uptime_ms":"5000"},
    })
}

/// Everything in a viewport read except the display's host snapshots.
fn without_snapshots(mut v: Value) -> Value {
    if let Some(display) = v["display"].as_object_mut() {
        display.remove("stats");
        display.remove("studio");
    }
    v
}

#[test]
fn an_agent_monitors_the_host_s_latest_stats_and_interface_unchanged_and_reads_change_nothing() {
    let project = tempfile::tempdir().unwrap();
    let sessions = tempfile::tempdir().unwrap();
    let root = project.path().canonicalize().unwrap();
    let (mut display, mut host, c) = hosted(&root, &sessions.path().join("s"));
    let disk = std::fs::read(root.join(MAP)).unwrap();

    // Before a present the host has no sample: both are null, never a made-up zero.
    let (c, before) = agent(&mut host, &mut display, c, |c| {
        let v = c.call("viewport", json!({}), true);
        assert!(v["display"].is_object(), "{v}");
        assert_eq!(v["display"]["stats"], Value::Null);
        assert_eq!(v["display"]["studio"], Value::Null);
        v
    });

    let stats = stats_sample("41", &root);
    let studio = studio_sample("41");
    display.stats = Some(stats.clone());
    display.studio = Some(studio.clone());
    let history_revision = display.history.revision();
    let (c, first) = agent(&mut host, &mut display, c, |c| {
        let v = c.call("viewport", json!({}), true);
        // Passed through exactly: u64 text stays text, nulls stay null, nothing is added.
        assert_eq!(v["display"]["stats"], stats);
        assert_eq!(v["display"]["studio"], studio);
        assert_eq!(
            v["display"]["stats"]["memory"]["resident_bytes"],
            "18446744073709551615"
        );
        assert_eq!(
            v["display"]["stats"]["frame_id"],
            v["display"]["studio"]["frame_id"]
        );
        // A repeated read without a new present repeats the same frame_id.
        assert_eq!(c.call("viewport", json!({}), true), v);
        // The rest of the read is what it was before Studio had a sample.
        assert_eq!(
            without_snapshots(v.clone()),
            without_snapshots(before.clone())
        );
        // A preview reports the same display telemetry and changes nothing.
        let preview = c.call(
            "viewport",
            json!({"expected_revision":v["revision"],"expected_view_revision":v["view_revision"],
            "dry_run":true,"ops":[ViewportOp::SetProjection {
                projection: engine_core::GridProjection::Isometric2to1,
            }]}),
            true,
        );
        assert_eq!(preview["display"]["stats"], stats);
        assert_eq!(preview["display"]["studio"], studio);
        assert_eq!(preview["view_revision"], v["view_revision"]);
        assert_eq!(c.call("viewport", json!({}), true), v);
        v
    });
    assert_eq!(first["revision"], before["revision"]);
    assert_eq!(first["audit"], json!([]));
    assert_eq!(display.history.revision(), history_revision);
    assert_eq!(display.history.undo_len(), 0);
    assert_eq!(display.view.revision(), 0);
    // The log text the producer chose is returned as it is, including its own path.
    assert!(
        first["display"]["stats"]["log_text"]
            .as_str()
            .unwrap()
            .contains(&root.display().to_string())
    );
    // MCP adds no absolute path of its own anywhere else in the read.
    let mut elsewhere = first.clone();
    elsewhere["display"]["stats"]["log_text"] = json!("");
    assert!(
        !elsewhere.to_string().contains(&root.display().to_string()),
        "{elsewhere}"
    );

    // A new present: the next read reports the newer sample.
    display.stats = Some(stats_sample("42", &root));
    display.studio = Some(studio_sample("42"));
    let (c, ()) = agent(&mut host, &mut display, c, |c| {
        let v = c.call("viewport", json!({}), true);
        assert_eq!(v["display"]["stats"]["frame_id"], "42");
        assert_eq!(v["display"]["studio"]["frame_id"], "42");
        assert_eq!(v["revision"], first["revision"]);
    });

    // The host stops reporting (a parked map or no telemetry): null again, not the old sample.
    display.stats = None;
    display.studio = None;
    let (_c, ()) = agent(&mut host, &mut display, c, |c| {
        let v = c.call("viewport", json!({}), true);
        assert_eq!(v["display"]["stats"], Value::Null);
        assert_eq!(v["display"]["studio"], Value::Null);
    });
    assert_eq!(std::fs::read(root.join(MAP)).unwrap(), disk);
    assert!(host.stop().is_some(), "the writer lock comes back");
}

#[test]
fn a_standalone_session_has_no_display_and_so_no_studio_stats() {
    let root = tempfile::tempdir().unwrap();
    SceneDocument::new_template("Alone", 16)
        .save_to_path(&root.path().join(MAP))
        .unwrap();
    let mut c = Client::new(root.path(), true);
    let v = c.call("viewport", json!({}), true);
    assert_eq!(v["display"], Value::Null, "{v}");
    let info = c.call("session_info", json!({}), true);
    assert_eq!(info.get("host_activity"), Some(&Value::Null), "{info}");
    assert!(!v.to_string().contains("\"stats\""), "{v}");
}

#[test]
fn an_agent_finds_how_to_monitor_studio_stats() {
    let root = tempfile::tempdir().unwrap();
    SceneDocument::new_template("Docs", 16)
        .save_to_path(&root.path().join(MAP))
        .unwrap();
    let mut c = Client::new(root.path(), false);
    let status = c.call("docs_search", json!({"query":"host_activity"}), true);
    assert!(
        status["matches"].as_array().unwrap().iter().any(|m| {
            m["tool"] == "session_info"
                && m["details"]
                    .as_str()
                    .is_some_and(|s| s.contains("calls_served") && s.contains("uptime_ms"))
        }),
        "{status}"
    );
    for query in [
        "studio stats",
        "display.stats",
        "display.studio",
        "frame_id",
    ] {
        let found = c.call("docs_search", json!({ "query": query }), true);
        let hit = found["matches"]
            .as_array()
            .unwrap()
            .iter()
            // The tool's details, not one of its output fields (`display.studio.first_steps`).
            .find(|m| m["tool"] == "viewport" && m.get("output").is_none())
            .unwrap_or_else(|| panic!("docs_search({query}) finds viewport: {found}"));
        let details = hit["details"].as_str().unwrap();
        assert!(details.contains("display.stats"), "{details}");
        assert!(details.contains("display.studio"), "{details}");
    }
}
