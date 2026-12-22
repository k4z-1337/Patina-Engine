//! A real Studio host and two stdio bridges on private local transports. The
//! layout is drawn by Studio. Timing/device values below are wire fixtures,
//! not measurements of the machine which happens to be running this test.
use crate::{state::StudioState, ui::StudioUiInteraction};
use engine_debug::studio_stats::{Adapter, Cpu, Frames, Gpu, Memory, Resolution, Snapshot};
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, BufRead, BufReader, Write},
    path::Path,
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

const MAIN: &str = "scenes/meadowbrook.scene.json";
const OTHER: &str = "scenes/observatory.scene.json";
const FIRST: u64 = (1 << 32) + 21;

fn pump<T>(studio: &mut StudioState, mut ready: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(output) = ready() {
            return output;
        }
        assert!(
            Instant::now() < deadline,
            "shared session stopped answering"
        );
        assert!(!studio.pump_shared_session().unwrap().closed);
        thread::sleep(Duration::from_millis(1));
    }
}

struct Client {
    input: io::PipeWriter,
    replies: mpsc::Receiver<Value>,
    bridge: thread::JoinHandle<()>,
    reader: thread::JoinHandle<()>,
    id: u32,
}

#[path = "controls_tests.rs"]
mod controls_tests;
#[path = "first_steps_tests.rs"]
mod first_steps_tests;
#[path = "layers_tests.rs"]
mod layers_tests;
#[path = "pins_tests.rs"]
mod pins_tests;
#[path = "play_3d_tests.rs"]
mod play_3d_tests;
impl Client {
    fn connect(studio: &mut StudioState, sessions: &Path, name: &str, write: bool) -> Self {
        Self::with_grants(studio, sessions, name, write, false)
    }

    fn with_grants(
        studio: &mut StudioState,
        sessions: &Path,
        name: &str,
        write: bool,
        execute: bool,
    ) -> Self {
        let root = studio
            .files
            .project_root
            .as_ref()
            .unwrap()
            .canonicalize()
            .unwrap();
        let sessions = sessions.to_owned();
        let (stdin, input) = io::pipe().unwrap();
        let (output, stdout) = io::pipe().unwrap();
        let bridge = thread::spawn(move || {
            let grant = engine_session::Request {
                write,
                execute,
                scene: None,
            };
            let (stream, _) = engine_session::attach_in(&sessions, &root, &grant)
                .unwrap()
                .unwrap();
            engine_mcp::bridge(stream, BufReader::new(stdin), stdout).unwrap();
        });
        let (send, replies) = mpsc::channel();
        let reader = thread::spawn(move || {
            for line in BufReader::new(output).lines() {
                if send
                    .send(serde_json::from_str(&line.unwrap()).unwrap())
                    .is_err()
                {
                    return;
                }
            }
        });
        let mut client = Self {
            input,
            replies,
            bridge,
            reader,
            id: 0,
        };
        let init = client.rpc(
            studio,
            "initialize",
            json!({
                "protocolVersion":"2025-11-25","capabilities":{},
                "clientInfo":{"name":name,"version":"1"}
            }),
        );
        assert_eq!(init["protocolVersion"], "2025-11-25");
        client.send(json!({"jsonrpc":"2.0","method":"notifications/initialized"}));
        client
    }

    fn send(&mut self, request: Value) {
        writeln!(self.input, "{request}").unwrap();
        self.input.flush().unwrap();
    }

    fn rpc(&mut self, studio: &mut StudioState, method: &str, params: Value) -> Value {
        self.id += 1;
        self.send(json!({"jsonrpc":"2.0","id":self.id,"method":method,"params":params}));
        let reply = pump(studio, || match self.replies.try_recv() {
            Ok(value) => Some(value),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => panic!("stdio bridge closed"),
        });
        assert_eq!(reply["id"], self.id, "{reply}");
        assert!(reply["result"].is_object(), "{reply}");
        reply["result"].clone()
    }

    fn viewport(&mut self, studio: &mut StudioState, args: Value, ok: bool) -> Value {
        let result = self.rpc(
            studio,
            "tools/call",
            json!({"name":"viewport","arguments":args}),
        );
        assert_eq!(result["isError"], !ok, "{result}");
        let data = &result["structuredContent"];
        let text: Value =
            serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(text, *data);
        data.clone()
    }

    fn check_activity(&mut self, studio: &mut StudioState, shared: &str) {
        let before = studio.sharing_activity().unwrap();
        let result = self.rpc(
            studio,
            "tools/call",
            json!({"name":"session_info","arguments":{}}),
        );
        assert_eq!(result["isError"], false, "{result}");
        let data = &result["structuredContent"];
        assert_eq!(data["scene"], shared);
        let host = &data["host_activity"];
        assert_eq!(host["agents"], json!(["stdio:viewer", "stdio:artist"]));
        assert_eq!(host["calls_served"], before.calls_served.to_string());
        let ms = host["uptime_ms"].as_str().unwrap().parse::<u64>().unwrap();
        let after = studio.sharing_activity().unwrap();
        assert!((before.uptime_ms..=after.uptime_ms).contains(&ms));
        assert_eq!(after.calls_served, before.calls_served + 1);
        assert_eq!(host.as_object().unwrap().len(), 3);
    }

    fn read(&mut self, studio: &mut StudioState) -> Value {
        self.viewport(studio, json!({}), true)
    }

    fn close(self, studio: &mut StudioState) {
        drop(self.input);
        pump(studio, || {
            (self.bridge.is_finished() && self.reader.is_finished()).then_some(())
        });
        self.bridge.join().unwrap();
        self.reader.join().unwrap();
    }
}

fn hosted(present_before_sharing: bool, check: impl FnOnce(&mut StudioState, &Path)) {
    let project = tempfile::tempdir().unwrap();
    let private = tempfile::tempdir().unwrap();
    let sessions = private.path().join("s");
    let root = project.path();
    let mut seed = StudioState::new_with_sample();
    seed.bootstrap_and_open_sample_project(root).unwrap();
    drop(seed);
    // Identical names and contents ensure a display is keyed by the lent origin.
    fs::copy(root.join(MAIN), root.join(OTHER)).unwrap();
    let original = fs::read(root.join(MAIN)).unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    if present_before_sharing {
        publish(&mut studio, FIRST - 1);
    }
    studio
        .start_sharing(Some(&sessions), Arc::new(|| {}))
        .unwrap();
    check(&mut studio, &sessions);
    studio.stop_sharing();
    for scene in [MAIN, OTHER] {
        assert_eq!(fs::read(root.join(scene)).unwrap(), original);
    }
}

fn connect(studio: &mut StudioState, sessions: &Path) -> (Client, Client) {
    (
        Client::connect(studio, sessions, "viewer", false),
        Client::connect(studio, sessions, "artist", true),
    )
}

fn publish(studio: &mut StudioState, frame_id: u64) -> StudioUiInteraction {
    let mut ui = StudioUiInteraction::new();
    ui.window.focused = true;
    let ctx = egui::Context::default();
    crate::theme::install_studio_fonts(&ctx);
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280., 800.),
        )),
        ..Default::default()
    };
    let mut output = ctx.run_ui(input, |root| {
        crate::ui::draw_studio_ui(
            root,
            studio,
            &mut ui,
            egui::TextureId::default(),
            egui::TextureId::default(),
            0.,
        );
    });
    output.textures_delta.clear();
    publish_layout(studio, frame_id, &ui);
    ui
}

fn publish_layout(studio: &mut StudioState, frame_id: u64, ui: &StudioUiInteraction) {
    let sample = Snapshot {
        version: 1,
        frame_id,
        captured_unix_ms: 1_800_000_000_000 + frame_id,
        scene: studio.doc.name.clone(),
        playing: studio.pie.is_some(),
        adapter: Adapter {
            name: "Fixture adapter".into(),
            driver: None,
            driver_info: None,
            backend: "Fixture".into(),
        },
        resolution: Resolution {
            window_px: [1280, 800],
            viewport_px: ui.viewport_bounds(studio).map(|(_, _, w, h)| [w, h]),
        },
        frame: Frames {
            samples: 20,
            fps: Some(125.),
            last_ms: Some(8.),
            p95_ms: Some(12.5),
            median_ms: Some(6.0625),
            p99_ms: Some(12.125),
            worst_ms: Some(12.125),
            long_intervals: 2,
            longest_long_run: 1,
            dt_error_p95_ms: Some(0.25),
        },
        cpu: Cpu {
            update_dt_ms: Some(6.0625),
            ..Default::default()
        },
        gpu: Gpu {
            frame_id: Some(frame_id - 2),
            viewport_ms: Some(0.75),
            ui_ms: None,
        },
        memory: Memory {
            resident_bytes: Some((1 << 33) + 1),
        },
        render: Default::default(),
        world: Default::default(),
        network: Default::default(),
    };
    studio.publish_display(sample, ui);
}

fn absent(view: &Value, scene: &str) {
    assert_eq!(view["scene"], scene);
    assert!(view["display"]["center_world"].is_array());
    for key in ["stats", "studio"] {
        assert_eq!(view["display"].get(key), Some(&Value::Null), "{view}");
    }
}

fn routed_or_absent(view: &Value, scene: &str, id: u64) {
    assert_eq!(view["scene"], scene);
    let display = &view["display"];
    let stats = display.get("stats").unwrap();
    if !stats.is_null() {
        assert_eq!(stats["frame_id"], id.to_string());
    }
    let state = display.get("studio").unwrap();
    if !state.is_null() {
        assert_eq!(state["frame_id"], id.to_string());
        assert_eq!(state["project"]["path"], scene);
        assert_eq!(state["mcp"]["running"], true);
        assert_eq!(state["mcp"]["shared_map"], scene);
    }
}

fn published(studio: &mut StudioState, client: &mut Client, id: u64, scene: &str) -> Value {
    let ui = publish(studio, id);
    let activity = studio.sharing_activity().unwrap();
    let view = client.read(studio);
    assert_eq!(view["scene"], scene);
    assert_eq!(view["origin"], studio.undo.origin().to_string());
    let stats = &view["display"]["stats"];
    let source = studio.current_stats().unwrap();
    assert_eq!(*stats, source.wire().unwrap());
    assert_eq!(stats["frame_id"], id.to_string());
    assert_eq!(stats["log_text"], source.log_text());
    assert_eq!(stats["gpu"]["frame_id"], (id - 2).to_string());
    assert_eq!(stats["memory"]["resident_bytes"], "8589934593");
    assert_eq!(stats["gpu"]["ui_ms"], Value::Null);
    // Pacing reads arrive through the same generic read, with nothing hand-wired.
    assert_eq!(stats["frame"]["median_ms"], 6.0625);
    assert_eq!(stats["frame"]["worst_ms"], 12.125);
    assert_eq!(stats["frame"]["long_intervals"], 2);
    assert_eq!(stats["frame"]["longest_long_run"], 1);
    assert_eq!(stats["frame"]["dt_error_p95_ms"], 0.25);
    assert_eq!(stats["cpu"]["update_dt_ms"], 6.0625);
    assert!(
        source
            .log_text()
            .contains("Long intervals = 2\nLongest long run = 1\n")
    );
    let state = &view["display"]["studio"];
    assert_eq!(state["version"], 1);
    assert_eq!(state["frame_id"], stats["frame_id"]);
    assert_eq!(state["project"]["path"], scene);
    assert_eq!(state["project"]["scene"], stats["scene"]);
    assert_eq!(state["project"]["dirty"], false);
    assert_eq!(state["workspace"]["active_tab"], scene);
    assert_eq!(state["workspace"]["surface"], "map");
    assert_eq!(state["workspace"]["panels"], json!(ui.visible_panels));
    assert_eq!(state["selection"]["layer"], studio.active_layer);
    assert_eq!(
        state["selection"]["cursor_tile"],
        json!(studio.cursor_tile.to_array())
    );
    assert_eq!(
        state["viewport"]["bounds_px"],
        json!(ui.viewport_bounds(studio).unwrap())
    );
    assert_eq!(state["viewport"]["projection"], view["projection"]);
    assert_eq!(
        state["viewport"]["diagnostics_mode"],
        view["diagnostics_mode"]
    );
    assert_eq!(state["window"]["size_px"], stats["resolution"]["window_px"]);
    assert_eq!(state["window"]["focused"], true);
    assert_eq!(state["play"]["playing"], stats["playing"]);
    assert_eq!(
        state["play"]["tick"],
        json!(studio.pie.as_ref().map(|p| p.world_tick.to_string()))
    );
    let mcp = &state["mcp"];
    assert_eq!(mcp["running"], true);
    assert_eq!(mcp["transport"], "stdio");
    assert_eq!(mcp["shared_map"], scene);
    assert_eq!(mcp["agents"], json!(["stdio:viewer", "stdio:artist"]));
    assert_eq!(mcp["calls_served"], activity.calls_served.to_string());
    assert!(mcp["uptime_ms"].as_str().unwrap().parse::<u64>().is_ok());
    let private = json!(studio.files.project_root).to_string();
    assert!(
        !view["display"]
            .to_string()
            .contains(private.trim_matches('"'))
    );
    view
}

fn request(view: &Value, op: Value, dry_run: bool) -> Value {
    json!({"expected_revision":view["revision"], "expected_view_revision":view["view_revision"],
           "dry_run":dry_run, "ops":[op]})
}

#[test]
fn hosted_diagnostics_share_snapshot_permissions_lease_and_undo() {
    hosted(false, |studio, sessions| {
        let (mut viewer, mut writer) = connect(studio, sessions);
        let reader = &mut viewer;
        let revision = studio.undo.revision();
        let first = reader.read(studio);
        absent(&first, MAIN);
        reader.check_activity(studio, MAIN);
        let now = published(studio, reader, FIRST, MAIN);
        assert_eq!(now["diagnostics_mode"], "off");
        assert_eq!(
            reader.read(studio)["display"]["stats"],
            now["display"]["stats"]
        );
        let panel = json!({"op":"viewport.set_diagnostics","mode":"panel"});
        let preview = reader.viewport(studio, request(&now, panel.clone(), true), true);
        assert_eq!(preview["diagnostics_mode"], "panel");
        // A new RPC advances the host counters, even when it only previews.
        let mut before = now["display"].clone();
        let mut after = preview["display"].clone();
        for field in ["uptime_ms", "calls_served"] {
            let a = before["studio"]["mcp"][field]
                .take()
                .as_str()
                .unwrap()
                .parse::<u64>()
                .unwrap();
            let b = after["studio"]["mcp"][field]
                .take()
                .as_str()
                .unwrap()
                .parse::<u64>()
                .unwrap();
            assert!(b >= a);
            if field == "calls_served" {
                assert_eq!(b, a + 2);
            }
        }
        assert_eq!(before, after);
        for key in ["view_revision", "revision", "audit"] {
            assert_eq!(preview[key], now[key]);
        }
        let commit = request(&now, panel, false);
        assert_eq!(
            reader.viewport(studio, commit.clone(), false)["code"],
            "permission_denied"
        );
        let held = studio.lease_command("acquire", None, false).unwrap();
        assert_eq!(
            writer.viewport(studio, commit.clone(), false)["code"],
            "lease_held"
        );
        studio
            .lease_command("release", held["lease"]["lease_id"].as_str(), false)
            .unwrap();
        assert_eq!(reader.read(studio)["diagnostics_mode"], "off");
        let changed = writer.viewport(studio, commit, true);
        assert_eq!(changed["view_revision"], "1");
        assert_eq!(changed["audit"][0]["actor"], "stdio:artist");
        let active = reader.read(studio);
        assert_eq!(
            active["display"]["studio"]["viewport"]["diagnostics_mode"],
            "panel"
        );
        assert_eq!(active["display"]["stats"], now["display"]["stats"]);

        // A read does not present a frame. Export precisely the observation
        // that the active panel and the attached reader can both see.
        let logs = tempfile::tempdir().unwrap();
        let source = studio.current_stats().unwrap();
        let observed = &active["display"]["stats"];
        assert_eq!(observed["frame_id"], source.frame_id.to_string());
        assert_eq!(
            observed["captured_unix_ms"],
            source.captured_unix_ms.to_string()
        );
        let expected = observed["log_text"].as_str().unwrap().as_bytes();
        let receipt = crate::ui::diagnostics::export_test_log(
            source,
            studio.files.project_root.as_deref().unwrap(),
            &logs,
        );
        assert_eq!(receipt.bytes, u64::try_from(expected.len()).unwrap());
        let file = logs.path().join(receipt.file_name);
        assert_eq!(fs::read(&file).unwrap(), expected);

        let next = published(studio, reader, FIRST + 1, MAIN);
        assert_ne!(next["display"]["stats"]["log_text"], observed["log_text"]);
        assert_eq!(fs::read(file).unwrap(), expected);
        let undo = request(&next, json!({"op":"viewport.undo"}), false);
        let undone = writer.viewport(studio, undo, true);
        assert_eq!(undone["diagnostics_mode"], "off");
        assert_eq!(undone["can_redo"], true);
        assert_eq!(
            reader.read(studio)["display"]["studio"]["viewport"]["diagnostics_mode"],
            "off"
        );
        assert_eq!(studio.undo.revision(), revision);
        assert!(!studio.undo.is_dirty());
        viewer.close(studio);
        writer.close(studio);
    });
}

#[test]
fn only_the_active_shared_origin_lends_completed_layout_and_statistics() {
    hosted(true, |studio, sessions| {
        let (mut viewer, writer) = connect(studio, sessions);
        let reader = &mut viewer;
        // The last presentation predates the host and both attached clients.
        routed_or_absent(&reader.read(studio), MAIN, FIRST - 1);
        let edit = published(studio, reader, FIRST, MAIN);
        studio.start_play().unwrap();
        // Commands are live, but the previous Edit frame is still the last
        // completed observation. It must not be exported as a Play frame.
        assert!(studio.current_stats().is_none());
        let between = reader.read(studio);
        assert_eq!(between["display"]["studio"]["play"]["playing"], true);
        assert_eq!(between["display"]["stats"], edit["display"]["stats"]);
        studio.step_play(0.05, glam::Vec2::X);
        let play = published(studio, reader, FIRST + 1, MAIN);
        assert_eq!(play["display"]["stats"]["playing"], true);
        let tick = studio.pie.as_ref().unwrap().world_tick;
        assert_eq!(
            reader.read(studio)["display"]["stats"],
            play["display"]["stats"]
        );
        assert_eq!(studio.pie.as_ref().unwrap().world_tick, tick);
        studio.stop_play();

        studio.open_project_file(OTHER);
        let other_origin = studio.undo.origin().to_string();
        assert_ne!(edit["origin"], other_origin);
        absent(&reader.read(studio), MAIN);
        publish(studio, FIRST + 2);
        absent(&reader.read(studio), MAIN);
        reader.check_activity(studio, MAIN);
        let refused = studio
            .share_map_instead(OTHER, edit["revision"].as_str().unwrap(), false)
            .unwrap_err();
        assert_eq!(refused["code"], "document_busy");
        viewer.close(studio);
        writer.close(studio);
        studio
            .share_map_instead(OTHER, edit["revision"].as_str().unwrap(), false)
            .unwrap();
        let (mut viewer, writer) = connect(studio, sessions);
        let reader = &mut viewer;
        // The last presentation was of OTHER, but MAIN was shared at the time.
        routed_or_absent(&reader.read(studio), OTHER, FIRST + 2);
        let other = published(studio, reader, FIRST + 3, OTHER);
        assert_eq!(other["origin"], other_origin);
        studio.open_project_file(MAIN);
        absent(&reader.read(studio), OTHER);
        viewer.close(studio);
        writer.close(studio);
        studio
            .share_map_instead(MAIN, other["revision"].as_str().unwrap(), false)
            .unwrap();
        let (mut viewer, writer) = connect(studio, sessions);
        let reader = &mut viewer;
        // The last layout still belongs to the second tab, despite the identical scene name.
        absent(&reader.read(studio), MAIN);
        let back = published(studio, reader, FIRST + 4, MAIN);
        assert_eq!(back["origin"], edit["origin"]);
        viewer.close(studio);
        writer.close(studio);
    });
}

#[test]
fn tab_and_play_changes_keep_the_last_drawn_surface_on_the_shared_map() {
    const GUIDE: &str = "behaviors/guide.pscript";
    hosted(false, |studio, sessions| {
        let mut viewer = Client::connect(studio, sessions, "viewer", false);

        // A measurement without a canvas has no surface to report.
        publish_layout(studio, FIRST - 1, &StudioUiInteraction::new());
        let bare = viewer.read(studio);
        assert_eq!(
            bare["display"]["studio"]["workspace"].get("surface"),
            Some(&Value::Null)
        );

        let map = publish(studio, FIRST);
        studio.open_project_file(GUIDE);
        let switched = viewer.read(studio);
        let live = &switched["display"]["studio"];
        assert_eq!(live["frame_id"], FIRST.to_string());
        assert_eq!(live["workspace"]["tabs"], json!([MAIN, GUIDE]));
        assert_eq!(live["workspace"]["active_tab"], GUIDE);
        assert_eq!(live["workspace"]["surface"], "map");
        assert_eq!(live["workspace"]["panels"], json!(map.visible_panels));
        assert!(live["viewport"]["bounds_px"].is_array());

        let script = publish(studio, FIRST + 1);
        assert!(script.visible_panels.contains(&"script"));
        studio.start_play().unwrap();
        let starting = viewer.read(studio);
        let live = &starting["display"]["studio"];
        assert_eq!(starting["origin"], switched["origin"]);
        assert_eq!(live["play"]["playing"], true);
        assert_eq!(starting["display"]["stats"]["playing"], false);
        assert_eq!(live["frame_id"], (FIRST + 1).to_string());
        assert_eq!(live["workspace"]["surface"], "script");
        assert_eq!(live["workspace"]["panels"], json!(script.visible_panels));
        assert_eq!(live["viewport"]["bounds_px"], Value::Null);

        publish(studio, FIRST + 2);
        let play = viewer.read(studio);
        assert_eq!(play["display"]["stats"]["playing"], true);
        assert_eq!(play["display"]["studio"]["workspace"]["surface"], "map");
        studio.stop_play();

        studio.open_project_file(OTHER);
        absent(&viewer.read(studio), MAIN);
        publish(studio, FIRST + 3);
        absent(&viewer.read(studio), MAIN);
        viewer.close(studio);
    });
}
