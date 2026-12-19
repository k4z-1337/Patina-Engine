//! An agent pins the paused Studio Play moment the person sees, over the shared session.
//!
//! This binary holds exactly one test. Studio and `debug_pins` find their data root through
//! `PATINA_DEBUG_DATA_ROOT`, so the test runs itself again as a child process with that set to
//! a temporary folder: no pin lands in the developer's own data directory. Studio's pumps here
//! draw a fixed 640x360 frame, as a host without a GPU would; the journal, tick and camera are
//! Studio's own.
#![cfg(not(target_family = "wasm"))]

use engine_editor::{StudioState, ui::StudioUiInteraction};
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, BufRead, BufReader, Write},
    path::Path,
    process::Command,
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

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
        let mut frame =
            |_: &StudioState| Ok(engine_debug::RgbaImage::solid(640, 360, [30, 80, 50, 255]));
        assert!(
            !studio
                .pump_shared_session_with_frames(&mut frame)
                .unwrap()
                .closed
        );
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

impl Client {
    fn connect(studio: &mut StudioState, sessions: &Path, name: &str) -> Self {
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
                write: true,
                execute: true,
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

    /// The structured result of a tool call and whether it was an error.
    fn call(&mut self, studio: &mut StudioState, name: &str, args: Value) -> (Value, bool) {
        let result = self.rpc(studio, "tools/call", json!({"name":name,"arguments":args}));
        let failed = result["isError"].as_bool().unwrap();
        (result["structuredContent"].clone(), failed)
    }

    fn viewport(&mut self, studio: &mut StudioState, patch: Value) -> Value {
        let (view, failed) = self.call(studio, "viewport", json!({}));
        assert!(!failed, "{view}");
        let edit = json!({
            "expected_revision":view["revision"], "expected_view_revision":view["view_revision"],
            "dry_run":false, "ops":[{"op":"viewport.studio","controls":patch}],
        });
        let (reply, failed) = self.call(studio, "viewport", edit);
        assert!(!failed, "{reply}");
        reply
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

/// Studio's own frames, as the window draws them: each one advances recorded Play.
fn draw_frames(studio: &mut StudioState, ui: &mut StudioUiInteraction, frames: u32) {
    let ctx = egui::Context::default();
    engine_editor::theme::install_studio_fonts(&ctx);
    for _ in 0..frames {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280., 800.),
            )),
            ..Default::default()
        };
        let texture = egui::TextureId::default();
        let mut output = ctx.run_ui(input, |root| {
            engine_editor::ui::draw_studio_ui(root, studio, ui, texture, texture, 0.05);
        });
        output.textures_delta.clear();
    }
}

/// Set only in the child process this test starts.
const CHILD: &str = "PATINA_HOSTED_LIVE_PIN_CHILD";
const NAME: &str = "an_agent_pins_the_paused_studio_play_tick_the_person_recorded";

#[test]
fn an_agent_pins_the_paused_studio_play_tick_the_person_recorded() {
    if std::env::var_os(CHILD).is_none() {
        let data = tempfile::tempdir().unwrap();
        let status = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--include-ignored", "--nocapture"])
            .env(CHILD, "1")
            .env("PATINA_DEBUG_DATA_ROOT", data.path())
            // `verify_replay` replays a Studio Play pin in a sibling Studio process.
            .env("PATINA_STUDIO_BIN", env!("CARGO_BIN_EXE_patina-studio"))
            .status()
            .unwrap();
        assert!(status.success(), "{status}");
        return;
    }
    let data = std::path::PathBuf::from(std::env::var_os("PATINA_DEBUG_DATA_ROOT").unwrap());
    let project = tempfile::tempdir().unwrap();
    let private = tempfile::tempdir().unwrap();
    let sessions = private.path().join("s");
    let mut studio = StudioState::new_with_sample();
    studio
        .bootstrap_and_open_sample_project(project.path())
        .unwrap();
    studio
        .start_sharing(Some(&sessions), Arc::new(|| {}))
        .unwrap();
    let mut player = Client::connect(&mut studio, &sessions, "player");

    let (found, failed) = player.call(&mut studio, "tool_search", json!({"name":"debug_pins"}));
    assert!(!failed, "{found}");
    let pins = found["matches"][0].clone();
    assert_eq!(pins["name"], "debug_pins", "{found}");
    let properties = &pins["inputSchema"]["properties"];

    player.viewport(&mut studio, json!({"playing":true}));
    let mut ui = StudioUiInteraction::new();
    draw_frames(&mut studio, &mut ui, 61);
    player.viewport(&mut studio, json!({"comment_paused":true}));
    assert_eq!(studio.pie.as_ref().unwrap().world_tick, 61);

    // The person's recording: one Studio Play session with its journal.
    let recorded: Vec<_> = fs::read_dir(data.join("debug-sessions"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert_eq!(recorded.len(), 1, "{recorded:?}");
    let session = recorded[0]
        .file_name()
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    assert!(session.starts_with("studio-"), "{session}");
    assert!(recorded[0].join("session_journal.jsonl").is_file());
    let save = fs::read_to_string(recorded[0].join("starting_save_redacted.json")).unwrap();
    assert!(save.contains("studio_project_digest"), "{save}");

    // An agent that names no source on a shared Play map is told to choose one.
    let (legacy, failed) = player.call(
        &mut studio,
        "debug_pins",
        json!({"op":"create","note":"door clips"}),
    );
    assert!(failed, "{legacy}");
    assert_eq!(legacy["code"], "source_required", "{legacy}");

    // The paused tick the person sees, with the person's journal.
    let (pin, failed) = player.call(
        &mut studio,
        "debug_pins",
        json!({"op":"create","note":"door clips","source":"studio_play","expected_tick":"61"}),
    );
    assert!(!failed, "{pin}");
    // As every debug_pins result gives a tick.
    assert_eq!(pin["tick"], 61);
    assert_eq!(pin["has_replay"], true);
    assert_eq!(pin["session_id"], session.as_str());
    assert_eq!(pin["actor"], "stdio:player");
    for key in ["source", "expected_tick", "dry_run"] {
        assert!(properties.get(key).is_some(), "{key}: {pins}");
    }
    let id = pin["id"].as_str().unwrap();
    let comment = recorded[0].join("comments").join(id);
    assert!(comment.join("comment.json").is_file());
    assert!(comment.join("frame_clean.png").is_file());

    // The agent's pin replays to the tick it keeps, as the person's F9 pin does.
    let (verified, failed) = player.call(
        &mut studio,
        "debug_pins",
        json!({"op":"verify_replay","id":id}),
    );
    assert!(!failed, "{verified}");
    assert_eq!(verified["adapter"], "studio_play_v1", "{verified}");
    assert_eq!(verified["verified"], true, "{verified}");
    assert_eq!(verified["simulated_ticks"], 61, "{verified}");

    // A host that keeps its pins elsewhere keeps an agent's isolated debugger session there
    // too, so the agent's own list, the dock and the pin counter find the pin it makes.
    let store = tempfile::tempdir().unwrap();
    studio.pin_store_root = Some(store.path().to_owned());
    let (started, failed) = player.call(&mut studio, "debug_session", json!({"op":"start"}));
    assert!(!failed, "{started}");
    let debug = started["session_id"].as_str().unwrap().to_owned();
    assert!(
        !data.join("debug-sessions").join(&debug).exists(),
        "{debug}"
    );
    let debug_dir = store.path().join("debug-sessions").join(&debug);
    assert!(debug_dir.is_dir(), "{debug}");
    for args in [json!({"op":"step","ticks":2}), json!({"op":"freeze"})] {
        let (reply, failed) = player.call(&mut studio, "debug_session", args);
        assert!(!failed, "{reply}");
    }
    let revision = studio.pins_revision();
    let (isolated, failed) = player.call(
        &mut studio,
        "debug_pins",
        json!({"op":"create","note":"isolated door","source":"debug_session"}),
    );
    assert!(!failed, "{isolated}");
    assert_eq!(isolated["has_replay"], true, "{isolated}");
    let isolated = isolated["id"].as_str().unwrap().to_owned();
    assert!(debug_dir.join("comments").join(&isolated).is_dir());
    assert_eq!(studio.pins_revision(), revision + 1);
    let (listed, failed) = player.call(&mut studio, "debug_pins", json!({"op":"list"}));
    assert!(!failed, "{listed}");
    assert!(
        listed["pins"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["id"] == isolated.as_str()),
        "{listed}"
    );
    // An agent's edit is one step of Studio's own pin history: the revision moves once, and a
    // dry run moves nothing.
    for (dry_run, moved) in [(true, 1), (false, 2)] {
        let (edited, failed) = player.call(
            &mut studio,
            "debug_pins",
            json!({"op":"edit","id":isolated,"note":"edited by the agent","dry_run":dry_run}),
        );
        assert!(!failed, "{edited}");
        assert_eq!(studio.pins_revision(), revision + moved, "{edited}");
    }
    let (stopped, failed) = player.call(&mut studio, "debug_session", json!({"op":"stop"}));
    assert!(!failed, "{stopped}");

    player.close(&mut studio);
    studio.stop_sharing();
}
