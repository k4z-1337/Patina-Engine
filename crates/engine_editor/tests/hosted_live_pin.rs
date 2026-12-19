//! An agent pins the paused Studio Play moment the person sees, over the shared session.
//!
//! This binary holds exactly one test. `debug_pins` finds its data root through
//! `PATINA_DEBUG_DATA_ROOT`, so the test runs itself again as a child process with that set to
//! a temporary folder: no pin lands in the developer's own data directory.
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
#[ignore = "stage B: debug_pins has no studio_play source yet; the shared door lands next"]
fn an_agent_pins_the_paused_studio_play_tick_the_person_recorded() {
    if std::env::var_os(CHILD).is_none() {
        let data = tempfile::tempdir().unwrap();
        let status = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--include-ignored", "--nocapture"])
            .env(CHILD, "1")
            .env("PATINA_DEBUG_DATA_ROOT", data.path())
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
    assert_eq!(pin["tick"], "61");
    assert_eq!(pin["has_replay"], true);
    assert_eq!(pin["session_id"], session.as_str());
    for key in ["source", "expected_tick", "dry_run"] {
        assert!(properties.get(key).is_some(), "{key}: {pins}");
    }

    player.close(&mut studio);
    studio.stop_sharing();
}
