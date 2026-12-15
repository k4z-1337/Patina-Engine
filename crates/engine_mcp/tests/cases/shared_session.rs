//! The shared live session over MCP (ADR-0014 Phase 1). One `patina-mcp --host` serves two
//! agents on one map: each sees the other's edit at once, a stale `expected_revision` is
//! refused, the history names each agent, and one agent undoes the other's edit. Clients that
//! ask for more than the host holds, or another map, are refused at launch; a host that stops
//! withdraws its record, and its clients get `session_host_gone` rather than a hang.
use super::{Client, command, meadowbrook::meadowbrook_copy};
use engine_session::SESSION_DIR_ENV;
use serde_json::{Value, json};
use std::{
    path::Path,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

const MAP: &str = "scenes/meadowbrook.scene.json";

struct HostProcess(Child);

impl Drop for HostProcess {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn record_in(sessions: &Path) -> Option<std::path::PathBuf> {
    std::fs::read_dir(sessions).ok()?.find_map(|e| {
        let p = e.ok()?.path();
        (p.extension()? == "json").then_some(p)
    })
}

/// Starts `patina-mcp --host` on `root` with session folder `sessions`, and waits for its record.
fn host(root: &Path, sessions: &Path) -> HostProcess {
    let child = Command::new(env!("CARGO_BIN_EXE_patina-mcp"))
        .args(["--host", "--write", "--scene", MAP, "--project"])
        .arg(root)
        .env(SESSION_DIR_ENV, sessions)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let start = Instant::now();
    while record_in(sessions).is_none() {
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "the host never published its record"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    HostProcess(child)
}

fn client(root: &Path, sessions: &Path, write: bool) -> Command {
    let mut cmd = command(root, MAP, write);
    cmd.env(SESSION_DIR_ENV, sessions);
    cmd
}

fn revision(c: &mut Client) -> Value {
    c.call("history_list", json!({}), true)["revision"].clone()
}

fn xy(c: &mut Client, entity: &str) -> Value {
    c.call("entity_get", json!({"entity": entity}), true)["components"]["engine.transform"]["xy"]
        .clone()
}

fn set_xy(c: &mut Client, entity: &str, xy: [f32; 2], expected: &Value, ok: bool) -> Value {
    c.call(
        "transaction_apply",
        json!({"expected_revision": expected, "label": "Move", "dry_run": false, "edits": [
            {"op": "component.set", "entity": entity, "component": "engine.transform",
             "field": "xy", "value": xy}]}),
        ok,
    )
}

#[test]
fn two_agents_share_one_map_and_one_history() {
    let project = meadowbrook_copy();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let mut host = host(root, &sessions);
    let mut a = Client::launch_as(client(root, &sessions, true), "agent-a");
    let mut b = Client::launch_as(client(root, &sessions, true), "agent-b");

    // One session: the same revision, each client under its own name.
    let r0 = revision(&mut a);
    assert_eq!(revision(&mut b), r0);
    assert_eq!(
        a.call("session_info", json!({}), true)["actor"],
        "stdio:agent-a"
    );
    assert_eq!(
        b.call("session_info", json!({}), true)["actor"],
        "stdio:agent-b"
    );

    let entity = a.call("scene_summary", json!({}), true)["entities"][0]
        .as_str()
        .unwrap()
        .to_owned();
    let before = xy(&mut b, &entity);
    set_xy(&mut a, &entity, [320.0, 48.0], &r0, true);
    assert_eq!(
        xy(&mut b, &entity),
        json!([320.0, 48.0]),
        "B sees A's edit at once"
    );
    let r1 = revision(&mut b);
    assert_ne!(r1, r0);

    // B planned against the revision before A's edit: refused, nothing changed.
    let refused = set_xy(&mut b, &entity, [8.0, 8.0], &r0, false);
    assert_eq!(refused["code"], "revision_conflict", "{refused}");
    assert_eq!(xy(&mut a, &entity), json!([320.0, 48.0]));
    assert_eq!(revision(&mut a), r1);

    // The one history names A's entry, and B undoes it.
    let history = b.call("history_list", json!({}), true);
    let actors: Vec<Value> = history["entries"]["listed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["actor"].clone())
        .collect();
    assert!(actors.contains(&json!("stdio:agent-a")), "{history}");
    b.call("undo", json!({"expected_revision": r1}), true);
    assert_eq!(xy(&mut a, &entity), before, "A sees B's undo of A's edit");

    // A's edit, not yet saved: a read-only client launched now sees it, so it joined the
    // session rather than reading the map from disk. It can read but not write.
    let r = revision(&mut a);
    set_xy(&mut a, &entity, [64.0, 48.0], &r, true);
    let mut reader = Client::launch_as(client(root, &sessions, false), "reader");
    assert_eq!(xy(&mut reader, &entity), json!([64.0, 48.0]));
    let r = revision(&mut reader);
    let denied = set_xy(&mut reader, &entity, [1.0, 1.0], &r, false);
    assert_eq!(denied["code"], "permission_denied", "{denied}");
    assert_eq!(
        reader.call("session_info", json!({}), true)["permission"],
        "read"
    );
    assert_eq!(
        a.call("session_info", json!({}), true)["permission"],
        "write"
    );

    // B saves the one document, A's edit in it.
    let r = revision(&mut b);
    b.call("scene_save", json!({"expected_revision": r}), true);
    assert_eq!(a.call("session_info", json!({}), true)["dirty"], false);

    // The host stops when its stdin closes: the record goes, and clients are told.
    drop(host.0.stdin.take());
    assert!(host.0.wait().unwrap().success());
    assert!(
        record_in(&sessions).is_none(),
        "the record goes with the host"
    );
    let gone = a.rpc(
        "tools/call",
        json!({"name": "session_info", "arguments": {}}),
    );
    assert_eq!(gone["error"]["data"]["code"], "session_host_gone", "{gone}");

    // With no host, a client reads the map from disk: it holds A's edit.
    let mut alone = Client::launch_as(client(root, &sessions, false), "alone");
    assert_eq!(xy(&mut alone, &entity), json!([64.0, 48.0]));
}

/// The host answers whatever a stdio session answers, however large, takes the map in any
/// spelling, and keeps serving everyone while one client stops reading its answers.
#[test]
fn the_host_answers_large_reads_and_is_not_stalled_by_a_client() {
    let project = meadowbrook_copy();
    let root = project.path();
    // A script whose answer, escaped twice over, is past 1 MiB.
    let line = format!("// {}\n", "\"".repeat(200));
    std::fs::create_dir_all(root.join("scripts")).unwrap();
    std::fs::write(root.join("scripts/big.pscript"), line.repeat(1200)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut spelled = command(root, "./scenes/./meadowbrook.scene.json", true);
    spelled.env(SESSION_DIR_ENV, &sessions);
    let mut a = Client::launch_as(spelled, "agent-a");
    let read = a.call("script_read", json!({"path": "scripts/big.pscript"}), true);
    assert_eq!(read["text"].as_str().map(str::len), Some(line.len() * 1200));

    // A client that sends and never reads.
    let mut stuck = client(root, &sessions, true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    {
        use std::io::Write;
        let input = stuck.stdin.as_mut().unwrap();
        let hello = json!({"jsonrpc":"2.0","id":0,"method":"initialize","params":{
            "protocolVersion":"2025-11-25","capabilities":{},
            "clientInfo":{"name":"stuck","version":"1"}}});
        writeln!(input, "{hello}").unwrap();
        writeln!(
            input,
            "{}",
            json!({"jsonrpc":"2.0","method":"notifications/initialized"})
        )
        .unwrap();
        for id in 1..400 {
            writeln!(
                input,
                "{}",
                json!({"jsonrpc":"2.0","id":id,"method":"tools/list"})
            )
            .unwrap();
        }
    }
    let start = Instant::now();
    assert!(revision(&mut a).is_string(), "A is still answered");
    assert!(start.elapsed() < Duration::from_secs(20));
    let _ = stuck.kill();
    let _ = stuck.wait();
}

#[test]
fn clients_asking_for_more_than_the_host_holds_are_refused_at_launch() {
    let project = meadowbrook_copy();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let refused = |mut cmd: Command| {
        let out = cmd.stdin(Stdio::null()).output().unwrap();
        assert!(!out.status.success());
        String::from_utf8_lossy(&out.stderr).into_owned()
    };

    // A host holds the writer lock for every client, so it needs --write.
    let mut read_host = Command::new(env!("CARGO_BIN_EXE_patina-mcp"));
    read_host
        .args(["--host", "--scene", MAP, "--project"])
        .arg(root);
    read_host.env(SESSION_DIR_ENV, &sessions);
    let err = refused(read_host);
    assert!(err.contains("session_host_needs_write"), "{err}");

    let _host = host(root, &sessions);
    let mut execute = client(root, &sessions, true);
    execute.arg("--execute");
    let err = refused(execute);
    assert!(err.contains("session_grant_refused"), "{err}");

    let mut other = Command::new(env!("CARGO_BIN_EXE_patina-mcp"));
    other
        .args([
            "--stdio",
            "--write",
            "--scene",
            "scenes/other.scene.json",
            "--project",
        ])
        .arg(root)
        .env(SESSION_DIR_ENV, &sessions);
    let err = refused(other);
    assert!(err.contains("session_scene_mismatch"), "{err}");

    // One host per project.
    let mut second = Command::new(env!("CARGO_BIN_EXE_patina-mcp"));
    second
        .args(["--host", "--write", "--scene", MAP, "--project"])
        .arg(root)
        .env(SESSION_DIR_ENV, &sessions);
    let err = refused(second);
    assert!(err.contains("writer lock"), "{err}");
}
