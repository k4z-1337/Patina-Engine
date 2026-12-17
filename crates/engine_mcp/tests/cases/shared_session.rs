//! The shared live session over MCP (ADR-0014 Phase 1). One `patina-mcp --host` serves two
//! agents on one map: each sees the other's edit at once, a stale `expected_revision` is
//! refused, the history names each agent, and one agent undoes the other's edit. Clients that
//! ask for more than the host holds, or another map, are refused at launch; a host that stops
//! withdraws its record, and its clients get `session_host_gone` rather than a hang.
use super::{Client, command, meadowbrook::meadowbrook_copy};
use engine_session::SESSION_DIR_ENV;
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Seek, Write},
    path::Path,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

const MAP: &str = "scenes/meadowbrook.scene.json";

pub(super) struct HostProcess(Child);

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
pub(super) fn host(root: &Path, sessions: &Path) -> HostProcess {
    // Preserve diagnostics for a failed start without leaving an unread pipe on a live host.
    let mut errors = tempfile::tempfile().unwrap();
    let child = Command::new(env!("CARGO_BIN_EXE_patina-mcp"))
        .args(["--host", "--write", "--scene", MAP, "--project"])
        .arg(root)
        .env(SESSION_DIR_ENV, sessions)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(errors.try_clone().unwrap())
        .spawn()
        .unwrap();
    let mut host = HostProcess(child);
    let start = Instant::now();
    while record_in(sessions).is_none() {
        if let Some(status) = host.0.try_wait().unwrap() {
            errors.rewind().unwrap();
            let error = std::io::read_to_string(errors).unwrap();
            panic!("patina-mcp --host exited before publishing its record ({status})\n{error}");
        }
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "the host never published its record"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    host
}

pub(super) fn client(root: &Path, sessions: &Path, write: bool) -> Command {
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

const SECOND: &str = "scenes/second.scene.json";

fn two_maps() -> tempfile::TempDir {
    let project = meadowbrook_copy();
    std::fs::copy(project.path().join(MAP), project.path().join(SECOND)).unwrap();
    project
}

fn open_args(path: &str, revision: &Value, dry_run: bool) -> Value {
    json!({"op":"open","path":path,"expected_revision":revision,"dry_run":dry_run})
}

fn view_args(view: &Value, op: &str, dry_run: bool) -> Value {
    let mut command = json!({"op":op});
    if op == "viewport.set_projection" {
        command["projection"] = json!("isometric_2_to_1");
    }
    json!({"expected_revision":view["revision"],"expected_view_revision":view["view_revision"],
        "dry_run":dry_run,"ops":[command]})
}

#[test]
fn viewport_follows_the_retained_map_and_rejects_stale_map_revisions() {
    let project = two_maps();
    let root = project.path();
    let bytes = std::fs::read(root.join(MAP)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut c = Client::launch_as(client(root, &sessions, true), "writer");
    let first = c.call("viewport", json!({}), true);
    assert_eq!(first["scene"], MAP);
    let set = view_args(&first, "viewport.set_projection", false);
    let iso = c.call("viewport", set.clone(), true);
    let parked = c.call("viewport", view_args(&iso, "viewport.undo", false), true);
    assert_eq!(parked["view_revision"], "2");
    assert_eq!(parked["can_redo"], true);
    let redo = view_args(&parked, "viewport.redo", false);

    c.call(
        "project_file_edit",
        open_args(SECOND, &first["revision"], true),
        true,
    );
    assert_eq!(c.call("viewport", json!({}), true), parked);
    let opened = c.call(
        "project_file_edit",
        open_args(SECOND, &first["revision"], false),
        true,
    );
    let second = c.call("viewport", json!({}), true);
    assert_eq!(second["scene"], SECOND);
    assert_eq!(second["revision"], opened["revision"]);
    assert_eq!(second["view_revision"], first["view_revision"]);
    assert_eq!(second["projection"], "orthogonal");
    assert_eq!(second["audit"], json!([]));
    assert_eq!(second["can_redo"], false);
    let stale_preview = view_args(&first, "viewport.set_projection", true);
    assert_eq!(
        c.call("viewport", stale_preview, false)["code"],
        "revision_conflict"
    );
    assert_eq!(c.call("viewport", set, false)["code"], "revision_conflict");
    assert_eq!(c.call("viewport", json!({}), true), second);
    c.call(
        "viewport",
        view_args(&second, "viewport.set_projection", false),
        true,
    );

    let opened = c.call(
        "project_file_edit",
        open_args(MAP, &second["revision"], false),
        true,
    );
    let back = c.call("viewport", json!({}), true);
    assert_eq!(back["scene"], MAP);
    assert_eq!(back["revision"], opened["revision"]);
    for key in [
        "view_revision",
        "projection",
        "can_undo",
        "can_redo",
        "audit",
    ] {
        assert_eq!(back[key], parked[key], "{key}");
    }
    assert_eq!(c.call("viewport", redo, false)["code"], "revision_conflict");
    let redone = c.call("viewport", view_args(&back, "viewport.redo", false), true);
    assert_eq!(redone["projection"], "isometric_2_to_1");
    assert_eq!(redone["view_revision"], "3");
    assert_eq!(revision(&mut c), back["revision"]);
    for map in [MAP, SECOND] {
        assert_eq!(std::fs::read(root.join(map)).unwrap(), bytes);
    }
}

#[test]
fn viewport_lease_allows_every_preview_and_only_the_owners_commits() {
    let project = meadowbrook_copy();
    let root = project.path();
    let bytes = std::fs::read(root.join(MAP)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut owner = Client::launch_as(client(root, &sessions, true), "owner");
    let mut other = Client::launch_as(client(root, &sessions, true), "other");
    let mut reader = Client::launch_as(client(root, &sessions, false), "reader");
    let held = acquire(&mut owner);
    let before = owner.call("history_list", json!({}), true);
    for (op, target, next) in [
        ("viewport.set_projection", "isometric_2_to_1", "1"),
        ("viewport.undo", "orthogonal", "2"),
        ("viewport.redo", "isometric_2_to_1", "3"),
    ] {
        let view = owner.call("viewport", json!({}), true);
        for c in [&mut owner, &mut other, &mut reader] {
            assert_eq!(c.call("viewport", json!({}), true), view);
            let preview = c.call("viewport", view_args(&view, op, true), true);
            assert_eq!(preview["projection"], target);
            assert_eq!(preview["view_revision"], view["view_revision"]);
            assert_eq!(preview["audit"], view["audit"]);
        }
        let args = view_args(&view, op, false);
        let denied = reader.call("viewport", args.clone(), false);
        assert_eq!(denied["code"], "permission_denied");
        assert_held(&other.call("viewport", args.clone(), false), &held);
        assert_eq!(owner.call("viewport", json!({}), true), view);
        let committed = owner.call("viewport", args, true);
        assert_eq!(committed["projection"], target);
        assert_eq!(committed["view_revision"], next);
        assert_eq!(committed["revision"], before["revision"]);
        let shared = reader.call("viewport", json!({}), true);
        assert_eq!(shared["audit"], committed["audit"]);
        assert_eq!(shared["projection"], target);
        assert_eq!(shared["view_revision"], next);
    }
    let view = other.call("viewport", json!({}), true);
    let audit = view["audit"].as_array().unwrap();
    assert_eq!(audit.len(), 3);
    for action in audit {
        assert_eq!(action["actor"], "stdio:owner");
    }
    owner.call(
        "session_lease",
        json!({"op":"release","lease_id":held["lease_id"],"dry_run":false}),
        true,
    );
    let undone = other.call("viewport", view_args(&view, "viewport.undo", false), true);
    assert_eq!(undone["projection"], "orthogonal");
    assert_eq!(undone["audit"][3]["actor"], "stdio:other");
    let after = reader.call("history_list", json!({}), true);
    assert_map_history_unchanged(&before, &after);
    assert_eq!(reader.call("session_info", json!({}), true)["dirty"], false);
    assert_eq!(std::fs::read(root.join(MAP)).unwrap(), bytes);
}

#[test]
fn document_open_round_trip_invalidates_old_revisions_and_transaction_retries() {
    let project = two_maps();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut a = Client::launch_as(client(root, &sessions, true), "writer");
    let original = xy(&mut a, "2");
    let r0 = revision(&mut a);
    let edit = json!({"expected_revision":r0,"idempotency_key":"first-move","label":"Move",
        "dry_run":false,"edits":[{"op":"component.set","entity":"2",
        "component":"engine.transform","field":"xy","value":[14.0,8.0]}]});
    let receipt = a.call("transaction_apply", edit.clone(), true);
    assert_eq!(a.call("transaction_apply", edit.clone(), true), receipt);
    let r1 = revision(&mut a);
    a.call("scene_save", json!({"expected_revision":r1}), true);

    let same = a.call(
        "project_file_edit",
        open_args("./scenes/./meadowbrook.scene.json", &r1, false),
        true,
    );
    assert_eq!(same["changed"], false);
    assert_eq!(same["revision"], r1);
    let mut current = r1.clone();
    for (path, previous, expected) in [(SECOND, MAP, original), (MAP, SECOND, json!([14.0, 8.0]))] {
        let opened = a.call("project_file_edit", open_args(path, &current, false), true);
        assert_eq!(opened["scene"], path);
        assert_eq!(opened["changed"], true);
        assert_eq!(opened["dirty"], false);
        assert_eq!(opened["dry_run"], false);
        let next = revision(&mut a);
        assert_eq!(opened["revision"], next);
        assert_ne!(next, current);
        assert_ne!(next, r0);
        assert_ne!(next, r1);
        let stale = a.call("transaction_apply", edit.clone(), false);
        assert_eq!(stale["code"], "revision_conflict", "{stale}");
        assert_eq!(
            set_xy(&mut a, "2", [1.0, 1.0], &current, false)["code"],
            "revision_conflict"
        );
        assert_eq!(xy(&mut a, "2"), expected);
        assert_eq!(revision(&mut a), next);
        current = next;

        // Success has already changed which explicit --scene can join.
        let out = command(root, previous, false)
            .env(SESSION_DIR_ENV, &sessions)
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("session_scene_mismatch"));
    }
    let mut b = Client::launch_as(client(root, &sessions, false), "reader");
    assert_eq!(revision(&mut b), current);
    assert_eq!(xy(&mut b, "2"), json!([14.0, 8.0]));
    let history = b.call("history_list", json!({}), true);
    let opens: Vec<_> = history["actions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|action| action["command"] == "document.open")
        .collect();
    assert_eq!(opens.len(), 2, "{history}");
    for (action, (from, to)) in opens.into_iter().zip([(MAP, SECOND), (SECOND, MAP)]) {
        assert_eq!(action["actor"], "stdio:writer");
        assert_eq!(action["from"], from);
        assert_eq!(action["to"], to);
    }
}

#[test]
fn document_open_requires_a_sole_writer_even_before_another_bridge_initializes() {
    let project = two_maps();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut reader = Client::launch_as(client(root, &sessions, false), "reader");
    let rev = revision(&mut reader);
    let preview = reader.call("project_file_edit", open_args(SECOND, &rev, true), true);
    assert_eq!(preview["dry_run"], true);
    assert_eq!(reader.call("session_info", json!({}), true)["scene"], MAP);
    let open = open_args(SECOND, &rev, false);
    let denied = reader.call("project_file_edit", open.clone(), false);
    assert_eq!(denied["code"], "permission_denied");
    let mut writer = Client::launch_as(client(root, &sessions, true), "writer");
    let busy = writer.call("project_file_edit", open.clone(), false);
    assert_eq!(busy["code"], "document_busy", "{busy}");
    drop(reader);
    let until = Instant::now() + Duration::from_secs(10);
    while writer.call("session_info", json!({}), true)["session"]["actors"]
        .as_array()
        .unwrap()
        .len()
        != 1
    {
        assert!(Instant::now() < until, "reader did not disconnect");
        std::thread::sleep(Duration::from_millis(10));
    }
    let held = acquire(&mut writer);
    assert_held(
        &writer.call("project_file_edit", open.clone(), false),
        &held,
    );
    assert_eq!(lease(&mut writer)["lease_id"], held["lease_id"]);
    writer.call(
        "session_lease",
        json!({"op":"release","lease_id":held["lease_id"],"dry_run":false}),
        true,
    );

    let (mut unnamed, _) = engine_session::attach_in(
        &sessions,
        &root.canonicalize().unwrap(),
        &engine_session::Request::default(),
    )
    .unwrap()
    .unwrap();
    let busy = writer.call("project_file_edit", open.clone(), false);
    assert_eq!(busy["code"], "document_busy", "{busy}");
    assert_eq!(writer.call("session_info", json!({}), true)["scene"], MAP);
    unnamed.write_all(engine_session::END_OF_INPUT).unwrap();
    let mut line = String::new();
    assert_eq!(BufReader::new(unnamed).read_line(&mut line).unwrap(), 0);
    assert_eq!(
        writer.call("project_file_edit", open, true)["scene"],
        SECOND
    );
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

    // The one history names A's entry, and B undoes it by its ID.
    let history = b.call("history_list", json!({}), true);
    let theirs = history["entries"]["listed"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["actor"] == "stdio:agent-a")
        .unwrap_or_else(|| panic!("{history}"))["entry"]
        .clone();
    b.call(
        "undo",
        json!({"expected_revision": r1, "entry": theirs}),
        true,
    );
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
        let input = stuck.stdin.as_mut().unwrap();
        let hello = json!({"jsonrpc":"2.0","id":0,"method":"initialize","params":{
            "protocolVersion":"2025-11-25","capabilities":{"experimental":{"patina":{"toolSurface":"legacy"}}},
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

/// Selective undo across agents (ADR-0014 (g)). A plain undo takes the caller's own newest
/// entry, and is refused with `undo_conflict` while another agent's later edit builds on it.
/// The cascade undoes both as one change, redo mirrors it, a stale revision names who changed
/// the map, and entry IDs travel as decimal strings.
#[test]
fn agents_undo_each_others_entries_by_id() {
    let project = meadowbrook_copy();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut a = Client::launch_as(client(root, &sessions, true), "agent-a");
    let mut b = Client::launch_as(client(root, &sessions, true), "agent-b");
    let entity = a.call("scene_summary", json!({}), true)["entities"][0]
        .as_str()
        .unwrap()
        .to_owned();
    let original = xy(&mut a, &entity);
    let newest = |c: &mut Client| {
        c.call("history_list", json!({}), true)["entries"]["listed"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()["entry"]
            .clone()
    };

    // Nothing of B's to undo yet.
    let r = revision(&mut b);
    let empty = b.call("undo", json!({"expected_revision": r}), false);
    assert_eq!(empty["code"], "empty_history", "{empty}");

    let r = revision(&mut a);
    set_xy(&mut a, &entity, [10.0, 0.0], &r, true);
    let h1 = newest(&mut a);
    let r = revision(&mut b);
    set_xy(&mut b, &entity, [20.0, 0.0], &r, true);
    let h2 = newest(&mut b);

    // A's own newest entry has B's later edit of the same field on top of it.
    let r = revision(&mut a);
    let refused = a.call("undo", json!({"expected_revision": r}), false);
    assert_eq!(refused["code"], "undo_conflict", "{refused}");
    assert_eq!(refused["entry"], h1);
    assert_eq!(refused["dependents"][0]["entry"], h2);
    assert_eq!(refused["dependents"][0]["actor"], "stdio:agent-b");
    assert!(refused["hint"].as_str().is_some_and(|h| !h.is_empty()));
    assert_eq!(
        (xy(&mut a, &entity), revision(&mut a)),
        (json!([20.0, 0.0]), r.clone())
    );

    // The cascade undoes B's edit, then A's, as one change.
    let undone = a.call(
        "undo",
        json!({"expected_revision": r, "entry": h1, "cascade": true}),
        true,
    );
    assert_eq!(undone["entry"], h1);
    assert_eq!(undone["cascaded"].as_array().map(Vec::len), Some(1));
    let audit = a.call("history_list", json!({}), true)["actions"].clone();
    let last = audit.as_array().unwrap().last().unwrap().clone();
    assert!(
        last.to_string().contains("(cascade: "),
        "the audit names what the cascade took: {last}"
    );
    assert_eq!(xy(&mut b, &entity), original);

    // B's redo of its own edit needs A's back first.
    let r = revision(&mut b);
    let refused = b.call("redo", json!({"expected_revision": r}), false);
    assert_eq!(refused["code"], "redo_conflict", "{refused}");
    assert_eq!(refused["needs"][0]["entry"], h1);
    assert_eq!(refused["needs"][0]["actor"], "stdio:agent-a");
    b.call(
        "redo",
        json!({"expected_revision": r, "entry": h2, "cascade": true}),
        true,
    );
    assert_eq!(xy(&mut a, &entity), json!([20.0, 0.0]));

    // A stale revision names the map and who changed it last, and how.
    let stale = set_xy(&mut a, &entity, [1.0, 1.0], &r, false);
    assert_eq!(stale["code"], "revision_conflict");
    assert_eq!(stale["path"], "expected_revision");
    assert_eq!(stale["document"], MAP);
    assert_eq!(
        stale["by"],
        json!({"actor": "stdio:agent-b", "entry": h2, "change": "redo"})
    );
    let changes = a.call("history_list", json!({}), true)["changes"]["listed"].clone();
    let kinds: Vec<(Value, Value)> = changes
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c["actor"].clone(), c["change"].clone()))
        .collect();
    assert_eq!(
        kinds,
        [
            (json!("stdio:agent-a"), json!("edit")),
            (json!("stdio:agent-b"), json!("edit")),
            (json!("stdio:agent-a"), json!("undo")),
            (json!("stdio:agent-b"), json!("redo")),
        ]
    );

    // IDs are decimal strings; one near u64::MAX is refused plainly.
    let r = revision(&mut a);
    let far = (u64::MAX - 1).to_string();
    let unknown = a.call("undo", json!({"expected_revision": r, "entry": far}), false);
    assert_eq!(unknown["code"], "unknown_entry", "{unknown}");
    assert_eq!(unknown["entry"], far);
}

/// Two clients that report the same name stay two actors: the second is renamed for this
/// session, `history_list` says so in `you`, and its plain undo does not take the first's edit.
#[test]
fn clients_with_the_same_name_stay_apart() {
    let project = meadowbrook_copy();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut a = Client::launch_as(client(root, &sessions, true), "same");
    let mut b = Client::launch_as(client(root, &sessions, true), "same");
    let you = |c: &mut Client| c.call("history_list", json!({}), true)["you"].clone();
    let (ya, yb) = (you(&mut a), you(&mut b));
    assert_eq!(ya, "stdio:same");
    assert!(
        yb.as_str().is_some_and(|y| y.starts_with("stdio:same#")),
        "{yb}"
    );
    // Names alike in the characters an actor keeps collide too, and the suffix is kept.
    let long = "x".repeat(120);
    let mut c = Client::launch_as(client(root, &sessions, true), &long);
    let mut d = Client::launch_as(client(root, &sessions, true), &format!("{long}y"));
    let (yc, yd) = (you(&mut c), you(&mut d));
    assert_eq!(yc, format!("stdio:{}", "x".repeat(100)));
    assert!(yd.as_str().is_some_and(|y| y.contains('#')), "{yd}");
    assert_ne!(yc, yd);
    drop((c, d));
    let entity = a.call("scene_summary", json!({}), true)["entities"][0]
        .as_str()
        .unwrap()
        .to_owned();
    let r = revision(&mut a);
    set_xy(&mut a, &entity, [10.0, 0.0], &r, true);
    let r = revision(&mut b);
    let empty = b.call("undo", json!({"expected_revision": r}), false);
    assert_eq!(empty["code"], "empty_history", "{empty}");
    assert_eq!(xy(&mut b, &entity), json!([10.0, 0.0]));
}

fn lease(c: &mut Client) -> Value {
    c.call("session_info", json!({}), true)
        .get("lease")
        .expect("session_info reports the lease")
        .clone()
}

fn acquire(c: &mut Client) -> Value {
    let result = c.call(
        "session_lease",
        json!({"op":"acquire","dry_run":false}),
        true,
    );
    assert_eq!(result["tier"], "write");
    assert_eq!(result["dry_run"], false);
    let held = &result["lease"];
    assert_eq!(held["path"], MAP);
    assert_eq!(held["mine"], true);
    let id = held["lease_id"].as_str().unwrap().parse::<u64>().unwrap();
    assert_eq!(held["lease_id"], id.to_string());
    assert!((1..=30_000).contains(&held["expires_in_ms"].as_u64().unwrap()));
    held.clone()
}

fn assert_held(error: &Value, held: &Value) {
    assert_eq!(error["code"], "lease_held", "{error}");
    assert_eq!(error["path"], MAP);
    assert_eq!(error["holder"], held["holder"]);
    assert_eq!(error["lease_id"], held["lease_id"]);
    assert!((1..=30_000).contains(&error["expires_in_ms"].as_u64().unwrap()));
    for field in ["message", "expected", "actual", "hint"] {
        assert!(
            error[field].as_str().is_some_and(|s| !s.is_empty()),
            "{error}"
        );
    }
}

fn assert_lease_audit(history: &Value, expected: &[(&str, &str, &Value)]) {
    let events: Vec<_> = history["actions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["tool"] == "session_lease")
        .collect();
    assert_eq!(events.len(), expected.len(), "{events:?}");
    for (event, &(reason, actor, held)) in events.into_iter().zip(expected) {
        assert_eq!(event["command"], format!("session.lease.{reason}"));
        assert_eq!(event["actor"], actor);
        assert_eq!(
            event["tier"],
            if reason == "break" {
                "destructive"
            } else {
                "write"
            }
        );
        assert_eq!(event["path"], MAP);
        assert_eq!(event["holder"], held["holder"]);
        assert_eq!(event["lease_id"], held["lease_id"]);
    }
}

fn assert_map_history_unchanged(before: &Value, after: &Value) {
    for key in [
        "revision",
        "entries",
        "redo_entries",
        "changes",
        "undo_count",
        "redo_count",
    ] {
        assert_eq!(after[key], before[key], "{key}");
    }
}

/// A closed bridge must free its lease well before its thirty-second TTL.
fn wait_for_release(c: &mut Client) {
    let start = Instant::now();
    loop {
        let held = lease(c);
        if held.is_null() {
            return;
        }
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "still leased: {held}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn lease_contention_has_one_winner_even_with_identical_client_names() {
    let project = meadowbrook_copy();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut a = Client::launch_as(client(root, &sessions, true), "same");
    let mut b = Client::launch_as(client(root, &sessions, true), "same");
    let gate = std::sync::Barrier::new(2);
    let attempt = |c: &mut Client| {
        gate.wait();
        c.rpc(
            "tools/call",
            json!({"name":"session_lease","arguments":{"op":"acquire","dry_run":false}}),
        )["result"]
            .clone()
    };
    let (first, second) = std::thread::scope(|s| {
        let pending = s.spawn(|| attempt(&mut a));
        let second = attempt(&mut b);
        (pending.join().unwrap(), second)
    });
    let (won, lost, owner, other) = if first["isError"] == false {
        (first, second, &mut a, &mut b)
    } else {
        (second, first, &mut b, &mut a)
    };
    assert_eq!(won["isError"], false, "{won}");
    assert_eq!(lost["isError"], true, "{lost}");
    let held = &won["structuredContent"]["lease"];
    assert_held(&lost["structuredContent"], held);
    assert_eq!(lease(owner)["mine"], true);
    assert_eq!(lease(other)["mine"], false);
    let denied = other.call(
        "session_lease",
        json!({"op":"release","dry_run":false,"lease_id":held["lease_id"]}),
        false,
    );
    assert_held(&denied, held);
    assert_eq!(lease(owner)["lease_id"], held["lease_id"]);
}

#[test]
fn lease_rehost_rejects_stale_break_and_release_by_the_same_actor() {
    let project = meadowbrook_copy();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let mut first = host(root, &sessions);
    let mut old_client = Client::launch_as(client(root, &sessions, true), "agent");
    let old = acquire(&mut old_client);
    drop(first.0.stdin.take());
    assert!(first.0.wait().unwrap().success());
    assert!(record_in(&sessions).is_none());
    drop(old_client);

    // A newly attached client can replay a request prepared before the host restarted.
    let _second = host(root, &sessions);
    let mut c = Client::launch_as(client(root, &sessions, true), "agent");
    assert_eq!(lease(&mut c), Value::Null);
    let fresh = acquire(&mut c);
    assert_eq!(fresh["holder"], old["holder"]);
    for op in ["break", "release"] {
        let refused = c.call(
            "session_lease",
            json!({"op":op,"dry_run":false,"lease_id":old["lease_id"]}),
            false,
        );
        assert_eq!(refused["code"], "lease_changed", "{refused}");
        let current = lease(&mut c);
        assert_eq!(current["lease_id"], fresh["lease_id"]);
        assert_eq!(current["mine"], true);
    }
    assert_ne!(fresh["lease_id"], old["lease_id"]);
    assert_lease_audit(
        &c.call("history_list", json!({}), true),
        &[("acquire", "stdio:agent", &fresh)],
    );
}

#[test]
fn lease_requires_host_identity_and_canonical_observed_ids() {
    let project = meadowbrook_copy();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut c = Client::launch_as(client(root, &sessions, true), "agent");
    for args in [
        json!({"dry_run":false}),
        json!({"op":"acquire"}),
        json!({"op":"acquire","dry_run":false,"holder":"studio"}),
        json!({"op":"acquire","dry_run":false,"path":MAP}),
        json!({"op":"acquire","dry_run":false,"lease_id":null}),
        json!({"op":"acquire","dry_run":false,"lease_id":"1"}),
        json!({"op":"heartbeat","dry_run":false}),
    ] {
        c.call("session_lease", args, false);
        assert_eq!(lease(&mut c), Value::Null);
    }
    let held = acquire(&mut c);
    for op in ["release", "break"] {
        c.call("session_lease", json!({"op":op,"dry_run":false}), false);
        for id in [
            json!(1),
            json!("+1"),
            json!("01"),
            json!("-1"),
            json!("18446744073709551616"),
        ] {
            c.call(
                "session_lease",
                json!({"op":op,"dry_run":false,"lease_id":id}),
                false,
            );
        }
        assert_eq!(lease(&mut c)["lease_id"], held["lease_id"]);
    }
    assert_lease_audit(
        &c.call("history_list", json!({}), true),
        &[("acquire", "stdio:agent", &held)],
    );
}

#[test]
fn lease_permissions_preview_break_and_release_preserve_dirty_history() {
    let project = meadowbrook_copy();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut a = Client::launch_as(client(root, &sessions, true), "agent-a");
    let mut b = Client::launch_as(client(root, &sessions, true), "agent-b");
    let mut reader = Client::launch_as(client(root, &sessions, false), "reader");
    let bytes = std::fs::read(root.join(MAP)).unwrap();
    let r = revision(&mut a);
    let preview = reader.call(
        "session_lease",
        json!({"op":"acquire","dry_run":true}),
        true,
    );
    assert_eq!(preview["tier"], "write");
    assert_eq!(preview["dry_run"], true);
    let denied = reader.call(
        "session_lease",
        json!({"op":"acquire","dry_run":false}),
        false,
    );
    assert_eq!(denied["code"], "permission_denied");
    assert_eq!(lease(&mut b), Value::Null);
    let held = acquire(&mut a);
    let id = &held["lease_id"];
    assert_eq!(&acquire(&mut a)["lease_id"], id);
    assert_eq!(&lease(&mut reader)["lease_id"], id);
    for op in ["release", "break"] {
        let denied = reader.call(
            "session_lease",
            json!({"op":op,"lease_id":id,"dry_run":false}),
            false,
        );
        assert_eq!(denied["code"], "permission_denied");
    }
    set_xy(&mut a, "2", [14.0, 8.0], &r, true);
    assert_eq!(
        set_xy(&mut a, "2", [9.0, 9.0], &r, false)["code"],
        "revision_conflict"
    );
    let before = b.call("history_list", json!({}), true);
    let r1 = &before["revision"];
    let entry = &before["entries"]["listed"][0]["entry"];
    assert_held(
        &b.call(
            "undo",
            json!({"expected_revision":r1,"entry":entry,"cascade":true}),
            false,
        ),
        &held,
    );
    let preview = b.call(
        "session_lease",
        json!({"op":"break","lease_id":id,"dry_run":true}),
        true,
    );
    assert_eq!(preview["tier"], "destructive");
    assert_eq!(preview["dry_run"], true);
    assert_eq!(&lease(&mut a)["lease_id"], id);
    assert_eq!(
        b.call("history_list", json!({}), true)["actions"],
        before["actions"]
    );
    let broken = b.call(
        "session_lease",
        json!({"op":"break","lease_id":id,"dry_run":false}),
        true,
    );
    assert_eq!(broken["tier"], "destructive");
    assert_eq!(broken["lease"], Value::Null);
    assert_eq!(lease(&mut a), Value::Null);
    // A stale break or release must not touch the next generation, even with the same owner.
    let fresh = acquire(&mut a);
    assert_ne!(fresh["lease_id"], held["lease_id"]);
    for (c, op) in [(&mut a, "release"), (&mut b, "break")] {
        let stale = c.call(
            "session_lease",
            json!({"op":op,"lease_id":id,"dry_run":false}),
            false,
        );
        assert_eq!(stale["code"], "lease_changed", "{stale}");
    }
    for dry_run in [true, false] {
        let released = a.call(
            "session_lease",
            json!({"op":"release","lease_id":fresh["lease_id"],"dry_run":dry_run}),
            true,
        );
        assert_eq!(released["tier"], "write");
        assert_eq!(released["dry_run"], dry_run);
        if dry_run {
            assert_eq!(lease(&mut b)["lease_id"], fresh["lease_id"]);
        } else {
            assert_eq!(released["lease"], Value::Null);
            assert_eq!(lease(&mut b), Value::Null);
        }
    }
    let after = b.call("history_list", json!({}), true);
    assert_map_history_unchanged(&before, &after);
    assert_lease_audit(
        &after,
        &[
            ("acquire", "stdio:agent-a", &held),
            ("break", "stdio:agent-b", &held),
            ("acquire", "stdio:agent-a", &fresh),
            ("release", "stdio:agent-a", &fresh),
        ],
    );
    assert_eq!(b.call("session_info", json!({}), true)["dirty"], true);
    assert_eq!(xy(&mut reader, "2"), json!([14.0, 8.0]));
    assert_eq!(std::fs::read(root.join(MAP)).unwrap(), bytes);
    set_xy(&mut b, "2", [18.0, 9.0], r1, true);
}

#[test]
fn lease_guards_file_rewrites_and_recovery_without_blocking_disjoint_files() {
    use super::rename_references::{differ, tree};
    let project = meadowbrook_copy();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    std::fs::copy(root.join(MAP), root.join("scenes/north.scene.json")).unwrap();
    let mut recovered = engine_scene::SceneDocument::load_from_path(&root.join(MAP)).unwrap();
    recovered.name = "Recovered".to_owned();
    std::fs::write(
        root.join(format!("{MAP}.autosave.json")),
        recovered.to_json_pretty().unwrap(),
    )
    .unwrap();
    let _host = host(root, &sessions);
    let mut a = Client::launch_as(client(root, &sessions, true), "agent-a");
    let mut b = Client::launch_as(client(root, &sessions, true), "agent-b");
    let held = acquire(&mut a);
    let original = tree(root);
    let history = b.call("history_list", json!({}), true);
    let rev = &history["revision"];
    let files = b.call("project_files", json!({}), true);
    for path in [MAP, "scenes"] {
        for dry_run in [true, false] {
            let denial = b.call(
                "project_file_edit",
                json!({"op":"trash","path":path,"expected_revision":rev,"dry_run":dry_run}),
                false,
            );
            assert_eq!(denial["code"], "file_is_shared_map", "{denial}");
            let hint = denial["hint"].as_str().unwrap();
            assert!(
                hint.contains("patina-mcp --host") && !hint.contains("person"),
                "{denial}"
            );
        }
    }
    let guide = b.call("entity_get", json!({"entity":"2"}), true);
    assert_eq!(
        guide["components"]["patina.behavior"]["asset"],
        "behaviors/guide.pscript"
    );

    for (tool, mut args) in [
        (
            "project_file_edit",
            json!({"op":"rename","path":MAP,"new_name":"village"}),
        ),
        (
            "project_file_edit",
            json!({"op":"rename","path":"behaviors/guide.pscript","new_name":"mentor"}),
        ),
        ("scene_recover", json!({})),
    ] {
        args["expected_revision"] = rev.clone();
        args["dry_run"] = json!(true);
        let plan = b.call(tool, args.clone(), true);
        if args["path"] == "behaviors/guide.pscript" {
            assert_eq!(plan["references"], json!(["2"]));
            assert!(plan["maps"].to_string().contains("scenes/north.scene.json"));
        }
        args["dry_run"] = json!(false);
        if args["path"] == MAP {
            // Even the owner must end the lease before replacing the shared path.
            assert_held(&a.call(tool, args.clone(), false), &held);
        }
        assert_held(&b.call(tool, args, false), &held);
        assert!(differ(&original, &tree(root)).is_empty());
        assert_eq!(b.call("project_files", json!({}), true), files);
        assert_eq!(b.call("history_list", json!({}), true), history);
        assert_eq!(b.call("entity_get", json!({"entity":"2"}), true), guide);
        assert_eq!(b.call("session_info", json!({}), true)["dirty"], false);
    }
    let created = b.call(
        "project_file_edit",
        json!({"op":"create","path":"other","expected_revision":rev,"dry_run":false}),
        true,
    );
    assert_eq!(differ(&original, &tree(root)), ["behaviors/other.pscript"]);
    b.call(
        "project_file_edit",
        json!({"op":"undo","expected_revision":created["revision"],"dry_run":false}),
        true,
    );
    assert!(differ(&original, &tree(root)).is_empty());
    assert_eq!(lease(&mut a)["lease_id"], held["lease_id"]);
}

#[test]
fn lease_follows_the_hosted_map_after_release_and_rename() {
    let project = meadowbrook_copy();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut a = Client::launch_as(client(root, &sessions, true), "agent-a");
    let first = acquire(&mut a);
    a.call(
        "session_lease",
        json!({"op":"release","lease_id":first["lease_id"],"dry_run":false}),
        true,
    );
    let rev = revision(&mut a);
    let moved = a.call(
        "project_file_edit",
        json!({"op":"rename","path":MAP,"new_name":"village",
        "expected_revision":rev,"dry_run":false}),
        true,
    );
    let path = "scenes/village.scene.json";
    assert_eq!(moved["scene"], path);
    let next = a.call(
        "session_lease",
        json!({"op":"acquire","dry_run":false}),
        true,
    )["lease"]
        .clone();
    assert_eq!(next["path"], path);
    assert_ne!(first["lease_id"], next["lease_id"]);
    let mut join = command(root, path, true);
    join.env(SESSION_DIR_ENV, &sessions);
    let mut b = Client::launch_as(join, "agent-b");
    assert_eq!(lease(&mut b)["path"], path);
    let undo = a.call(
        "project_file_edit",
        json!({"op":"undo","expected_revision":rev,"dry_run":false}),
        false,
    );
    assert_eq!(undo["code"], "lease_held");
    assert_eq!(undo["path"], path);
    assert!(root.join(path).is_file());
}

#[test]
fn lease_blocks_upgrade_and_restore_and_keeps_ids_distinct_across_reopen() {
    use super::rename_references::tree;
    let project = super::project_upgrade::preview_meadowbrook();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut a = Client::launch_as(client(root, &sessions, true), "agent-a");
    let mut b = Client::launch_as(client(root, &sessions, true), "agent-b");
    let start = a.call("session_info", json!({}), true)["events"].clone();
    let held = acquire(&mut a);
    let original = tree(root);
    let plan = b.call("project_upgrade", json!({"operation":"dry_run"}), true);
    let apply = json!({"operation":"apply","plan_id":plan["plan"]["plan_id"]});
    for c in [&mut a, &mut b] {
        assert_held(&c.call("project_upgrade", apply.clone(), false), &held);
    }
    assert_eq!(tree(root), original);
    a.call(
        "session_lease",
        json!({"op":"release","lease_id":held["lease_id"],"dry_run":false}),
        true,
    );
    // Neither the lease actions nor refused upgrades are map revisions.
    assert_eq!(poll(&mut b, &start), start);
    let applied = b.call("project_upgrade", apply, true);
    let reopened = poll(&mut a, &start);
    assert_eq!(reopened["gap"], "epoch_changed");
    assert_eq!(reopened["entries"], json!([]));
    assert!(root.join("patina.project.json").is_file());
    let upgraded = tree(root);
    let next = acquire(&mut a);
    assert_ne!(next["lease_id"], held["lease_id"]);
    let stale = b.call(
        "session_lease",
        json!({"op":"break","lease_id":held["lease_id"],"dry_run":false}),
        false,
    );
    assert_eq!(stale["code"], "lease_changed");
    let restore = json!({"operation":"restore","record":applied["record"]});
    for c in [&mut a, &mut b] {
        assert_held(&c.call("project_upgrade", restore.clone(), false), &next);
    }
    assert_eq!(tree(root), upgraded);
    a.call(
        "session_lease",
        json!({"op":"release","lease_id":next["lease_id"],"dry_run":false}),
        true,
    );
    b.call("project_upgrade", restore, true);
    assert_eq!(poll(&mut b, &reopened)["gap"], "epoch_changed");
    assert!(!root.join("patina.project.json").exists());
}

// Attach at the bridge's transport boundary to control when the host can drain replies.
fn leased_stream(root: &Path, sessions: &Path) -> BufReader<engine_session::Stream> {
    let request = engine_session::Request {
        write: true,
        execute: false,
        scene: Some(MAP.to_owned()),
    };
    let (mut stream, _) =
        engine_session::attach_in(sessions, &root.canonicalize().unwrap(), &request)
            .unwrap()
            .unwrap();
    for frame in [
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{
            "protocolVersion":"2025-11-25","capabilities":{"experimental":{"patina":{"toolSurface":"legacy"}}},"clientInfo":{"name":"holder","version":"1"}}}),
        json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"session_lease","arguments":{"op":"acquire","dry_run":false}}}),
    ] {
        writeln!(stream, "{frame}").unwrap();
    }
    let mut reader = BufReader::new(stream);
    read_reply(&mut reader, 1);
    let reply = read_reply(&mut reader, 2);
    assert_eq!(
        reply["result"]["structuredContent"]["lease"]["mine"], true,
        "{reply}"
    );
    reader
}

fn read_reply(reader: &mut impl BufRead, id: u32) -> Value {
    let mut line = String::new();
    assert_ne!(
        reader.read_line(&mut line).unwrap(),
        0,
        "missing reply {id}"
    );
    let reply: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(reply["id"], id);
    reply
}

#[test]
fn lease_ends_on_graceful_eof_before_pending_replies_are_drained() {
    let project = meadowbrook_copy();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut b = Client::launch_as(client(root, &sessions, true), "agent-b");
    let mut stream = leased_stream(root, &sessions);
    assert_eq!(lease(&mut b)["holder"], "stdio:holder");
    // Stay below the in-flight request limit while exceeding local answer buffers.
    for id in 3..43 {
        writeln!(
            stream.get_mut(),
            "{}",
            json!({"jsonrpc":"2.0","id":id,"method":"tools/list"})
        )
        .unwrap();
    }
    stream
        .get_mut()
        .write_all(engine_session::END_OF_INPUT)
        .unwrap();
    wait_for_release(&mut b);
    let mine = acquire(&mut b);
    for id in 3..43 {
        assert!(read_reply(&mut stream, id)["result"]["tools"].is_array());
    }
    drop(stream);
    assert_eq!(lease(&mut b)["lease_id"], mine["lease_id"]);
}

// Linux reports a failed peer write after SHUT_RD. Other systems may discard the
// answer successfully or close both directions. The host's injected writer failure
// test in shared.rs covers the disconnect path on all supported transports.
#[cfg(target_os = "linux")]
#[test]
fn lease_ends_on_broken_answer_writer_without_request_eof() {
    let project = meadowbrook_copy();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut b = Client::launch_as(client(root, &sessions, true), "agent-b");
    let mut stream = leased_stream(root, &sessions);
    assert_eq!(lease(&mut b)["holder"], "stdio:holder");
    stream.get_mut().shutdown(std::net::Shutdown::Read).unwrap();
    writeln!(
        stream.get_mut(),
        "{}",
        json!({"jsonrpc":"2.0","id":3,"method":"ping"})
    )
    .unwrap();
    wait_for_release(&mut b);
    acquire(&mut b);
    drop(stream);
}

/// ADR-0014's Scenario B with agent A in Studio's place. The first edits need no lease.
/// B's edit planned at an older revision is refused naming the map and A's entry, and
/// changes nothing; B re-reads, dry-runs and commits; A undoes B's edit by its ID and B undoes
/// A's; the session log names each change; the host's save is the document, with no
/// `external_change`. Revisions near `u64::MAX` are refused plainly.
#[test]
fn scenario_b_two_agents() {
    let project = meadowbrook_copy();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut a = Client::launch_as(client(root, &sessions, true), "agent-a");
    let mut b = Client::launch_as(client(root, &sessions, true), "agent-b");
    let entity = a.call("scene_summary", json!({}), true)["entities"][0]
        .as_str()
        .unwrap()
        .to_owned();
    let original = xy(&mut a, &entity);
    let newest = |c: &mut Client| {
        c.call("history_list", json!({}), true)["entries"]["listed"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .clone()
    };

    // 2. A sets the position at R0.
    let r0 = revision(&mut a);
    set_xy(&mut a, &entity, [10.0, 0.0], &r0, true);
    let r1 = revision(&mut a);
    let h1 = newest(&mut a);
    assert_eq!(h1["actor"], "stdio:agent-a");
    let h1 = h1["entry"].clone();

    // 3. B's edit planned at R0 is refused, and nothing changes.
    let entries_before = b.call("history_list", json!({}), true)["entries"].clone();
    let refused = set_xy(&mut b, &entity, [20.0, 0.0], &r0, false);
    assert_eq!(refused["code"], "revision_conflict", "{refused}");
    assert_eq!(refused["path"], "expected_revision");
    assert_eq!(refused["document"], MAP);
    assert_eq!((&refused["expected"], &refused["actual"]), (&r0, &r1));
    assert_eq!(
        refused["by"],
        json!({"actor": "stdio:agent-a", "entry": h1, "change": "edit"})
    );
    assert!(refused["hint"].as_str().is_some_and(|h| !h.is_empty()));
    assert_eq!(xy(&mut b, &entity), json!([10.0, 0.0]));
    assert_eq!(revision(&mut b), r1);
    assert_eq!(
        b.call("history_list", json!({}), true)["entries"],
        entries_before
    );

    // 4. B re-reads, dry-runs (the revision stays), then commits.
    let r = revision(&mut b);
    b.call(
        "transaction_apply",
        json!({"expected_revision": r, "label": "Move", "dry_run": true, "edits": [
            {"op": "component.set", "entity": entity, "component": "engine.transform",
             "field": "xy", "value": [20.0, 0.0]}]}),
        true,
    );
    assert_eq!(revision(&mut b), r1);
    set_xy(&mut b, &entity, [20.0, 0.0], &r1, true);
    let h2 = newest(&mut b);
    assert_eq!(h2["actor"], "stdio:agent-b");
    let h2 = h2["entry"].clone();
    assert_eq!(xy(&mut a, &entity), json!([20.0, 0.0]), "A sees it at once");

    // 5. A undoes B's entry by its ID.
    let r = revision(&mut a);
    a.call("undo", json!({"expected_revision": r, "entry": h2}), true);
    assert_eq!(xy(&mut b, &entity), json!([10.0, 0.0]));

    // 6. B undoes A's entry: nothing live builds on it now.
    let r = revision(&mut b);
    b.call("undo", json!({"expected_revision": r, "entry": h1}), true);
    assert_eq!(xy(&mut a, &entity), original);

    // 7. The session log names each change, its actor and entry.
    let changes = a.call("history_list", json!({}), true)["changes"]["listed"].clone();
    let got: Vec<Value> = changes
        .as_array()
        .unwrap()
        .iter()
        .map(|c| json!([c["actor"], c["entry"], c["change"]]))
        .collect();
    assert_eq!(
        got,
        [
            json!(["stdio:agent-a", h1, "edit"]),
            json!(["stdio:agent-b", h2, "edit"]),
            json!(["stdio:agent-a", h2, "undo"]),
            json!(["stdio:agent-b", h1, "undo"]),
        ]
    );

    // A revision near u64::MAX is refused plainly, naming it.
    let far = (u64::MAX - 1).to_string();
    let refused = set_xy(&mut a, &entity, [1.0, 1.0], &json!(far), false);
    assert_eq!(refused["code"], "revision_conflict", "{refused}");
    assert_eq!(refused["expected"], far);

    // 8. The host saves: the file is the document, and a second save raises no
    // external_change.
    let r = revision(&mut a);
    a.call("scene_save", json!({"expected_revision": r}), true);
    let saved: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join(MAP)).unwrap()).unwrap();
    assert_eq!(
        saved["entities"][&entity]["components"]["engine.transform"]["xy"],
        original
    );
    let r = revision(&mut b);
    b.call("scene_save", json!({"expected_revision": r}), true);

    // The saved map still has both redo entries. A lease is separate from that history.
    let before = b.call("history_list", json!({}), true);
    assert_eq!(before["redo_count"], 2);
    let bytes = std::fs::read(root.join(MAP)).unwrap();
    let held = acquire(&mut a);
    assert_eq!(held["holder"], "stdio:agent-a");
    let other = lease(&mut b);
    assert_eq!(other["mine"], false);
    assert_eq!(other["lease_id"], held["lease_id"]);
    assert_eq!(xy(&mut b, &entity), original);
    b.call(
        "transaction_apply",
        json!({"expected_revision":r,"label":"Preview","dry_run":true,"edits":[
            {"op":"component.set","entity":entity,"component":"engine.transform",
                "field":"xy","value":[8.0,8.0]}]}),
        true,
    );
    assert_held(&set_xy(&mut b, &entity, [8.0, 8.0], &r, false), &held);
    for (tool, args) in [
        ("session_lease", json!({"op":"acquire","dry_run":false})),
        ("redo", json!({"expected_revision":r,"entry":h1})),
        ("scene_save", json!({"expected_revision":r})),
    ] {
        assert_held(&b.call(tool, args, false), &held);
    }
    drop(a); // Client::drop kills the real bridge without sending an end-of-input frame.
    wait_for_release(&mut b);
    let mine = acquire(&mut b);
    assert_eq!(mine["holder"], "stdio:agent-b");
    assert_ne!(mine["lease_id"], held["lease_id"]);
    let after = b.call("history_list", json!({}), true);
    assert_map_history_unchanged(&before, &after);
    assert_lease_audit(
        &after,
        &[
            ("acquire", "stdio:agent-a", &held),
            ("disconnect", "stdio:agent-a", &held),
            ("acquire", "stdio:agent-b", &mine),
        ],
    );
    assert_eq!(b.call("session_info", json!({}), true)["dirty"], false);
    assert_eq!(xy(&mut b, &entity), original);
    assert_eq!(std::fs::read(root.join(MAP)).unwrap(), bytes);
}

/// A client's input that ends without a final newline, or holds lines the host answers with a
/// null ID (a parse error, the bridge's own end-of-input line), is answered in full, and the
/// client exits: nothing waits on an answer that cannot be matched, and nothing is cut off.
#[test]
fn every_line_is_answered_however_the_input_ends() {
    use std::io::Read;
    let project = meadowbrook_copy();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut child = client(root, &sessions, false)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    input.write_all(b"garbage\n").unwrap();
    input.write_all(engine_session::END_OF_INPUT).unwrap();
    input
        .write_all(br#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#)
        .unwrap();
    drop(input);
    let start = Instant::now();
    while child.try_wait().unwrap().is_none() {
        if start.elapsed() > Duration::from_secs(20) {
            let _ = child.kill();
            panic!("the client hung after its input ended");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let mut out = String::new();
    child
        .stdout
        .take()
        .unwrap()
        .read_to_string(&mut out)
        .unwrap();
    let answers: Vec<Value> = out
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(answers.len(), 3, "{out}");
    assert_eq!(answers[0]["error"]["code"], -32700);
    assert_eq!(answers[0]["id"], Value::Null);
    assert_eq!(answers[1]["error"]["code"], -32700);
    assert_eq!(answers[2]["id"], 1);
    assert!(answers[2].get("result").is_some(), "{out}");
}

/// `session_info.session` names who shares the map (ADR-0014 Phase 2, presence only): the
/// host, and each connected agent with what it may do here, in the order they connected. An
/// agent that disconnects drops out. A session of its own (`--stdio`) shares with no one.
#[test]
fn agents_see_who_shares_the_map() {
    let project = meadowbrook_copy();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut a = Client::launch_as(client(root, &sessions, true), "agent-a");
    let b = Client::launch_as(client(root, &sessions, false), "agent-b");
    let session = a.call("session_info", json!({}), true)["session"].clone();
    assert_eq!(
        session,
        json!({"host": "patina-mcp", "actors": [
            {"actor": "stdio:agent-a", "kind": "agent", "write": true, "execute": false},
            {"actor": "stdio:agent-b", "kind": "agent", "write": false, "execute": false},
        ]})
    );
    drop(b);
    let start = Instant::now();
    loop {
        let actors = a.call("session_info", json!({}), true)["session"]["actors"].clone();
        if actors.as_array().map(Vec::len) == Some(1) {
            assert_eq!(actors[0]["actor"], "stdio:agent-a");
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "agent-b never dropped out: {actors}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }

    let own = meadowbrook_copy();
    let mut alone = Client::launch(command(own.path(), MAP, true));
    assert_eq!(
        alone.call("session_info", json!({}), true)["gesture_notices"],
        json!([])
    );
    assert_eq!(
        alone.call("session_info", json!({}), true)["session"],
        Value::Null
    );
    assert_eq!(lease(&mut alone), Value::Null);
    let unavailable = alone.call(
        "session_lease",
        json!({"op":"acquire","dry_run":false}),
        false,
    );
    assert_eq!(unavailable["code"], "lease_unavailable");
}

/// A refused transaction says where it met the change that refused it (`conflict_path`, in the
/// history's spelling): the field another agent set, the cell it painted, or, for a delete of
/// the entity it moved, the field. Null when the edits overlap nothing changed since.
/// `docs_search` explains it, and `session_info.session`.
#[test]
fn a_conflict_names_where_the_edits_met_the_change() {
    let project = meadowbrook_copy();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut a = Client::launch_as(client(root, &sessions, true), "agent-a");
    let mut b = Client::launch_as(client(root, &sessions, true), "agent-b");
    let stale = revision(&mut b);
    set_xy(&mut a, "2", [64.0, 64.0], &stale.clone(), true);
    let now = revision(&mut a);
    a.call(
        "transaction_apply",
        json!({"expected_revision": now, "label": "Paint", "dry_run": false,
            "edits": [{"op": "tile.paint", "layer": "Ground", "cell": [3, 3], "tile": 4}]}),
        true,
    );
    let refused = |b: &mut Client, edits: Value| {
        b.call(
            "transaction_apply",
            json!({"expected_revision": stale, "label": "Late", "dry_run": false, "edits": edits}),
            false,
        )
    };
    let moved = refused(
        &mut b,
        json!([{"op": "component.set", "entity": "2", "component": "engine.transform",
            "field": "xy", "value": [0.0, 0.0]}]),
    );
    assert_eq!(moved["code"], "revision_conflict", "{moved}");
    assert_eq!(moved["path"], "expected_revision");
    assert_eq!(
        moved["conflict_path"],
        "/entities/2/components/engine.transform/xy"
    );
    let painted = refused(
        &mut b,
        json!([{"op": "tile.paint", "layer": "Ground", "cell": [3, 3], "tile": 1}]),
    );
    assert_eq!(painted["conflict_path"], "/tile_layers/Ground/cells/3,3");
    let deleted = refused(&mut b, json!([{"op": "entity.delete", "entity": "2"}]));
    assert_eq!(
        deleted["conflict_path"],
        "/entities/2/components/engine.transform/xy"
    );
    let elsewhere = refused(
        &mut b,
        json!([{"op": "tile.paint", "layer": "Ground", "cell": [9, 9], "tile": 1}]),
    );
    assert_eq!(elsewhere["code"], "revision_conflict");
    assert_eq!(elsewhere["conflict_path"], Value::Null, "{elsewhere}");
    assert_eq!(elsewhere.get("conflict_path_complete"), None);
    // A batch over the edit cap is not compared: its null is not a proof.
    let cells: Vec<Value> = (0..=256)
        .map(|x| json!({"op": "tile.paint", "layer": "Ground", "cell": [x, 40], "tile": 1}))
        .collect();
    let over = refused(&mut b, Value::Array(cells));
    assert_eq!(over["code"], "revision_conflict", "{over}");
    assert_eq!(over["conflict_path"], Value::Null);
    assert_eq!(over["conflict_path_complete"], false);

    for (query, output) in [
        ("conflict_path", "conflict_path"),
        ("who shares", "session"),
        ("gesture_notices", "gesture_notices"),
    ] {
        let hits = b.call("docs_search", json!({"query": query}), true)["matches"].clone();
        assert!(
            hits.as_array()
                .unwrap()
                .iter()
                .any(|h| h["output"] == output),
            "{query}: {hits}"
        );
    }
}

fn poll(c: &mut Client, previous: &Value) -> Value {
    c.call(
        "session_info",
        json!({"epoch":previous["epoch"],"since":previous["cursor"]}),
        true,
    )["events"]
        .clone()
}

#[test]
fn event_cursor_survives_reconnect_and_orders_two_agents_edits_undo_and_redo() {
    let project = meadowbrook_copy();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let mut first = host(root, &sessions);
    let mut a = Client::launch_as(client(root, &sessions, true), "alice");
    let mut b = Client::launch_as(client(root, &sessions, true), "bob");
    let snapshot = a.call("session_info", json!({}), true);
    let start = &snapshot["events"];
    assert_eq!(start["cursor"], "0");
    assert_eq!(poll(&mut b, start), *start);
    let rev = &snapshot["revision"];
    let edit = set_xy(&mut a, "2", [320.0, 48.0], rev, true);
    set_xy(&mut b, "2", [321.0, 48.0], rev, false);
    let seen = poll(&mut b, start);
    assert_eq!(seen["cursor"], "1");
    assert!(seen["gap"].is_null());
    let event = &seen["entries"][0];
    assert_eq!(event["kind"], "edit");
    assert_eq!(event["actor"], "stdio:alice");
    assert_eq!(event["revision"], edit["revision"]);
    assert_eq!(event["entry"], edit["entry"]);
    assert!(event["entry"].is_string());
    assert_eq!(poll(&mut a, start), seen, "polling never consumes events");
    // A validated zero move commits no entry and does not advance either clock.
    let same = b.call(
        "transaction_apply",
        json!({"expected_revision":edit["revision"],
        "label":"Zero move","dry_run":false,
        "edits":[{"op":"entities.move","entities":["2"],"delta":[0.0,0.0]}]}),
        true,
    );
    assert_eq!(same["revision"], edit["revision"]);
    assert_eq!(same["applied"], 0);
    assert_eq!(poll(&mut a, &seen)["entries"], json!([]));
    let undo = b.call(
        "undo",
        json!({"entry":event["entry"],"expected_revision":edit["revision"]}),
        true,
    );
    let redo = b.call(
        "redo",
        json!({"entry":event["entry"],"expected_revision":undo["revision"]}),
        true,
    );
    let edited = set_xy(&mut b, "2", [64.0, 48.0], &redo["revision"], true);
    let after = poll(&mut a, &seen);
    assert_eq!(after["cursor"], "4");
    assert_eq!(after["entries"].as_array().unwrap().len(), 3);
    for (row, (cursor, kind, result)) in after["entries"].as_array().unwrap().iter().zip([
        ("2", "undo", undo),
        ("3", "redo", redo),
        ("4", "edit", edited),
    ]) {
        assert_eq!(row["cursor"], cursor);
        assert_eq!(row["kind"], kind);
        assert_eq!(row["actor"], "stdio:bob");
        assert_eq!(row["revision"], result["revision"]);
        assert_eq!(row["entry"], result["entry"]);
    }
    drop(a);
    drop(b);
    let mut reader = Client::launch_as(client(root, &sessions, false), "reader");
    assert_eq!(poll(&mut reader, &seen), after);
    assert_eq!(poll(&mut reader, &after)["entries"], json!([]));
    drop(first.0.stdin.take());
    assert!(first.0.wait().unwrap().success());
    drop(reader);
    let _second = host(root, &sessions);
    let mut reader = Client::launch_as(client(root, &sessions, false), "reader");
    let reset = poll(&mut reader, start);
    assert_ne!(reset["epoch"], start["epoch"]);
    assert_eq!(reset["gap"], "epoch_changed");
    assert_eq!(reset["entries"], json!([]));
    assert!(poll(&mut reader, &reset)["gap"].is_null());
}

#[test]
fn event_cursor_tracks_only_committed_document_switches() {
    let project = two_maps();
    let root = project.path();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root, &sessions);
    let mut c = Client::launch_as(client(root, &sessions, true), "writer");
    let snap = c.call("session_info", json!({}), true);
    let start = &snap["events"];
    for (path, dry) in [(MAP, false), (SECOND, true)] {
        c.call(
            "project_file_edit",
            open_args(path, &snap["revision"], dry),
            true,
        );
        assert_eq!(poll(&mut c, start), *start);
    }
    let out = c.call(
        "project_file_edit",
        open_args(SECOND, &snap["revision"], false),
        true,
    );
    let back = c.call(
        "project_file_edit",
        open_args(MAP, &out["revision"], false),
        true,
    );
    let events = poll(&mut c, start);
    assert_eq!(events["epoch"], start["epoch"]);
    assert_eq!(events["cursor"], "2");
    assert_eq!(
        events["entries"],
        json!([
            {"kind":"document.open","cursor":"1","actor":"stdio:writer","scene":SECOND,"revision":out["revision"]},
            {"kind":"document.open","cursor":"2","actor":"stdio:writer","scene":MAP,"revision":back["revision"]}
        ])
    );
    assert_eq!(poll(&mut c, &events)["entries"], json!([]));
}

#[test]
fn discovery_is_local_to_the_client_and_never_borrows_another_clients_grant() {
    let root = meadowbrook_copy();
    let dir = tempfile::tempdir().unwrap();
    // The host creates a private folder even when the test runner's umask is permissive.
    let sessions = dir.path().join("sessions");
    let _host = host(root.path(), &sessions);
    let mut legacy = Client::launch_as(client(root.path(), &sessions, true), "writer");
    let mut reader =
        Client::with_capabilities(client(root.path(), &sessions, false), "reader", json!({}));
    let listed = legacy.rpc("tools/list", json!({}));
    assert!(
        listed["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["name"] == "scene_save")
    );
    let page = reader.rpc("tools/list", json!({}));
    assert_eq!(page["result"]["tools"].as_array().unwrap().len(), 8);
    assert_eq!(
        reader.call("tool_search", json!({"name":"scene_save"}), true)["total"],
        0
    );
    let writer_entry = legacy.call("tool_search", json!({"name":"transaction_apply"}), true);
    assert_eq!(
        writer_entry["matches"][0]["annotations"]["destructiveHint"],
        true
    );
    let reader_entry = reader.call("tool_search", json!({"name":"transaction_apply"}), true);
    assert_eq!(
        reader_entry["matches"][0]["annotations"]["readOnlyHint"],
        true
    );
    assert_eq!(
        reader.call("scene_save", json!({"expected_revision":"0"}), false)["code"],
        "permission_denied"
    );
    assert_eq!(revision(&mut legacy), revision(&mut reader));
}
