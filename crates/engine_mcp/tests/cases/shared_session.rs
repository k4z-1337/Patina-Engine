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
        .get("lease").expect("session_info reports the lease").clone()
}

fn acquire(c: &mut Client) -> Value {
    let result = c.call("session_lease", json!({"op":"acquire","dry_run":false}), true);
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
        assert!(error[field].as_str().is_some_and(|s| !s.is_empty()), "{error}");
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
        assert!(start.elapsed() < Duration::from_secs(10), "still leased: {held}");
        std::thread::sleep(Duration::from_millis(10));
    }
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
    for key in ["revision", "entries", "redo_entries", "changes", "undo_count", "redo_count"] {
        assert_eq!(after[key], before[key], "{key}");
    }
    assert_eq!(b.call("session_info", json!({}), true)["dirty"], false);
    assert_eq!(xy(&mut b, &entity), original);
    assert_eq!(std::fs::read(root.join(MAP)).unwrap(), bytes);
}

/// A client's input that ends without a final newline, or holds lines the host answers with a
/// null ID (a parse error, the bridge's own end-of-input line), is answered in full, and the
/// client exits: nothing waits on an answer that cannot be matched, and nothing is cut off.
#[test]
fn every_line_is_answered_however_the_input_ends() {
    use std::io::{Read, Write};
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
