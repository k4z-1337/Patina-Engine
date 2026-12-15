//! One spelling per kind of actor, wherever an action is recorded (ADR-0014 Phase 0): an MCP
//! client over stdio is `stdio:<client name>`, a batch command file is `batch`, and Studio is
//! `studio`. The audit, history entries, project-creation history and upgrade records all use
//! the same spelling, before and after a reopen.
use super::{Client, project_upgrade::preview_meadowbrook};
use serde_json::{Value, json};
use std::{
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

/// Runs `calls` as a `patina-mcp --batch` command file, returning each call's result.
fn batch(root: &Path, scene: Option<&str>, calls: &Value) -> Vec<Value> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_patina-mcp"));
    cmd.arg("--batch").arg("--project").arg(root).arg("--write");
    if let Some(scene) = scene {
        cmd.arg("--scene").arg(scene);
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(calls.to_string().as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn a_batch_run_is_batch_on_a_map_and_after_an_upgrade_reopens_it() {
    let project = super::meadowbrook::meadowbrook_copy();
    let out = batch(
        project.path(),
        Some("scenes/meadowbrook.scene.json"),
        &json!([
            {"name":"transaction_apply","arguments":{"expected_revision":"0","label":"Add a rock",
                "dry_run":false,"edits":[{"op":"entity.spawn","position":[1.0,2.0],"name":"Rock"}]}},
            {"name":"history_list","arguments":{}}
        ]),
    );
    assert_eq!(out[1]["actions"][0]["actor"], "batch", "{}", out[1]);
    assert_eq!(out[1]["entries"]["listed"][0]["actor"], "batch");

    let preview = preview_meadowbrook();
    let out = batch(
        preview.path(),
        None,
        &json!([{"name":"project_upgrade","arguments":{"operation":"dry_run"}}]),
    );
    let plan = out[0]["plan"]["plan_id"].clone();
    let out = batch(
        preview.path(),
        None,
        &json!([
            {"name":"project_upgrade","arguments":{"operation":"apply","plan_id":plan}},
            {"name":"project_upgrade","arguments":{"operation":"history"}},
            {"name":"history_list","arguments":{}}
        ]),
    );
    assert_eq!(out[1]["upgrades"][0]["actor"], "batch", "{}", out[1]);
    assert_eq!(out[2]["actions"][0]["actor"], "batch", "{}", out[2]);
}

#[test]
fn an_mcp_client_is_stdio_client_when_it_creates_a_project_too() {
    let parent = tempfile::tempdir().unwrap();
    let root = parent.path().join("fresh");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_patina-mcp"));
    cmd.arg("--stdio")
        .arg("--project")
        .arg(&root)
        .arg("--write");
    let mut c = Client::launch(cmd);
    let created = c.call(
        "project_create",
        json!({"expected_revision":"0","project":{"name":"Paper town","tile_size":12},"dry_run":false}),
        true,
    );
    assert_eq!(
        created["audit"][0]["actor"], "stdio:test-studio",
        "{created}"
    );
}
