//! Authored game projection uses the reflected scene commands over stdio and --batch.
use super::{
    Client,
    meadowbrook::{meadowbrook_copy, open},
    revision,
};
use serde_json::{Value, json};
use std::{fs, process::Command};

const MAP: &str = "scenes/meadowbrook.scene.json";
const FIELD: &str = "game_projection";
const ISO: &str = "isometric_2_to_1";
const PATH: &str = "/properties/game_projection";

fn read(c: &mut Client) -> Value {
    c.call("scene_properties", json!({}), true)
}

fn set(dry_run: bool) -> Value {
    json!({"expected_revision":"0", "label":"Play in diamond projection", "dry_run":dry_run,
        "edits":[{"op":"scene.property.set","field":FIELD,"value":ISO}]})
}

#[test]
fn reflected_projection_is_discoverable_atomic_audited_and_undoable() {
    let project = meadowbrook_copy();
    let mut reader = open(project.path(), false);
    let initial = read(&mut reader);
    assert!(initial["properties"].get(FIELD).is_none());
    let spec = initial["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["key"] == FIELD)
        .unwrap();
    assert_eq!(spec["schema"]["enum"], json!(["orthogonal", ISO]));
    assert!(spec["description"].as_str().unwrap().contains("orthogonal"));
    let docs = reader.call("docs_search", json!({"query": FIELD}), true);
    assert!(
        docs["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|hit| hit["component"] == "scene.properties" && hit["field"] == FIELD)
    );
    let preview = reader.call("transaction_apply", set(true), true);
    assert_eq!(preview["revision"], "0");
    assert_eq!(
        reader.call("transaction_apply", set(false), false)["code"],
        "permission_denied"
    );
    assert_eq!(read(&mut reader), initial);
    drop(reader);

    let mut c = open(project.path(), true);
    let mut bad = set(false);
    bad["edits"]
        .as_array_mut()
        .unwrap()
        .push(json!({"op":"scene.property.set","field":FIELD,"value":"diamond"}));
    let error = c.call("transaction_apply", bad, false);
    assert_eq!(error["code"], "invalid_edit");
    assert_eq!(error["path"], "edits[1].scene.properties.game_projection");
    assert_eq!(error["expected"]["enum"], spec["schema"]["enum"]);
    assert_eq!(error["got"], "diamond");
    assert_eq!(c.call("transaction_apply", set(true), true), preview);
    assert_eq!(read(&mut c), initial);
    assert_eq!(c.call("history_list", json!({}), true)["undo_count"], 0);

    let applied = c.call("transaction_apply", set(false), true);
    assert_eq!(applied["revision"], "1");
    assert_eq!(read(&mut c)["properties"][FIELD], ISO);
    assert_eq!(c.call("scene_validate", json!({}), true)["errors"], 0);
    let stale = c.call("transaction_apply", set(false), false);
    assert_eq!(stale["code"], "revision_conflict");
    assert_eq!(stale["conflict_path"], PATH);
    let history = c.call("history_list", json!({}), true);
    let entry = &history["entries"]["listed"][0];
    assert_eq!(entry["actor"], "stdio:test-studio");
    assert_eq!(entry["entry"], applied["entry"]);
    assert_eq!(entry["touched"], json!([PATH]));
    assert_eq!(entry["actor"], history["actions"][0]["actor"]);
    assert_eq!(history["actions"][0]["tool"], "transaction_apply");

    c.call(
        "transaction_apply",
        json!({"expected_revision":"1","dry_run":false,
        "label":"Use default projection","edits":[{"op":"scene.property.remove","field":FIELD}]}),
        true,
    );
    assert!(read(&mut c)["properties"].get(FIELD).is_none());
    c.call("undo", revision(2), true);
    assert_eq!(read(&mut c)["properties"][FIELD], ISO);
    c.call("redo", revision(3), true);
    assert!(read(&mut c)["properties"].get(FIELD).is_none());
}

#[test]
fn version_two_preserves_edits_until_the_reviewed_upgrade_then_saves_and_reopens() {
    const OLD: &[u8] = include_bytes!(
        "../../../../testdata/upgrade/constructed/game-projection-v2/scenes/meadowbrook.scene.json"
    );
    let project = meadowbrook_copy();
    let path = project.path().join(MAP);
    fs::write(&path, OLD).unwrap();
    let mut c = open(project.path(), true);
    c.call("transaction_apply", set(false), true);
    let error = c.call("scene_save", revision(1), false);
    assert_eq!(error["code"], "upgrade_required");
    assert_eq!(error["path"], PATH);
    assert_eq!(error["expected"], "schema_version >= 3");
    assert_eq!(error["got"], 2);
    let hint = error["hint"].as_str().unwrap();
    assert!(
        hint.contains("project_upgrade") && !hint.contains("choose entity"),
        "{hint}"
    );
    assert_eq!(read(&mut c)["properties"][FIELD], ISO);
    assert_eq!(c.call("session_info", json!({}), true)["dirty"], true);
    assert_eq!(fs::read(&path).unwrap(), OLD);

    c.call("undo", revision(1), true);
    c.call("scene_save", revision(2), true);
    let saved = fs::read(&path).unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&saved).unwrap(),
        serde_json::from_slice::<Value>(OLD).unwrap()
    );
    let dry = c.call("project_upgrade", json!({"operation":"dry_run"}), true);
    assert!(dry["report_text"].as_str().unwrap().contains("orthogonal"));
    assert_eq!(fs::read(&path).unwrap(), saved);
    let done = c.call(
        "project_upgrade",
        json!({"operation":"apply","plan_id":dry["plan"]["plan_id"]}),
        true,
    );
    assert_eq!(done["files"], json!([MAP]));
    assert_eq!(
        fs::read(
            project
                .path()
                .join(done["backup"].as_str().unwrap())
                .join("before")
                .join(MAP)
        )
        .unwrap(),
        saved
    );
    assert!(read(&mut c)["properties"].get(FIELD).is_none());
    c.call("transaction_apply", set(false), true);
    c.call("scene_save", revision(1), true);
    drop(c);

    let mut reopened = open(project.path(), false);
    assert_eq!(read(&mut reopened)["properties"][FIELD], ISO);
    assert_eq!(
        serde_json::from_slice::<Value>(&fs::read(path).unwrap()).unwrap()["schema_version"],
        engine_scene::SCENE_SCHEMA_VERSION
    );
}

#[test]
fn batch_and_stdio_write_identical_game_projection_bytes() {
    let project = meadowbrook_copy();
    let commands = project.path().join("commands.json");
    fs::write(
        &commands,
        json!([
            {"name":"transaction_apply","arguments":set(true)},
            {"name":"transaction_apply","arguments":set(false)},
            {"name":"history_list","arguments":{}},
            {"name":"scene_save","arguments":revision(1)}
        ])
        .to_string(),
    )
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_patina-mcp"))
        .args(["--batch", "--write", "--project"])
        .arg(project.path())
        .args(["--scene", MAP])
        .stdin(fs::File::open(commands).unwrap())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let results: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(results[2]["actions"][0]["actor"], "batch");
    let twin = meadowbrook_copy();
    let mut c = open(twin.path(), true);
    assert_eq!(results[0], c.call("transaction_apply", set(true), true));
    c.call("transaction_apply", set(false), true);
    c.call("scene_save", revision(1), true);
    assert_eq!(
        fs::read(project.path().join(MAP)).unwrap(),
        fs::read(twin.path().join(MAP)).unwrap()
    );
    assert_eq!(
        read(&mut open(project.path(), false))["properties"][FIELD],
        ISO
    );
}
