//! `layer.tileset.set` over MCP: the serializable form of Studio's Set tileset, discovered in
//! `transaction_apply`'s schema, previewed, applied, refused plainly, undone, and saved to the
//! same map bytes Studio's Set tileset saves.
use super::{Client, command, meadowbrook::meadowbrook_copy};
use serde_json::{Value, json};
use std::fs;

const MAP: &str = "scenes/meadowbrook.scene.json";

fn revision(c: &mut Client) -> Value {
    c.call("history_list", json!({}), true)["revision"].clone()
}

fn set(c: &mut Client, layer: &str, path: Value, dry_run: bool, ok: bool) -> Value {
    let rev = revision(c);
    c.call(
        "transaction_apply",
        json!({"expected_revision":rev,"label":"Set layer tileset","dry_run":dry_run,
            "edits":[{"op":"layer.tileset.set","layer":layer,"path":path}]}),
        ok,
    )
}

#[test]
fn an_agent_sets_a_layer_s_tileset_as_studio_does() {
    let project = meadowbrook_copy();
    let mut c = Client::launch(command(project.path(), MAP, true));
    let tools = c.rpc("tools/list", json!({}))["result"]["tools"].clone();
    let tx = tools
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "transaction_apply")
        .unwrap();
    assert!(tx["inputSchema"].to_string().contains("layer.tileset.set"));
    let hits = c.call("docs_search", json!({"query":"tileset"}), true)["matches"].clone();
    assert!(
        hits.as_array()
            .unwrap()
            .iter()
            .any(|h| h["tool"] == "transaction_apply")
    );
    // docs_search reads the op names a schema gives, not its JSON-Schema keywords.
    let by_op =
        c.call("docs_search", json!({"query":"layer.tileset.set"}), true)["matches"].clone();
    assert!(
        by_op
            .as_array()
            .unwrap()
            .iter()
            .any(|h| h["tool"] == "transaction_apply"),
        "{by_op}"
    );
    let keyword =
        c.call("docs_search", json!({"query":"additionalproperties"}), true)["matches"].clone();
    assert!(
        !keyword
            .as_array()
            .unwrap()
            .iter()
            .any(|h| h["tool"].is_string()),
        "{keyword}"
    );

    let preview = set(&mut c, "Ground", json!("../tiles/ground.png"), true, true);
    assert_eq!(preview["changes"][0]["before"], Value::Null, "{preview}");
    assert_eq!(revision(&mut c), "0", "a dry run changes nothing");

    // Refused plainly, with nothing changed and the field the agent sent named with its value:
    // an IntGrid or unknown layer, a misspelled or escaping path.
    for (layer, path, field) in [
        ("Collision", json!("../tiles/ground.png"), "layer"),
        ("Nowhere", json!("../tiles/ground.png"), "layer"),
        ("Ground", json!("../tiles/ground.jpg"), "path"),
        ("Ground", json!(""), "path"),
        ("Ground", json!("/tiles/ground.png"), "path"),
        ("Ground", json!("..\\tiles\\ground.png"), "path"),
        ("Ground", json!("../../outside.png"), "path"),
    ] {
        let refused = set(&mut c, layer, path.clone(), false, false);
        assert_eq!(refused["code"], "invalid_edit", "{layer} {path}: {refused}");
        assert_eq!(refused["path"], format!("edits[0].{field}"), "{refused}");
        let sent = if field == "layer" { json!(layer) } else { path };
        assert_eq!(refused["got"], sent, "{refused}");
    }
    // `path` is required: leaving it out is refused, never read as clearing the tileset.
    let rev = revision(&mut c);
    let missing = c.call(
        "transaction_apply",
        json!({"expected_revision":rev,"label":"Set layer tileset","dry_run":false,
            "edits":[{"op":"layer.tileset.set","layer":"Ground"}]}),
        false,
    );
    assert_eq!(missing["code"], "invalid_arguments", "{missing}");
    assert_eq!(revision(&mut c), "0");

    let applied = set(&mut c, "Ground", json!("../tiles/ground.png"), false, true);
    assert_eq!(applied["applied"], 1);
    let h = c.call("history_list", json!({}), true);
    assert_eq!(
        h["entries"]["listed"][0]["touched"],
        json!(["/tile_layers/Ground/tileset"])
    );
    let again = set(&mut c, "Ground", json!("../tiles/ground.png"), false, true);
    assert_eq!(
        (&again["applied"], &again["entry"]),
        (&json!(0), &Value::Null),
        "setting the same tileset records nothing"
    );

    let rev = revision(&mut c);

    c.call("undo", json!({"expected_revision": rev}), true);
    let undone = set(&mut c, "Ground", json!(null), true, true);
    assert_eq!(
        undone["changes"],
        json!([]),
        "undo cleared it again: {undone}"
    );
    let rev = revision(&mut c);
    c.call("redo", json!({"expected_revision": rev}), true);
    let rev = revision(&mut c);
    c.call("scene_save", json!({"expected_revision": rev}), true);
    drop(c);

    // Studio's Set tileset on another copy saves the same map.
    let studio_copy = meadowbrook_copy();
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(studio_copy.path()).unwrap();
    studio
        .open_scene_from(&studio_copy.path().join(MAP))
        .unwrap();
    studio.active_layer = "Ground".into();
    studio.set_layer_tileset("../tiles/ground.png").unwrap();
    assert_eq!(
        studio.undo.entries().last().unwrap().touched,
        ["/tile_layers/Ground/tileset"]
    );
    studio.save_scene().unwrap();
    assert_eq!(
        fs::read_to_string(studio_copy.path().join(MAP)).unwrap(),
        fs::read_to_string(project.path().join(MAP)).unwrap()
    );
}
