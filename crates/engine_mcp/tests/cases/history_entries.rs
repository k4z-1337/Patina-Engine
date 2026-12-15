//! History entries over MCP (ADR-0014 (g), Phase 0): each undo and redo entry has a
//! session-wide ID (a decimal string), the actor that made it and the paths it touched, and
//! keeps its ID through undo and redo.
use super::{Client, command, meadowbrook::meadowbrook_copy};
use serde_json::{Value, json};

const MAP: &str = "scenes/meadowbrook.scene.json";

fn history(c: &mut Client) -> Value {
    c.call("history_list", json!({}), true)
}

fn tx(c: &mut Client, label: &str, edits: Value) -> Value {
    let rev = history(c)["revision"].clone();
    c.call(
        "transaction_apply",
        json!({"expected_revision":rev,"label":label,"dry_run":false,"edits":edits}),
        true,
    )
}

#[test]
fn entries_have_ids_actors_and_touched_paths_through_undo_and_redo() {
    let project = meadowbrook_copy();
    let mut c = Client::launch(command(project.path(), MAP, true));
    let spawned = tx(
        &mut c,
        "Add a rock",
        json!([{"op":"entity.spawn","position":[3.0,4.0],"name":"Rock"}]),
    );
    let rock = spawned["created_entities"][0].as_str().unwrap().to_owned();
    let tile = c.call("tile_get", json!({"layer":"Ground","cell":[2,-3]}), true);
    let other = if tile["tile"] == 1 { 2 } else { 1 };
    let named = tx(
        &mut c,
        "Name the rock",
        json!([
            {"op":"component.set","entity":rock,"component":"engine.name","field":"value","value":"Boulder"},
            {"op":"tile.paint","layer":"Ground","cell":[2,-3],"tile":other}
        ]),
    );
    let (first, second) = (
        spawned["entry"].as_str().unwrap().to_owned(),
        named["entry"].as_str().unwrap().to_owned(),
    );
    assert!(second.parse::<u64>().unwrap() > first.parse::<u64>().unwrap());

    let h = history(&mut c);
    let actor = h["actions"][0]["actor"].clone();
    assert!(actor.as_str().unwrap().starts_with("stdio"), "{actor}");
    assert_eq!(h["entries"]["omitted"], 0);
    assert_eq!(
        h["entries"]["listed"],
        json!([
            {"entry":first,"actor":actor,"label":"Add a rock","touched":[format!("/entities/{rock}")]},
            {"entry":second,"actor":actor,"label":"Name the rock","touched":[
                format!("/entities/{rock}/components/engine.name/value"),
                "/tile_layers/Ground/cells/2,-3"]}
        ]),
        "{h}"
    );
    assert_eq!(h["redo_entries"]["listed"], json!([]));

    // A batch whose every edit changes nothing records no entry, and says so.
    let same = tx(
        &mut c,
        "Paint it again",
        json!([{"op":"tile.paint","layer":"Ground","cell":[2,-3],"tile":other}]),
    );
    assert_eq!(
        (&same["applied"], &same["entry"]),
        (&json!(0), &Value::Null),
        "{same}"
    );
    let h = history(&mut c);
    assert_eq!(h["entries"]["listed"].as_array().unwrap().len(), 2);

    let undone = c.call("undo", json!({"expected_revision":h["revision"]}), true);
    assert_eq!(undone["entry"], second);
    let h = history(&mut c);
    assert_eq!(h["entries"]["listed"].as_array().unwrap().len(), 1);
    assert_eq!(h["redo_entries"]["listed"][0]["entry"], second);
    let redone = c.call("redo", json!({"expected_revision":h["revision"]}), true);
    assert_eq!(
        redone["entry"], second,
        "an entry keeps its ID through undo and redo"
    );
    assert_eq!(history(&mut c)["entries"]["listed"][1]["entry"], second);
}
