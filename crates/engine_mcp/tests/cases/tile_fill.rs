//! `tile.fill` over MCP: Studio's Fill tool as one serializable edit. A fill paints up to a
//! 32 × 32 window, past the 256 `tile.paint` edits one transaction takes, and undoes as one entry.
use super::{Client, command, meadowbrook::meadowbrook_copy};
use serde_json::{Value, json};
use std::fs;

const MAP: &str = "scenes/meadowbrook.scene.json";
/// Far from Meadowbrook's painted ground: every cell of the fill window is empty (tile 0).
const OPEN: [i32; 2] = [1000, 1000];

fn revision(c: &mut Client) -> Value {
    c.call("history_list", json!({}), true)["revision"].clone()
}

fn tx(c: &mut Client, edits: Value, dry_run: bool, ok: bool) -> Value {
    let rev = revision(c);
    c.call(
        "transaction_apply",
        json!({"expected_revision":rev,"label":"Fill","dry_run":dry_run,"edits":edits}),
        ok,
    )
}

fn tile(c: &mut Client, cell: [i32; 2]) -> Value {
    c.call("tile_get", json!({"layer":"Ground","cell":cell}), true)["tile"].clone()
}

#[test]
fn an_agent_fills_past_the_batch_cap_as_studio_does() {
    let project = meadowbrook_copy();
    let mut c = Client::launch(command(project.path(), MAP, true));
    let hits = c.call("docs_search", json!({"query":"tile.fill"}), true)["matches"].clone();
    assert!(
        hits.as_array()
            .unwrap()
            .iter()
            .any(|h| h["tool"] == "transaction_apply"),
        "{hits}"
    );

    // The window's 1024 cells as single paints are over the cap and refused whole.
    let paints: Vec<_> = (0..32)
        .flat_map(|dx| (0..32).map(move |dy| (dx, dy)))
        .map(|(dx, dy)| json!({"op":"tile.paint","layer":"Ground","cell":[985+dx,985+dy],"tile":3}))
        .collect();
    assert_eq!(
        tx(&mut c, json!(paints), false, false)["code"],
        "invalid_transaction"
    );

    let fill = json!([{"op":"tile.fill","layer":"Ground","cell":OPEN,"tile":3}]);
    let preview = tx(&mut c, fill.clone(), true, true);
    assert_eq!(preview["changes"][0]["before"], 0, "{preview}");
    assert_eq!(tile(&mut c, OPEN), 0, "a dry run paints nothing");

    let unknown = tx(
        &mut c,
        json!([{"op":"tile.fill","layer":"Nowhere","cell":OPEN,"tile":3}]),
        false,
        false,
    );
    assert_eq!(
        (&unknown["code"], &unknown["path"], &unknown["got"]),
        (
            &json!("invalid_edit"),
            &json!("edits[0].layer"),
            &json!("Nowhere")
        ),
        "{unknown}"
    );
    let missing = tx(
        &mut c,
        json!([{"op":"tile.fill","layer":"Ground","cell":OPEN}]),
        false,
        false,
    );
    assert_eq!(missing["code"], "invalid_arguments", "{missing}");
    assert_eq!(revision(&mut c), "0");

    let applied = tx(&mut c, fill.clone(), false, true);
    assert_eq!(applied["applied"], 1, "{applied}");
    // The window: 15 cells behind the start and 16 past it, along each axis.
    for (cell, painted) in [
        ([985, 985], 3),
        ([1016, 1016], 3),
        ([984, 1000], 0),
        ([1017, 1000], 0),
    ] {
        assert_eq!(tile(&mut c, cell), painted, "{cell:?}");
    }
    let entry = &c.call("history_list", json!({}), true)["entries"]["listed"][0];
    assert_eq!(entry["label"], "Fill");
    assert_eq!(
        u64::try_from(entry["touched"].as_array().unwrap().len()).unwrap()
            + entry["touched_omitted"].as_u64().unwrap(),
        32 * 32
    );
    let again = tx(&mut c, fill, false, true);
    assert_eq!(
        (&again["applied"], &again["entry"]),
        (&json!(0), &Value::Null),
        "a fill whose start already holds the tile records nothing"
    );

    let rev = revision(&mut c);
    c.call("undo", json!({"expected_revision": rev}), true);
    assert_eq!(
        (tile(&mut c, [985, 985]), tile(&mut c, OPEN)),
        (json!(0), json!(0))
    );
    let rev = revision(&mut c);
    c.call("redo", json!({"expected_revision": rev}), true);
    assert_eq!(tile(&mut c, [1016, 1016]), 3);

    // A fill of the map's own painted ground, from Studio's Fill tool and from MCP.
    let start = [2, -3];
    let ground = tile(&mut c, start);
    let other = if ground == 4 { 5 } else { 4 };
    tx(
        &mut c,
        json!([{"op":"tile.fill","layer":"Ground","cell":start,"tile":other}]),
        false,
        true,
    );
    let rev = revision(&mut c);
    c.call("scene_save", json!({"expected_revision": rev}), true);
    drop(c);

    let studio_copy = meadowbrook_copy();
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(studio_copy.path()).unwrap();
    studio
        .open_scene_from(&studio_copy.path().join(MAP))
        .unwrap();
    studio.active_layer = "Ground".into();
    studio.selected_tile_id = 3;
    assert_eq!(studio.flood_fill_at(OPEN.into()).unwrap(), 32 * 32);
    studio.selected_tile_id = other;
    assert!(studio.flood_fill_at(start.into()).unwrap() > 1);
    assert_eq!(studio.flood_fill_at(start.into()).unwrap(), 0);
    assert_eq!(
        studio.undo.entries().len(),
        2,
        "a no-op fill records nothing"
    );
    studio.save_scene().unwrap();
    assert_eq!(
        fs::read_to_string(studio_copy.path().join(MAP)).unwrap(),
        fs::read_to_string(project.path().join(MAP)).unwrap()
    );
}
