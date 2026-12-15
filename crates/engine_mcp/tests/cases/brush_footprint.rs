//! Studio's 3 × 3 brush and its stamp paste are `tile.paint` edits run together: the same map
//! bytes as an agent's batch of those edits, one undo entry per stroke.
use super::{Client, command, meadowbrook::meadowbrook_copy};
use serde_json::{Value, json};
use std::fs;

const MAP: &str = "scenes/meadowbrook.scene.json";

fn revision(c: &mut Client) -> Value {
    c.call("history_list", json!({}), true)["revision"].clone()
}

#[test]
fn a_studio_brush_stroke_saves_what_an_agent_s_paints_save() {
    // Two frames of a 3 × 3 brush at (40, 40) and (41, 40), then a 2 × 1 stamp at (60, 60).
    let mut cells = std::collections::BTreeMap::new();
    for (cx, cy) in [(40, 40), (41, 40)] {
        for dy in -1..=1 {
            for dx in -1..=1 {
                cells.insert((cx + dx, cy + dy), 6);
            }
        }
    }
    cells.insert((60, 60), 6);
    cells.insert((61, 60), 7);

    let project = meadowbrook_copy();
    let mut c = Client::launch(command(project.path(), MAP, true));
    let edits: Vec<_> = cells
        .iter()
        .map(
            |(&(x, y), &tile)| json!({"op":"tile.paint","layer":"Ground","cell":[x,y],"tile":tile}),
        )
        .collect();
    let rev = revision(&mut c);
    c.call(
        "transaction_apply",
        json!({"expected_revision":rev,"label":"Paint","dry_run":false,"edits":edits}),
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
    studio.brush_footprint = 3;
    studio.selected_tile_id = 6;
    for x in [40, 41] {
        studio
            .paint_tile_at(glam::IVec2::new(x, 40), Some(11))
            .unwrap();
    }
    let stroke: Vec<_> = studio.undo.entries().collect();
    assert_eq!(stroke.len(), 1, "one stroke is one entry");
    assert_eq!(stroke[0].label, "Paint Tiles (Ground)");
    assert_eq!(stroke[0].touched.len(), 12, "{:?}", stroke[0].touched);
    drop(stroke);
    // A stamp copied from two cells painted 6 and 7 elsewhere, pasted at (60, 60).
    let layer = studio.doc.layer_mut("Ground").unwrap();
    let source = glam::IVec2::new(-500, -500);
    let originals = [
        layer.get_tile(source),
        layer.get_tile(source + glam::IVec2::X),
    ];
    layer.set_tile(source, 6).unwrap();
    layer.set_tile(source + glam::IVec2::X, 7).unwrap();
    studio
        .copy_tile_stamp(source, source + glam::IVec2::X)
        .unwrap();
    let layer = studio.doc.layer_mut("Ground").unwrap();
    layer.set_tile(source, originals[0]).unwrap();
    layer
        .set_tile(source + glam::IVec2::X, originals[1])
        .unwrap();
    studio
        .paint_tile_at(glam::IVec2::new(60, 60), Some(12))
        .unwrap();
    assert_eq!(studio.undo.entries().len(), 2);
    studio.save_scene().unwrap();
    assert_eq!(
        fs::read_to_string(studio_copy.path().join(MAP)).unwrap(),
        fs::read_to_string(project.path().join(MAP)).unwrap()
    );
}
