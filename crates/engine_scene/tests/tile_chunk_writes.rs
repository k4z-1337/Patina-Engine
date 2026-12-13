//! Writing a tile into a chunk that is not 16 by 16 cells (short, empty or over-long) is
//! refused in the words maps are opened and recovered with ("invalid tile chunk length in
//! <layer>", item 108), and changes nothing: `TileLayerDoc::set_tile`, the paint command every
//! host's tile edits go through (`SceneEdit` and `PaintTileCommand`, on an `UndoStack` and in a
//! `SceneTransaction`), its undo, terrain paint and live terrain. No Studio or MCP open or
//! recovery path lets such a chunk in; a document built or parsed in code
//! (`SceneDocument::from_json`, the public `chunks`) can still hold one. Whole chunks, a whole
//! chunk beside a bad one, and reading past a bad chunk's end keep their results.
use engine_scene::{
    ComponentRegistry, PrefabRegistry, SceneDocument, SceneSdkError, UndoStack,
    command_bus::{SceneEdit, SceneTransaction},
    commands::PaintTileCommand,
};
use glam::IVec2;

const LAYER: &str = "Ground";
const REFUSED: &str = "invalid tile chunk length in Ground";

/// A map parsed from JSON whose Ground chunk `0,0` holds `len` cells (the first painted 5),
/// beside a whole chunk `1,0` painted 3.
fn map(len: usize) -> SceneDocument {
    let doc = SceneDocument::new_template("Chunks", 32);
    let mut v = serde_json::to_value(&doc).unwrap();
    let layer = v["tile_layers"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|l| l["name"] == LAYER)
        .unwrap();
    let mut cells = vec![0; len];
    if let Some(first) = cells.first_mut() {
        *first = 5;
    }
    layer["chunks"] = serde_json::json!({"0,0": cells, "1,0": vec![3; 256]});
    SceneDocument::from_json(&v.to_string()).unwrap()
}

fn hosts() -> (ComponentRegistry, PrefabRegistry) {
    (
        ComponentRegistry::with_engine_defaults(),
        PrefabRegistry::new(),
    )
}

/// The bad chunk's lengths, and writes into it: the first and last cell, painting and erasing.
const BAD: [usize; 3] = [255, 0, 257];
const WRITES: [([i32; 2], i32); 4] = [([0, 0], 7), ([15, 15], 7), ([15, 15], 0), ([0, 0], 0)];

#[test]
fn set_tile_refuses_a_chunk_that_is_not_whole_and_changes_nothing() {
    for len in BAD {
        for (cell, tile) in WRITES {
            let mut doc = map(len);
            let before = doc.clone();
            let layer = doc.layer_mut(LAYER).unwrap();
            let refused = layer.set_tile(cell.into(), tile);
            assert!(
                matches!(&refused, Err(SceneSdkError::TileChunkLength(l)) if l == LAYER),
                "{len} cells, {cell:?} = {tile}: {refused:?}"
            );
            assert_eq!(refused.unwrap_err().to_string(), REFUSED);
            assert_eq!(doc, before, "{len} cells, {cell:?} = {tile}: unchanged");
        }
    }
}

/// The paint every host's tile edit becomes, one cell (`SceneEdit::Paint` on an `UndoStack`,
/// as Studio's brush runs it) and in a transaction (as MCP's `transaction_apply` runs it), and a
/// batch that also paints the whole chunk beside it (as a brush footprint, fill or stamp
/// does): refused in the shared words, with the map, revision and history unchanged.
#[test]
fn the_paint_command_refuses_a_chunk_that_is_not_whole_and_changes_nothing() {
    let (registry, prefabs) = hosts();
    for len in BAD {
        for (cell, tile) in WRITES {
            let case = format!("{len} cells, {cell:?} = {tile}");
            let edit = SceneEdit::Paint {
                layer: LAYER.into(),
                cell,
                tile,
            };
            let mut doc = map(len);
            let before = doc.clone();
            let mut history = UndoStack::new();
            let refused = edit.execute(&mut history, &mut doc, &registry, &prefabs, None);
            assert_eq!(refused.unwrap_err().to_string(), REFUSED, "{case}");
            assert_eq!(doc, before, "{case}: the map");
            assert_eq!((history.revision(), history.undo_len()), (0, 0), "{case}");

            let edits = [edit.clone()];
            let transaction = SceneTransaction {
                expected_revision: 0,
                label: "Paint",
                edits: &edits,
            };
            for dry_run in [true, false] {
                let ran = transaction.run(&mut doc, &mut history, &registry, &prefabs, dry_run);
                if before.layer(LAYER).unwrap().get_tile(cell.into()) == tile {
                    // Erasing a cell that already reads 0 (past the end, or a 0 inside an
                    // over-long chunk) is no edit at all, so the transaction skips it, as before.
                    assert!(ran.is_ok(), "{case} (dry run {dry_run}): {:?}", ran.err());
                } else {
                    let err = ran.err().map(|e| e.to_string()).unwrap_or_default();
                    assert!(err.contains(REFUSED), "{case} (dry run {dry_run}): {err}");
                }
                assert_eq!(doc, before, "{case} (dry run {dry_run}): the map");
                assert_eq!(history.undo_len(), 0, "{case} (dry run {dry_run})");
            }

            // The whole chunk's cell comes first in the batch and is not painted either.
            let batch = PaintTileCommand::batch(
                LAYER,
                vec![(IVec2::new(16, 0), 9), (cell.into(), tile)],
                None,
            );
            let refused = history.execute(&mut doc, &registry, &prefabs, batch);
            assert_eq!(refused.unwrap_err().to_string(), REFUSED, "{case}: batch");
            assert_eq!(doc, before, "{case}: the batch changes nothing");
            assert_eq!(history.undo_len(), 0, "{case}: batch");
        }
    }
}

/// Undoing a paint, one of whose chunks has since become one that is not whole, is refused,
/// changes nothing (not even the whole chunk's cell, which undo restores first) and stays
/// undoable.
#[test]
fn undo_refuses_a_chunk_that_is_not_whole_and_changes_nothing() {
    let (registry, prefabs) = hosts();
    let mut doc = map(256);
    let mut history = UndoStack::new();
    let paint = PaintTileCommand::batch(
        LAYER,
        vec![(IVec2::new(3, 3), 7), (IVec2::new(20, 3), 7)],
        None,
    );
    history
        .execute(&mut doc, &registry, &prefabs, paint)
        .unwrap();
    doc.layer_mut(LAYER)
        .unwrap()
        .chunks
        .get_mut("1,0")
        .unwrap()
        .pop();
    let before = doc.clone();
    let refused = history.undo(&mut doc, &registry, &prefabs);
    assert_eq!(refused.unwrap_err().to_string(), REFUSED);
    assert_eq!(doc, before);
    assert_eq!((history.undo_len(), history.redo_len()), (1, 0));
}

/// Neighbours keep their results: whole chunks paint and erase their first and last cell
/// (erasing the last painted cell prunes the chunk), far coordinates paint a new chunk, a
/// whole chunk beside a bad one paints and undoes, and reading past a bad chunk's end is 0.
#[test]
fn whole_chunks_and_their_neighbours_keep_their_results() {
    let (registry, prefabs) = hosts();
    let mut doc = map(256);
    let layer = doc.layer_mut(LAYER).unwrap();
    assert_eq!(layer.set_tile(IVec2::new(0, 0), 7).unwrap(), 5);
    assert_eq!(layer.set_tile(IVec2::new(15, 15), 8).unwrap(), 0);
    assert_eq!(layer.get_tile(IVec2::new(15, 15)), 8);
    assert_eq!(layer.set_tile(IVec2::new(0, 0), 0).unwrap(), 7);
    assert_eq!(layer.set_tile(IVec2::new(15, 15), 0).unwrap(), 8);
    assert!(
        !layer.chunks.contains_key("0,0"),
        "the empty chunk is pruned"
    );
    assert_eq!(layer.set_tile(IVec2::new(-1, -1), 0).unwrap(), 0, "nothing");
    for far in [
        IVec2::new(i32::MIN, i32::MIN),
        IVec2::new(i32::MAX, i32::MAX),
    ] {
        assert_eq!(layer.set_tile(far, 4).unwrap(), 0);
        assert_eq!(layer.get_tile(far), 4);
        assert_eq!(
            layer.chunks.values().filter(|c| c.len() == 256).count(),
            layer.chunks.len()
        );
    }

    for len in BAD {
        let mut doc = map(len);
        assert_eq!(doc.layer(LAYER).unwrap().get_tile(IVec2::new(15, 15)), 0);
        let bad = doc.layer(LAYER).unwrap().chunks["0,0"].clone();
        let mut history = UndoStack::new();
        let paint = PaintTileCommand::single(LAYER, IVec2::new(31, 15), 9, None);
        history
            .execute(&mut doc, &registry, &prefabs, paint)
            .unwrap();
        assert_eq!(doc.layer(LAYER).unwrap().get_tile(IVec2::new(31, 15)), 9);
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        assert_eq!(doc, map(len), "{len} cells: undone");
        assert_eq!(
            doc.layer(LAYER).unwrap().chunks["0,0"],
            bad,
            "{len} cells kept"
        );
    }
}

#[cfg(feature = "terrain")]
mod terrain {
    use super::*;
    use engine_ecs::physics2d::CollisionWorld2d;
    use engine_scene::terrain::LiveTerrain;
    use serde_json::{Value, json};

    /// Item 108's yard: a bound terrain source, Collision, drawn on the Ground display.
    fn yard() -> SceneDocument {
        let mut doc = SceneDocument::new_template("Yard", 8);
        let set: Value =
            serde_json::from_str(include_str!("../../../testdata/terrain/yard.json")).unwrap();
        doc.properties.insert(
            "autotiles".into(),
            json!({"Collision":{"display":"Ground","seed":"18446744073709551615","set":set}}),
        );
        doc.properties
            .insert("navigation".into(), json!({"min":[-4,0],"max":[34,0]}));
        doc
    }

    /// The display's chunk is cut short after the map is built in code.
    fn cut(doc: &mut SceneDocument) {
        doc.layer_mut("Ground")
            .unwrap()
            .chunks
            .insert("0,0".into(), vec![0; 10]);
    }

    /// Terrain paint (`terrain.paint`) writes the source, then the display around it: a
    /// display chunk that is not whole is refused before either changes.
    #[test]
    fn terrain_paint_refuses_a_display_chunk_that_is_not_whole_and_changes_nothing() {
        let (registry, prefabs) = hosts();
        let mut doc = yard();
        engine_scene::terrain::rebuild_displays(&mut doc).unwrap();
        cut(&mut doc);
        let before = doc.clone();
        let mut history = UndoStack::new();
        let edit = SceneEdit::Terrain {
            layer: "Collision".into(),
            cell: [3, 0],
            terrain: 1,
        };
        let refused = edit.execute(&mut history, &mut doc, &registry, &prefabs, None);
        assert_eq!(refused.unwrap_err().to_string(), REFUSED);
        assert_eq!(doc, before);
        assert_eq!(history.undo_len(), 0);
    }

    /// Live terrain refuses the stroke before writing the map, and its own layer goes back.
    #[test]
    fn live_terrain_refuses_a_display_chunk_that_is_not_whole_and_changes_nothing() {
        let mut doc = yard();
        let mut physics = CollisionWorld2d::default();
        let mut live = LiveTerrain::new(&mut doc, "Collision", &mut physics, 17).unwrap();
        cut(&mut doc);
        let before = doc.clone();
        let tile = live.tile_at([3, 0]);
        let refused = live.paint(&mut doc, &mut physics, [([3, 0], 1)]);
        assert_eq!(refused.err().as_deref(), Some(REFUSED));
        assert_eq!(doc, before);
        assert_eq!(live.tile_at([3, 0]), tile, "the live layer goes back");
    }

    /// The source's chunk `1,0` is cut short; `0,0` is whole.
    fn cut_source(doc: &mut SceneDocument) {
        let source = doc.layer_mut("Collision").unwrap();
        source.chunks.insert("0,0".into(), vec![0; 256]);
        source.chunks.insert("1,0".into(), vec![0; 10]);
    }

    const SOURCE_REFUSED: &str = "invalid tile chunk length in Collision";

    /// A terrain stroke over two source cells, the first in a whole chunk: a source chunk that
    /// is not whole is refused before either cell, or the display, changes.
    #[test]
    fn terrain_paint_refuses_a_source_chunk_that_is_not_whole_and_changes_nothing() {
        let (registry, prefabs) = hosts();
        let mut doc = yard();
        engine_scene::terrain::rebuild_displays(&mut doc).unwrap();
        cut_source(&mut doc);
        let before = doc.clone();
        let mut history = UndoStack::new();
        let stroke = PaintTileCommand::batch(
            "Collision",
            vec![(IVec2::new(3, 0), 1), (IVec2::new(20, 0), 1)],
            None,
        );
        let refused = history.execute(&mut doc, &registry, &prefabs, stroke);
        assert_eq!(refused.unwrap_err().to_string(), SOURCE_REFUSED);
        assert_eq!(doc, before);
        assert_eq!(history.undo_len(), 0);
    }

    /// Live terrain refuses the same stroke before writing the map, and its layer goes back.
    #[test]
    fn live_terrain_refuses_a_source_chunk_that_is_not_whole_and_changes_nothing() {
        let mut doc = yard();
        let mut physics = CollisionWorld2d::default();
        let mut live = LiveTerrain::new(&mut doc, "Collision", &mut physics, 17).unwrap();
        cut_source(&mut doc);
        let before = doc.clone();
        let tiles = (live.tile_at([3, 0]), live.tile_at([20, 0]));
        let refused = live.paint(&mut doc, &mut physics, [([3, 0], 1), ([20, 0], 1)]);
        assert_eq!(refused.err().as_deref(), Some(SOURCE_REFUSED));
        assert_eq!(doc, before);
        assert_eq!((live.tile_at([3, 0]), live.tile_at([20, 0])), tiles);
    }
}
