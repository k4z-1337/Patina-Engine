#![cfg(feature = "nav")]
use engine_ecs::physics2d::{CollisionKind, CollisionTiles};
use engine_nav::{Bounds, Cell, NavQuery, Search, SearchStatus};
use engine_scene::{
    SceneDocument, TileLayerDoc,
    navigation::{SceneNav, from_collision_tiles},
};
use glam::{IVec2, Vec2};
use serde_json::json;

const fn c(x: i32, y: i32) -> Cell {
    Cell::new(x, y)
}
#[test]
fn signed_multiresolution_paint_blocker_and_authored_link_agree_on_native_and_wasi() {
    let mut doc = SceneDocument::new_template("Gate", 8);
    let collision = doc.layer_mut("Collision").unwrap();
    collision.int_grid_size = Some(4);
    collision.px_offset = [2, 0];
    collision.set_tile(IVec2::new(-1, 0), 1).unwrap(); // x=[-2,2) overlaps both -1 and 0.
    let mut roads = TileLayerDoc::new("Roads", 0.);
    roads.set_tile(IVec2::new(1, 1), 5).unwrap();
    doc.tile_layers.push(roads);
    doc.properties.insert(
        "navigation".into(),
        json!({
            "min":[-2,0],"max":[2,1],
            "layers":[{"name":"Collision","solid":[1]},{"name":"Roads","terrain":{"5":7}}],
            "links":[{"id":"gate-ladder","from":[-2,0],"to":[2,0],"cost":6}],
            "blockers":[[-1,1]],"traversal":{"costs":{"7":3}}
        }),
    );
    let source = SceneNav::from_document(&doc).unwrap();
    let mut grid = source.build().unwrap();
    assert!(grid.tile(c(-1, 0)).unwrap().solid && grid.tile(c(0, 0)).unwrap().solid);
    assert!(!grid.tile(c(1, 0)).unwrap().solid);
    assert_eq!(grid.tile(c(1, 1)).unwrap().terrain, 7);
    let run = |grid: &engine_nav::NavGrid, from, to| {
        let mut search = Search::new(
            grid,
            NavQuery {
                start: from,
                goal: to,
                traversal: source.traversal().clone(),
            },
        );
        search.advance(grid, 100)
    };
    let SearchStatus::Found(route) = run(&grid, c(-2, 0), c(2, 0)) else {
        panic!("authored ladder must connect both banks")
    };
    assert_eq!(route.cost, 6);
    assert_eq!(
        route.steps.last().unwrap().link.as_deref(),
        Some("gate-ladder")
    );
    assert_eq!(run(&grid, c(2, 0), c(-2, 0)), SearchStatus::NoPath);
    grid.set_blocked(c(-1, 1), false);
    assert!(matches!(
        run(&grid, c(2, 0), c(-2, 0)),
        SearchStatus::Found(_)
    ));

    let mut physics = CollisionTiles::new(Vec2::ZERO, 8).unwrap();
    physics.set(IVec2::new(-2, 0), Some(CollisionKind::Solid));
    physics.set(IVec2::new(1, 0), Some(CollisionKind::Sensor));
    let collision = from_collision_tiles(Bounds::new(c(-2, 0), c(2, 0)).unwrap(), &physics);
    assert!(collision.tile(c(-2, 0)).unwrap().solid);
    assert!(!collision.tile(c(1, 0)).unwrap().solid);
}

#[test]
fn sparse_layers_reject_invalid_chunks_and_bound_large_raster_work() {
    let mut doc = SceneDocument::new_template("Invalid asset", 1);
    doc.properties.insert("navigation".into(),json!({"min":[0,0],"max":[2147483647,2147483647],"layers":[{"name":"Collision","solid":[1]}]}));
    doc.layer_mut("Collision").unwrap().int_grid_size = Some(u32::MAX);
    doc.layer_mut("Collision")
        .unwrap()
        .set_tile(IVec2::ZERO, 1)
        .unwrap();
    assert!(
        SceneNav::from_document(&doc)
            .err()
            .unwrap()
            .contains("budget")
    );
    let layer = doc.layer_mut("Collision").unwrap();
    layer.chunks.clear();
    layer.chunks.insert("134217728,0".into(), vec![1; 256]);
    assert!(
        SceneNav::from_document(&doc)
            .err()
            .unwrap()
            .contains("coordinate")
    );
    let layer = doc.layer_mut("Collision").unwrap();
    layer.chunks.clear();
    layer.chunks.insert("0,0".into(), vec![1]);
    assert!(
        SceneNav::from_document(&doc)
            .err()
            .unwrap()
            .contains("length")
    );
}

#[test]
fn dirty_chunk_refresh_preserves_other_chunk_and_live_blockers() {
    let mut doc = SceneDocument::new_template("Roads", 8);
    doc.properties.insert(
        "navigation".into(),
        json!({"min":[-32,-2],"max":[48,2],"layers":[{"name":"Collision","solid":[1]}]}),
    );
    let layer = doc.layer_mut("Collision").unwrap();
    for x in [-18, 3, 21] {
        layer.set_tile(IVec2::new(x, 0), 1).unwrap();
    }
    let mut source = SceneNav::from_document(&doc).unwrap();
    let mut grid = source.build().unwrap();
    grid.set_blocked(c(1, 0), true);
    let layer = doc.layer_mut("Collision").unwrap();
    layer.set_tile(IVec2::new(-18, 0), 0).unwrap();
    layer.set_tile(IVec2::new(3, 0), 0).unwrap();
    assert!(source.refresh_chunk(&doc, &mut grid, c(0, 0)).unwrap());
    assert!(grid.blocked(c(1, 0)));
    assert!(!grid.tile(c(3, 0)).unwrap().solid);
    assert!(grid.tile(c(-18, 0)).unwrap().solid);
    assert!(!source.refresh_chunk(&doc, &mut grid, c(0, 0)).unwrap());
    assert!(source.refresh_chunk(&doc, &mut grid, c(-2, 0)).unwrap());
    assert!(!grid.tile(c(-18, 0)).unwrap().solid);
}
