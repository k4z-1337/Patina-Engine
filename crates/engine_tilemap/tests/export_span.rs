#![cfg(feature = "scene")]

//! Sparse allocation must not hide an unbounded inclusive export rectangle.
use engine_scene::SceneDocument;
use engine_tilemap::LdtkProject;
use engine_tilemap::starter::{MAX_STARTER_CELLS, own_tileset_project, starter_project};
use glam::{IVec2, UVec2};
use std::collections::BTreeMap;

fn export(own: bool, lo: IVec2, hi: IVec2) -> Result<Option<LdtkProject>, String> {
    let mut doc = SceneDocument::new_template("Sparse", if own { 1 } else { 32 });
    let layer = doc.layer_mut("Ground").unwrap();
    layer.set_tile(lo, 1).unwrap();
    layer.set_tile(hi, 1).unwrap();
    assert_eq!(layer.painted_tile_bounds(), Some((lo, hi)));
    if own {
        layer.tileset_rel_path = Some("one.png".into());
        own_tileset_project(&doc, &BTreeMap::from([("Ground".into(), UVec2::ONE)]))
    } else {
        starter_project(&doc)
    }
}

fn oversized(own: bool) {
    let (min, max) = (i32::MIN, i32::MAX);
    for (lo, hi) in [
        // 2^31 cells. The difference fits i32 but the inclusive length does not.
        (IVec2::ZERO, IVec2::new(max, 0)),
        (IVec2::ZERO, IVec2::new(0, max)),
        (IVec2::new(-1, 0), IVec2::new(max, 0)),
        (IVec2::new(0, -1), IVec2::new(0, max)),
        (IVec2::new(min, 0), IVec2::new(max, 0)),
        (IVec2::new(0, min), IVec2::new(0, max)),
        // Both dimensions are 2^32, so even a u64 area would overflow.
        (IVec2::MIN, IVec2::MAX),
        (IVec2::ZERO, IVec2::new(1024, 1023)),
    ] {
        let error = export(own, lo, hi).unwrap_err();
        assert!(
            error.contains(&MAX_STARTER_CELLS.to_string()),
            "{lo}..={hi}: {error}"
        );
    }
}

#[test]
fn starter_wide() {
    oversized(false);
}

#[test]
fn own_wide() {
    oversized(true);
}

#[test]
fn exactly_the_area_cap_preserves_the_two_sparse_corners() {
    assert_eq!(MAX_STARTER_CELLS, 1024 * 1024);
    let lo = IVec2::splat(-512);
    let hi = IVec2::splat(511);
    for own in [false, true] {
        let project = export(own, lo, hi).unwrap().unwrap();
        let level = &project.worlds[0].levels[0];
        let layer = &level.layers[0];
        let grid = if own { 1 } else { 32 };
        // The starter export pads its dual grid by one cell.
        assert_eq!(
            layer.size_cells,
            UVec2::splat(if own { 1024 } else { 1025 })
        );
        assert_eq!(level.size, layer.size_cells * layer.grid_size);
        let px: Vec<_> = layer.tiles.iter().map(|tile| tile.px).collect();
        assert_eq!(px, [lo * grid, hi * grid]);
    }
}

#[test]
fn a_single_tile_at_representable_pixel_extremes_is_not_a_large_span() {
    for own in [false, true] {
        let grid = if own { 1 } else { 32 };
        let cell = IVec2::new(i32::MIN / grid, i32::MAX / grid);
        for pos in [cell, IVec2::new(cell.y, cell.x)] {
            let project = export(own, pos, pos).unwrap().unwrap();
            let tiles = &project.worlds[0].levels[0].layers[0].tiles;
            assert_eq!(tiles.len(), 1);
            assert_eq!(tiles[0].px, pos * grid);
        }
    }
}

fn two_layers(grid: u32, first: i32, last: i32) -> Result<Option<LdtkProject>, String> {
    let mut doc = SceneDocument::new_template("Separate", grid);
    let mut sizes = BTreeMap::new();
    for (name, x) in [("Ground", first), ("Decor", last)] {
        let layer = doc.layer_mut(name).unwrap();
        layer.tileset_rel_path = Some("one.png".into());
        layer.set_tile(IVec2::new(x, 0), 1).unwrap();
        sizes.insert(name.into(), UVec2::splat(grid));
    }
    own_tileset_project(&doc, &sizes)
}

#[test]
fn separate_layers_keep_their_own_budgets_and_a_representable_level_size() {
    let project = two_layers(1, i32::MIN, i32::MAX - 1).unwrap().unwrap();
    assert_eq!(project.worlds[0].levels[0].size, UVec2::new(u32::MAX, 1));
    assert!(two_layers(1, i32::MIN, i32::MAX).is_err());
    assert!(two_layers(32, i32::MIN / 32, i32::MAX / 32).is_err());
}

#[test]
fn starter_singletons_outside_pixel_coordinates_are_refused_before_wang_blending() {
    for cell in [IVec2::MIN, IVec2::MAX] {
        assert!(export(false, cell, cell).is_err());
    }
}
