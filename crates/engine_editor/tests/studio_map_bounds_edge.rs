//! Studio frames and measures a map painted at the edge of the `i32` tile range without
//! overflowing: no debug panic, and no wrapped bounds in release.
use engine_editor::StudioState;
use glam::{IVec2, Vec2};

fn painted(cells: &[IVec2]) -> StudioState {
    let mut studio = StudioState::new_with_sample();
    studio.doc.entities.clear();
    for layer in &mut studio.doc.tile_layers {
        layer.chunks.clear();
    }
    for &cell in cells {
        studio
            .paint_specific_tile_at("Ground", cell, 1, None)
            .unwrap();
    }
    studio
}

/// The world-pixel centre of tile `cell` at Studio's sample tile size.
fn centre(studio: &StudioState, cell: IVec2) -> Vec2 {
    let ts = f64::from(studio.doc.tile_size);
    let c = |v: i32| ((f64::from(v) + 0.5) * ts) as f32;
    Vec2::new(c(cell.x), c(cell.y))
}

#[test]
fn fit_and_the_game_frame_centre_on_a_tile_at_the_last_signed_coordinate() {
    for cell in [IVec2::new(i32::MAX, 0), IVec2::new(0, i32::MAX)] {
        let mut studio = painted(&[cell]);
        assert_eq!(studio.painted_map_tile_bounds(), (cell, cell));
        assert_eq!(studio.clamped_game_camera_center(), centre(&studio, cell));
        studio.fit_camera_to_map(Vec2::new(1560.0, 860.0));
        assert_eq!(studio.camera_center(), centre(&studio, cell), "{cell}");
    }
}

#[test]
fn a_chunk_no_tile_coordinate_reaches_adds_nothing_to_studio_bounds() {
    let only = IVec2::new(3, 4);
    let mut studio = painted(&[only]);
    let mut cells = vec![0; 256];
    cells[0] = 1;
    let ground = studio.doc.layer_mut("Ground").unwrap();
    // One past the last chunk a tile coordinate writes, on each side of both axes.
    for key in ["134217728,0", "-134217729,0", "0,134217728", "0,-134217729"] {
        ground.chunks.insert(key.into(), cells.clone());
    }
    assert_eq!(studio.painted_map_tile_bounds(), (only, only));
}
