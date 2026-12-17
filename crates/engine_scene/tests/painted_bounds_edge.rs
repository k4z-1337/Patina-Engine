//! Painted bounds at the edges of the `i32` tile range: no overflow in debug, no wrapped
//! bounds in release.
use engine_scene::SceneDocument;
use engine_scene::starter::painted_bounds_px;
use glam::{IVec2, Vec2};

fn map() -> SceneDocument {
    let mut doc = SceneDocument::new_template("Edge", 32);
    for layer in &mut doc.tile_layers {
        layer.chunks.clear();
    }
    doc
}

#[test]
fn only_positive_painted_values_have_zero_based_image_cells() {
    let mut doc = map();
    let layer = doc.layer_mut("Ground").unwrap();
    for (value, cell) in [
        (i32::MIN, None),
        (-1, None),
        (0, None),
        (1, Some(0)),
        (i32::MAX, Some(2_147_483_646)),
    ] {
        layer.set_tile(IVec2::ZERO, value).unwrap();
        assert_eq!(layer.get_atlas_tile(IVec2::ZERO), cell);
    }
}

#[test]
fn a_tile_at_the_last_signed_coordinate_has_its_far_edge_in_pixels() {
    let (min, max) = (i32::MIN, i32::MAX);
    for (lo, hi) in [
        (IVec2::new(max, 0), IVec2::new(max, 0)),
        (IVec2::new(0, max), IVec2::new(0, max)),
        (IVec2::new(min, min), IVec2::new(max, max)),
    ] {
        let mut doc = map();
        let layer = doc.layer_mut("Ground").unwrap();
        layer.set_tile(lo, 1).unwrap();
        layer.set_tile(hi, 1).unwrap();
        let (px_lo, px_hi) = painted_bounds_px(&doc).unwrap();
        assert_eq!(px_lo, lo.as_vec2() * 32.0);
        let far = |c: i32| (f64::from(c) + 1.0) * 32.0;
        assert_eq!(px_hi, Vec2::new(far(hi.x) as f32, far(hi.y) as f32));
        assert!(px_hi.cmpge(px_lo).all(), "{px_lo} .. {px_hi}");
    }
    let mut doc = map();
    doc.layer_mut("Ground")
        .unwrap()
        .set_tile(IVec2::new(2, 3), 1)
        .unwrap();
    assert_eq!(
        painted_bounds_px(&doc),
        Some((Vec2::new(64.0, 96.0), Vec2::new(96.0, 128.0)))
    );
}

#[test]
fn a_chunk_no_tile_coordinate_reaches_adds_nothing_to_the_painted_bounds() {
    let mut doc = map();
    let layer = doc.layer_mut("Ground").unwrap();
    layer.set_tile(IVec2::new(i32::MAX, -1), 1).unwrap();
    let mut cells = vec![0; 256];
    cells[0] = 1;
    // One past the last chunk `chunk_key_and_index` writes on each side, on both axes.
    for key in ["134217728,0", "-134217729,0", "0,134217728", "0,-134217729"] {
        layer.chunks.insert(key.into(), cells.clone());
    }
    let only = IVec2::new(i32::MAX, -1);
    assert_eq!(layer.painted_tile_bounds(), Some((only, only)));
}
