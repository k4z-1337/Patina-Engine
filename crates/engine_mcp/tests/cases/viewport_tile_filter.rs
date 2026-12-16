//! Studio's viewport shades an Aseprite tilemap's tiles as the game binds a surface material to
//! them: only the tiles its entity's tile surface filter selects, and every tile without a
//! filter. Here testdata's 2 x 2 tilemap (tile IDs 1, 2 above 3, 4) is placed over MCP where
//! the export check places it (`build_scenes.py tilefilter`), once per case, each in its own
//! project. Studio's game frames are compared, in edit and in Play: with ink dyed teal and a
//! filter on tile 3, only the bottom-left tile is the plain frame's pixels times the dye. That
//! is what `tools/export_verify/tilefilter.mjs` checks of the exported game in a browser.
use super::meadowbrook::{meadowbrook_copy, open};
use super::tile_filter_export::write_assets;
use super::viewport_material::studio_frame;
use serde_json::{Value, json};

const DYE: [f32; 3] = [0.1, 0.6, 0.7];
const W: usize = 320;

/// Studio's game frames of Meadowbrook with the tilemap and `components` beside it (none at
/// all for `None`), in edit and in Play, or `None` without a GPU adapter.
fn frames(
    components: Option<Value>,
    renderer: &mut Option<(
        engine_render::GpuContext,
        engine_editor::viewport_gpu::WgpuViewportRenderer,
    )>,
) -> Option<[Vec<u8>; 2]> {
    let project = meadowbrook_copy();
    let root = project.path();
    write_assets(root);
    let centre = super::uncompilable_script::studio(root).clamped_game_camera_center();
    if let Some(mut components) = components {
        components["engine.aseprite_tilemap"] =
            json!({"source": "art/tilemap.aseprite", "frame": 0, "include_hidden": false});
        let mut c = open(root, true);
        // Where `build_scenes.py tilefilter` puts the dyed copy relative to the camera.
        c.call(
            "transaction_apply",
            json!({"expected_revision": "0", "label": "Weave", "dry_run": false, "edits": [
                {"op": "entity.spawn", "position": [centre.x + 58.0, centre.y - 36.0],
                 "name": "Weave", "components": components}]}),
            true,
        );
        c.call("scene_save", json!({"expected_revision": "1"}), true);
    }
    let mut studio = super::uncompilable_script::studio(root);
    let edit = studio_frame(&studio, renderer)?;
    studio.start_play().unwrap();
    studio.set_camera_center(centre).unwrap();
    let play = studio_frame(&studio, renderer).unwrap();
    studio.stop_play();
    Some([edit, play])
}

fn rgb(frame: &[u8], i: usize) -> [u8; 3] {
    frame[i * 4..i * 4 + 3].try_into().unwrap()
}

/// Pixel indices where `a` and `b` differ.
fn changed(a: &[u8], b: &[u8]) -> Vec<usize> {
    (0..a.len() / 4)
        .filter(|&i| rgb(a, i) != rgb(b, i))
        .collect()
}

/// Splits `pixels` (of the tilemap's frame `[x0, y0, x1, y1)`) into its four tiles, numbered
/// 1, 2 above 3, 4, and checks each is `plain`'s pixel times the dye, within two levels.
fn dyed_by_tile(pixels: &[usize], plain: &[u8], got: &[u8], frame: [usize; 4]) -> [usize; 4] {
    let [x0, y0, x1, y1] = frame;
    let mut tiles = [0; 4];
    for &i in pixels {
        let (x, y) = (i % W, i / W);
        assert!(
            (x0..x1).contains(&x) && (y0..y1).contains(&y),
            "({x}, {y}) is outside the tilemap"
        );
        let tile = usize::from(x >= (x0 + x1) / 2) + 2 * usize::from(y >= (y0 + y1) / 2);
        tiles[tile] += 1;
        let (p, g) = (rgb(plain, i), rgb(got, i));
        let want: [f32; 3] = std::array::from_fn(|k| f32::from(p[k]) * DYE[k]);
        assert!(
            (0..3).all(|k| (f32::from(g[k]) - want[k]).abs() <= 2.0),
            "({x}, {y}) is {g:?}, not {p:?} dyed"
        );
    }
    tiles
}

#[test]
fn studios_viewport_shades_only_the_tiles_a_tile_surface_filter_selects() {
    let ink = json!({"material": "materials/ink.material.json",
        "overrides": {"color": [DYE[0], DYE[1], DYE[2], 1.0]}});
    let filter = |layer: &str, tile: i32| json!({"layer": layer, "tile_id": tile});
    let mut renderer = None;
    let Some(empty) = frames(None, &mut renderer) else {
        return;
    };
    let plain = frames(Some(json!({})), &mut renderer).unwrap();
    let case = |components: Value, renderer: &mut _| frames(Some(components), renderer).unwrap();
    let third = case(
        json!({"engine.material2d": ink, "engine.tile_surface_filter": filter("", 3)}),
        &mut renderer,
    );
    let every = case(json!({"engine.material2d": ink}), &mut renderer);
    let elsewhere = case(
        json!({"engine.material2d": ink, "engine.tile_surface_filter": filter("No such layer", -1)}),
        &mut renderer,
    );
    for (mode, when) in ["edit", "Play"].iter().enumerate() {
        // The tilemap's frame: where it changes the empty meadow.
        let drawn = changed(&empty[mode], &plain[mode]);
        assert!(
            drawn.len() > 700,
            "{when}: the tilemap drew {} pixels",
            drawn.len()
        );
        let xs = drawn.iter().map(|i| i % W);
        let ys = drawn.iter().map(|i| i / W);
        let frame = [
            xs.clone().min().unwrap(),
            ys.clone().min().unwrap(),
            xs.max().unwrap() + 1,
            ys.max().unwrap() + 1,
        ];
        assert_eq!(
            [frame[2] - frame[0], frame[3] - frame[1]],
            [32, 32],
            "{when}: {frame:?}"
        );
        println!("{when}: tilemap at {frame:?}");

        let tiles = dyed_by_tile(
            &changed(&plain[mode], &third[mode]),
            &plain[mode],
            &third[mode],
            frame,
        );
        assert_eq!(tiles[0] + tiles[1] + tiles[3], 0, "{when}: {tiles:?}");
        assert!(tiles[2] > 150, "{when}: tile 3 dyed in {tiles:?}");
        let tiles = dyed_by_tile(
            &changed(&plain[mode], &every[mode]),
            &plain[mode],
            &every[mode],
            frame,
        );
        assert!(tiles.iter().all(|&n| n > 150), "{when}: {tiles:?}");
        assert_eq!(
            changed(&plain[mode], &elsewhere[mode]),
            Vec::<usize>::new(),
            "{when}"
        );
        println!("{when}: tile 3 alone dyed; unfiltered {tiles:?}");
    }
}
