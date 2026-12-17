//! Studio's viewport shades an Aseprite tilemap's tiles as the game binds a surface material to
//! them: only the tiles its entity's tile surface filter selects, and every tile without a
//! filter. Here testdata's 2 x 2 tilemap (tile IDs 1, 2 above 3, 4) is placed over MCP where
//! the export check places it (`build_scenes.py tilefilter`), once per case, each in its own
//! project. Studio's game frames are compared, in edit and in Play: with ink dyed teal and a
//! filter on tile 3, only the bottom-left tile is the plain frame's pixels times the dye. That
//! is what `tools/export_verify/tilefilter.mjs` checks of the exported game in a browser.
use super::meadowbrook::{meadowbrook_copy, open};
use super::tile_filter_export::write_assets;
use super::tileset_export::write_tileset;
use super::viewport_material::studio_frame;
use serde_json::{Value, json};

const DYE: [f32; 3] = [0.1, 0.6, 0.7];
const W: usize = 320;

type Renderer = Option<(
    engine_render::GpuContext,
    engine_editor::viewport_gpu::WgpuViewportRenderer,
)>;

fn edit_and_play(
    mut studio: engine_editor::StudioState,
    renderer: &mut Renderer,
) -> Option<[Vec<u8>; 2]> {
    let centre = studio.clamped_game_camera_center();
    let edit = studio_frame(&studio, renderer)?;
    studio.start_play().unwrap();
    studio.set_camera_center(centre).unwrap();
    let play = studio_frame(&studio, renderer).unwrap();
    studio.stop_play();
    Some([edit, play])
}

/// Studio's game frames of Meadowbrook with the tilemap and `components` beside it (none at
/// all for `None`), in edit and in Play, or `None` without a GPU adapter.
fn frames(components: Option<Value>, renderer: &mut Renderer) -> Option<[Vec<u8>; 2]> {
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
    edit_and_play(super::uncompilable_script::studio(root), renderer)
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

/// Four layers share the very same image. The first three paint cells 0, 5, 0.
/// The third layer shares the Aseprite layer's *name*. The fourth has a single
/// cell shifted into view. Switching the filter over MCP must shade only one
/// target, including in Play and with cached surface pages.
#[test]
fn studios_viewport_shades_only_the_selected_painted_layer_and_image_cells() {
    use engine_scene::{SceneDocument, TileLayerDoc};

    const MAP: &str = "scenes/filter.scene.json";
    const LAYERS: [&str; 4] = ["Ground", "Decor", "Tilemap 1", "Edge"];
    let project = meadowbrook_copy();
    let root = project.path();
    write_assets(root);
    write_tileset(root);
    let mut layers = LAYERS.map(|name| TileLayerDoc::new(name, 0.));
    layers[2].px_offset = [7, 5];
    // The source cell is outside even the viewport's guard cells. Only the
    // first 17 px are visible after translating it to x = 18 * 32 - 273.
    layers[3].px_offset = [-273, 7];
    SceneDocument {
        tile_layers: layers.into(),
        ..SceneDocument::new_template("Shared atlas", 32)
    }
    .save_to_path(&root.join(MAP))
    .unwrap();
    let mut c = super::Client::launch(super::command(root, MAP, true));
    let mut apply = |edits: Value| {
        let rev = c.call("history_list", json!({}), true)["revision"].clone();
        let result = c.call(
            "transaction_apply",
            json!({"expected_revision": rev, "label": "Dye", "dry_run": false, "edits": edits}),
            true,
        );
        c.call(
            "scene_save",
            json!({"expected_revision":result["revision"]}),
            true,
        );
    };
    let mut edits = Vec::new();
    for (y, layer) in (0i32..).zip(LAYERS) {
        edits.push(json!({"op":"layer.tileset.set","layer": layer, "path":"../tiles/props.png"}));
        if layer == "Edge" {
            edits.push(json!({"op":"tile.paint","layer":layer,"cell":[18,2],"tile":1}));
            continue;
        }
        for (x, tile) in (0i32..).zip([1, 6, 1]) {
            edits.push(json!({"op":"tile.paint","layer":layer,"cell":[x,y],"tile":tile}));
        }
    }
    // An entity filter naming Ground must leave the identically named painted row alone.
    edits.push(json!({"op":"entity.spawn","position":[128.0,32.0],"name":"Weave","components":{
        "engine.aseprite_tilemap":{"source":"art/tilemap.aseprite","frame":0,"include_hidden":false},
        "engine.material2d":{"material":"materials/ink.material.json",
            "overrides":{"color":[DYE[0],DYE[1],DYE[2],1.0]}},
        "engine.tile_surface_filter":{"target":"entity","layer":"Ground","tile_id":5},
        "engine.visibility":{"visible":true}
    }}));
    // Otherwise Play creates a Preview Explorer at (0, 0), covering the first
    // painted cell. Keep the player to the left of the painted map.
    edits.push(json!({"op":"entity.spawn","position":[-64.0,32.0],"prefab":"player.spawn"}));
    apply(Value::Array(edits));

    let capture = |renderer: &mut Renderer| {
        let mut studio = engine_editor::StudioState::new_with_sample();
        studio.open_project_directory(root).unwrap();
        studio.open_scene_from(&root.join(MAP)).unwrap();
        edit_and_play(studio, renderer)
    };
    let mut renderer = None;
    let expected = std::env::var("PATINA_EXPECT_GPU_BACKEND").ok();
    let Some(plain) = capture(&mut renderer) else {
        assert!(
            expected.is_none(),
            "required adapter unavailable: {expected:?}"
        );
        return;
    };
    let info = renderer.as_ref().unwrap().0.adapter.get_info();
    println!("Studio painted tiles on {:?} {}", info.backend, info.name);
    if let Some(expected) = expected {
        assert_eq!(format!("{:?}", info.backend).to_lowercase(), expected);
    }

    // The camera clamps to the map's left edge and centres the 96 px height
    // inside the 320 x 180 frame. Check the actual offset rectangles pixel by pixel.
    let cell_at = |i: usize| {
        [(0, 42, 96), (0, 74, 96), (7, 111, 96), (303, 113, 32)]
            .into_iter()
            .enumerate()
            .find_map(|(row, (left, top, width))| {
                let x = (i % W).checked_sub(left)?;
                let y = (i / W).checked_sub(top)?;
                (x < width && y < 32).then_some((x / 32, row))
            })
    };
    let set = |field: &str, value: Value| {
        json!({"op":"component.set", "entity":"1",
        "component":"engine.tile_surface_filter", "field":field, "value":value})
    };
    let mut offset_frame = None;
    for (row, id) in [(0, 5), (1, 0), (2, -1), (3, 0)] {
        apply(json!([
            set("target", json!("painted_map")),
            set("layer", json!(LAYERS[row])),
            set("tile_id", json!(id))
        ]));
        let dyed = capture(&mut renderer).unwrap();
        for (mode, when) in ["edit", "Play"].iter().enumerate() {
            let (before, after) = (&plain[mode], &dyed[mode]);
            for i in 0..W * 180 {
                let original = rgb(before, i);
                if let Some((col, y)) = cell_at(i) {
                    let cell = [0, 5, 0][col];
                    assert_eq!(
                        original,
                        [if cell == 0 { 40 } else { 240 }; 3],
                        "{when} cell {col},{y}"
                    );
                    if y == row && (id == -1 || cell == id) {
                        let got = rgb(after, i);
                        assert!(
                            (0..3).all(|k| (f32::from(original[k]) * DYE[k] - f32::from(got[k]))
                                .abs()
                                <= 2.0),
                            "{when} cell {col},{y} pixel {i} should be dyed, got {got:?}"
                        );
                        continue;
                    }
                }
                assert_eq!(
                    rgb(after, i),
                    original,
                    "{when} unexpected change to pixel {i} for {} cell {id}",
                    LAYERS[row]
                );
            }
        }
        if row == 2 {
            let [edit, _] = dyed;
            offset_frame = Some(edit);
        }
    }
    // A hidden filter owner leaves the painted map itself intact.
    apply(
        json!([{"op":"component.set", "entity":"1", "component":"engine.visibility",
         "field":"visible", "value":false}]),
    );
    let hidden = capture(&mut renderer).unwrap();
    for mode in 0..2 {
        let changes = changed(&plain[mode], &hidden[mode]);
        assert!(changes.len() > 700, "the Aseprite tilemap was visible");
        assert!(changes.iter().all(|&i| cell_at(i).is_none()));
    }

    // Hand the saved map to Studio. An attached agent should see the exact logical
    // pixels checked above, including an unsaved selection and its undo.
    drop(c);
    let edits = json!([
        {"op":"component.set","entity":"1","component":"engine.visibility","field":"visible","value":true},
        set("layer", json!(LAYERS[2])),
        set("tile_id", json!(-1))
    ]);
    attached_selection(
        root,
        MAP,
        renderer.as_mut().unwrap(),
        edits,
        &hidden[0],
        &offset_frame.unwrap(),
    );
}

fn attached_selection(
    root: &std::path::Path,
    map: &str,
    (gpu, renderer): &mut (
        engine_render::GpuContext,
        engine_editor::viewport_gpu::WgpuViewportRenderer,
    ),
    edits: Value,
    hidden: &[u8],
    selected: &[u8],
) {
    use super::studio_hosts::pump_while;
    use engine_session::SESSION_DIR_ENV;
    use std::{fs, sync::Arc};

    let saved = fs::read(root.join(map)).unwrap();
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    studio.open_scene_from(&root.join(map)).unwrap();
    let info = gpu.adapter.get_info();
    studio.set_host_gpu(info.backend.to_str(), &info.name);
    let sessions = tempfile::tempdir().unwrap();
    let dir = sessions.path().join("s");
    studio.start_sharing(Some(&dir), Arc::new(|| {})).unwrap();
    let mut cmd = super::command(root, map, true);
    cmd.env(SESSION_DIR_ENV, &dir);
    let mut c = pump_while(&mut studio, || super::Client::launch(cmd));
    // A CPU oracle for the 2x game frame, independent of Studio's upscale pass.
    let double = |pixels: &[u8]| {
        assert_eq!(pixels.len(), W * 180 * 4);
        let mut result = Vec::with_capacity(640 * 360 * 4);
        for row in pixels.as_chunks::<{ W * 4 }>().0 {
            for _ in 0..2 {
                for pixel in row.as_chunks::<4>().0 {
                    result.extend_from_slice(pixel);
                    result.extend_from_slice(pixel);
                }
            }
        }
        result
    };
    let (before, after) = (double(hidden), double(selected));
    assert!(before != after);
    let start = studio.undo.revision();
    for dry_run in [true, false] {
        pump_while(&mut studio, || {
            c.call(
                "transaction_apply",
                json!({"expected_revision":start.to_string(), "label":"Select imported tiles",
                   "dry_run":dry_run,"edits":edits}),
                true,
            )
        });
        let revision = studio.undo.revision();
        assert_eq!(revision == start, dry_run);
        super::game_frame::capture(
            &mut c,
            &mut studio,
            renderer,
            gpu,
            revision,
            if dry_run { &before } else { &after },
        );
    }
    let changed = studio.undo.revision();
    pump_while(&mut studio, || {
        c.call(
            "undo",
            json!({"expected_revision":changed.to_string()}),
            true,
        )
    });
    let revision = studio.undo.revision();
    assert!(revision > changed);
    super::game_frame::capture(&mut c, &mut studio, renderer, gpu, revision, &before);
    studio.stop_sharing();
    assert_eq!(fs::read(root.join(map)).unwrap(), saved);
}
