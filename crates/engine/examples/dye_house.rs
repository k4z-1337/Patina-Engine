//! Printed fabric with one ordinary sprite, one shaded sprite and a filtered LDtk layer.
use engine::{
    glam::UVec2,
    prelude::*,
    render::{
        Camera2d, RenderPlugin, Sprite,
        material::{MaterialInstance2d, MaterialPlugin, Parameter, TileSurfaceFilter},
    },
    tilemap::{LdtkProject, Tilemap, TilemapConfig, TilemapPlugin},
};
use std::sync::Arc;
#[path = "common/pixel_canvas.rs"]
mod pixel_canvas;
#[path = "common/pixel_glyphs.rs"]
mod pixel_glyphs;
use pixel_canvas::PixelCanvas;
const SIZE: UVec2 = UVec2::new(320, 184);
const RAW: [u8; 3] = [240, 208, 160];
const THREAD: [u8; 3] = [85, 70, 62];
struct Loom {
    sprite: Entity,
    tiles: Entity,
    dye: usize,
    mirror: bool,
}
fn material(dye: usize, mirrored: bool) -> MaterialInstance2d {
    let factor = [[1., 1., 1., 1.], [1., 0.5, 0.25, 1.], [0.25, 0.75, 1., 1.]][dye];
    MaterialInstance2d {
        material: "ink.material.json".into(),
        overrides: [
            ("color".into(), Parameter::Vec4(factor)),
            ("mirror".into(), Parameter::Float(f32::from(mirrored))),
        ]
        .into(),
    }
}
fn cloth() -> ImageAsset {
    let mut c = PixelCanvas::new(46, 36, [0; 4]);
    c.rect(0, 0, 46, 31, RAW);
    for x in 0..46 {
        for y in 0..(5 - x % 6) {
            c.dot(x, 31 + y, RAW);
        }
    }
    c.rect(5, 0, 3, 31, THREAD);
    c.rect(11, 0, 1, 31, THREAD);
    c.rect(0, 25, 46, 2, THREAD);
    // Loose threads reveal the wall through half-coverage fiber on the last woven row.
    for texel in &mut c.0.rgba8.as_chunks_mut::<4>().0[30 * 46..31 * 46] {
        texel[3] = 128;
    }
    c.0
}
fn tiles() -> ImageAsset {
    let mut c = PixelCanvas::new(32, 16, [RAW[0], RAW[1], RAW[2], 255]);
    for x in 0..32 {
        c.dot(x, 15, THREAD);
        c.dot(x, (x % 16 - 7).abs() + 4, THREAD);
    }
    c.rect(0, 0, 1, 16, THREAD);
    c.rect(16, 0, 1, 16, THREAD);
    c.0
}
fn setup(world: &mut World, res: &mut Resources) {
    let server = res.get_mut::<AssetServer>().unwrap();
    let mut wall = PixelCanvas::new(320, 184, [47, 53, 55, 255]);
    wall.rect(0, 0, 320, 32, [36, 41, 41]);
    wall.text(14, 8, "Dye house", 2, [236, 220, 183]);
    wall.text(56, 39, "Source cloth", 1, [236, 220, 183]);
    wall.text(191, 39, "Dyed cloth", 1, [236, 220, 183]);
    wall.rect(42, 51, 237, 3, [166, 138, 102]);
    wall.text(48, 99, "Woven border", 1, [236, 220, 183]);
    wall.text(
        12,
        163,
        "0 Original  1 Ochre  2 Teal  M Mirror",
        1,
        [236, 220, 183],
    );
    world.spawn((
        Sprite::new(server.insert(wall.0)),
        Transform::IDENTITY,
        RenderLayer::PARALLAX_BG,
    ));
    let swatch = server.insert(cloth());
    world.spawn((
        Sprite::new(swatch.clone()),
        Transform::from_xy(66., 55.),
        RenderLayer::ACTORS,
    ));
    let sprite = world.spawn((
        Sprite::new(swatch),
        Transform::from_xy(204., 55.),
        RenderLayer::ACTORS,
        material(1, false),
    ));
    let doc = Arc::new(
        LdtkProject::from_json(include_str!("../../../testdata/materials/loom.ldtk"), "").unwrap(),
    );
    let map =
        Tilemap::new(doc, TilemapConfig::default()).with_tileset_image(1, server.insert(tiles()));
    let tiles = world.spawn((
        map,
        Transform::from_xy(48., 116.),
        material(1, false),
        TileSurfaceFilter {
            layer: "Weave".into(),
            tile_id: 1,
            ..TileSurfaceFilter::default()
        },
    ));
    world.spawn((Camera2d::new(SIZE.as_vec2() * 0.5),));
    res.insert(Loom {
        sprite,
        tiles,
        dye: 1,
        mirror: false,
    });
}
fn control(world: &mut World, res: &mut Resources) {
    let keys = res.get::<InputState>().unwrap();
    let choice = [KeyCode::Digit0, KeyCode::Digit1, KeyCode::Digit2]
        .into_iter()
        .position(|k| keys.key_just_pressed(k));
    let mirror = keys.key_just_pressed(KeyCode::KeyM);
    if choice.is_none() && !mirror {
        return;
    }
    let loom = res.get_mut::<Loom>().unwrap();
    loom.dye = choice.unwrap_or(loom.dye);
    loom.mirror ^= mirror;
    for e in [loom.sprite, loom.tiles] {
        *world.get::<&mut MaterialInstance2d>(e).unwrap() = material(loom.dye, loom.mirror);
    }
}
fn main() {
    let mut app = App::new(AppConfig {
        title: "Dye house".into(),
        viewport: ViewportConfig {
            internal_size: SIZE,
            ..Default::default()
        },
        ..Default::default()
    });
    #[cfg(not(target_family = "wasm"))]
    let path = "testdata/materials";
    #[cfg(target_family = "wasm")]
    let path = "assets";
    app.add_plugin(PlatformPlugin {
        window: WindowConfig {
            initial_size: SIZE * 2,
            ..Default::default()
        },
    })
    .add_plugin(AssetPlugin {
        base_dir: path.into(),
    })
    .add_plugin(InputPlugin)
    .add_plugin(RenderPlugin::default())
    .add_plugin(TilemapPlugin)
    .add_plugin(MaterialPlugin)
    .add_system(Stage::Startup, setup)
    .add_system(Stage::Update, control);
    app.run();
}
