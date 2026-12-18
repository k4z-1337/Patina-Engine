//! GPU readback test: one tile chunk (flips, an animated tile with its hashed phase) drawn
//! through the sprite batcher must produce exact pixels.
//!
//! Ignored by default because CI may have no GPU. Run with:
//! `ENGINE_GPU_TESTS=1 cargo test -p engine_tilemap --test gpu_chunk`
//! (add `WGPU_BACKEND=gl` to exercise the GL / WebGL2-style path on desktop).
#![cfg(not(target_family = "wasm"))]

use std::sync::Arc;

use engine_assets::{AssetServer, ImageAsset};
use engine_core::Color;
use engine_render::wgpu;
use engine_render::{
    GpuContext, RenderSettings, SceneTarget, SceneView, SpriteBatcher, encode_world_2d_pass,
    read_texture_rgba8,
};
use engine_tilemap::{
    LdtkProject, TileAnimationSchema, TileExtractParams, TileLayerSettings, Tilemap, TilemapConfig,
    tile_phase_hash,
};
use glam::{IVec2, UVec2, Vec2};

type Rgba = [u8; 4];

const FIXTURE: &str = include_str!("fixtures/small.ldtk");
const CLEAR: Rgba = [10, 20, 30, 255];
const LOGICAL: UVec2 = UVec2::new(32, 24);
const TICK: u64 = 37;

/// 4x2 tiles of 8 px: a distinct colour per tile id plus a white marker on each tile's
/// top-left texel and a black one right of it, so every flip is visible.
fn tileset_image() -> ImageAsset {
    let colours: [Rgba; 8] = [
        [60, 140, 70, 255],
        [90, 170, 80, 255],
        [120, 110, 100, 255],
        [40, 120, 40, 255],
        [40, 90, 200, 255],
        [50, 110, 210, 255],
        [60, 130, 220, 255],
        [70, 150, 230, 255],
    ];
    let (w, h) = (32u32, 16u32);
    let mut rgba8 = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let id = (y / 8) * 4 + x / 8;
            let c = match (x % 8, y % 8) {
                (0, 0) => [255, 255, 255, 255],
                (1, 0) => [0, 0, 0, 255],
                _ => colours[id as usize],
            };
            rgba8.extend_from_slice(&c);
        }
    }
    ImageAsset {
        width: w,
        height: h,
        rgba8,
    }
}

fn texel(image: &ImageAsset, x: u32, y: u32) -> Rgba {
    let i = ((y * image.width + x) * 4) as usize;
    [
        image.rgba8[i],
        image.rgba8[i + 1],
        image.rgba8[i + 2],
        image.rgba8[i + 3],
    ]
}

/// Fails closed on the backend CI asked for: a set `PATINA_EXPECT_GPU_BACKEND` must name the
/// adapter wgpu picked, or this readback would pass on the wrong driver.
fn expect_backend(info: &wgpu::AdapterInfo) {
    let Some(raw) = std::env::var_os("PATINA_EXPECT_GPU_BACKEND") else {
        return;
    };
    // A set variable always demands a backend; a blank one would otherwise pass anywhere.
    let expected = raw
        .to_str()
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| {
            panic!("PATINA_EXPECT_GPU_BACKEND is set but blank or not UTF-8 ({raw:?}); name vulkan or gl, or unset it")
        });
    assert!(
        info.backend.to_str().eq_ignore_ascii_case(expected),
        "PATINA_EXPECT_GPU_BACKEND={expected:?} but wgpu picked {:?} ({}, driver {} {}); set WGPU_BACKEND={} so only that backend is enumerated",
        info.backend,
        info.name,
        info.driver,
        info.driver_info,
        expected
    );
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn one_tile_chunk_renders_exact_pixels() {
    let gpu = GpuContext::new_headless_blocking(&RenderSettings::default())
        .expect("a GPU adapter is required for ENGINE_GPU_TESTS");
    let info = gpu.adapter.get_info();
    eprintln!("gpu_chunk on {:?}: {}", info.backend, info.name);
    expect_backend(&info);

    let project = Arc::new(LdtkProject::from_json(FIXTURE, "").unwrap());
    let mut hidden = TileLayerSettings::ground();
    hidden.visible = false;
    let config = TilemapConfig {
        levels: Some(vec!["Level_0".into()]),
        ..TilemapConfig::default()
    }
    .with_layer("Tufts", hidden.clone())
    .with_layer("Collision", hidden);

    let mut assets = AssetServer::new("");
    let image = tileset_image();
    let reference = image.clone();
    let handle = assets.insert(image);
    let map = Tilemap::new(Arc::clone(&project), config).with_tileset_image(1, handle);
    assert_eq!(
        map.chunk_count(),
        1,
        "the whole Ground layer is one 16x16 chunk"
    );

    let mut sprites = Vec::new();
    let params = TileExtractParams {
        tick: TICK,
        ..TileExtractParams::default()
    };
    assert_eq!(map.extract_into(&mut sprites, &params), 1);
    assert_eq!(sprites.len(), 12);

    // Expected scene: every Ground tile copied texel by texel from the tileset, honouring flip
    // bits and the animated tile's frame at TICK with its position-hashed phase.
    let level = project.level("Level_0").unwrap();
    let ground = level.layer("Ground").unwrap();
    let tileset = project.tileset(1).unwrap();
    let schema = TileAnimationSchema::default();
    let view_origin = level.world_position; // world (-16, -8) lands on target texel (1, 1)
    let mut expected = vec![CLEAR; ((LOGICAL.x + 2) * (LOGICAL.y + 2)) as usize];
    let width = LOGICAL.x + 2;
    for tile in &ground.tiles {
        let world = ground.origin + tile.px.as_vec2();
        let rect = match tileset
            .custom_data(tile.tile_id)
            .and_then(|d| schema.parse(d))
        {
            Some(anim) => {
                let cell = (world / 8.0).floor().as_ivec2();
                let phase = tile_phase_hash(cell.x, cell.y, ground.layer_def_uid as u32);
                tileset.tile_rect(anim.frames[anim.frame_at(TICK, 60.0, phase)])
            }
            None => engine_render::SpriteRect::new(tile.src.x, tile.src.y, 8, 8),
        };
        for y in 0..8u32 {
            for x in 0..8u32 {
                let sx = if tile.flip_x { 7 - x } else { x };
                let sy = if tile.flip_y { 7 - y } else { y };
                let dest = world.as_ivec2() - view_origin + IVec2::new(x as i32, y as i32) + 1;
                expected[(dest.y as u32 * width + dest.x as u32) as usize] =
                    texel(&reference, rect.x + sx, rect.y + sy);
            }
        }
    }

    let target = SceneTarget::new(&gpu.device, LOGICAL);
    let mut batcher = SpriteBatcher::new(&gpu);
    // View top-left = camera - (16, 12) = (-16, -8).
    let view = SceneView::new(Vec2::new(0.0, 4.0), 1, LOGICAL);
    assert_eq!(view.snap.texel_origin, IVec2::new(-16, -8));
    let stats = batcher.prepare(&gpu, &view, &sprites, &assets);
    assert_eq!((stats.drawn, stats.batches), (12, 1));

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let clear = Color::from_rgba8(CLEAR[0], CLEAR[1], CLEAR[2], CLEAR[3]);
    assert_eq!(
        encode_world_2d_pass(&mut encoder, &target, &batcher, clear),
        1
    );
    gpu.queue.submit(std::iter::once(encoder.finish()));
    let data = read_texture_rgba8(&gpu, target.color_texture()).unwrap();

    for (i, (actual, want)) in data.chunks(4).zip(&expected).enumerate() {
        let (x, y) = (i as u32 % width, i as u32 / width);
        assert_eq!(actual, want, "scene texel ({x}, {y})");
    }
}
