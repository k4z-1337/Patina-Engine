//! GPU readback test for tile-layer palette row cycling (`T-135` M4).
#![cfg(not(target_family = "wasm"))]

use std::sync::Arc;

use engine_assets::{AssetServer, ImageAsset, PaletteAsset};
use engine_core::Color;
use engine_render::palette::palette_lookup;
use engine_render::wgpu;
use engine_render::{
    GpuContext, RenderSettings, SceneTarget, SceneView, SpriteBatcher, SpritePalette,
    encode_world_2d_pass, read_texture_rgba8,
};
use engine_tilemap::{
    LdtkProject, TileAnimationSchema, TileExtractParams, TileLayerSettings, TilePaletteCycle,
    Tilemap, TilemapConfig, tile_phase_hash,
};
use glam::{IVec2, UVec2, Vec2};

type Rgba = [u8; 4];

const FIXTURE: &str = include_str!("fixtures/small.ldtk");
const CLEAR: Rgba = [10, 20, 30, 255];
const LOGICAL: UVec2 = UVec2::new(32, 24);

fn slot_at(x: u32, y: u32) -> u8 {
    match (x % 8, y % 8) {
        (0, 0) => 9,
        (1, 0) => 10,
        _ => ((y / 8) * 4 + x / 8 + 1) as u8,
    }
}

fn index_tileset_image() -> ImageAsset {
    let (w, h) = (32u32, 16u32);
    let mut rgba8 = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let s = slot_at(x, y);
            rgba8.extend_from_slice(&[s, s, s, 255]);
        }
    }
    ImageAsset {
        width: w,
        height: h,
        rgba8,
    }
}

/// 11-slot x 4-row strip (every alpha 255, slot 0 unused) where only slots 5..=8 (tile ids 4..=7,
/// the animated water frames) differ between rows.
fn water_palette_strip() -> PaletteAsset {
    let mut rgba8 = Vec::with_capacity(11 * 4 * 4);
    for row in 0..4u32 {
        for slot in 0..11u32 {
            let c: Rgba = match slot {
                0 => [0, 0, 0, 255],
                1..=4 => [30 + 20 * slot as u8, 120 + 10 * slot as u8, 60, 255],
                5..=8 => [
                    (20 + 15 * row + 10 * (slot - 5)) as u8,
                    (90 + 25 * row + 12 * (slot - 5)) as u8,
                    (180 + 15 * row) as u8,
                    255,
                ],
                9 => [255, 255, 255, 255],
                10 => [0, 0, 0, 255],
                _ => unreachable!(),
            };
            rgba8.extend_from_slice(&c);
        }
    }
    PaletteAsset {
        colors_per_row: 11,
        row_count: 4,
        rgba8,
    }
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
fn tile_palette_cycle_steps_rows_in_one_batch() {
    let gpu = GpuContext::new_headless_blocking(&RenderSettings::default())
        .expect("a GPU adapter is required for ENGINE_GPU_TESTS");
    let info = gpu.adapter.get_info();
    eprintln!("gpu_palette_cycle on {:?}: {}", info.backend, info.name);
    expect_backend(&info);

    let project = Arc::new(LdtkProject::from_json(FIXTURE, "").unwrap());
    let mut assets = AssetServer::new("");
    let handle = assets.insert(index_tileset_image());
    let strip = water_palette_strip();
    let strip_handle = assets.insert(strip.clone());

    let cycle = TilePaletteCycle::new(0, 4, 7.5);
    let mut hidden = TileLayerSettings::ground();
    hidden.visible = false;
    let config = TilemapConfig {
        levels: Some(vec!["Level_0".into()]),
        ..TilemapConfig::default()
    }
    .with_layer(
        "Ground",
        TileLayerSettings::ground()
            .with_palette(SpritePalette::new(strip_handle, 0))
            .with_palette_cycle(cycle),
    )
    .with_layer("Tufts", hidden.clone())
    .with_layer("Collision", hidden);

    let map = Tilemap::new(Arc::clone(&project), config).with_tileset_image(1, handle);
    assert_eq!(map.chunk_count(), 1);

    let target = SceneTarget::new(&gpu.device, LOGICAL);
    let mut batcher = SpriteBatcher::new(&gpu);
    let view = SceneView::new(Vec2::new(0.0, 4.0), 1, LOGICAL);
    assert_eq!(view.snap.texel_origin, IVec2::new(-16, -8));

    let level = project.level("Level_0").unwrap();
    let ground = level.layer("Ground").unwrap();
    let tileset = project.tileset(1).unwrap();
    let schema = TileAnimationSchema::default();
    let view_origin = level.world_position;
    let width = LOGICAL.x + 2;

    for tick in [0u64, 8, 16, 24, 32, 37] {
        let row = cycle.row_at(tick, 60.0);
        assert_eq!(row, ((tick / 8) % 4) as u32);

        let mut sprites = Vec::new();
        let params = TileExtractParams {
            tick,
            ..TileExtractParams::default()
        };
        assert_eq!(map.extract_into(&mut sprites, &params), 1);
        assert_eq!(sprites.len(), 12);

        let mut expected = vec![CLEAR; ((LOGICAL.x + 2) * (LOGICAL.y + 2)) as usize];
        for tile in &ground.tiles {
            let world = ground.origin + tile.px.as_vec2();
            let rect = match tileset
                .custom_data(tile.tile_id)
                .and_then(|d| schema.parse(d))
            {
                Some(anim) => {
                    let cell = (world / 8.0).floor().as_ivec2();
                    let phase = tile_phase_hash(cell.x, cell.y, ground.layer_def_uid as u32);
                    tileset.tile_rect(anim.frames[anim.frame_at(tick, 60.0, phase)])
                }
                None => engine_render::SpriteRect::new(tile.src.x, tile.src.y, 8, 8),
            };
            for y in 0..8u32 {
                for x in 0..8u32 {
                    let sx = if tile.flip_x { 7 - x } else { x };
                    let sy = if tile.flip_y { 7 - y } else { y };
                    let dest = world.as_ivec2() - view_origin + IVec2::new(x as i32, y as i32) + 1;
                    expected[(dest.y as u32 * width + dest.x as u32) as usize] =
                        palette_lookup(&strip, row, slot_at(rect.x + sx, rect.y + sy)).unwrap();
                }
            }
        }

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

        for (i, (actual, want)) in data.as_chunks::<4>().0.iter().zip(&expected).enumerate() {
            let (x, y) = (i as u32 % width, i as u32 / width);
            assert_eq!(actual, want, "tick={tick} scene texel ({x}, {y})");
        }
    }
}
