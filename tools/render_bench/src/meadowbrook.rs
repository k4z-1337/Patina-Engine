//! The real Meadowbrook template's first frame as a neutral [`Scene`]: the template scene
//! instantiated as the exported player does (painted tiles, starter actors, the camera on the
//! player), then the current renderer's own extract (`extract_sprites`, then
//! `extract_tilemaps`) at the player's 320x180 view.
//!
//! The camera is rounded to whole pixels and the view moved to the origin, so both renderers
//! draw the same texels at scale 1. The player's 3x upscale, its banner text and its animation
//! are not part of the frame (the text-glyphs scene covers bitmap text).

use engine::core::{Resources, Transform, ViewportConfig, World};
use engine::glam::{UVec2, Vec2};
use engine::render::{Camera2d, ExtractedSprites, extract_sprites};
use engine::scene_sdk::{ComponentRegistry, PrefabRegistry, SceneDocument, starter};
use engine::sprite::starter_play::spawn_starter_actors;
use engine::tilemap;
use engine_assets::{AssetServer, ImageAsset};

use crate::scene::Scene;
use crate::scene_file;

/// The template scene this extracts.
pub const TEMPLATE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../distribution/templates/Meadowbrook/scenes/meadowbrook.scene.json"
);

/// Extracts the frame.
pub fn extract() -> Result<Scene, String> {
    let text = std::fs::read_to_string(TEMPLATE).map_err(|e| format!("{TEMPLATE}: {e}"))?;
    let doc = SceneDocument::from_json(&text).map_err(|e| format!("{TEMPLATE}: {e}"))?;
    let mut registry = ComponentRegistry::with_engine_defaults();
    let mut prefabs = PrefabRegistry::default();
    starter::register_starter_pack(&mut registry, &mut prefabs);
    registry.register(engine::script::patina_behavior_descriptor());
    let mut world = World::new();
    let live = doc
        .instantiate(&mut world, &registry, &prefabs)
        .map_err(|e| format!("instantiating Meadowbrook: {e}"))?;

    let png = engine::scene_sdk::starter_art::atlas_png()?;
    let atlas_image =
        ImageAsset::from_png_bytes(&png).map_err(|e| format!("starter atlas: {e}"))?;
    let mut assets = AssetServer::new("");
    let atlas = assets.insert(atlas_image);

    if let Some(project) = tilemap::starter::starter_project(&doc)? {
        let map = tilemap::starter::starter_tilemap(project, atlas.clone(), doc.tile_size);
        world.spawn((map, Transform::default()));
    }
    let order: Vec<_> = doc
        .entities
        .keys()
        .map(|id| live.scene_to_ecs[id])
        .collect();
    let cast = spawn_starter_actors(&mut world, order, &atlas, doc.tile_size);
    let player = cast.player.ok_or("Meadowbrook has no player spawn")?;
    // As the exported player's `starter_camera_target`: the player's foot, clamped to the map.
    #[allow(clippy::cast_precision_loss, reason = "tile sizes are far below 2^24")]
    let foot = starter::foot_offset(doc.tile_size.max(1) as f32);
    let target = world
        .get::<&Transform>(player)
        .map(|t| t.position.truncate() + foot)
        .map_err(|e| format!("player transform: {e}"))?;
    let target = starter::painted_bounds_px(&doc).map_or(target, |b| {
        starter::clamp_camera(target, b, Vec2::new(160.0, 90.0))
    });
    let camera = target.round();
    world.spawn((Camera2d::new(camera),));

    let size = UVec2::new(320, 180);
    let viewport = ViewportConfig {
        internal_size: size,
        ..ViewportConfig::default()
    };
    let mut res = Resources::new();
    res.insert(viewport.clone());
    res.insert(assets);
    let mut render_world = Resources::new();
    // The RenderPlugin's order: sprites (which clears the list), then the TilemapPlugin's tiles.
    extract_sprites(&world, &res, &mut render_world);
    tilemap::extract_tilemaps(&world, &res, &mut render_world);
    let sprites = render_world
        .remove::<ExtractedSprites>()
        .ok_or("the extract wrote no sprites")?;
    let assets = res.get::<AssetServer>().ok_or("asset server")?;
    #[allow(
        clippy::cast_possible_truncation,
        reason = "a whole number of pixels near 0"
    )]
    let origin = [(camera.x - 160.0) as i32, (camera.y - 90.0) as i32];
    scene_file::from_extracted(
        "meadowbrook",
        [size.x, size.y],
        rgba8(viewport.clear_color),
        origin,
        &sprites.sprites,
        assets,
    )
}

/// `Color` (0..=1 per channel) as the RGBA8 the scene file holds; the default clear colour is
/// itself made from RGBA8, so this is exact.
fn rgba8(c: engine::core::Color) -> [u8; 4] {
    // Rounded and clamped to 0..=255 first.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let channel = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    [channel(c.r), channel(c.g), channel(c.b), channel(c.a)]
}
