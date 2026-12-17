#![forbid(unsafe_code)]
//! LDtk tilemaps: loading, queries, animated tiles and chunked, depth-sorted drawing.
//!
//! - [`LdtkProject`] parses `.ldtk` JSON (worlds, levels, `Tiles` / `AutoLayer` / `IntGrid` /
//!   `Entities` layers, flips, layer offsets, typed entity and level fields, tileset custom
//!   data and enum tags) and answers queries: IntGrid value at a tile, world-to-tile
//!   coordinates (floored, so negative coordinates work), and entity listing.
//! - Animated tiles come from tileset `customData` through a configurable JSON schema
//!   ([`TileAnimationSchema`], see the [`anim`] module), advance on whole fixed ticks and get a
//!   per-tile random phase hashed from the tile position.
//! - [`Tilemap`] (a component) splits each tile layer into chunks (16x16 tiles by default).
//!   Every frame the chunks that overlap the view push their tiles into the renderer's
//!   `ExtractedSprites`, so tiles reuse the sprite batcher (one draw call per tileset run) and
//!   sort together with sprites by `SpriteSortKey`: a layer is either
//!   [`TileSortMode::Flat`] (drawn first within its render layer and elevation) or
//!   [`TileSortMode::YSorted`] (each tile by its bottom edge plus a per-layer offset).
//!
//! Register [`TilemapPlugin`] **after** `engine_render::RenderPlugin`, whose extract system
//! clears `ExtractedSprites` every frame.

#[cfg(feature = "terrain")]
pub use engine_scene::terrain as autotile;
pub mod anim;
#[cfg(feature = "aseprite-native")]
pub mod aseprite;
#[cfg(all(feature = "aseprite-native", feature = "scene"))]
mod aseprite_scene;
#[cfg(all(feature = "aseprite-native", feature = "scene"))]
pub use aseprite_scene::{TileImportLimits, TileImportState};
#[cfg(feature = "nav")]
mod navigation;
mod project;
mod render;
#[cfg(feature = "scene")]
pub mod starter;

pub use anim::{TileAnimation, TileAnimationSchema, tile_phase_hash, whole_ticks_per_frame};
pub use project::{
    EntityInstance, FieldInstance, FieldValue, IntGridValueDef, Layer, LayerDef, LayerKind,
    LdtkError, LdtkProject, LdtkWorld, Level, TileInstance, Tileset, TilesetRect,
};
pub use render::{
    TileChunk, TileExtractParams, TileLayerSettings, TilePaletteCycle, TileSortMode, Tilemap,
    TilemapConfig, TilemapLayer,
};

use std::sync::Arc;

use engine_assets::{AssetEvent, AssetServer, Handle, TilemapAsset};
use engine_core::{
    App, Entity, EventReader, GridProjection, InheritedVisibility, Plugin, Resources, Stage, Time,
    Transform, ViewportConfig, Visibility, World,
};
use engine_render::{
    ActiveLook, ExtractedLook, ExtractedSpriteOrder, ExtractedSprites, ExtractedViewBounds,
};
use glam::Vec2;

/// World pixels added around the view before chunk culling (covers external render targets a
/// little larger than the window and tiles taller than their cell).
pub const CULL_MARGIN: f32 = 64.0;

/// Builds a [`Tilemap`] on this entity from an LDtk asset once it has loaded, and rebuilds it
/// when the asset is hot-reloaded (`AssetEvent::Modified`). Tileset images already assigned
/// are kept across rebuilds.
#[derive(Debug, Clone)]
pub struct TilemapSource {
    /// The `.ldtk` asset (`AssetServer::load_tilemap`).
    pub asset: Handle<TilemapAsset>,
    /// Build configuration.
    pub config: TilemapConfig,
    /// Error of the last failed parse, if any.
    pub last_error: Option<String>,
}

impl TilemapSource {
    /// Builds from `asset` with `config`.
    pub fn new(asset: Handle<TilemapAsset>, config: TilemapConfig) -> Self {
        Self {
            asset,
            config,
            last_error: None,
        }
    }
}

/// Chunks drawn by the last [`extract_tilemaps`], stored in the `RenderWorld`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TilemapExtractStats {
    /// Chunks whose tiles were pushed.
    pub chunks: usize,
    /// Tiles pushed.
    pub tiles: usize,
}

/// Registers [`build_tilemap_sources`] and [`load_tileset_images`] in `Update` and
/// [`extract_tilemaps`] as an extract system.
#[derive(Debug, Default)]
pub struct TilemapPlugin;

impl Plugin for TilemapPlugin {
    fn build(&self, app: &mut App) {
        #[cfg(all(feature = "aseprite-native", feature = "scene"))]
        aseprite_scene::register(app);
        app.add_system(Stage::Update, build_tilemap_sources);
        app.add_system(Stage::Update, load_tileset_images);
        app.add_extract_system(extract_tilemaps);
    }
}

#[derive(Default)]
struct TilemapReloadReader(EventReader<AssetEvent<TilemapAsset>>);

/// `Update`: (re)builds the [`Tilemap`] of every [`TilemapSource`] whose asset is loaded and
/// has no tilemap yet or was modified.
pub fn build_tilemap_sources(world: &mut World, res: &mut Resources) {
    let mut reader = res.remove::<TilemapReloadReader>().unwrap_or_default();
    let modified: Vec<u64> = res
        .events::<AssetEvent<TilemapAsset>>()
        .map(|events| {
            reader
                .0
                .read(events)
                .filter_map(|e| match e {
                    AssetEvent::Modified(h) => Some(h.id().raw()),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default();
    res.insert(reader);

    let Some(server) = res.get::<AssetServer>() else {
        return;
    };
    let mut built = Vec::new();
    let mut failed = Vec::new();
    for (entity, source, existing) in world
        .query::<(Entity, &TilemapSource, Option<&Tilemap>)>()
        .iter()
    {
        let was_modified = modified.contains(&source.asset.id().raw());
        // Build once; after a failed parse, wait for the next modification.
        let needs_build = was_modified || (existing.is_none() && source.last_error.is_none());
        if !needs_build {
            continue;
        }
        let Some(asset) = server.get(&source.asset) else {
            continue;
        };
        match LdtkProject::from_asset(asset) {
            Ok(project) => {
                let mut tilemap = Tilemap::new(Arc::new(project), source.config.clone());
                if let Some(old) = existing {
                    for layer in old.layers() {
                        if let Some(image) = old.tileset_image(layer.tileset_uid) {
                            tilemap.set_tileset_image(layer.tileset_uid, image.clone());
                        }
                    }
                }
                built.push((entity, tilemap));
            }
            Err(e) => failed.push((entity, e.to_string())),
        }
    }
    for (entity, tilemap) in built {
        if let Ok(mut source) = world.get::<&mut TilemapSource>(entity) {
            source.last_error = None;
        }
        let _ = world.insert_one(entity, tilemap);
    }
    for (entity, error) in failed {
        if let Ok(mut source) = world.get::<&mut TilemapSource>(entity) {
            source.last_error = Some(error);
        }
    }
}

/// `Update`: starts loading the tileset images that tilemaps still lack (paths relative to the
/// project file).
pub fn load_tileset_images(world: &mut World, res: &mut Resources) {
    let Some(server) = res.get_mut::<AssetServer>() else {
        return;
    };
    for tilemap in world.query_mut::<&mut Tilemap>() {
        tilemap.load_missing_tileset_images(server);
    }
}

/// Extract system: pushes the tiles of every visible tilemap chunk into `ExtractedSprites`
/// (after `extract_sprites` has cleared and refilled it) and writes [`TilemapExtractStats`].
pub fn extract_tilemaps(world: &World, res: &Resources, render_world: &mut Resources) {
    let bounds = render_world
        .get::<ExtractedViewBounds>()
        .map(|b| b.expanded(CULL_MARGIN));
    let (tick, fixed_hz) = res.get::<Time>().map_or((0, 60.0), |t| {
        (t.fixed_tick_count(), fixed_hz(t.fixed_delta_secs()))
    });
    let animate_palettes = palette_cycles_enabled(res, render_world);
    let projection = res.get::<GridProjection>().copied().unwrap_or_default();
    let order = render_world.remove::<ExtractedSpriteOrder>();
    #[cfg(feature = "materials")]
    let mut surfaces = render_world
        .remove::<engine_render::material::ExtractedSurfaces>()
        .unwrap_or_default();
    #[cfg(feature = "materials")]
    let library = res.get::<engine_render::material::MaterialLibrary>();
    let out = render_world.get_or_insert_default::<ExtractedSprites>();
    let before = out.sprites.len();
    let mut chunks = 0;
    let mut query = world.query::<(
        Entity,
        &Tilemap,
        Option<&Transform>,
        Option<&Visibility>,
        Option<&InheritedVisibility>,
    )>();
    for (entity, tilemap, transform, visibility, inherited) in query.iter() {
        if visibility.is_some_and(|v| !v.visible) || inherited.is_some_and(|v| !v.0) {
            continue;
        }
        let params = TileExtractParams {
            offset: transform.map_or(Vec2::ZERO, |t| t.position.truncate()),
            bounds,
            tick,
            fixed_hz,
            id_salt: u64::from(entity.id()),
            animate_palettes,
        };
        let entity_key = order
            .as_ref()
            .and_then(|o| o.tilemap_key(world, entity, params.offset));
        let plane = render::TilePlane::new(projection, transform, entity_key);
        #[cfg(feature = "materials")]
        if let Some(binding) = library.and_then(|l| l.entity_surface(entity)) {
            let default = engine_render::material::TileSurfaceFilter::default();
            let selection = world
                .get::<&engine_render::material::TileSurfaceFilter>(entity)
                .ok();
            let filter = selection.as_deref().unwrap_or(&default);
            // A painted selection belongs to the map, even if its authoring entity
            // also draws an Aseprite tilemap with an identically named layer.
            if filter.target == engine_render::material::TileFilterTarget::Entity {
                chunks += tilemap.extract_selected(
                    &mut out.sprites,
                    &params,
                    plane,
                    Some((binding, filter, &mut surfaces)),
                );
                continue;
            }
        }
        chunks += tilemap.extract_selected(
            &mut out.sprites,
            &params,
            plane,
            #[cfg(feature = "materials")]
            None,
        );
    }
    let tiles = out.sprites.len() - before;
    if let Some(order) = order {
        render_world.insert(order);
    }
    #[cfg(feature = "materials")]
    render_world.insert(surfaces);
    render_world.insert(TilemapExtractStats { chunks, tiles });
}

/// Whether tile palette rows cycle this frame. Uses `ActiveLook::palette_cycle` (off at
/// `LookQuality::Off` and under reduced motion) when an `ExtractedLook` exists, otherwise the
/// engine's accessibility switch `ViewportConfig::reduced_motion`.
pub fn palette_cycles_enabled(res: &Resources, render_world: &Resources) -> bool {
    match render_world.get::<ExtractedLook>() {
        Some(look) => ActiveLook::resolve(look, None).palette_cycle,
        None => !res
            .get::<ViewportConfig>()
            .is_some_and(|v| v.reduced_motion),
    }
}

/// Fixed step rate from the fixed delta, rounded to 1/1000 Hz (`60` when unknown).
fn fixed_hz(fixed_delta_secs: f32) -> f32 {
    if fixed_delta_secs.is_finite() && fixed_delta_secs > 0.0 {
        ((1.0 / f64::from(fixed_delta_secs) * 1000.0).round() / 1000.0) as f32
    } else {
        60.0
    }
}

#[cfg(test)]
mod tests;
