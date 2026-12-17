//! Chunked tile drawing through the renderer's sprite batcher, with tile layers taking part in
//! the depth sort.

#[cfg(feature = "terrain")]
#[path = "render_terrain.rs"]
mod terrain_updates;

use std::collections::HashMap;
use std::sync::Arc;

use engine_assets::{AssetServer, Handle, ImageAsset};
use engine_core::{Color, GridProjection, RenderLayer, Transform};
use engine_render::{
    ExtractedSprite, ExtractedViewBounds, SpritePalette, SpriteRect, SpriteSortKey,
};
use glam::{IVec2, Mat2, Vec2};

use crate::anim::{TileAnimation, TileAnimationSchema, tile_phase_hash, whole_ticks_per_frame};
use crate::project::{LayerKind, LdtkProject};

/// How a tile layer sorts against sprites (and other tile layers) inside its render layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TileSortMode {
    /// Drawn before everything else of the same render layer and elevation (ground, floors,
    /// bridge decks). Flat layers keep their LDtk order among themselves.
    Flat,
    /// Every tile sorts by its bottom edge plus `offset_y`, interleaving with sprites by
    /// `(elevation, y)` (grass tufts, fence fronts, tall grass).
    YSorted {
        /// Added to each tile's bottom edge (negative to sort a two-tile-tall top half by the
        /// lower tile's edge, for example).
        offset_y: f32,
    },
}

/// Cycles the palette row of every tile of a layer on whole fixed ticks (e.g. a water
/// shimmer). Rows `first_row .. first_row + row_count` of the layer's palette strip show in
/// turn, all tiles in phase. The row is per instance, so every row shares one batch: no texture
/// re-upload, no shader change.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TilePaletteCycle {
    /// First row shown (and the row held while cycling is frozen).
    pub first_row: u32,
    /// Rows in the cycle.
    pub row_count: u32,
    /// Rows per second.
    pub fps: f32,
}

impl TilePaletteCycle {
    pub const fn new(first_row: u32, row_count: u32, fps: f32) -> Self {
        Self {
            first_row,
            row_count,
            fps,
        }
    }

    /// Row at fixed tick `tick`; `first_row` for `fps <= 0`, non-finite `fps` or < 2 rows.
    pub fn row_at(&self, tick: u64, fixed_hz: f32) -> u32 {
        if !(self.fps.is_finite() && self.fps > 0.0) || self.row_count < 2 {
            return self.first_row;
        }
        let per_row = u64::from(whole_ticks_per_frame(self.fps, fixed_hz));
        self.first_row
            .saturating_add(((tick / per_row) % u64::from(self.row_count)) as u32)
    }
}

/// Render settings of one tile layer.
#[derive(Debug, Clone, PartialEq)]
pub struct TileLayerSettings {
    /// Render layer of the tiles (sprites use `RenderLayer::ACTORS` by default).
    pub render_layer: RenderLayer,
    /// Elevation tier; sorts like `YSort::elevation`.
    pub elevation: f32,
    /// Sort mode.
    pub sort: TileSortMode,
    /// Tie-breaker at equal `(elevation, y)`, like `YSort::z_bias`. Flat layers add their LDtk
    /// draw index so stacked flat layers keep their editor order.
    pub z_bias: i16,
    /// Draw the layer at all.
    pub visible: bool,
    /// Multiplied with every tile (the layer and tile opacity multiply its alpha).
    pub tint: Color,
    /// Indexed palette remap for every tile of the layer (the tileset image is then an index
    /// image), the same path as sprites (ADR-0003 §2).
    pub palette: Option<SpritePalette>,
    /// Cycles `palette`'s row on whole fixed ticks; replaces `palette.row`. Ignored without `palette`.
    pub palette_cycle: Option<TilePaletteCycle>,
}

impl Default for TileLayerSettings {
    fn default() -> Self {
        Self::ground()
    }
}

impl TileLayerSettings {
    /// Flat layer in `RenderLayer::GROUND`, below every actor (the default).
    pub fn ground() -> Self {
        Self {
            render_layer: RenderLayer::GROUND,
            elevation: 0.0,
            sort: TileSortMode::Flat,
            z_bias: 0,
            visible: true,
            tint: Color::WHITE,
            palette: None,
            palette_cycle: None,
        }
    }

    /// Flat layer drawn first within `elevation` among the actors (bridge decks, floors on
    /// an upper tier).
    pub fn flat(render_layer: RenderLayer, elevation: f32) -> Self {
        Self {
            render_layer,
            elevation,
            ..Self::ground()
        }
    }

    /// Y-sorted layer among the actors (`RenderLayer::ACTORS`, elevation `0`).
    pub fn y_sorted(offset_y: f32) -> Self {
        Self {
            render_layer: RenderLayer::ACTORS,
            sort: TileSortMode::YSorted { offset_y },
            ..Self::ground()
        }
    }

    /// Builder: sets the elevation.
    #[must_use]
    pub fn with_elevation(mut self, elevation: f32) -> Self {
        self.elevation = elevation;
        self
    }

    /// Builder: sets the z-bias.
    #[must_use]
    pub fn with_z_bias(mut self, z_bias: i16) -> Self {
        self.z_bias = z_bias;
        self
    }

    /// Builder: sets the palette remap.
    #[must_use]
    pub fn with_palette(mut self, palette: SpritePalette) -> Self {
        self.palette = Some(palette);
        self
    }

    /// Builder: sets the fixed-tick palette row cycle.
    #[must_use]
    pub fn with_palette_cycle(mut self, cycle: TilePaletteCycle) -> Self {
        self.palette_cycle = Some(cycle);
        self
    }

    /// Sort key of a tile whose bottom edge is at world `bottom_y`. `draw_index` is the layer's
    /// position in the LDtk stack (0 = bottom).
    pub fn sort_key(&self, bottom_y: f32, draw_index: u32) -> SpriteSortKey {
        match self.sort {
            TileSortMode::Flat => SpriteSortKey::from_parts(
                self.render_layer.0,
                self.elevation,
                f32::NEG_INFINITY,
                self.z_bias
                    .saturating_add(i16::try_from(draw_index).unwrap_or(i16::MAX)),
            ),
            TileSortMode::YSorted { offset_y } => SpriteSortKey::from_parts(
                self.render_layer.0,
                self.elevation,
                bottom_y + offset_y,
                self.z_bias,
            ),
        }
    }
}

/// How a [`Tilemap`] is built from a project.
#[derive(Debug, Clone, PartialEq)]
pub struct TilemapConfig {
    /// Per-layer settings by LDtk layer identifier.
    pub layers: HashMap<String, TileLayerSettings>,
    /// Settings of layers not listed in `layers`.
    pub default_layer: TileLayerSettings,
    /// Chunk edge in tiles (default `16`).
    pub chunk_size: u32,
    /// Custom-data keys of animated tiles.
    pub animation_schema: TileAnimationSchema,
    /// Levels to build (`None` = every level).
    pub levels: Option<Vec<String>>,
    /// Skip layers saved hidden in the editor (default `true`).
    pub respect_editor_visibility: bool,
    /// Texture pixel multiplier relative to the LDtk logical `tile_grid_size` (`1` by default;
    /// `2` when mounting a `2×` HD tileset atlas such as `64×64` tiles onto a `32×32` logical grid).
    pub atlas_scale: u32,
}

impl Default for TilemapConfig {
    fn default() -> Self {
        Self {
            layers: HashMap::new(),
            default_layer: TileLayerSettings::ground(),
            chunk_size: 16,
            animation_schema: TileAnimationSchema::default(),
            levels: None,
            respect_editor_visibility: true,
            atlas_scale: 1,
        }
    }
}

impl TilemapConfig {
    /// Builder: sets the HD tileset pixel scale relative to the logical LDtk grid (`1` by default).
    #[must_use]
    pub fn with_atlas_scale(mut self, scale: u32) -> Self {
        self.atlas_scale = scale.max(1);
        self
    }

    /// Builder: settings for layer `identifier`.
    #[must_use]
    pub fn with_layer(
        mut self,
        identifier: impl Into<String>,
        settings: TileLayerSettings,
    ) -> Self {
        self.layers.insert(identifier.into(), settings);
        self
    }

    /// Settings of layer `identifier`.
    pub fn layer_settings(&self, identifier: &str) -> &TileLayerSettings {
        self.layers.get(identifier).unwrap_or(&self.default_layer)
    }
}

#[derive(Debug, Clone, PartialEq)]
struct ChunkTile {
    #[cfg(feature = "materials")]
    tile_id: i32,
    #[cfg(feature = "terrain")]
    cell: IVec2,
    position: Vec2,
    rect: SpriteRect,
    flip_x: bool,
    flip_y: bool,
    alpha: f32,
    animation: Option<u32>,
    phase: u32,
    order: u32,
}

/// A square block of tiles of one layer, culled as a whole.
#[derive(Debug, Clone, PartialEq)]
pub struct TileChunk {
    /// Chunk cell (layer pixels / chunk pixels, floored).
    pub coord: IVec2,
    /// World-space top-left of the chunk's tiles.
    pub min: Vec2,
    /// World-space bottom-right of the chunk's tiles.
    pub max: Vec2,
    tiles: Vec<ChunkTile>,
}

impl TileChunk {
    /// Number of tiles in the chunk.
    pub fn len(&self) -> usize {
        self.tiles.len()
    }

    /// Whether the chunk is empty (never true for built chunks).
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }
}

/// One drawable tile layer of a level.
#[derive(Debug, Clone, PartialEq)]
pub struct TilemapLayer {
    /// Level identifier.
    pub level: String,
    /// Layer identifier.
    pub identifier: String,
    /// Tileset uid of the tiles.
    pub tileset_uid: i64,
    /// Effective settings.
    pub settings: TileLayerSettings,
    /// Position in the level's LDtk stack, `0` = bottom.
    pub draw_index: u32,
    /// Chunks in row-major chunk order.
    pub chunks: Vec<TileChunk>,
    sequence: u32,
    #[cfg(feature = "terrain")]
    next_order: u64,
}

#[derive(Debug, Clone, PartialEq)]
struct ResolvedAnimation {
    animation: TileAnimation,
    rects: Vec<SpriteRect>,
}

/// Per-frame inputs of [`Tilemap::extract_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileExtractParams {
    /// World offset added to every tile (the tilemap entity's translation).
    pub offset: Vec2,
    /// Visible world rectangle (chunks outside are skipped); `None` draws every chunk.
    pub bounds: Option<ExtractedViewBounds>,
    /// Fixed tick count driving animated tiles.
    pub tick: u64,
    /// Fixed step rate.
    pub fixed_hz: f32,
    /// Mixed into the tiles' stable ids so several tilemaps never tie.
    pub id_salt: u64,
    /// Palette cycles advance; `false` holds `first_row`.
    pub animate_palettes: bool,
}

impl Default for TileExtractParams {
    fn default() -> Self {
        Self {
            offset: Vec2::ZERO,
            bounds: None,
            tick: 0,
            fixed_hz: 60.0,
            id_salt: 0,
            animate_palettes: true,
        }
    }
}

/// The affine ground plane of one map for this frame. Layer offsets,
/// animation and UV flips stay in the source map's logical pixels.
#[derive(Clone, Copy)]
pub(super) struct TilePlane {
    projection: GridProjection,
    linear: Mat2,
    entity_key: Option<SpriteSortKey>,
}

impl TilePlane {
    pub(super) fn new(
        projection: GridProjection,
        transform: Option<&Transform>,
        entity_key: Option<SpriteSortKey>,
    ) -> Self {
        let mut linear = projection.matrix();
        if projection == GridProjection::Isometric2to1
            && let Some(t) = transform
        {
            let m = t.compute_matrix();
            linear *= Mat2::from_cols(
                m.x_axis.truncate().truncate(),
                m.y_axis.truncate().truncate(),
            );
        }
        Self {
            projection,
            linear,
            entity_key,
        }
    }

    fn overlaps(self, chunk: &TileChunk, offset: Vec2, bounds: ExtractedViewBounds) -> bool {
        if self.projection == GridProjection::Orthogonal {
            return bounds.overlaps(chunk.min + offset, chunk.max + offset);
        }
        // All four transformed corners contribute, including when the map
        // has a rotation, a reflection or non-uniform scale.
        let center = offset + self.linear * ((chunk.min + chunk.max) * 0.5);
        let half = (chunk.max - chunk.min) * 0.5;
        let extent = self.linear.x_axis.abs() * half.x + self.linear.y_axis.abs() * half.y;
        bounds.overlaps(center - extent, center + extent)
    }

    fn tile(
        self,
        layer: &TilemapLayer,
        offset: Vec2,
        position: Vec2,
        size: Vec2,
    ) -> (Vec2, SpriteSortKey) {
        let settings = &layer.settings;
        if self.projection == GridProjection::Orthogonal {
            let min = position + offset;
            return (
                min + size * 0.5,
                settings.sort_key(min.y + size.y, layer.draw_index),
            );
        }
        let center = position + size * 0.5;
        let key = self.entity_key.unwrap_or_else(|| match settings.sort {
            TileSortMode::Flat => settings.sort_key(0.0, layer.draw_index),
            TileSortMode::YSorted { offset_y } => {
                let foot = center + Vec2::new(0.0, size.y * 0.5 + offset_y);
                SpriteSortKey::from_parts(
                    settings.render_layer.0,
                    settings.elevation,
                    (offset + self.linear * foot).y,
                    settings.z_bias,
                )
            }
        });
        (
            offset + self.linear * center,
            key.with_diamond_layer(layer.draw_index),
        )
    }
}

/// A drawable LDtk project (an ECS component): tile layers pre-split into chunks, animated
/// tiles resolved, and the tileset images to draw with.
///
/// Every frame, `extract_tilemaps` (registered by `TilemapPlugin`) pushes the tiles of the
/// visible chunks into `ExtractedSprites`, so tiles and sprites share one sort and one batcher.
/// The entity transform translates the whole map. Diamond maps also apply
/// its rotation and scale in logical space before projecting to the view.
#[derive(Debug, Clone)]
pub struct Tilemap {
    project: Arc<LdtkProject>,
    config: TilemapConfig,
    layers: Vec<TilemapLayer>,
    animations: Vec<ResolvedAnimation>,
    #[cfg(feature = "terrain")]
    animation_index: HashMap<(i64, i32), u32>,
    images: HashMap<i64, Handle<ImageAsset>>,
}

impl Tilemap {
    /// Builds the chunks of every (selected) level's tile layers.
    pub fn new(project: Arc<LdtkProject>, config: TilemapConfig) -> Self {
        let mut animations = Vec::new();
        let mut animation_index: HashMap<(i64, i32), u32> = HashMap::new();
        for tileset in &project.tilesets {
            let mut ids: Vec<_> = tileset.custom_data.keys().copied().collect();
            ids.sort_unstable();
            for id in ids {
                let Some(animation) = config.animation_schema.parse(&tileset.custom_data[&id])
                else {
                    continue;
                };
                let rects = animation
                    .frames
                    .iter()
                    .map(|&f| tileset.tile_rect(f))
                    .collect();
                animation_index.insert((tileset.uid, id), animations.len() as u32);
                animations.push(ResolvedAnimation { animation, rects });
            }
        }

        let chunk_size = config.chunk_size.max(1);
        let mut layers = Vec::new();
        for level in project.levels() {
            if config
                .levels
                .as_ref()
                .is_some_and(|names| !names.contains(&level.identifier))
            {
                continue;
            }
            let count = level.layers.len() as u32;
            for (i, layer) in level.layers.iter().enumerate().rev() {
                let draw_index = count - 1 - i as u32;
                let settings = config.layer_settings(&layer.identifier).clone();
                if !settings.visible
                    || (config.respect_editor_visibility && !layer.visible)
                    || layer.kind == LayerKind::Entities
                    || layer.tiles.is_empty()
                {
                    continue;
                }
                let Some(tileset) = layer.tileset_uid.and_then(|uid| project.tileset(uid)) else {
                    continue;
                };
                let tile_size = tileset.tile_grid_size;
                let chunk_px = (chunk_size * layer.grid_size.max(1)) as f32;
                let mut chunks: HashMap<IVec2, TileChunk> = HashMap::new();
                for (order, tile) in layer.tiles.iter().enumerate() {
                    let position = layer.origin + tile.px.as_vec2();
                    let coord = (tile.px.as_vec2() / chunk_px).floor().as_ivec2();
                    let cell = (position / layer.grid_size.max(1) as f32)
                        .floor()
                        .as_ivec2();
                    let animation = animation_index.get(&(tileset.uid, tile.tile_id)).copied();
                    let size = Vec2::splat(tile_size as f32);
                    let chunk = chunks.entry(coord).or_insert_with(|| TileChunk {
                        coord,
                        min: position,
                        max: position + size,
                        tiles: Vec::new(),
                    });
                    chunk.min = chunk.min.min(position);
                    chunk.max = chunk.max.max(position + size);
                    chunk.tiles.push(ChunkTile {
                        #[cfg(feature = "materials")]
                        tile_id: tile.tile_id,
                        #[cfg(feature = "terrain")]
                        cell: IVec2::new(
                            (i64::from(tile.px.x).div_euclid(i64::from(layer.grid_size.max(1))))
                                as i32,
                            (i64::from(tile.px.y).div_euclid(i64::from(layer.grid_size.max(1))))
                                as i32,
                        ),
                        position,
                        rect: SpriteRect::new(tile.src.x, tile.src.y, tile_size, tile_size),
                        flip_x: tile.flip_x,
                        flip_y: tile.flip_y,
                        alpha: tile.alpha * layer.opacity,
                        animation,
                        phase: tile_phase_hash(cell.x, cell.y, layer.layer_def_uid as u32),
                        order: order as u32,
                    });
                }
                let mut chunks: Vec<TileChunk> = chunks.into_values().collect();
                chunks.sort_by_key(|c| (c.coord.y, c.coord.x));
                let sequence = layers.len() as u32;
                layers.push(TilemapLayer {
                    level: level.identifier.clone(),
                    identifier: layer.identifier.clone(),
                    tileset_uid: tileset.uid,
                    settings,
                    draw_index,
                    chunks,
                    sequence,
                    #[cfg(feature = "terrain")]
                    next_order: u64::try_from(layer.tiles.len()).expect("number of tiles fits u64"),
                });
            }
        }
        Self {
            project,
            config,
            layers,
            animations,
            #[cfg(feature = "terrain")]
            animation_index,
            images: HashMap::new(),
        }
    }

    /// The project.
    pub fn project(&self) -> &Arc<LdtkProject> {
        &self.project
    }

    /// The build configuration.
    pub fn config(&self) -> &TilemapConfig {
        &self.config
    }

    /// Drawable layers, bottom layer of each level first.
    pub fn layers(&self) -> &[TilemapLayer] {
        &self.layers
    }

    /// Total chunk count.
    pub fn chunk_count(&self) -> usize {
        self.layers.iter().map(|l| l.chunks.len()).sum()
    }

    /// Number of distinct animated tiles found in the tilesets' custom data.
    pub fn animation_count(&self) -> usize {
        self.animations.len()
    }

    /// Uses `image` for tileset `uid`.
    pub fn set_tileset_image(&mut self, uid: i64, image: Handle<ImageAsset>) {
        self.images.insert(uid, image);
    }

    /// Builder form of [`set_tileset_image`](Self::set_tileset_image).
    #[must_use]
    pub fn with_tileset_image(mut self, uid: i64, image: Handle<ImageAsset>) -> Self {
        self.set_tileset_image(uid, image);
        self
    }

    /// Image of tileset `uid`.
    pub fn tileset_image(&self, uid: i64) -> Option<&Handle<ImageAsset>> {
        self.images.get(&uid)
    }

    /// Starts loading every used tileset image that has no handle yet, from
    /// `<project base_dir>/<relPath>`. Returns how many loads were started.
    pub fn load_missing_tileset_images(&mut self, server: &mut AssetServer) -> usize {
        let mut started = 0;
        let used: Vec<i64> = self.layers.iter().map(|l| l.tileset_uid).collect();
        for uid in used {
            if self.images.contains_key(&uid) {
                continue;
            }
            let Some(rel) = self.project.tileset(uid).and_then(|t| t.rel_path.clone()) else {
                continue;
            };
            let path = engine_assets::relative_asset_path(&self.project.base_dir, &rel);
            self.images.insert(uid, server.load_image(&path));
            started += 1;
        }
        started
    }

    /// Pushes the tiles of every visible chunk into `out` as sprites. Returns the number of
    /// chunks drawn.
    pub fn extract_into(
        &self,
        out: &mut Vec<ExtractedSprite>,
        params: &TileExtractParams,
    ) -> usize {
        self.extract_selected(
            out,
            params,
            TilePlane::new(GridProjection::Orthogonal, None, None),
            #[cfg(feature = "materials")]
            None,
        )
    }
    pub(super) fn extract_selected(
        &self,
        out: &mut Vec<ExtractedSprite>,
        params: &TileExtractParams,
        plane: TilePlane,
        #[cfg(feature = "materials")] mut material: Option<(
            &engine_render::material::SurfaceBinding,
            &engine_render::material::TileSurfaceFilter,
            &mut engine_render::material::ExtractedSurfaces,
        )>,
    ) -> usize {
        let mut drawn = 0;
        let offset = plane.projection.to_view(params.offset);
        let atlas_scale = self.config.atlas_scale.max(1);
        let tile_linear = if atlas_scale == 1 {
            plane.linear
        } else {
            plane.linear * Mat2::from_diagonal(Vec2::splat(1.0 / atlas_scale as f32))
        };
        for layer in &self.layers {
            let Some(image) = self.images.get(&layer.tileset_uid) else {
                continue;
            };
            let settings = &layer.settings;
            let tint = settings.tint.to_array();
            let palette = match (&settings.palette, settings.palette_cycle) {
                (Some(p), Some(cycle)) => Some(SpritePalette::new(
                    p.palette.clone(),
                    if params.animate_palettes {
                        cycle.row_at(params.tick, params.fixed_hz)
                    } else {
                        cycle.first_row
                    },
                )),
                (p, _) => p.clone(),
            };
            for chunk in &layer.chunks {
                if params
                    .bounds
                    .is_some_and(|b| !plane.overlaps(chunk, offset, b))
                {
                    continue;
                }
                drawn += 1;
                for tile in &chunk.tiles {
                    let logical_rect = match tile
                        .animation
                        .and_then(|a| self.animations.get(a as usize))
                    {
                        Some(anim) => {
                            let frame =
                                anim.animation
                                    .frame_at(params.tick, params.fixed_hz, tile.phase);
                            anim.rects[frame]
                        }
                        None => tile.rect,
                    };
                    let logical_size = logical_rect.size().as_vec2();
                    let rect = if atlas_scale == 1 {
                        logical_rect
                    } else {
                        SpriteRect::new(
                            logical_rect.x.saturating_mul(atlas_scale),
                            logical_rect.y.saturating_mul(atlas_scale),
                            logical_rect.width.saturating_mul(atlas_scale),
                            logical_rect.height.saturating_mul(atlas_scale),
                        )
                    };
                    // Centre pivot in source-texel space: flipping mirrors the tile in place inside
                    // its logical cell (`position .. position + logical_size`).
                    let pivot = rect.size().as_vec2() * 0.5;
                    let (center, sort_key) = plane.tile(layer, offset, tile.position, logical_size);
                    #[cfg(feature = "materials")]
                    if let Some((binding, filter, output)) = &mut material
                        && filter.matches(&layer.identifier, tile.tile_id)
                    {
                        output.bind(out.len()..out.len() + 1, binding);
                    }
                    out.push(ExtractedSprite {
                        image: image.clone(),
                        source_rect: Some(rect),
                        flip_x: tile.flip_x,
                        flip_y: tile.flip_y,
                        tint: Color::rgba(tint[0], tint[1], tint[2], tint[3] * tile.alpha),
                        pivot,
                        palette: palette.clone(),
                        translation: center.extend(0.0),
                        linear: tile_linear,
                        sort_key,
                        stable_id: TILE_ID_BIT
                            | ((params.id_salt & 0x7FFF) << 48)
                            | ((u64::from(layer.sequence) & 0xFFFF) << 32)
                            | u64::from(tile.order),
                        mask_interaction: Default::default(),
                    });
                }
            }
        }
        drawn
    }
}

/// Tiles' stable ids have the top bit set, so at fully equal keys they sort after entity
/// sprites (whose ids are entity bits).
const TILE_ID_BIT: u64 = 1 << 63;

#[cfg(test)]
mod tests {
    use super::*;
    use engine_render::pack_sprite_instance_for_zoom;
    use glam::UVec2;

    #[test]
    fn atlas_scale_2x_extracts_64px_source_rects_into_exact_32px_logical_cells() {
        let ldtk = r#"{
            "defs": {
                "tilesets": [{
                    "uid": 1,
                    "identifier": "Tiles",
                    "relPath": "tiles.png",
                    "pxWid": 512,
                    "pxHei": 512,
                    "tileGridSize": 32,
                    "spacing": 0,
                    "padding": 0,
                    "customData": [],
                    "enumTags": []
                }],
                "layers": [{
                    "uid": 10,
                    "identifier": "Ground",
                    "type": "Tiles",
                    "gridSize": 32,
                    "intGridValues": []
                }]
            },
            "levels": [{
                "identifier": "L0",
                "uid": 100,
                "worldX": 0,
                "worldY": 0,
                "pxWid": 64,
                "pxHei": 32,
                "fieldInstances": [],
                "layerInstances": [{
                    "__identifier": "Ground",
                    "__type": "Tiles",
                    "__gridSize": 32,
                    "__cWid": 2,
                    "__cHei": 1,
                    "__opacity": 1.0,
                    "__pxTotalOffsetX": 0,
                    "__pxTotalOffsetY": 0,
                    "__tilesetDefUid": 1,
                    "layerDefUid": 10,
                    "visible": true,
                    "intGridCsv": [],
                    "autoLayerTiles": [],
                    "gridTiles": [
                        { "px": [0, 0], "src": [32, 64], "f": 0, "t": 33, "a": 1.0 },
                        { "px": [32, 0], "src": [64, 64], "f": 1, "t": 34, "a": 1.0 }
                    ],
                    "entityInstances": []
                }]
            }]
        }"#;
        let project = Arc::new(LdtkProject::from_json(ldtk, "").unwrap());
        let mut assets = AssetServer::new("");
        let hd_atlas = assets.insert(ImageAsset::solid(1024, 1024, [255; 4]));
        let map = Tilemap::new(project, TilemapConfig::default().with_atlas_scale(2))
            .with_tileset_image(1, hd_atlas);

        let mut out = Vec::new();
        assert_eq!(map.extract_into(&mut out, &TileExtractParams::default()), 1);
        assert_eq!(out.len(), 2);

        // Tile 0: 64x64 source rect at (64, 128), packed at zoom=2 covers [0, 0]..[32, 32] logical
        // with zero seam against Tile 1 at [32, 0]..[64, 32].
        assert_eq!(out[0].source_rect, Some(SpriteRect::new(64, 128, 64, 64)));
        let i0 = pack_sprite_instance_for_zoom(&out[0], UVec2::splat(1024), 2).unwrap();
        let i1 = pack_sprite_instance_for_zoom(&out[1], UVec2::splat(1024), 2).unwrap();
        assert_eq!(
            (i0.origin, i0.axis_x, i0.axis_y),
            ([0.0, 0.0], [32.0, 0.0], [0.0, 32.0])
        );
        assert_eq!(
            (i1.origin, i1.axis_x, i1.axis_y),
            ([32.0, 0.0], [32.0, 0.0], [0.0, 32.0])
        );
        assert!(out[1].flip_x);
    }
}
