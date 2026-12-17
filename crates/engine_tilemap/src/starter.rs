//! Painted scene tile layers drawn with Studio's starter art, as a chunked [`Tilemap`].
//!
//! A starter scene paints palette ids into its `Ground`, `Decor` and other tile layers. Studio
//! draws plain tiles on the grid and blends dirt paths and tall grass with 4-corner Wang tiles
//! on a second grid offset by half a tile. [`starter_project`] builds the same layers as an
//! LDtk project over the starter atlas ([`engine_scene::starter`]), so a game draws what Studio
//! shows. Layers with their own tileset image are drawn by [`own_tileset_project`] instead, and
//! [`in_studio_order`] stacks both maps' layers as Studio's viewport does.
#![forbid(unsafe_code)]

use crate::{
    Layer, LayerDef, LayerKind, LdtkProject, LdtkWorld, Level, TileInstance, Tilemap,
    TilemapConfig, Tileset,
};
use engine_assets::{Handle, ImageAsset};
use engine_scene::starter::{
    AtlasRect, PATH_WANG_BY_CORNERS, STARTER_ATLAS_SIZE, STARTER_TILE_PX, TALL_WANG_BY_CORNERS,
    layer_cell_size, palette_tile_rect, path_variant_rect, tall_keyed_variant_rect,
    tall_variant_rect, wrap_palette_id,
};
use engine_scene::{SceneDocument, SceneLayerKind, TileLayerDoc};
use glam::{I64Vec2, IVec2, UVec2};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Tileset uid of the starter atlas in a [`starter_project`].
pub const STARTER_TILESET_UID: i64 = 1;

/// Cells of a painted map are limited to this many per layer (a 1024 × 1024 map).
pub const MAX_STARTER_CELLS: u64 = 1 << 20;

/// Whether `layer` is drawn from the starter atlas: a visible, painted tile layer without its
/// own tileset. IntGrid layers (such as `Collision`) are gameplay data and are not drawn.
#[must_use]
pub fn draws_with_starter_art(layer: &TileLayerDoc) -> bool {
    layer.visible
        && layer.kind != SceneLayerKind::IntGrid
        && layer.name != "Collision"
        && layer.tileset_rel_path.is_none()
        && layer.chunks.values().flatten().any(|&v| v != 0)
}

/// The atlas scale for a scene grid of `tile_size` px, or an explanation when the starter art
/// (32 px tiles) cannot be drawn at that size.
///
/// # Errors
/// When `tile_size` does not divide 32 (8, 16 and 32 px grids work).
pub fn starter_atlas_scale(tile_size: u32) -> Result<u32, String> {
    match tile_size {
        8 | 16 | 32 => Ok(STARTER_TILE_PX / tile_size),
        _ => Err(format!(
            "Starter tiles are drawn on an 8, 16 or 32 px grid; this scene uses {tile_size} px."
        )),
    }
}

/// The painted cells of all layers, as `(min, max)` inclusive, as Studio bounds its Wang blending.
fn painted_bounds(doc: &SceneDocument) -> Option<(IVec2, IVec2)> {
    doc.tile_layers
        .iter()
        .filter_map(TileLayerDoc::painted_tile_bounds)
        .reduce(|(a0, a1), (b0, b1)| (a0.min(b0), a1.max(b1)))
}

// abs_diff covers the entire signed coordinate range. Including both ends
// may take 2^32 cells, which cannot fit a layer or level dimension.
fn inclusive_span(min: IVec2, max: IVec2) -> Option<UVec2> {
    UVec2::new(min.x.abs_diff(max.x), min.y.abs_diff(max.y)).checked_add(UVec2::ONE)
}

// Both factors fit u32, so the area fits u64 exactly. Check the rectangle
// before scanning it, even when only two distant chunks are allocated.
fn bounded_span(min: IVec2, max: IVec2) -> Option<UVec2> {
    inclusive_span(min, max)
        .filter(|size| u64::from(size.x) * u64::from(size.y) <= MAX_STARTER_CELLS)
}

struct LayerBuilder {
    tile_size: i32,
    scale: u32,
    tiles: Vec<TileInstance>,
}

impl LayerBuilder {
    fn push(&mut self, cell: IVec2, rect: AtlasRect) {
        let Some(px) = cell.checked_mul(IVec2::splat(self.tile_size)) else {
            return;
        };
        self.tiles.push(TileInstance {
            px,
            src: UVec2::new(rect[0], rect[1]) / self.scale,
            flip_x: false,
            flip_y: false,
            tile_id: 0,
            alpha: 1.0,
        });
    }
}

/// Build the starter tilemap layers of `doc`: `None` when it paints nothing with starter art.
///
/// # Errors
/// When the grid cannot use starter art, the scan exceeds [`MAX_STARTER_CELLS`],
/// or a painted cell falls outside the pixel coordinate range.
pub fn starter_project(doc: &SceneDocument) -> Result<Option<LdtkProject>, String> {
    if !doc.tile_layers.iter().any(draws_with_starter_art) {
        return Ok(None);
    }
    let scale = starter_atlas_scale(doc.tile_size)?;
    let tile_size = i32::try_from(doc.tile_size).map_err(|_| "tile size out of range")?;
    let Some((map_min, map_max)) = painted_bounds(doc) else {
        return Ok(None);
    };
    let Some(span) = bounded_span(map_min, map_max) else {
        return Err(format!(
            "The painted map spans more than {MAX_STARTER_CELLS} cells; paint a smaller map."
        ));
    };
    // Starter tiles are at least 8 px wide, so representable pixel origins
    // also leave room for the dual grid's +/-1 cell neighbours.
    for corner in [map_min, map_max] {
        if corner.checked_mul(IVec2::splat(tile_size)).is_none() {
            return Err("The painted map extends outside world coordinates.".into());
        }
    }
    // Studio's dual grid: corners at cells (x, y)..(x + 1, y + 1), drawn half a tile in.
    let wang_max = IVec2::new(
        (map_max.x - 1).max(map_min.x),
        (map_max.y - 1).max(map_min.y),
    );
    let half = tile_size / 2;
    let new = || LayerBuilder {
        tile_size,
        scale,
        tiles: Vec::new(),
    };
    // Bottom first; reversed into LDtk's top-first order below.
    let mut stack: Vec<(String, IVec2, LayerBuilder)> = Vec::new();
    for layer in doc.tile_layers.iter().filter(|l| draws_with_starter_art(l)) {
        let mut plain = new();
        let mut path = new();
        let mut grass = new();
        let get = |x: i32, y: i32| layer.get_tile(IVec2::new(x, y));
        match layer.name.as_str() {
            "Ground" => {
                for y in map_min.y..=map_max.y {
                    for x in map_min.x..=map_max.x {
                        let id = get(x, y);
                        if id <= 0 {
                            continue;
                        }
                        let rect = match wrap_palette_id(id) {
                            1 | 3 => tall_variant_rect(6),
                            2 => tall_variant_rect(12),
                            other => palette_tile_rect(other),
                        };
                        plain.push(IVec2::new(x, y), rect);
                    }
                }
                wang(
                    &mut path,
                    map_min,
                    wang_max,
                    |x, y| get(x, y) == 3,
                    |m| path_variant_rect(PATH_WANG_BY_CORNERS[m]),
                );
            }
            "Decor" => {
                wang(
                    &mut grass,
                    map_min,
                    wang_max,
                    |x, y| get(x, y) == 2,
                    |m| tall_keyed_variant_rect(TALL_WANG_BY_CORNERS[m]),
                );
                for y in map_min.y..=map_max.y {
                    for x in map_min.x..=map_max.x {
                        let id = get(x, y);
                        if id > 0 && id != 2 {
                            plain.push(IVec2::new(x, y), palette_tile_rect(wrap_palette_id(id)));
                        }
                    }
                }
            }
            _ => {
                for y in map_min.y..=map_max.y {
                    for x in map_min.x..=map_max.x {
                        let id = get(x, y);
                        if id > 0 {
                            let wrapped = (id - 1).rem_euclid(7) + 1;
                            plain.push(IVec2::new(x, y), palette_tile_rect(wrapped));
                        }
                    }
                }
            }
        }
        let offset = IVec2::from(layer.px_offset);
        let dual = offset + IVec2::splat(half);
        match layer.name.as_str() {
            "Ground" => {
                stack.push((layer.name.clone(), offset, plain));
                stack.push((format!("{} paths", layer.name), dual, path));
            }
            "Decor" => {
                stack.push((format!("{} grass", layer.name), dual, grass));
                stack.push((layer.name.clone(), offset, plain));
            }
            _ => stack.push((layer.name.clone(), offset, plain)),
        }
    }
    stack.retain(|(_, _, b)| !b.tiles.is_empty());
    // At most (MAX_STARTER_CELLS + 1) * 32 pixels per padded axis.
    let size_cells = span + UVec2::ONE;
    let mut layers = Vec::new();
    let mut layer_defs = Vec::new();
    stack.reverse();
    for (uid, (name, offset, builder)) in (1i64..).zip(stack) {
        layer_defs.push(LayerDef {
            uid,
            identifier: name.clone(),
            grid_size: doc.tile_size,
            int_grid_values: vec![],
        });
        layers.push(Layer {
            identifier: name.clone(),
            iid: format!("starter-{uid}"),
            layer_def_uid: uid,
            kind: LayerKind::Tiles,
            grid_size: doc.tile_size,
            size_cells,
            px_total_offset: offset,
            opacity: 1.0,
            visible: true,
            tileset_uid: Some(STARTER_TILESET_UID),
            tileset_rel_path: None,
            tiles: builder.tiles,
            int_grid: vec![],
            entities: vec![],
            origin: offset.as_vec2(),
        });
    }
    let [atlas_w, atlas_h] = STARTER_ATLAS_SIZE;
    let level = Level {
        identifier: doc.name.clone(),
        iid: "starter".into(),
        uid: 0,
        world_position: IVec2::ZERO,
        world_depth: 0,
        size: size_cells * doc.tile_size,
        bg_color: None,
        layers,
        fields: vec![],
        external_rel_path: None,
    };
    Ok(Some(LdtkProject {
        json_version: "Patina starter".into(),
        base_dir: String::new(),
        worlds: vec![LdtkWorld {
            identifier: doc.name.clone(),
            iid: "starter".into(),
            levels: vec![level],
        }],
        tilesets: vec![Tileset {
            uid: STARTER_TILESET_UID,
            identifier: "Patina starter".into(),
            rel_path: None,
            tile_grid_size: doc.tile_size,
            spacing: 0,
            padding: 0,
            px_size: UVec2::new(atlas_w, atlas_h) / scale,
            columns: atlas_w / STARTER_TILE_PX,
            custom_data: Default::default(),
            enum_tags: Default::default(),
            tags: vec![],
        }],
        layer_defs,
    }))
}

/// Blend one material with corner masks over the dual grid `min..=max`.
fn wang(
    out: &mut LayerBuilder,
    min: IVec2,
    max: IVec2,
    is: impl Fn(i32, i32) -> bool,
    rect: impl Fn(usize) -> AtlasRect,
) {
    for y in min.y..=max.y {
        for x in min.x..=max.x {
            let mask = (usize::from(is(x, y)) << 3)
                | (usize::from(is(x + 1, y)) << 2)
                | (usize::from(is(x, y + 1)) << 1)
                | usize::from(is(x + 1, y + 1));
            if mask != 0 {
                out.push(IVec2::new(x, y), rect(mask));
            }
        }
    }
}

/// Whether `layer` is drawn from its own tileset image (`tileset_rel_path`), as Studio's viewport
/// draws it: a visible, painted tile layer. IntGrid layers and `Collision` are gameplay data.
#[must_use]
pub fn draws_with_own_tileset(layer: &TileLayerDoc) -> bool {
    layer.visible
        && layer.kind != SceneLayerKind::IntGrid
        && layer.name != "Collision"
        && layer.tileset_rel_path.is_some()
        && layer.chunks.values().flatten().any(|&v| v != 0)
}

/// The tileset uid of the `i`th layer (in document order) of an [`own_tileset_project`].
///
/// # Errors
/// More layers than a uid can count.
pub fn own_tileset_uid(i: usize) -> Result<i64, String> {
    i64::try_from(i)
        .ok()
        .and_then(|i| i.checked_add(1))
        .ok_or_else(|| "too many tile layers".to_owned())
}

/// The layers [`draws_with_own_tileset`] picks, drawn as Studio's viewport draws them, as one LDtk
/// project for a map with an atlas scale of 1. The `i`th of them (in document order) uses tileset
/// [`own_tileset_uid`]`(i)`, whose image is the layer's `tileset_rel_path` and
/// `image_px[layer name]` pixels in size. Tile `n` is cell `n - 1` of that image, counted along
/// rows of square cells, one image pixel to a logical map pixel. A diamond map
/// uses the layer's own imported cell size when present. `None` when no layer
/// has its own tileset.
///
/// # Errors
/// A layer without its image size, an image smaller than one tile, a tile outside its image, or a
/// layer over [`MAX_STARTER_CELLS`].
pub fn own_tileset_project(
    doc: &SceneDocument,
    image_px: &BTreeMap<String, UVec2>,
) -> Result<Option<LdtkProject>, String> {
    let projection = doc.game_projection().map_err(|error| error.to_string())?;
    if doc.tile_size == 0 || i32::try_from(doc.tile_size).is_err() {
        return Err("tile size out of range".into());
    }
    let mut layers = Vec::new();
    let mut layer_defs = Vec::new();
    let mut tilesets = Vec::new();
    let (mut map_min, mut map_end) = (I64Vec2::MAX, I64Vec2::MIN);
    for (i, layer) in doc
        .tile_layers
        .iter()
        .filter(|l| draws_with_own_tileset(l))
        .enumerate()
    {
        let uid = own_tileset_uid(i)?;
        let grid = layer_cell_size(projection, layer, doc.tile_size);
        let tile_size = i32::try_from(grid)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("Layer {}: tile size {grid} out of range.", layer.name))?;
        let path = layer.tileset_rel_path.clone().unwrap_or_default();
        let size = *image_px.get(&layer.name).ok_or_else(|| {
            format!(
                "Layer {}: the size of tileset {path} is not known.",
                layer.name
            )
        })?;
        let cells = size / grid;
        if cells.min_element() == 0 {
            return Err(format!(
                "Layer {}: tileset {path} ({} x {} px) is smaller than one {grid} px tile.",
                layer.name, size.x, size.y
            ));
        }
        let Some((min, max)) = layer.painted_tile_bounds() else {
            continue;
        };
        let Some(size_cells) = bounded_span(min, max) else {
            return Err(format!(
                "Layer {} spans more than {MAX_STARTER_CELLS} cells; paint a smaller map.",
                layer.name
            ));
        };
        // Cell coordinates on unlike grids cannot be unioned directly. Widen
        // before converting the exclusive edge, which can be one past i32::MAX.
        // Preserve the level dimensions of existing orthogonal projects.
        let offset = IVec2::from(layer.px_offset);
        let level_offset = match projection {
            engine_core::GridProjection::Orthogonal => I64Vec2::ZERO,
            engine_core::GridProjection::Isometric2to1 => offset.as_i64vec2(),
        };
        let edge = |cell: I64Vec2| {
            cell.checked_mul(I64Vec2::splat(i64::from(grid)))
                .and_then(|px| px.checked_add(level_offset))
                .ok_or("Tile layer extends outside world coordinates.")
        };
        map_min = map_min.min(edge(min.as_i64vec2())?);
        let end = max
            .as_i64vec2()
            .checked_add(I64Vec2::ONE)
            .ok_or("Tile layer extends outside world coordinates.")?;
        map_end = map_end.max(edge(end)?);
        let count = u64::from(cells.x) * u64::from(cells.y);
        let mut tiles = Vec::new();
        for y in min.y..=max.y {
            for x in min.x..=max.x {
                let value = layer.get_tile(IVec2::new(x, y));
                if value <= 0 {
                    continue;
                }
                let id = u32::try_from(value - 1).map_err(|_| "tile id out of range")?;
                if u64::from(id) >= count {
                    return Err(format!(
                        "Layer {} paints tile {value} at ({x}, {y}), outside its tileset {path} of {} x {} tiles. Paint a tile from 1 to {count}.",
                        layer.name, cells.x, cells.y
                    ));
                }
                let Some(px) = IVec2::new(x, y).checked_mul(IVec2::splat(tile_size)) else {
                    return Err(format!(
                        "Layer {} paints outside world coordinates.",
                        layer.name
                    ));
                };
                tiles.push(TileInstance {
                    px,
                    src: UVec2::new(id % cells.x, id / cells.x) * grid,
                    flip_x: false,
                    flip_y: false,
                    tile_id: value - 1,
                    alpha: 1.0,
                });
            }
        }
        layer_defs.push(LayerDef {
            uid,
            identifier: layer.name.clone(),
            grid_size: grid,
            int_grid_values: vec![],
        });
        layers.push(Layer {
            identifier: layer.name.clone(),
            iid: format!("own-tileset-{uid}"),
            layer_def_uid: uid,
            kind: LayerKind::Tiles,
            grid_size: grid,
            size_cells,
            px_total_offset: offset,
            opacity: 1.0,
            visible: true,
            tileset_uid: Some(uid),
            tileset_rel_path: Some(path.clone()),
            tiles,
            int_grid: vec![],
            entities: vec![],
            origin: offset.as_vec2(),
        });
        tilesets.push(Tileset {
            uid,
            identifier: layer.name.clone(),
            rel_path: Some(path),
            tile_grid_size: grid,
            spacing: 0,
            padding: 0,
            px_size: size,
            columns: cells.x,
            custom_data: Default::default(),
            enum_tags: Default::default(),
            tags: vec![],
        });
    }
    if layers.is_empty() {
        return Ok(None);
    }
    // LDtk lists the top layer first.
    layers.reverse();
    // Separate layers can be far apart. Their union is level metadata only,
    // so check that its pixel dimensions fit without charging a second scan.
    let size = map_end
        .checked_sub(map_min)
        .and_then(|span| {
            Some(UVec2::new(
                u32::try_from(span.x).ok()?,
                u32::try_from(span.y).ok()?,
            ))
        })
        .ok_or("The combined tileset layers exceed the level's pixel dimensions.")?;
    Ok(Some(LdtkProject {
        json_version: "Patina own tilesets".into(),
        base_dir: String::new(),
        worlds: vec![LdtkWorld {
            identifier: doc.name.clone(),
            iid: "own-tilesets".into(),
            levels: vec![Level {
                identifier: doc.name.clone(),
                iid: "own-tilesets".into(),
                uid: 0,
                world_position: IVec2::ZERO,
                world_depth: 0,
                size,
                bg_color: None,
                layers,
                fields: vec![],
                external_rel_path: None,
            }],
        }],
        tilesets,
        layer_defs,
    }))
}

/// Where Studio's viewport draws tile layer `name` of `doc`: `Ground`, then `Decor`, then the
/// other layers in document order.
fn studio_rank(doc: &SceneDocument, name: &str) -> Option<usize> {
    match name {
        "Ground" => Some(0),
        "Decor" => Some(1),
        _ => doc
            .tile_layers
            .iter()
            .position(|l| l.name == name)
            .and_then(|i| i.checked_add(2)),
    }
}

/// `config` with the layers of `project` (a [`starter_project`] or an [`own_tileset_project`] of
/// `doc`) drawn in the order Studio's viewport draws `doc`'s layers, whichever of the two maps a
/// layer is in. A starter layer's blended sublayer (`Ground paths`, `Decor grass`) keeps its place
/// within its layer.
///
/// # Errors
/// A layer `doc` does not name, or more layers than a sort key can order.
pub fn in_studio_order(
    doc: &SceneDocument,
    project: &LdtkProject,
    mut config: TilemapConfig,
) -> Result<TilemapConfig, String> {
    for level in project.levels() {
        let count = level.layers.len();
        for (i, layer) in level.layers.iter().enumerate() {
            let draw_index = count - 1 - i;
            let id = layer.identifier.as_str();
            let (name, sub) = if doc.layer(id).is_some() {
                (id, usize::from(id == "Decor"))
            } else if let Some(name) = id.strip_suffix(" paths") {
                (name, 1)
            } else if let Some(name) = id.strip_suffix(" grass") {
                (name, 0)
            } else {
                (id, 0)
            };
            let rank = studio_rank(doc, name)
                .filter(|_| doc.layer(name).is_some())
                .ok_or_else(|| format!("Tile layer {id} is not a layer of scene {}.", doc.name))?;
            // Flat layers add their draw index to the bias, so take it back off.
            let key = rank
                .checked_mul(4)
                .and_then(|k| k.checked_add(sub))
                .and_then(|k| i16::try_from(k).ok())
                .and_then(|k| k.checked_sub(i16::try_from(draw_index).ok()?))
                .ok_or_else(|| format!("Scene {} has too many tile layers to order.", doc.name))?;
            let settings = config.layer_settings(id).clone().with_z_bias(key);
            config.layers.insert(id.to_owned(), settings);
        }
    }
    Ok(config)
}

/// The settings a [`starter_project`] of `doc` is drawn with: the starter atlas scale for its grid,
/// and its layers in Studio's order ([`in_studio_order`]).
///
/// # Errors
/// As [`starter_atlas_scale`] and [`in_studio_order`].
pub fn starter_config(doc: &SceneDocument, project: &LdtkProject) -> Result<TilemapConfig, String> {
    let scale = starter_atlas_scale(doc.tile_size)?;
    in_studio_order(
        doc,
        project,
        TilemapConfig::default().with_atlas_scale(scale),
    )
}

/// An [`own_tileset_project`] of `doc` as a map, its layers in Studio's order, each bound to
/// `images[layer name]`.
///
/// # Errors
/// As [`in_studio_order`], or a layer without its image.
pub fn own_tileset_tilemap(
    doc: &SceneDocument,
    project: LdtkProject,
    images: &BTreeMap<String, Handle<ImageAsset>>,
) -> Result<Tilemap, String> {
    let config = in_studio_order(doc, &project, TilemapConfig::default())?;
    let mut map = Tilemap::new(Arc::new(project), config);
    for (i, layer) in doc
        .tile_layers
        .iter()
        .filter(|l| draws_with_own_tileset(l))
        .enumerate()
    {
        let image = images
            .get(&layer.name)
            .ok_or_else(|| format!("Layer {}: its tileset image is not loaded.", layer.name))?;
        map.set_tileset_image(own_tileset_uid(i)?, image.clone());
    }
    Ok(map)
}

/// Bind a [`starter_project`] to the starter atlas image.
#[must_use]
pub fn starter_tilemap(project: LdtkProject, atlas: Handle<ImageAsset>, tile_size: u32) -> Tilemap {
    let scale = starter_atlas_scale(tile_size).unwrap_or(1);
    let mut map = Tilemap::new(
        Arc::new(project),
        TilemapConfig::default().with_atlas_scale(scale),
    );
    map.set_tileset_image(STARTER_TILESET_UID, atlas);
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer<'a>(project: &'a LdtkProject, name: &str) -> &'a Layer {
        project.worlds[0].levels[0]
            .layers
            .iter()
            .find(|l| l.identifier == name)
            .unwrap_or_else(|| panic!("no layer {name}"))
    }

    #[test]
    fn a_dirt_patch_blends_on_the_dual_grid_like_studio() {
        let mut doc = SceneDocument::new_template("Patch", 32);
        let ground = doc.layer_mut("Ground").unwrap();
        for y in 0..4 {
            for x in 0..4 {
                ground.set_tile(IVec2::new(x, y), 1).unwrap();
            }
        }
        for (x, y) in [(1, 1), (2, 1), (1, 2), (2, 2)] {
            ground.set_tile(IVec2::new(x, y), 3).unwrap();
        }
        let project = starter_project(&doc).unwrap().unwrap();
        let names: Vec<_> = project.worlds[0].levels[0]
            .layers
            .iter()
            .map(|l| l.identifier.as_str())
            .collect();
        assert_eq!(names, ["Ground paths", "Ground"], "top layer first");
        let plain = layer(&project, "Ground");
        assert_eq!(plain.tiles.len(), 16);
        assert_eq!(plain.px_total_offset, IVec2::ZERO);
        // Grass and path cells both start as plain meadow; the path is blended on top.
        assert!(plain.tiles.iter().all(|t| t.src == UVec2::new(6 * 32, 32)));
        let paths = layer(&project, "Ground paths");
        assert_eq!(paths.px_total_offset, IVec2::splat(16), "half a tile in");
        // Corners (1,1)..(2,2) are all dirt: the solid path tile.
        let centre = paths
            .tiles
            .iter()
            .find(|t| t.px == IVec2::new(32, 32))
            .unwrap();
        assert_eq!(centre.src, UVec2::new(6 * 32, 0));
        // Corner (0,0) only touches dirt at its bottom-right: mask 0b0001.
        let corner = paths.tiles.iter().find(|t| t.px == IVec2::ZERO).unwrap();
        let [x, y, ..] = path_variant_rect(PATH_WANG_BY_CORNERS[1]);
        assert_eq!(corner.src, UVec2::new(x, y));
        // 3 x 3 dual cells, every one touching the patch.
        assert_eq!(paths.tiles.len(), 9);
    }

    #[test]
    fn a_16_px_grid_samples_the_32_px_atlas_at_half_scale() {
        let mut doc = SceneDocument::new_template("Small", 16);
        doc.layer_mut("Ground")
            .unwrap()
            .set_tile(IVec2::new(2, 0), 4)
            .unwrap();
        let project = starter_project(&doc).unwrap().unwrap();
        let tile = &layer(&project, "Ground").tiles[0];
        assert_eq!(tile.px, IVec2::new(32, 0));
        assert_eq!(tile.src, UVec2::new(0, 32), "atlas (0, 64) at scale 2");
        assert_eq!(project.tilesets[0].tile_grid_size, 16);
        assert!(starter_atlas_scale(24).is_err());
    }

    #[test]
    fn meadowbrook_draws_ground_paths_and_grass_and_not_its_collision_grid() {
        let doc = SceneDocument::from_json(include_str!(
            "../../../tools/distribution/templates/Meadowbrook/scenes/meadowbrook.scene.json"
        ))
        .unwrap();
        let project = starter_project(&doc).unwrap().unwrap();
        let level = &project.worlds[0].levels[0];
        let names: Vec<_> = level.layers.iter().map(|l| l.identifier.as_str()).collect();
        assert!(!names.contains(&"Collision"), "{names:?}");
        assert_eq!(names.last(), Some(&"Ground"));
        let painted = |name: &str| {
            doc.layer(name)
                .unwrap()
                .chunks
                .values()
                .flatten()
                .filter(|&&v| v > 0)
                .count()
        };
        assert_eq!(layer(&project, "Ground").tiles.len(), painted("Ground"));
        assert!(!layer(&project, "Ground paths").tiles.is_empty());
        assert!(names.contains(&"Decor grass") || names.contains(&"Decor"));
    }

    /// A scene painting starter Ground, an own-tileset Decor and a starter `Flowers` layer that
    /// the document lists before Ground.
    fn mixed() -> SceneDocument {
        let mut doc = SceneDocument::new_template("Mixed", 16);
        let mut flowers = TileLayerDoc::new("Flowers", 0.0);
        flowers.set_tile(IVec2::new(0, 0), 4).unwrap();
        doc.tile_layers.insert(0, flowers);
        let ground = doc.layer_mut("Ground").unwrap();
        for x in 0..3 {
            ground.set_tile(IVec2::new(x, 0), 3).unwrap();
            ground.set_tile(IVec2::new(x, 1), 1).unwrap();
        }
        let decor = doc.layer_mut("Decor").unwrap();
        decor.tileset_rel_path = Some("../tiles/props.png".into());
        decor.set_tile(IVec2::new(1, 0), 1).unwrap();
        decor.set_tile(IVec2::new(2, 1), 6).unwrap();
        doc
    }

    fn sizes(px: UVec2) -> BTreeMap<String, UVec2> {
        BTreeMap::from([("Decor".to_owned(), px)])
    }

    #[test]
    fn an_own_tileset_layer_draws_cells_of_its_image_as_studio_does() {
        let doc = mixed();
        assert!(!draws_with_starter_art(doc.layer("Decor").unwrap()));
        assert!(draws_with_own_tileset(doc.layer("Decor").unwrap()));
        // 48 x 32 px: 3 x 2 cells of 16 px; tile 6 is the last cell.
        let project = own_tileset_project(&doc, &sizes(UVec2::new(48, 32)))
            .unwrap()
            .unwrap();
        let decor = layer(&project, "Decor");
        assert_eq!(decor.tileset_uid, Some(own_tileset_uid(0).unwrap()));
        let tiles: Vec<_> = decor.tiles.iter().map(|t| (t.px, t.src)).collect();
        assert_eq!(
            tiles,
            [
                (IVec2::new(16, 0), UVec2::new(0, 0)),
                (IVec2::new(32, 16), UVec2::new(32, 16)),
            ]
        );
        assert_eq!(
            project.tilesets[0].rel_path.as_deref(),
            Some("../tiles/props.png")
        );
        assert_eq!(project.tilesets[0].columns, 3);
        // The starter map leaves Decor out and keeps its other layers.
        let starter = starter_project(&doc).unwrap().unwrap();
        let names: Vec<_> = starter.worlds[0].levels[0]
            .layers
            .iter()
            .map(|l| l.identifier.as_str())
            .collect();
        assert!(!names.iter().any(|n| n.starts_with("Decor")), "{names:?}");
        assert!(names.contains(&"Flowers") && names.contains(&"Ground"));
    }

    #[test]
    fn diamond_own_tilesets_use_each_layers_grid_for_uvs_bounds_and_placement() {
        use engine_core::{GridProjection, Resources, World};
        use engine_render::{ExtractedSprites, SpriteRect, pack_sprite_instance};

        let mut doc = SceneDocument::new_template("Quay", 32);
        let ground = doc.layer_mut("Ground").unwrap();
        ground.tileset_rel_path = Some("stone.png".into());
        ground.px_offset = [-4, 3];
        ground.set_tile(IVec2::new(-2, 1), 1).unwrap();
        let decor = doc.layer_mut("Decor").unwrap();
        decor.tileset_rel_path = Some("reeds.png".into());
        decor.int_grid_size = Some(16);
        decor.px_offset = [7, -5];
        decor.set_tile(IVec2::new(1, -2), 6).unwrap();
        let mut sizes = sizes(UVec2::new(48, 32));
        sizes.insert("Ground".into(), UVec2::splat(32));
        // Orthogonal games keep their original 32px interpretation.
        assert!(
            own_tileset_project(&doc, &sizes)
                .unwrap_err()
                .contains("1 x 1 tiles")
        );
        doc.properties.insert(
            "game_projection".into(),
            serde_json::json!("isometric_2_to_1"),
        );
        let project = own_tileset_project(&doc, &sizes).unwrap().unwrap();
        assert_eq!(layer(&project, "Ground").grid_size, 32);
        assert_eq!(layer(&project, "Decor").grid_size, 16);
        // Union of [-68,35)..[-36,67) and [23,-37)..[39,-21).
        assert_eq!(project.worlds[0].levels[0].size, UVec2::new(107, 104));
        let mut assets = engine_assets::AssetServer::new("");
        let tiles = assets.insert(ImageAsset::solid(48, 32, [255; 4]));
        let images = BTreeMap::from([
            ("Decor".to_owned(), tiles.clone()),
            (
                "Ground".to_owned(),
                assets.insert(ImageAsset::solid(32, 32, [255; 4])),
            ),
        ]);
        let mut world = World::new();
        world.spawn((own_tileset_tilemap(&doc, project, &images).unwrap(),));
        let mut res = Resources::new();
        res.insert(GridProjection::Isometric2to1);
        let mut rw = Resources::new();
        engine_render::extract_sprites(&world, &res, &mut rw);
        crate::extract_tilemaps(&world, &res, &mut rw);
        let sprites = &rw.get::<ExtractedSprites>().unwrap().sprites;
        assert_eq!(sprites.len(), 2);
        let reed = sprites.iter().find(|s| s.image == tiles).unwrap();
        assert_eq!(reed.source_rect, Some(SpriteRect::new(32, 16, 16, 16)));
        let quad = pack_sprite_instance(reed, UVec2::new(48, 32)).unwrap();
        assert_eq!(quad.origin, [30.0, -3.5]);
        assert_eq!(quad.axis_x, [8.0, 4.0]);
        assert_eq!(quad.axis_y, [-8.0, 4.0]);
    }

    #[test]
    fn diamond_sparse_layer_union_checks_span_at_and_beyond_four_billion_pixels() {
        let mut doc = SceneDocument::new_template("Far banks", 32);
        doc.properties.insert(
            "game_projection".into(),
            serde_json::json!("isometric_2_to_1"),
        );
        let mut images = BTreeMap::new();
        for (name, x, grid) in [("Ground", i32::MIN, 32), ("Decor", i32::MAX - 16, 16)] {
            let layer = doc.layer_mut(name).unwrap();
            layer.tileset_rel_path = Some("tiles.png".into());
            layer.int_grid_size = Some(grid);
            layer.px_offset = [x, 0];
            layer.set_tile(IVec2::ZERO, 1).unwrap();
            images.insert(name.to_owned(), UVec2::splat(32));
        }
        let map = own_tileset_project(&doc, &images).unwrap().unwrap();
        assert_eq!(map.worlds[0].levels[0].size, UVec2::new(u32::MAX, 32));
        for x in [i32::MAX - 15, i32::MAX] {
            doc.layer_mut("Decor").unwrap().px_offset[0] = x;
            let error = own_tileset_project(&doc, &images).unwrap_err();
            assert!(error.contains("combined tileset layers exceed"), "{error}");
        }
    }

    #[test]
    fn a_tile_outside_its_tileset_and_a_missing_size_are_refused() {
        let doc = mixed();
        let small = own_tileset_project(&doc, &sizes(UVec2::new(32, 32))).unwrap_err();
        assert!(
            small.contains("tile 6 at (2, 1)") && small.contains("2 x 2 tiles"),
            "{small}"
        );
        let tiny = own_tileset_project(&doc, &sizes(UVec2::new(8, 64))).unwrap_err();
        assert!(tiny.contains("smaller than one 16 px tile"), "{tiny}");
        let unknown = own_tileset_project(&doc, &BTreeMap::new()).unwrap_err();
        assert!(unknown.contains("not known"), "{unknown}");
        let plain = SceneDocument::new_template("Plain", 16);
        assert!(
            own_tileset_project(&plain, &BTreeMap::new())
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn diamond_mixed_atlases_keep_shared_edges_layer_offsets_and_wang_centres() {
        use engine_core::{GridProjection, Resources, World};
        use engine_render::{ExtractedSprites, pack_sprite_instance};
        use glam::Vec2;

        let mut doc = mixed();
        doc.layer_mut("Ground").unwrap().px_offset = [3, -2];
        doc.layer_mut("Decor").unwrap().px_offset = [7, 5];
        let mut assets = engine_assets::AssetServer::new("");
        let atlas = assets.insert(ImageAsset::solid(512, 512, [255; 4]));
        let own = assets.insert(ImageAsset::solid(48, 32, [255; 4]));
        let mut world = World::new();
        let decor = own_tileset_project(&doc, &sizes(UVec2::new(48, 32)))
            .unwrap()
            .unwrap();
        let images = BTreeMap::from([("Decor".to_owned(), own.clone())]);
        world.spawn((own_tileset_tilemap(&doc, decor, &images).unwrap(),));
        let starter = starter_project(&doc).unwrap().unwrap();
        let cfg = starter_config(&doc, &starter).unwrap();
        world.spawn((
            Tilemap::new(Arc::new(starter), cfg).with_tileset_image(STARTER_TILESET_UID, atlas),
        ));
        let mut res = Resources::new();
        let mut rw = Resources::new();
        res.insert(GridProjection::Isometric2to1);
        engine_render::extract_sprites(&world, &res, &mut rw);
        crate::extract_tilemaps(&world, &res, &mut rw);
        let sprites = &mut rw.get_mut::<ExtractedSprites>().unwrap().sprites;
        sprites.sort_by_key(|s| s.sort_key);
        assert_eq!(sprites.len(), 6 + 2 + 2 + 1);
        let first = pack_sprite_instance(&sprites[0], UVec2::splat(512)).unwrap();
        let next = pack_sprite_instance(&sprites[1], UVec2::splat(512)).unwrap();
        assert_eq!(first.origin, [2.5, 0.25]);
        assert_eq!(first.axis_x, [8.0, 4.0]);
        assert_eq!(first.axis_y, [-8.0, 4.0]);
        assert_eq!(
            Vec2::from(first.origin) + Vec2::from(first.axis_x),
            Vec2::from(next.origin)
        );
        let dual = pack_sprite_instance(&sprites[6], UVec2::splat(512)).unwrap();
        assert_eq!(dual.origin, [2.5, 4.25]);
        assert_eq!(sprites[8].image, own);
        assert_eq!(sprites[9].image, own);
        assert_ne!(sprites[10].image, own);
        let decor = pack_sprite_instance(&sprites[8], UVec2::new(48, 32)).unwrap();
        assert_eq!(decor.origin, [9.0, 7.0]);
        assert_eq!(decor.axis_x, first.axis_x);
        assert_eq!(decor.axis_y, first.axis_y);
    }

    #[test]
    fn both_maps_stack_their_layers_in_studio_s_order() {
        let doc = mixed();
        let starter = starter_project(&doc).unwrap().unwrap();
        let own = own_tileset_project(&doc, &sizes(UVec2::new(48, 32)))
            .unwrap()
            .unwrap();
        let mut keys = Vec::new();
        for project in [&starter, &own] {
            let config = in_studio_order(&doc, project, TilemapConfig::default()).unwrap();
            let level = &project.worlds[0].levels[0];
            let count = level.layers.len();
            for (i, l) in level.layers.iter().enumerate() {
                let draw_index = u32::try_from(count - 1 - i).unwrap();
                let key = config
                    .layer_settings(&l.identifier)
                    .sort_key(0.0, draw_index);
                keys.push((key, l.identifier.clone()));
            }
        }
        keys.sort();
        let order: Vec<_> = keys.iter().map(|(_, n)| n.as_str()).collect();
        // Studio draws Ground (plain, then paths), Decor, then the other layers in document
        // order, though the document lists Flowers first.
        assert_eq!(order, ["Ground", "Ground paths", "Decor", "Flowers"]);
        let unknown = SceneDocument::new_template("Other", 16);
        assert!(in_studio_order(&unknown, &starter, TilemapConfig::default()).is_err());
    }

    #[test]
    fn an_unpainted_scene_has_no_starter_tilemap() {
        let doc = SceneDocument::new_template("Empty", 32);
        assert!(starter_project(&doc).unwrap().is_none());
    }
}
