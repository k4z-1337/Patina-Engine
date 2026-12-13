//! Painted scene tile layers drawn with Studio's starter art, as a chunked [`Tilemap`].
//!
//! A starter scene paints palette ids into its `Ground`, `Decor` and other tile layers. Studio
//! draws plain tiles on the grid and blends dirt paths and tall grass with 4-corner Wang tiles
//! on a second grid offset by half a tile. [`starter_project`] builds the same layers as an
//! LDtk project over the starter atlas ([`engine_scene::starter`]), so a game draws what Studio
//! shows. Layers with their own tileset image are not drawn here.
#![forbid(unsafe_code)]

use crate::{
    Layer, LayerDef, LayerKind, LdtkProject, LdtkWorld, Level, TileInstance, Tilemap,
    TilemapConfig, Tileset,
};
use engine_assets::{Handle, ImageAsset};
use engine_scene::starter::{
    AtlasRect, PATH_WANG_BY_CORNERS, STARTER_ATLAS_SIZE, STARTER_TILE_PX, TALL_WANG_BY_CORNERS,
    palette_tile_rect, path_variant_rect, tall_keyed_variant_rect, tall_variant_rect,
    wrap_palette_id,
};
use engine_scene::{SceneDocument, SceneLayerKind, TileLayerDoc};
use glam::{IVec2, UVec2};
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
/// When the grid size cannot use the starter art, or a layer exceeds [`MAX_STARTER_CELLS`].
pub fn starter_project(doc: &SceneDocument) -> Result<Option<LdtkProject>, String> {
    if !doc.tile_layers.iter().any(draws_with_starter_art) {
        return Ok(None);
    }
    let scale = starter_atlas_scale(doc.tile_size)?;
    let tile_size = i32::try_from(doc.tile_size).map_err(|_| "tile size out of range")?;
    let Some((map_min, map_max)) = painted_bounds(doc) else {
        return Ok(None);
    };
    let cells = |min: IVec2, max: IVec2| {
        let size = (max - min + IVec2::ONE).max(IVec2::ZERO).as_i64vec2();
        u64::try_from(size.x.saturating_mul(size.y)).unwrap_or(u64::MAX)
    };
    if cells(map_min, map_max) > MAX_STARTER_CELLS {
        return Err(format!(
            "The painted map spans more than {MAX_STARTER_CELLS} cells; paint a smaller map."
        ));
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
    let size_cells = (map_max - map_min + IVec2::splat(2))
        .max(IVec2::ONE)
        .as_uvec2();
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

    #[test]
    fn an_unpainted_scene_has_no_starter_tilemap() {
        let doc = SceneDocument::new_template("Empty", 32);
        assert!(starter_project(&doc).unwrap().is_none());
    }
}
