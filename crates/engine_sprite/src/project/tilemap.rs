use super::{OpenError, SpriteDocument};
use engine_core::digest::sha256_hex;
use engine_scene::{command_bus::SceneEdit, sprite_source::TileSource};
use serde_json::{Value, json};
use std::path::Path;

impl SpriteDocument {
    pub fn cooked_tilemap(
        &self,
        frame: u32,
        include_hidden: bool,
        max_edge: u32,
    ) -> Result<
        (
            engine_tilemap::aseprite::ImportedTilemap,
            std::collections::BTreeMap<String, String>,
        ),
        String,
    > {
        self.cooked_tilemap_checked(frame, include_hidden, max_edge)
            .map_err(OpenError::message)
    }
    pub(super) fn cooked_tilemap_checked(
        &self,
        frame: u32,
        include_hidden: bool,
        max_edge: u32,
    ) -> Result<
        (
            engine_tilemap::aseprite::ImportedTilemap,
            std::collections::BTreeMap<String, String>,
        ),
        OpenError,
    > {
        let mut sources = std::collections::BTreeMap::new();
        let file = super::preview::native_file(
            self.source(),
            |n, l| self.read_source_checked(n, l),
            &mut sources,
        )?;
        let frame =
            usize::try_from(frame).map_err(|_| "tilemap frame exceeds addressable range")?;
        let map = engine_tilemap::aseprite::import(&file, frame, include_hidden, max_edge)?;
        Ok((map, sources))
    }
    /// Inspect bounded pages of the same converted native tile data used by the chunked renderer.
    pub fn tilemap(
        &self,
        frame: u32,
        include_hidden: bool,
        offset: u32,
        limit: u32,
    ) -> Result<Value, String> {
        if !(1..=256).contains(&limit) {
            return Err("tilemap page size must be 1..256".into());
        }
        let (map, sources) = self.cooked_tilemap(frame, include_hidden, 8192)?;
        let level = map
            .project
            .levels()
            .next()
            .ok_or("tilemap contains no level")?;
        let layers=level.layers.iter().map(|l|json!({"id":l.iid,"name":l.identifier,"grid":l.grid_size,"size":l.size_cells.to_array(),"offset":l.px_total_offset.to_array(),"opacity":l.opacity,"tileset":l.tileset_uid,"cells":l.tiles.len()})).collect::<Vec<_>>();
        let start = usize::try_from(offset).map_err(|_| "tile offset exceeds address space")?;
        let size = usize::try_from(limit).map_err(|_| "tile page exceeds address space")?;
        let count = level.layers.iter().try_fold(0u64, |total, layer| {
            let len = u64::try_from(layer.tiles.len()).map_err(|_| "tile count exceeds u64")?;
            total.checked_add(len).ok_or("tile count exceeds u64")
        })?;
        let cells=level.layers.iter().flat_map(|l|l.tiles.iter().map(move|t|(l,t))).skip(start).take(size).map(|(l,t)|json!({"layer":l.iid,"id":t.tile_id,"position":t.px.to_array(),"source":t.src.to_array(),"flip":[t.flip_x,t.flip_y]})).collect::<Vec<_>>();
        let sets=map.project.tilesets.iter().map(|s|json!({"id":s.uid,"name":s.identifier,"grid":s.tile_grid_size,"size":s.px_size.to_array(),"rgba_sha256":map.images.get(&s.uid).map(|im|sha256_hex(&im.rgba8))})).collect::<Vec<_>>();
        Ok(
            json!({"source":self.source(),"sources":sources,"frame":frame,"include_hidden":include_hidden,"layers":layers,"tilesets":sets,"cells":cells,"cell_count":count}),
        )
    }
}
/// Largest tile atlas edge accepted when checking a tilemap without a graphics device.
const CHECK_MAX_EDGE: u32 = 16384;

/// Check that a tilemap reference imports, and return the project-relative files the import
/// read, so a caller can check again when they change.
pub fn tile_sources(root: &Path, tilemap: &TileSource) -> Result<Vec<String>, String> {
    let doc = SpriteDocument::open(root, &tilemap.source)?;
    let (map, sources) =
        doc.cooked_tilemap(tilemap.frame, tilemap.include_hidden, CHECK_MAX_EDGE)?;
    map.project.levels().next().ok_or("missing tilemap level")?;
    let mut files: Vec<String> = sources.into_keys().collect();
    files.push(tilemap.source.clone());
    files.push(doc.metadata.clone());
    files.sort();
    files.dedup();
    Ok(files)
}

pub fn place(root: &Path, position: [f32; 2], tilemap: TileSource) -> Result<SceneEdit, String> {
    SpriteDocument::open(root, &tilemap.source)?.tilemap(
        tilemap.frame,
        tilemap.include_hidden,
        0,
        1,
    )?;
    Ok(SceneEdit::PlaceTilemap { position, tilemap })
}
