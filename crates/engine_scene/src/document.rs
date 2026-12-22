//! Versioned `*.scene.json` (`SceneDocument`) and `*.prefab.json` (`PrefabDocument`) formats
//! with chunked tile layers, prefab override resolution, and runtime `World` instantiation
//! (`EDITOR_DESIGN.md` `S2`–`S4`).

use std::collections::{BTreeMap, HashMap};
#[cfg(not(target_family = "wasm"))]
use std::io::{self, Write};
#[cfg(not(target_family = "wasm"))]
use std::path::{Path, PathBuf};

use engine_core::{Entity, World};
use engine_ecs::physics2d::{CollisionKind, CollisionTiles};
use glam::IVec2;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::registry::{ComponentRegistry, SceneSdkError};
use crate::upgrade::{TILE_FILTER, add_tile_target};

mod numbers;
mod save;
pub(crate) mod space;

pub use space::{Space, SpaceRefusal, fingerprint_content, read_prefab_space, read_scene_space};

/// Current scene schema. Version 4 stores the authored space and reserves the 3D components.
pub const SCENE_SCHEMA_VERSION: u32 = 4;
/// Current prefab schema. Version 3 stores the authored space and reserves the 3D components.
pub const PREFAB_SCHEMA_VERSION: u32 = 3;

/// Fixed tile width/height of one sparse `TileLayerDoc` chunk (`16×16` tiles).
pub const TILE_CHUNK_SIDE: i32 = 16;

/// Stable persistent identifier of an entity inside a `SceneDocument`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SceneEntityId(pub u64);

// A flattened map can supply an omitted field, or duplicate a present one.
// Destructure every field so adding a document field also updates this check.
// The flattened records below use their Rust field names as their wire keys.
macro_rules! check_extra {
    ($record:expr, $owner:expr, $kind:ident { $($key:ident),+ $(,)? }) => {{
        let $kind { extra, $($key: _,)+ } = $record;
        if let Some(key) = extra.keys().find(|k| matches!(k.as_str(), $(stringify!($key))|+)) {
            return Err(SceneSdkError::ValidationFailed {
                component: $owner.to_string(),
                field: key.clone(),
                reason: "An extension shadows a document field. Rename the extension or use the typed field.".into(),
            });
        }
    }};
}

/// Reusable entity template (`*.prefab.json`) storing default component maps (`S3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefabDocument {
    /// Schema version (see [`PREFAB_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Stable prefab slug (e.g. `"npc.villager"`).
    pub prefab_id: String,
    /// Friendly label in the Asset Browser.
    pub display_name: String,
    /// Asset Browser category (`"Characters"`, `"Props"`, `"Triggers"`).
    pub category: String,
    /// Optional relative path to thumbnail PNG.
    pub thumbnail: Option<String>,
    /// Default component map (`stable_component_id -> JSON object`).
    pub components: BTreeMap<String, Value>,
    /// The optional root `space` marker (see [`Self::space`]) and other extension keys.
    /// Keep absent keys absent so opening a 2D prefab never adds defaults to its source.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl PrefabDocument {
    /// Creates a new `PrefabDocument` with `schema_version = PREFAB_SCHEMA_VERSION`.
    pub fn new(
        prefab_id: impl Into<String>,
        display_name: impl Into<String>,
        category: impl Into<String>,
    ) -> Self {
        Self {
            schema_version: PREFAB_SCHEMA_VERSION,
            prefab_id: prefab_id.into(),
            display_name: display_name.into(),
            category: category.into(),
            thumbnail: None,
            components: BTreeMap::new(),
            extra: BTreeMap::new(),
        }
    }

    /// A complete current snapshot. Known fields come first in their declared order, then the
    /// kept keys (`extra`). Use [`Self::to_json_for_save`] to replace an older prefab.
    pub fn to_json_pretty(&self) -> Result<String, SceneSdkError> {
        self.space()?;
        check_extra!(
            self,
            "prefab",
            PrefabDocument {
                schema_version,
                prefab_id,
                display_name,
                category,
                thumbnail,
                components,
            }
        );
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Parses a prefab document and rejects schema versions this engine cannot instantiate.
    pub fn from_json(text: &str) -> Result<Self, SceneSdkError> {
        let (version, raw) = space::Owner::Prefab.parse(text)?;
        let mut prefab: Self = serde_json::from_value(raw)?;
        if version < 2 {
            add_tile_target(prefab.components.get_mut(TILE_FILTER), "The prefab")?;
        }
        prefab.schema_version = PREFAB_SCHEMA_VERSION;
        Ok(prefab)
    }

    /// Atomically writes an authored prefab to disk.
    #[cfg(not(target_family = "wasm"))]
    pub fn save_to_path(&self, path: &Path) -> Result<(), SceneSdkError> {
        write_document_text(path, &self.save_text_at(path)?)
    }

    /// Adds or replaces a default component JSON object on this prefab.
    pub fn with_component(mut self, stable_id: impl Into<String>, value: Value) -> Self {
        self.components.insert(stable_id.into(), value);
        self
    }
}

/// In-memory lookup table of loaded `PrefabDocument`s.
#[derive(Debug, Clone, Default)]
pub struct PrefabRegistry {
    #[cfg(all(not(target_family = "wasm"), feature = "material-authoring"))]
    pub(crate) project_root: Option<std::path::PathBuf>,
    #[cfg(not(target_family = "wasm"))]
    pub(crate) project_sources: BTreeMap<String, String>,
    /// Prefabs still registered whose project file a later scan no longer found.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) gone_sources: std::collections::BTreeSet<String>,
    pub(crate) prefabs: BTreeMap<String, PrefabDocument>,
}

impl PrefabRegistry {
    /// Creates an empty `PrefabRegistry`.
    pub const fn new() -> Self {
        Self {
            #[cfg(not(target_family = "wasm"))]
            project_sources: BTreeMap::new(),
            #[cfg(not(target_family = "wasm"))]
            gone_sources: std::collections::BTreeSet::new(),
            prefabs: BTreeMap::new(),
            #[cfg(all(not(target_family = "wasm"), feature = "material-authoring"))]
            project_root: None,
        }
    }

    /// Registers a `PrefabDocument`.
    pub fn register(&mut self, prefab: PrefabDocument) -> &mut Self {
        self.prefabs.insert(prefab.prefab_id.clone(), prefab);
        self
    }

    /// Looks up a `PrefabDocument` by `prefab_id`.
    pub fn get(&self, prefab_id: &str) -> Option<&PrefabDocument> {
        self.prefabs.get(prefab_id)
    }

    /// Iterates all registered prefabs.
    pub fn iter(&self) -> impl Iterator<Item = &PrefabDocument> {
        self.prefabs.values()
    }
}

/// Semantic encoding of a [`TileLayerDoc`]'s cell values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SceneLayerKind {
    /// Visual tile layer (`1`-based atlas tile IDs `t + 1`; `0` = unpainted/empty).
    #[default]
    Tiles,
    /// Integer logic grid (`0` = floor/empty; `>= 1` = raw IntGrid value such as Solid/TallGrass/Water).
    IntGrid,
    /// Rule-generated visual auto-layer (`1`-based atlas tile IDs `t + 1`; `0` = unpainted/empty).
    AutoLayer,
}

impl SceneLayerKind {
    /// Returns `true` when `self == Self::Tiles` (used to omit default kind in `*.scene.json`).
    pub const fn is_tiles(&self) -> bool {
        matches!(self, Self::Tiles)
    }
}

const fn default_layer_visible() -> bool {
    true
}

const fn is_layer_visible(visible: &bool) -> bool {
    *visible
}

const fn is_zero_offset(px_offset: &[i32; 2]) -> bool {
    px_offset[0] == 0 && px_offset[1] == 0
}

/// Sparse chunked tile layer inside a `SceneDocument` (`Ground`, `Decor`, `Collision`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TileLayerDoc {
    /// Layer name (`"Ground"`, `"Decor"`, `"Collision"`).
    pub name: String,
    /// 2.5D elevation tier (`0.0` default).
    pub elevation: f32,
    /// Semantic layer kind (`Tiles` default, `IntGrid`, or `AutoLayer`).
    #[serde(default, skip_serializing_if = "SceneLayerKind::is_tiles")]
    pub kind: SceneLayerKind,
    /// Imported layer cell size when it differs from the scene-wide grid (legacy JSON name).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub int_grid_size: Option<u32>,
    /// Optional signed world-tile origin `[ox, oy]` when authored/imported from a bounded level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_tile: Option<[i32; 2]>,
    /// Optional explicit `[width, height]` in cells so trailing `0` floor rows/columns stay intact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_cells: Option<[u32; 2]>,
    /// Optional sub-tile pixel offset remainder `[dx, dy]` (`[0, 0]` default).
    #[serde(default, skip_serializing_if = "is_zero_offset")]
    pub px_offset: [i32; 2],
    /// Optional relative path to the tileset PNG (`"../tiles/terrain.png"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tileset_rel_path: Option<String>,
    /// Optional IntGrid value legend (`value -> identifier`, e.g. `1 -> "Solid"`, `2 -> "TallGrass"`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub int_grid_legend: BTreeMap<i32, String>,
    /// Editor/default visibility flag (`true` default).
    #[serde(
        default = "default_layer_visible",
        skip_serializing_if = "is_layer_visible"
    )]
    pub visible: bool,
    /// Sparse `16×16` chunks keyed as `"cx,cy"` for clean JSON map serialization (`0` = empty).
    pub chunks: BTreeMap<String, Vec<i32>>,
    /// Keys this Patina does not know, kept as they were loaded so that saving never drops
    /// them. Known fields are always written from the typed fields, so a kept key can never
    /// stand in for an edited one.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl TileLayerDoc {
    /// Creates an empty chunked tile layer.
    pub fn new(name: impl Into<String>, elevation: f32) -> Self {
        Self {
            name: name.into(),
            elevation,
            kind: SceneLayerKind::Tiles,
            int_grid_size: None,
            origin_tile: None,
            size_cells: None,
            px_offset: [0, 0],
            tileset_rel_path: None,
            int_grid_legend: BTreeMap::new(),
            visible: true,
            chunks: BTreeMap::new(),
            extra: BTreeMap::new(),
        }
    }

    /// Creates an empty `IntGrid` logic layer (`0` = floor/unpainted, `>= 1` = IntGrid terrain code).
    pub fn new_int_grid(name: impl Into<String>, elevation: f32) -> Self {
        let mut layer = Self::new(name, elevation);
        layer.kind = SceneLayerKind::IntGrid;
        layer
    }

    /// Reads the `0`-based atlas tile index on visual (`Tiles` / `AutoLayer`) layers where non-empty cells store `t + 1`.
    pub fn get_atlas_tile(&self, coord: IVec2) -> Option<u32> {
        u32::try_from(self.get_tile(coord)).ok()?.checked_sub(1)
    }

    /// Computes the inclusive `(min_tile, max_tile)` bounding box across all non-zero painted cells.
    /// A chunk key that does not parse, or names a chunk outside the `i32` tile range (no tile
    /// coordinate reaches it, so [`Self::get_tile`] never reads it), adds nothing.
    pub fn painted_tile_bounds(&self) -> Option<(IVec2, IVec2)> {
        let mut bounds: Option<(IVec2, IVec2)> = None;
        for (key, cells) in &self.chunks {
            let Some((cx_s, cy_s)) = key.split_once(',') else {
                continue;
            };
            let (Ok(cx), Ok(cy)) = (cx_s.parse::<i32>(), cy_s.parse::<i32>()) else {
                continue;
            };
            let (Some(bx), Some(by)) = (
                cx.checked_mul(TILE_CHUNK_SIDE),
                cy.checked_mul(TILE_CHUNK_SIDE),
            ) else {
                continue;
            };
            for (idx, &val) in cells.iter().enumerate() {
                if val == 0 {
                    continue;
                }
                let Ok(idx) = i32::try_from(idx) else {
                    break;
                };
                let (Some(x), Some(y)) = (
                    bx.checked_add(idx % TILE_CHUNK_SIDE),
                    by.checked_add(idx / TILE_CHUNK_SIDE),
                ) else {
                    continue;
                };
                let pt = IVec2::new(x, y);
                bounds = Some(match bounds {
                    Some((lo, hi)) => (lo.min(pt), hi.max(pt)),
                    None => (pt, pt),
                });
            }
        }
        bounds
    }

    /// Extracts a dense row-major `width × height` cell slice starting at signed `origin_tile` (`0` for unpainted cells).
    pub fn extract_dense_grid(&self, origin_tile: IVec2, width: u32, height: u32) -> Vec<i32> {
        let cap = (width as usize).saturating_mul(height as usize);
        let mut out = Vec::with_capacity(cap);
        for dy in 0..height {
            let y = origin_tile.y.saturating_add(dy as i32);
            for dx in 0..width {
                let x = origin_tile.x.saturating_add(dx as i32);
                out.push(self.get_tile(IVec2::new(x, y)));
            }
        }
        out
    }

    /// Reads the tile ID at `coord` (`0` = empty/unpainted).
    pub fn get_tile(&self, coord: IVec2) -> i32 {
        let (key, local_idx) = chunk_key_and_index(coord);
        self.chunks
            .get(&key)
            .and_then(|c| c.get(local_idx).copied())
            .unwrap_or(0)
    }

    /// Refuses, as "invalid tile chunk length in `<layer>`" (the judgement maps are opened and
    /// recovered with, [`check_tile_chunks`]), when the chunk holding `coord` exists and is not
    /// [`TILE_CHUNK_SIDE`] squared cells: short, empty or over-long. A missing chunk, or one
    /// beside a bad chunk, is fine.
    pub fn check_chunk_at(&self, coord: IVec2) -> Result<(), SceneSdkError> {
        let (key, _) = chunk_key_and_index(coord);
        match self.chunks.get(&key) {
            Some(chunk) if chunk.len() != tile_chunk_cells()? => {
                Err(SceneSdkError::TileChunkLength(self.name.clone()))
            }
            _ => Ok(()),
        }
    }

    /// Sets the tile ID at `coord`, returning the previous tile ID. Automatically prunes all-zero chunks!
    /// Refused, changing nothing, when the chunk holding `coord` is not whole
    /// ([`Self::check_chunk_at`]): nothing is padded, truncated or repaired.
    pub fn set_tile(&mut self, coord: IVec2, tile_id: i32) -> Result<i32, SceneSdkError> {
        self.check_chunk_at(coord)?;
        let (key, local_idx) = chunk_key_and_index(coord);
        // A chunk that exists is whole (checked above), so `local_idx` (0..TILE_CHUNK_SIDE²)
        // is in range.
        Ok(if tile_id == 0 {
            let Some(chunk) = self.chunks.get_mut(&key) else {
                return Ok(0);
            };
            let prev = chunk[local_idx];
            chunk[local_idx] = 0;
            if chunk.iter().all(|&t| t == 0) {
                self.chunks.remove(&key);
            }
            prev
        } else {
            let len = tile_chunk_cells()?;
            let chunk = self.chunks.entry(key).or_insert_with(|| vec![0; len]);
            let prev = chunk[local_idx];
            chunk[local_idx] = tile_id;
            prev
        })
    }

    /// Counts non-zero painted tiles across all chunks in this layer.
    pub fn painted_tile_count(&self) -> usize {
        self.chunks
            .values()
            .flat_map(|c| c.iter())
            .filter(|&&t| t != 0)
            .count()
    }
}

fn chunk_key_and_index(coord: IVec2) -> (String, usize) {
    let cx = coord.x.div_euclid(TILE_CHUNK_SIDE);
    let cy = coord.y.div_euclid(TILE_CHUNK_SIDE);
    let lx = coord.x.rem_euclid(TILE_CHUNK_SIDE) as usize;
    let ly = coord.y.rem_euclid(TILE_CHUNK_SIDE) as usize;
    (format!("{cx},{cy}"), ly * (TILE_CHUNK_SIDE as usize) + lx)
}

/// Authoring record for one entity placed in a `SceneDocument`.
///
/// If `prefab` is `Some(id)`, `components` stores only sparse per-component property overrides
/// merged on top of the prefab's defaults!
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntityRecord {
    /// Stable persistent entity ID within this scene.
    pub id: SceneEntityId,
    /// Optional `PrefabDocument` ID this entity inherits from.
    pub prefab: Option<String>,
    /// Component overrides (or full components when `prefab` is `None`).
    pub components: BTreeMap<String, Value>,
    /// Keys this Patina does not know, kept as they were loaded so that saving never drops
    /// them. Known fields are always written from the typed fields, so a kept key can never
    /// stand in for an edited one.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl EntityRecord {
    /// Resolves the effective merged component map by overlaying `self.components` on top of
    /// `prefabs.get(prefab_id)` (when `prefab` is set). A creation-only field neither stores
    /// reads as its default. Defaults are those of a 2D document, so a 3D prefab is refused
    /// ([`PrefabDocument::require_2d`]).
    ///
    /// # Errors
    /// As [`Self::resolve_components_in`].
    pub fn resolve_components(
        &self,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<BTreeMap<String, Value>, SceneSdkError> {
        self.resolve_components_in(Space::TwoD, registry, prefabs)
    }

    /// [`Self::resolve_components`] for an entity of a document in `space`, with the defaults
    /// components have there.
    ///
    /// # Errors
    /// If the prefab is not registered or is not made for `space`
    /// ([`PrefabDocument::require_space`]).
    pub fn resolve_components_in(
        &self,
        space: Space,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<BTreeMap<String, Value>, SceneSdkError> {
        let mut resolved: BTreeMap<String, Value> = match &self.prefab {
            Some(pid) => {
                let p = prefabs
                    .get(pid)
                    .ok_or_else(|| SceneSdkError::UnknownPrefab(pid.clone()))?;
                p.require_space(space)?;
                p.components.clone()
            }
            None => BTreeMap::new(),
        };

        for (comp_id, override_val) in &self.components {
            let base = resolved.entry(comp_id.clone()).or_insert_with(|| {
                registry
                    .get(comp_id)
                    .map(|d| d.default_for(space))
                    .unwrap_or_else(|| Value::Object(Map::new()))
            });
            merge_json_objects(base, override_val);
        }
        // A prefab stores only some of its fields, and no edit can add a creation-only one
        // later, so one that is missing reads as its default here rather than as absent.
        if self.prefab.is_some() {
            for (comp_id, object) in &mut resolved {
                if let Some(desc) = registry.get(comp_id) {
                    desc.fill_creation_only(space, object);
                }
            }
        }

        Ok(resolved)
    }
}

pub(crate) fn merge_json_objects(target: &mut Value, patch: &Value) {
    if let (Some(dst), Some(src)) = (target.as_object_mut(), patch.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    } else {
        *target = patch.clone();
    }
}

/// Versioned scene document (`*.scene.json`) shared identically by the E1 editor and runtime game (`S2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneDocument {
    /// Schema version (see [`SCENE_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Human-readable scene title.
    pub name: String,
    /// Logical grid tile size in pixels (e.g. `64` per `art-2p5d-4k`, configurable).
    pub tile_size: u32,
    /// Next monotonic `SceneEntityId` allocator so deleted IDs are never silently reused.
    pub next_entity_id: u64,
    /// Optional signed world-pixel top-left origin `[world_x, world_y]` when imported/bounded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_px: Option<[i32; 2]>,
    /// Optional explicit pixel dimensions `[px_wid, px_hei]` when imported/bounded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_px: Option<[u32; 2]>,
    /// Optional scene/level custom properties (`"title"`, `"subtitle"`, `"zone"`, `"ldtk_level_iid"`, etc.).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub properties: BTreeMap<String, Value>,
    /// Ordered tile layers (`Ground`, `Decor`, `Collision`).
    pub tile_layers: Vec<TileLayerDoc>,
    /// Placed scene entities in deterministic `SceneEntityId` order.
    pub entities: BTreeMap<SceneEntityId, EntityRecord>,
    /// Keys this Patina does not know, kept as they were loaded so that saving never drops
    /// them. Known fields are always written from the typed fields, so a kept key can never
    /// stand in for an edited one.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl SceneDocument {
    /// Creates a starter template scene with `Ground`, `Decor`, and `Collision` layers (`E1` start loop).
    pub fn new_template(name: impl Into<String>, tile_size: u32) -> Self {
        Self {
            schema_version: SCENE_SCHEMA_VERSION,
            name: name.into(),
            tile_size: tile_size.max(1),
            next_entity_id: 1,
            origin_px: None,
            size_px: None,
            properties: BTreeMap::new(),
            tile_layers: vec![
                TileLayerDoc::new("Ground", 0.0),
                TileLayerDoc::new("Decor", 0.0),
                TileLayerDoc::new_int_grid("Collision", 0.0),
            ],
            entities: BTreeMap::new(),
            extra: BTreeMap::new(),
        }
    }

    /// Build a sparse collision field in world pixels from an explicitly selected IntGrid.
    /// Older Studio template scenes encode their named Collision layer as ordinary tiles.
    /// Game code maps non-zero cell values to solid, sensor or empty.
    pub fn collision_tiles(
        &self,
        name: &str,
        mut classify: impl FnMut(i32) -> Option<CollisionKind>,
    ) -> Option<CollisionTiles> {
        let layer = self.layer(name)?;
        if layer.kind != SceneLayerKind::IntGrid
            && !(layer.kind == SceneLayerKind::Tiles && name == "Collision")
        {
            return None;
        }
        let mut tiles = CollisionTiles::new(
            IVec2::from(layer.px_offset).as_vec2(),
            layer.int_grid_size.unwrap_or(self.tile_size),
        )?;
        let side = TILE_CHUNK_SIDE;
        for (key, cells) in &layer.chunks {
            let (x, y) = key.split_once(',')?;
            let x = x.parse::<i32>().ok()?.checked_mul(side)?;
            let y = y.parse::<i32>().ok()?.checked_mul(side)?;
            if cells.len() != (side * side) as usize {
                return None;
            }
            for (i, &value) in cells.iter().enumerate() {
                if value != 0
                    && let Some(kind) = classify(value)
                {
                    let pos = IVec2::new(
                        x.checked_add(i as i32 % side)?,
                        y.checked_add(i as i32 / side)?,
                    );
                    if !tiles.set(pos, Some(kind)) {
                        return None;
                    }
                }
            }
        }
        Some(tiles)
    }

    /// Extracts `(origin_tile, width, height, row_major_cells)` from `layer_name`, using explicit
    /// `origin_tile` + `size_cells` bounds when present (or `origin_px` / `size_px`, or painted bounds).
    pub fn extract_layer_grid(&self, layer_name: &str) -> Option<(IVec2, u32, u32, Vec<i32>)> {
        let layer = self.layer(layer_name)?;
        let ts = i32::try_from(self.tile_size.max(1)).ok()?;
        let (origin, width, height) = match (layer.origin_tile, layer.size_cells) {
            (Some([ox, oy]), Some([w, h])) if w > 0 && h > 0 => (IVec2::new(ox, oy), w, h),
            _ => match (self.origin_px, self.size_px) {
                (Some([px, py]), Some([pw, ph])) if pw > 0 && ph > 0 => (
                    IVec2::new(px.div_euclid(ts), py.div_euclid(ts)),
                    pw.div_ceil(self.tile_size.max(1)),
                    ph.div_ceil(self.tile_size.max(1)),
                ),
                _ => {
                    let (lo, hi) = layer.painted_tile_bounds().or_else(|| {
                        self.tile_layers
                            .iter()
                            .filter_map(TileLayerDoc::painted_tile_bounds)
                            .reduce(|(a0, a1), (b0, b1)| (a0.min(b0), a1.max(b1)))
                    })?;
                    let w = u32::try_from(i64::from(hi.x) - i64::from(lo.x) + 1).ok()?;
                    let h = u32::try_from(i64::from(hi.y) - i64::from(lo.y) + 1).ok()?;
                    (lo, w, h)
                }
            },
        };
        let cells = layer.extract_dense_grid(origin, width, height);
        Some((origin, width, height, cells))
    }

    /// Preview the stable ID a placement will use, even in older documents with a stale counter.
    pub fn next_placement_id(&self) -> Result<SceneEntityId, SceneSdkError> {
        let mut next = self.next_entity_id.max(1);
        for (id, _) in self.entities.range(SceneEntityId(next)..) {
            if id.0 != next {
                break;
            }
            next = next
                .checked_add(1)
                .ok_or_else(|| SceneSdkError::Io("scene entity IDs exhausted".into()))?;
        }
        if next == u64::MAX {
            return Err(SceneSdkError::Io("scene entity IDs exhausted".into()));
        }
        Ok(SceneEntityId(next))
    }

    /// Allocates a fresh unique `SceneEntityId`.
    pub fn allocate_entity_id(&mut self) -> SceneEntityId {
        if self.next_entity_id == 0 {
            self.next_entity_id = 1;
        }
        let id = SceneEntityId(self.next_entity_id);
        self.next_entity_id += 1;
        id
    }

    /// Borrows a `TileLayerDoc` by name.
    pub fn layer(&self, name: &str) -> Option<&TileLayerDoc> {
        self.tile_layers.iter().find(|l| l.name == name)
    }

    /// Borrows a `TileLayerDoc` mutably by name.
    pub fn layer_mut(&mut self, name: &str) -> Option<&mut TileLayerDoc> {
        self.tile_layers.iter_mut().find(|l| l.name == name)
    }

    /// Borrows an `EntityRecord` by `SceneEntityId`.
    pub fn entity(&self, id: SceneEntityId) -> Option<&EntityRecord> {
        self.entities.get(&id)
    }

    /// Reads the effective resolved value of `(component_id, field_name)` on `entity_id`.
    pub fn get_effective_property(
        &self,
        entity_id: SceneEntityId,
        component_id: &str,
        field_name: &str,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<Option<Value>, SceneSdkError> {
        let rec = self
            .entities
            .get(&entity_id)
            .ok_or(SceneSdkError::UnknownEntity(entity_id.0))?;
        let resolved = rec.resolve_components_in(self.space()?, registry, prefabs)?;
        Ok(resolved
            .get(component_id)
            .and_then(|obj| obj.get(field_name))
            .cloned())
    }

    /// Serializes this `SceneDocument` to deterministic pretty-printed JSON (`*.scene.json`).
    pub fn to_json_pretty(&self) -> Result<String, SceneSdkError> {
        self.space()?;
        self.game_projection()?;
        check_extra!(
            self,
            "scene",
            SceneDocument {
                schema_version,
                name,
                tile_size,
                next_entity_id,
                origin_px,
                size_px,
                properties,
                tile_layers,
                entities,
            }
        );
        for (id, record) in &self.entities {
            check_extra!(
                record,
                format_args!("entities/{}", id.0),
                EntityRecord {
                    id,
                    prefab,
                    components,
                }
            );
        }
        for (index, layer) in (0u64..).zip(&self.tile_layers) {
            check_extra!(
                layer,
                format_args!("tile_layers/{index}"),
                TileLayerDoc {
                    name,
                    elevation,
                    kind,
                    int_grid_size,
                    origin_tile,
                    size_cells,
                    px_offset,
                    tileset_rel_path,
                    int_grid_legend,
                    visible,
                    chunks,
                }
            );
        }
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Parses and migrates a `SceneDocument` from JSON text.
    pub fn from_json(json_str: &str) -> Result<Self, SceneSdkError> {
        Self::read_versioned(json_str).map(|(_, doc)| doc)
    }

    /// Keep the source version for a disk baseline. A project upgrade in another host
    /// changes a file even if both copies resolve to identical components.
    fn read_versioned(json_str: &str) -> Result<(u32, Self), SceneSdkError> {
        let (version, mut raw) = space::Owner::Scene.parse(json_str)?;
        // Only unversioned maps use the historical v1 layout.
        if let Some(obj) = raw.as_object_mut() {
            obj.entry("schema_version").or_insert(Value::from(1u32));
        }
        let mut doc: Self = serde_json::from_value(raw)?;
        // Version 0 had the same layout as 1. Bring both forward in memory only.
        if doc.schema_version < 2 {
            for record in doc.entities.values_mut() {
                add_tile_target(
                    record.components.get_mut(TILE_FILTER),
                    format_args!("Entity {}", record.id.0),
                )?;
            }
            doc.schema_version = 2;
        }
        // Validate against the original meaning before the property becomes active.
        doc.game_projection()?;
        doc.schema_version = SCENE_SCHEMA_VERSION;
        #[cfg(feature = "terrain")]
        crate::terrain::rebuild_displays(&mut doc)?;
        Ok((version, doc))
    }

    /// Writes `*.scene.json` to disk and clears any stale `.autosave` recovery sibling (desktop).
    #[cfg(not(target_family = "wasm"))]
    pub fn save_to_path(&self, path: &Path) -> Result<(), SceneSdkError> {
        self.write_snapshot_to(path)?;
        clear_map_recovery(path);
        Ok(())
    }

    /// Writes this scene atomically, preserving a separate recovery revision at its sidecar path.
    #[cfg(not(target_family = "wasm"))]
    pub fn write_snapshot_to(&self, path: &Path) -> Result<(), SceneSdkError> {
        write_document_text(path, &self.save_text_at(path)?)
    }

    /// Writes a crash-recovery sidecar `<scene>.autosave.json` without touching the saved file (desktop).
    #[cfg(not(target_family = "wasm"))]
    pub fn write_autosave(&self, target_scene_path: &Path) -> Result<PathBuf, SceneSdkError> {
        self.write_autosave_with_digest(target_scene_path)
            .map(|(path, _)| path)
    }

    /// Like [`Self::write_autosave`], also returning the SHA-256 hex digest of the exact recovery
    /// text written to `<scene>.autosave.json`.
    #[cfg(not(target_family = "wasm"))]
    pub fn write_autosave_with_digest(
        &self,
        target_scene_path: &Path,
    ) -> Result<(PathBuf, String), SceneSdkError> {
        let autosave = autosave_path_for(target_scene_path);
        let text = self.current_for_save()?.to_json_pretty()?;
        write_document_text(&autosave, &text)?;
        let digest = engine_core::digest::sha256_hex(text.as_bytes());
        Ok((autosave, digest))
    }

    /// Loads a `SceneDocument` from disk (desktop).
    #[cfg(not(target_family = "wasm"))]
    pub fn load_from_path(path: &Path) -> Result<Self, SceneSdkError> {
        let text = std::fs::read_to_string(path).map_err(|e| SceneSdkError::Io(e.to_string()))?;
        Self::from_json(&text)
    }

    /// Instantiates all entities in this `SceneDocument` into `world`, returning the mapping
    /// between persistent `SceneEntityId`s and live `hecs::Entity` handles (`S4`).
    pub fn instantiate(
        &self,
        world: &mut World,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<InstantiatedScene, SceneSdkError> {
        let mut scene_to_ecs = HashMap::with_capacity(self.entities.len());
        let mut ecs_to_scene = HashMap::with_capacity(self.entities.len());

        #[cfg(not(feature = "mesh3d"))]
        let result: Result<(), SceneSdkError> = (|| {
            self.require_2d()?;
            for (&scene_id, rec) in &self.entities {
                let resolved = rec.resolve_components(registry, prefabs)?;
                let ecs_entity = world.spawn(());
                scene_to_ecs.insert(scene_id, ecs_entity);
                ecs_to_scene.insert(ecs_entity, scene_id);
                for (comp_id, comp_json) in &resolved {
                    let desc = registry
                        .get(comp_id)
                        .ok_or_else(|| SceneSdkError::UnknownComponent(comp_id.clone()))?;
                    desc.attach(world, ecs_entity, comp_json)?;
                }
            }
            Ok(())
        })();

        #[cfg(feature = "mesh3d")]
        let result: Result<(), SceneSdkError> = (|| {
            match self.space()? {
                Space::TwoD => {
                    self.require_2d()?;
                    for (&scene_id, rec) in &self.entities {
                        let resolved = rec.resolve_components(registry, prefabs)?;
                        let ecs_entity = world.spawn(());
                        scene_to_ecs.insert(scene_id, ecs_entity);
                        ecs_to_scene.insert(ecs_entity, scene_id);
                        for (comp_id, comp_json) in &resolved {
                            let desc = registry
                                .get(comp_id)
                                .ok_or_else(|| SceneSdkError::UnknownComponent(comp_id.clone()))?;
                            desc.attach(world, ecs_entity, comp_json)?;
                        }
                    }
                }
                Space::ThreeD => {
                    space::refuse_tile_layers(self)?;
                    for (&scene_id, rec) in &self.entities {
                        let resolved =
                            rec.resolve_components_in(Space::ThreeD, registry, prefabs)?;
                        let ecs_entity = crate::spawn::spawn_marked(world, Space::ThreeD);
                        let _ = world.insert(
                            ecs_entity,
                            (scene_id, engine_core::RenderOrderKey3d::root(scene_id.0)),
                        );
                        scene_to_ecs.insert(scene_id, ecs_entity);
                        ecs_to_scene.insert(ecs_entity, scene_id);
                        for (comp_id, comp_json) in &resolved {
                            let desc = registry
                                .get(comp_id)
                                .ok_or_else(|| SceneSdkError::UnknownComponent(comp_id.clone()))?;
                            desc.attach(world, ecs_entity, comp_json)?;
                        }
                        let authored_motion = world
                            .get::<&crate::scene3d::AuthoredLinearMotion3d>(ecs_entity)
                            .ok()
                            .map(|r| *r);
                        if let Some(authored) = authored_motion {
                            let tf_pos = world
                                .get::<&engine_core::Transform>(ecs_entity)
                                .map_err(|_| crate::clock3d::missing_transform_error(scene_id))?
                                .position;
                            let origin_m = resolved
                                .get("engine.transform")
                                .map(|val| {
                                    let xy = val.get("xy").and_then(Value::as_array);
                                    let x = xy
                                        .and_then(|a| a.first())
                                        .and_then(Value::as_f64)
                                        .unwrap_or(0.0);
                                    let y = xy
                                        .and_then(|a| a.get(1))
                                        .and_then(Value::as_f64)
                                        .unwrap_or(0.0);
                                    let z = val.get("z").and_then(Value::as_f64).unwrap_or(0.0);
                                    [x, y, z]
                                })
                                .unwrap_or_else(|| tf_pos.as_dvec3().to_array());
                            let motion = crate::clock3d::LinearMotion3d::from_authored(
                                scene_id,
                                origin_m,
                                authored.delta_m,
                                authored.duration_ticks,
                            )?;
                            let _ = world.insert_one(ecs_entity, motion);
                        }
                    }
                    engine_ecs::propagate_hierarchy_3d(world, engine_mesh::MAX_HIERARCHY_DEPTH_3D)
                        .map_err(|err| SceneSdkError::ValidationFailed {
                            component: "engine.hierarchy3d".into(),
                            field: format!("entities[{}].transform", err.entity.id()),
                            reason: format!("{}: {}", err.code, err),
                        })?;
                }
            }
            Ok(())
        })();
        if let Err(err) = result {
            for &entity in scene_to_ecs.values() {
                let _ = world.despawn(entity);
            }
            return Err(err);
        }

        Ok(InstantiatedScene {
            scene_to_ecs,
            ecs_to_scene,
        })
    }

    /// Instantiates the document and installs space-specific world contracts
    /// (such as [`engine_core::RenderOrderContract3d`] for 3D documents) into `resources`.
    #[cfg(feature = "mesh3d")]
    pub fn instantiate_with_resources(
        &self,
        world: &mut World,
        resources: &mut engine_core::Resources,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<InstantiatedScene, SceneSdkError> {
        let inst = self.instantiate(world, registry, prefabs)?;
        if self.space()? == Space::ThreeD {
            resources.insert(engine_core::RenderOrderContract3d);
        } else {
            resources.remove::<engine_core::RenderOrderContract3d>();
        }
        Ok(inst)
    }
}

/// Write the exact text the save preflight produced. Drafts retain its digest.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn write_document_text(path: &Path, text: &str) -> Result<(), SceneSdkError> {
    write_replacement(path, |file| file.write_all(text.as_bytes()))
        .map_err(|e| SceneSdkError::Io(e.to_string()))
}

/// Resolve the destination the save actually reaches, including through folders it creates.
#[cfg(not(target_family = "wasm"))]
fn replacement_destination(path: &Path) -> io::Result<PathBuf> {
    use std::fs;
    // Where nothing is found at `path`, make the folders it names before looking for a link
    // there, so a link is found through folders the save makes
    // (`newdir/../scenes/linked.scene.json`) as through folders that exist. These are the
    // folders a save there made anyway; any other failure to look is returned below, as before.
    if fs::symlink_metadata(path).is_err_and(|err| err.kind() == io::ErrorKind::NotFound) {
        fs::create_dir_all(replacement_parent(path))?;
    }
    // Preserve the scene link, including a link to a new scene that has yet to be written.
    let mut destination = path.to_owned();
    for hops in 0..=40 {
        match fs::symlink_metadata(&destination) {
            Ok(metadata) if metadata.is_symlink() => {
                if hops == 40 {
                    return Err(io::Error::other("too many symbolic links in scene path"));
                }
                destination = destination.with_file_name(fs::read_link(&destination)?);
            }
            Ok(_) => break,
            Err(err) if err.kind() == io::ErrorKind::NotFound => break,
            Err(err) => return Err(err),
        }
    }
    fs::create_dir_all(replacement_parent(&destination))?;
    Ok(destination)
}

#[cfg(not(target_family = "wasm"))]
fn replacement_parent(destination: &Path) -> &Path {
    destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

/// Flush a complete sibling file before replacing a saved scene or its recovery copy.
#[cfg(not(target_family = "wasm"))]
pub fn write_replacement(
    path: &Path,
    write: impl FnOnce(&mut std::fs::File) -> io::Result<()>,
) -> io::Result<()> {
    use std::fs::{self, OpenOptions};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_FILE: AtomicU64 = AtomicU64::new(0);
    let destination = replacement_destination(path)?;
    let parent = replacement_parent(&destination);
    let old_permissions = match OpenOptions::new().write(true).open(&destination) {
        Ok(file) => Some(file.metadata()?.permissions()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => None,
        Err(err) => return Err(err),
    };
    let (temporary, mut file) = loop {
        let number = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".patina-save-{}-{number}.tmp", std::process::id()));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => break (candidate, file),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    };
    let result = (|| {
        if let Some(permissions) = old_permissions {
            file.set_permissions(permissions)?;
        }
        write(&mut file)?;
        file.sync_all()
    })();
    drop(file);
    let result = result.and_then(|()| fs::rename(&temporary, &destination));
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

/// Bidirectional map between authoring `SceneEntityId`s and spawned `hecs::Entity` handles.
#[derive(Debug, Default)]
pub struct InstantiatedScene {
    /// Authoring ID -> runtime `hecs::Entity`.
    pub scene_to_ecs: HashMap<SceneEntityId, Entity>,
    /// Runtime `hecs::Entity` -> authoring ID.
    pub ecs_to_scene: HashMap<Entity, SceneEntityId>,
}

/// Computes the `<scene>.autosave.json` recovery file path for `path`.
#[cfg(not(target_family = "wasm"))]
pub fn autosave_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(engine_upgrade::RECOVERY_COPY_SUFFIX);
    PathBuf::from(os)
}

/// Largest draft recovery file (a prefab's, a script's or loop points') read back, in bytes.
/// Drafts are small text; a larger file is ignored.
pub const MAX_DRAFT_RECOVERY_BYTES: u64 = 16 * 1024 * 1024;

/// Whether the draft recovery file of `file` (at [`autosave_path_for`]) is offered back: a
/// regular file of at most [`MAX_DRAFT_RECOVERY_BYTES`] that is not older than `reference` (the
/// file it recovers, or what was last saved from it). A missing `reference` does not make it
/// stale. A map's recovery copy has no age rule: it is offered whenever recovering it would be
/// accepted ([`load_map_recovery`]).
#[cfg(not(target_family = "wasm"))]
pub fn draft_recovery_is_current(file: &Path, reference: &Path) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(autosave_path_for(file)) else {
        return false;
    };
    if !meta.is_file() || meta.len() > MAX_DRAFT_RECOVERY_BYTES {
        return false;
    }
    let reference_time = std::fs::metadata(reference)
        .ok()
        .and_then(|m| m.modified().ok());
    match (reference_time, meta.modified()) {
        // Saved after this draft was written.
        (Some(reference_time), Ok(written)) => written >= reference_time,
        _ => true,
    }
}

/// `file`'s draft recovery file read back as Studio offers it: its text when
/// [`draft_recovery_is_current`] holds, the file opened is that same regular file, and it reads
/// to at most [`MAX_DRAFT_RECOVERY_BYTES`] of UTF-8. Otherwise `None`, as for a stale copy: a
/// missing, symlinked, non-regular, over-limit, unreadable or non-UTF-8 file, including one
/// swapped or grown after the check. It reads at most the limit plus one byte, and never writes
/// or removes anything. Studio's prefab, script and loop-point drafts recover through this, and
/// a script rename reads the prefab copies it re-points with it.
#[cfg(not(target_family = "wasm"))]
pub fn read_draft_recovery(file: &Path, reference: &Path) -> Option<String> {
    if !draft_recovery_is_current(file, reference) {
        return None;
    }
    read_regular_text(&autosave_path_for(file), MAX_DRAFT_RECOVERY_BYTES)
        .ok()
        .flatten()
}

/// A script draft's crash-recovery file, `<script>.autosave.json`, which Studio writes while
/// the draft is unsaved and removes when it is saved or discarded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptRecovery {
    /// Project-relative script path, so a file copied elsewhere is not applied to another.
    pub asset: String,
    /// The unsaved source.
    pub source: String,
}

/// The unsaved source script `rel` of the project at `root` recovers to, as Studio loads it
/// when it opens the script: its recovery file ([`read_draft_recovery`], not older than the
/// script on disk, or the script is gone) names `rel` and holds something other than
/// `on_disk`. Studio's Script Workspace and MCP's `script_read` both read it with this.
#[cfg(not(target_family = "wasm"))]
pub fn read_script_recovery(root: &Path, rel: &str, on_disk: Option<&str>) -> Option<String> {
    let script = crate::project_path::confined_join(root, rel).ok()?;
    let text = read_draft_recovery(&script, &script)?;
    let recovery: ScriptRecovery = serde_json::from_str(&text).ok()?;
    (recovery.asset == rel && Some(recovery.source.as_str()) != on_disk).then_some(recovery.source)
}

/// Largest map recovery copy (`<scene>.autosave.json`) read back, in bytes: the size a script
/// rename reads a map's recovery copy at (`file_ops::MAX_REFERENCE_MAP_BYTES`), which is the
/// size MCP opens a scene at. A policy limit. Studio writes a map's copy at any size; one over
/// this is refused and left in place.
pub const MAX_MAP_RECOVERY_BYTES: u64 = 32 << 20;

/// The text of map `scene`'s recovery copy (at [`autosave_path_for`]), or `None` when there is
/// none. Refused, with the reason, when it is not a regular file (a folder, a symlink, a FIFO),
/// is over [`MAX_MAP_RECOVERY_BYTES`], cannot be read, is not UTF-8, or is swapped or grown past
/// the limit after it was checked. It reads at most the limit plus one byte, and never writes or
/// removes anything. Studio's map recovery reads the copy with this ([`load_map_recovery`]),
/// and a script rename reads the map copies it re-points with it. A map's copy has no age rule:
/// it is offered whenever recovering it would be accepted.
#[cfg(not(target_family = "wasm"))]
pub fn read_map_recovery(scene: &Path) -> Result<Option<String>, String> {
    read_regular_text(&autosave_path_for(scene), MAX_MAP_RECOVERY_BYTES)
}

/// Refuses a map with a tile chunk that is not [`TILE_CHUNK_SIDE`] squared cells, naming the
/// first such layer: tile code reads and writes a chunk's cells by index, so no host opens or
/// recovers such a map (Studio and MCP alike). Nothing is padded, truncated or repaired.
pub fn check_tile_chunks(doc: &SceneDocument) -> Result<(), SceneSdkError> {
    let cells = tile_chunk_cells()?;
    match doc
        .tile_layers
        .iter()
        .find(|layer| layer.chunks.values().any(|chunk| chunk.len() != cells))
    {
        Some(layer) => Err(SceneSdkError::TileChunkLength(layer.name.clone())),
        None => Ok(()),
    }
}

/// The shared judgement on a map a host is about to open, recover or create: a 2D one with whole
/// tile chunks ([`check_tile_chunks`]), or a 3D one with no tile layers. A build without the
/// `mesh3d` feature has none of the 3D components, so it opens only 2D
/// ([`SceneDocument::require_2d`]).
///
/// # Errors
/// As those two, and `space_unsupported` for a 3D map with tile layers.
pub fn check_map_opens(doc: &SceneDocument) -> Result<(), SceneSdkError> {
    if cfg!(not(feature = "mesh3d")) || doc.space()? == Space::TwoD {
        doc.require_2d()?;
        return check_tile_chunks(doc);
    }
    space::refuse_tile_layers(doc)
}

/// The shared judgement on a prefab a host is about to open or create, as [`check_map_opens`]
/// is on a map.
///
/// # Errors
/// For a prefab whose space cannot be read, or a 3D one in a build without the `mesh3d` feature.
pub fn check_prefab_opens(prefab: &PrefabDocument) -> Result<(), SceneSdkError> {
    if cfg!(feature = "mesh3d") {
        return prefab.space().map(drop);
    }
    prefab.require_2d()
}

/// The cells in a whole tile chunk: [`TILE_CHUNK_SIDE`] squared, with checked conversion and
/// multiplication. The one length [`check_tile_chunks`] and [`TileLayerDoc::set_tile`] accept.
fn tile_chunk_cells() -> Result<usize, SceneSdkError> {
    let side = usize::try_from(TILE_CHUNK_SIDE).map_err(|e| SceneSdkError::Io(e.to_string()))?;
    side.checked_mul(side).ok_or_else(|| {
        SceneSdkError::Io("tile chunk side squared does not fit this platform".into())
    })
}

/// A map read from `path` as a host opens it: [`SceneDocument::load_from_path`], then refused
/// when its tile chunks are not [`TILE_CHUNK_SIDE`] squared ([`check_tile_chunks`]). Studio opens
/// maps with this, as MCP's session does with the same check.
#[cfg(not(target_family = "wasm"))]
pub fn load_map(path: &Path) -> Result<SceneDocument, SceneSdkError> {
    let doc = SceneDocument::load_from_path(path)?;
    check_map_opens(&doc)?;
    Ok(doc)
}

/// A staged map snapshot read from `path` for an isolated journey child: regular-file-only,
/// bounded by [`MAX_MAP_RECOVERY_BYTES`] (`read_regular_text`), parsed with
/// [`SceneDocument::from_json`] (restoring exact float values and terrain displays), and checked
/// with [`check_tile_chunks`].
#[cfg(not(target_family = "wasm"))]
pub fn load_staged_map(path: &Path) -> Result<SceneDocument, SceneSdkError> {
    let text = read_regular_text(path, MAX_MAP_RECOVERY_BYTES)
        .map_err(SceneSdkError::Io)?
        .ok_or_else(|| SceneSdkError::Io("staged scene file is missing".to_owned()))?;
    let doc = SceneDocument::from_json(&text)?;
    check_map_opens(&doc)?;
    Ok(doc)
}

/// The words a host's map save is refused with when the map's file changed after the host
/// read or last wrote it: MCP's `scene_save` (`external_change`) and Studio's saves both say it.
pub const MAP_CHANGED_ON_DISK: &str = "changed since opening or saving";

/// The map files a host has read or written, each with a digest of the map it last read or
/// wrote there, so a save never silently replaces a map another host (MCP, another Studio, an
/// editor) saved since. The digest is of the map's content, as the one serializer writes it
/// ([`SceneDocument::to_json_pretty`]), so a save of the same map in another layout (a trailing
/// line break, another host's save of an unedited map) is not a change, and replacing it loses
/// nothing; a file that does not parse is judged by its bytes. Keyed by the file's real path, so every spelling of one file is one
/// entry. A file the host never read or wrote is not checked: saving there is the user's choice
/// (Save As onto a file). Studio keeps one for every map it opens or saves; MCP keeps the map's
/// text itself and refuses in the same words ([`MAP_CHANGED_ON_DISK`]).
#[cfg(not(target_family = "wasm"))]
#[derive(Debug, Clone, Default)]
pub struct KnownMapFiles {
    digests: BTreeMap<PathBuf, String>,
}

#[cfg(not(target_family = "wasm"))]
impl KnownMapFiles {
    /// What a known path held when the host last looked: no file at all.
    const ABSENT: &'static str = "absent";

    /// Opens map `path` as [`load_map`] does, remembering the bytes it parsed.
    ///
    /// # Errors
    /// As [`load_map`]: the file cannot be read, is not UTF-8, does not parse, or its tile chunks
    /// are not [`TILE_CHUNK_SIDE`] squared.
    pub fn load(&mut self, path: &Path) -> Result<SceneDocument, SceneSdkError> {
        let bytes = std::fs::read(path).map_err(|e| SceneSdkError::Io(e.to_string()))?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| SceneSdkError::Io("stream did not contain valid UTF-8".to_owned()))?;
        let doc = SceneDocument::from_json(text)?;
        check_map_opens(&doc)?;
        self.remember(path, &bytes);
        Ok(doc)
    }

    /// Remembers `bytes` as what is in map file `path` now (just read or written there).
    pub fn remember(&mut self, path: &Path, bytes: &[u8]) {
        if let Some(key) = Self::key(path) {
            self.digests.insert(key, Self::digest(bytes));
        }
    }

    /// Remembers what is at `path` now, as a host that picked it as a map's new home without
    /// reading it (a new map, a template, an import named after its level): a map that appears
    /// there later, saved by another host, is then not overwritten. A file already there is
    /// remembered as it is.
    pub fn expect(&mut self, path: &Path) {
        match std::fs::read(path) {
            Ok(bytes) => self.remember(path, &bytes),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if let Some(key) = Self::key(path) {
                    self.digests.insert(key, Self::ABSENT.to_owned());
                }
            }
            Err(_) => {}
        }
    }

    /// Carries what is known of map file `from` to `to`, where the host just moved it (a rename
    /// or move in Files, or its undo). Whatever was known of `to` before is forgotten.
    pub fn moved(&mut self, from: &Path, to: &Path) {
        let known = Self::key(from).and_then(|key| self.digests.remove(&key));
        if let Some(key) = Self::key(to) {
            self.digests.remove(&key);
            if let Some(known) = known {
                self.digests.insert(key, known);
            }
        }
    }

    /// The real path `path` names, also when no file is there: its folder resolved, then its
    /// name.
    fn key(path: &Path) -> Option<PathBuf> {
        path.canonicalize().ok().or_else(|| {
            let name = path.file_name()?;
            let parent = match path.parent() {
                Some(p) if !p.as_os_str().is_empty() => p.canonicalize().ok()?,
                _ => std::env::current_dir().ok()?,
            };
            Some(parent.join(name))
        })
    }

    /// The digest of map file bytes: of the map as the serializer writes it when they parse as
    /// one, else of the bytes themselves.
    fn digest(bytes: &[u8]) -> String {
        let canonical = std::str::from_utf8(bytes)
            .ok()
            .and_then(|text| SceneDocument::read_versioned(text).ok())
            .and_then(|(version, mut doc)| {
                doc.schema_version = version;
                doc.to_json_pretty().ok()
            });
        match canonical {
            Some(text) => engine_core::digest::sha256_hex(text.as_bytes()),
            None => format!("bytes:{}", engine_core::digest::sha256_hex(bytes)),
        }
    }

    /// Compare bytes already read by the caller with the held map's baseline, without
    /// reading the contents again or updating the baseline. Resolve the path as it exists
    /// now. A missing or unknown file cannot establish that the held map is current.
    pub fn matches_bytes(&self, path: &Path, bytes: &[u8]) -> bool {
        path.canonicalize()
            .ok()
            .and_then(|key| self.digests.get(&key))
            .is_some_and(|known| *known == Self::digest(bytes))
    }

    /// Whether two map-file byte slices represent the same map content under the canonical
    /// serializer digest (`Self::digest`), treating formatting-only rewrites identically while
    /// falling back to raw bytes when either slice does not parse.
    pub fn same_map_bytes(a: &[u8], b: &[u8]) -> bool {
        Self::digest(a) == Self::digest(b)
    }

    /// Refuses saving over map file `path` when this host read, wrote or picked it and it holds
    /// another map now: another host saved it since (or made it, where there was none). A file
    /// this host does not know, or one that is gone, is not refused.
    ///
    /// # Errors
    /// [`SceneSdkError::Io`] saying nothing was written because the map [`MAP_CHANGED_ON_DISK`];
    /// or that the file could not be read to check it.
    pub fn check(&self, path: &Path) -> Result<(), SceneSdkError> {
        self.checked_original(path)
            .map(drop)
            .map_err(SceneSdkError::Io)
    }

    /// Reuse the bytes already read for a known map when preserving its version on save.
    fn checked_original(&self, path: &Path) -> Result<Option<Vec<u8>>, String> {
        let Some(known) = Self::key(path).and_then(|key| self.digests.get(&key)) else {
            return Ok(None);
        };
        let now = match std::fs::read(path) {
            Ok(now) => now,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(format!(
                    "nothing was written: the map could not be read to check it is unchanged: {e}"
                ));
            }
        };
        if Self::digest(&now) == *known {
            return Ok(Some(now));
        }
        Err(format!(
            "nothing was written: the map on disk {MAP_CHANGED_ON_DISK}; another program or an \
             agent saved it."
        ))
    }

    /// Saves `doc` as map `path` as [`SceneDocument::save_to_path`] does (writing it and
    /// clearing its recovery copy) once [`Self::check`] passes, and remembers what it wrote.
    /// When the check refuses, `doc` is written to the map's recovery copy instead
    /// ([`SceneDocument::write_autosave`]), so the unsaved edits survive a crash, and the refusal
    /// says so and what to do.
    ///
    /// # Errors
    /// [`Self::check`]'s refusal, with the map not written; or the write's failure.
    pub fn save(&mut self, doc: &SceneDocument, path: &Path) -> Result<(), SceneSdkError> {
        self.save_with_limit(doc, path, u64::MAX)
    }

    /// As [`Self::save`], with a host byte limit on the exact file to write. An older
    /// destination may be smaller than the in-memory document's current snapshot.
    ///
    /// # Errors
    /// [`SceneSdkError::MapSaveTooLarge`] before writing a map or recovery copy,
    /// or the same errors as [`Self::save`].
    pub fn save_with_limit(
        &mut self,
        doc: &SceneDocument,
        path: &Path,
        limit: u64,
    ) -> Result<(), SceneSdkError> {
        self.save_with_limit_reporting_recovery(doc, path, limit)
            .map_err(|(err, _)| err)
    }

    /// Like [`Self::save`], returning the SHA-256 hex digest of the recovery copy written on a
    /// [`MAP_CHANGED_ON_DISK`] conflict when (and only when) that recovery write succeeded.
    pub fn save_reporting_recovery(
        &mut self,
        doc: &SceneDocument,
        path: &Path,
    ) -> Result<(), (SceneSdkError, Option<String>)> {
        self.save_with_limit_reporting_recovery(doc, path, u64::MAX)
    }

    /// Like [`Self::save_with_limit`], returning the SHA-256 hex digest of the recovery copy
    /// written on a [`MAP_CHANGED_ON_DISK`] conflict when (and only when) that recovery write
    /// succeeded.
    pub fn save_with_limit_reporting_recovery(
        &mut self,
        doc: &SceneDocument,
        path: &Path,
        limit: u64,
    ) -> Result<(), (SceneSdkError, Option<String>)> {
        let original = match self.checked_original(path) {
            Ok(original) => original,
            Err(refused) => {
                // On conflict the only possible output is a current-schema recovery copy.
                if limit != u64::MAX {
                    let text = doc
                        .current_for_save()
                        .and_then(|current| current.to_json_pretty())
                        .map_err(|e| (e, None))?;
                    check_map_save_size(&text, limit).map_err(|e| (e, None))?;
                }
                let (kept, digest) = match doc.write_autosave_with_digest(path) {
                    Ok((_, digest)) => (
                        "Your edits are kept unsaved and in its recovery copy.".to_owned(),
                        Some(digest),
                    ),
                    Err(e) => (
                        format!(
                            "Your edits are kept unsaved, but its recovery copy could not be written: {e}."
                        ),
                        None,
                    ),
                };
                return Err((
                    SceneSdkError::Io(format!(
                        "{refused} {kept} Save Scene As to keep them in another file, or reopen the map \
                 to load the newer one."
                    )),
                    digest,
                ));
            }
        };
        self.write_checked(doc, path, original, limit)
            .map_err(|e| (e, None))?;
        clear_map_recovery(path);
        Ok(())
    }

    /// Writes `doc` as map `path` as [`SceneDocument::write_snapshot_to`] does (its recovery
    /// copy is left as it is) once [`Self::check`] passes, and remembers what it wrote.
    ///
    /// # Errors
    /// [`Self::check`]'s refusal, with nothing written; or the write's failure.
    pub fn write(&mut self, doc: &SceneDocument, path: &Path) -> Result<(), SceneSdkError> {
        let original = self.checked_original(path).map_err(|refused| {
            SceneSdkError::Io(format!(
                "{refused} Your edits are kept unsaved, and the recovery copy is left as it was. \
                 Save Scene As to keep them in another file, or reopen the map to load the newer \
                 one."
            ))
        })?;
        self.write_checked(doc, path, original, u64::MAX)
    }

    fn write_checked(
        &mut self,
        doc: &SceneDocument,
        path: &Path,
        original: Option<Vec<u8>>,
        limit: u64,
    ) -> Result<(), SceneSdkError> {
        let text = match original {
            Some(bytes) => doc.to_json_for_save(
                std::str::from_utf8(&bytes).map_err(|e| SceneSdkError::Io(e.to_string()))?,
            )?,
            None => doc.save_text_at(path)?,
        };
        check_map_save_size(&text, limit)?;
        self.check(path)?;
        write_document_text(path, &text)?;
        self.remember(path, text.as_bytes());
        Ok(())
    }
}

/// Check the UTF-8 bytes of the actual destination text before writing.
///
/// # Errors
/// [`SceneSdkError::MapSaveTooLarge`] if the host's limit is exceeded.
#[cfg(not(target_family = "wasm"))]
pub fn check_map_save_size(text: &str, limit: u64) -> Result<(), SceneSdkError> {
    let bytes = u64::try_from(text.len())
        .map_err(|_| SceneSdkError::Io("Map length exceeds the file size range.".into()))?;
    if bytes > limit {
        return Err(SceneSdkError::MapSaveTooLarge { bytes, limit });
    }
    Ok(())
}

/// Map `scene`'s recovery copy as Studio recovers it: read with [`read_map_recovery`], parsed
/// with [`SceneDocument::from_json`], then refused when its tile chunks are not
/// [`TILE_CHUNK_SIDE`] squared ([`check_tile_chunks`]), as opening such a map is, or it is not
/// in `space`, the open map's ([`SceneDocument::require_space`]). `None` when there is none. Studio and MCP recover the copy with this, and offer it only while this
/// accepts it, so a copy recovery would refuse is never offered. It never writes or removes
/// anything.
#[cfg(not(target_family = "wasm"))]
pub fn load_map_recovery(
    scene: &Path,
    space: Space,
) -> Result<Option<SceneDocument>, SceneSdkError> {
    read_map_recovery(scene)
        .map_err(SceneSdkError::Io)?
        .map(|text| {
            let doc = SceneDocument::from_json(&text)?;
            check_map_opens(&doc)?;
            doc.require_space(space)?;
            Ok(doc)
        })
        .transpose()
}

/// Clears the recovery copy of the map just saved at `scene`, as every host's save does once the
/// map is written: `<scene>.autosave.json` is removed when something exists there, a link
/// itself and never what it points to. A sibling that cannot be removed as a file (a folder)
/// is left, as is a dangling link, which is not seen as existing. `scene` is the map's path as
/// opened, not resolved: the copy sits beside that path, a link to the map included.
#[cfg(not(target_family = "wasm"))]
pub fn clear_map_recovery(scene: &Path) {
    let autosave = autosave_path_for(scene);
    if autosave.exists() {
        let _ = std::fs::remove_file(autosave);
    }
}

/// Map `scene`'s recovery copy read back, whatever its space, refused as "it no longer exists"
/// when there is none. A host recovers with [`recover_map_with_digest`].
#[cfg(not(target_family = "wasm"))]
pub fn recover_map(scene: &Path) -> Result<SceneDocument, SceneSdkError> {
    read_back(scene).map(|(doc, _)| doc)
}

/// Map `scene`'s recovery copy read back for recovering it into a map open in `space`
/// ([`load_map_recovery`]), refused as "it no longer exists" when there is none. Studio's Recover Crash Autosave and MCP's
/// `scene_recover` read the copy again with this when recovering, and install it as one
/// [`crate::RecoverMapCommand`].
///
/// Also returns the SHA-256 hex digest of the exact recovery file bytes
/// read in that single bounded read (`read_map_recovery`), so a host can distinguish the copy it
/// recovered from a newer recovery copy written later.
#[cfg(not(target_family = "wasm"))]
pub fn recover_map_with_digest(
    scene: &Path,
    space: Space,
) -> Result<(SceneDocument, String), SceneSdkError> {
    let (doc, digest) = read_back(scene)?;
    doc.require_space(space)?;
    Ok((doc, digest))
}

#[cfg(not(target_family = "wasm"))]
fn read_back(scene: &Path) -> Result<(SceneDocument, String), SceneSdkError> {
    let text = read_map_recovery(scene)
        .map_err(SceneSdkError::Io)?
        .ok_or_else(|| SceneSdkError::Io("it no longer exists".to_owned()))?;
    let digest = engine_core::digest::sha256_hex(text.as_bytes());
    let doc = SceneDocument::from_json(&text)?;
    check_map_opens(&doc)?;
    Ok((doc, digest))
}

/// The SHA-256 hex digest of map `scene`'s current recovery copy bytes, if a readable regular
/// recovery file exists there.
#[cfg(not(target_family = "wasm"))]
pub fn map_recovery_digest(scene: &Path) -> Option<String> {
    read_map_recovery(scene)
        .ok()
        .flatten()
        .map(|text| engine_core::digest::sha256_hex(text.as_bytes()))
}

/// Whether map `scene`'s recovery copy is offered: `None` when there is none, `Ok` when
/// recovering it would be accepted ([`load_map_recovery`]), or else the refusal recovering gives.
/// Studio's File menu, status note and start screen offer the copy with this, and MCP's
/// `session_info` reports it, so both say the same, in the same words.
#[cfg(not(target_family = "wasm"))]
pub fn map_recovery_offer(scene: &Path, space: Space) -> Option<Result<(), SceneSdkError>> {
    match load_map_recovery(scene, space) {
        Ok(Some(_)) => Some(Ok(())),
        Ok(None) => None,
        Err(err) => Some(Err(err)),
    }
}

/// What a recovery read says of a file that is not UTF-8: the words the read said before it was
/// bounded.
#[cfg(not(target_family = "wasm"))]
const NOT_UTF8: &str = "stream did not contain valid UTF-8";

/// The UTF-8 text of the regular file at `path`, read at most `max` bytes, or `None` when there
/// is nothing there. Refused when it is not a regular file, is larger than `max`, cannot be read,
/// is not UTF-8, or the file opened is not the one checked. It reads at most `max + 1` bytes,
/// whatever the file does after it was checked.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn read_regular_text(path: &Path, max: u64) -> Result<Option<String>, String> {
    let checked = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    if !checked.is_file() {
        return Err("it is not a regular file".to_owned());
    }
    let too_large = || format!("it is larger than {max} bytes");
    if checked.len() > max {
        return Err(too_large());
    }
    let opened = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let meta = opened.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() || !same_file(&checked, &meta) {
        return Err("it changed while it was being read".to_owned());
    }
    let bytes = read_bounded(opened, max)
        .map_err(|e| e.to_string())?
        .ok_or_else(too_large)?;
    String::from_utf8(bytes)
        .map(Some)
        .map_err(|_| NOT_UTF8.to_owned())
}

/// At most `max` bytes from `reader`, or `None` when it holds more: it reads at most `max + 1`
/// bytes, whatever the file does after it was checked.
#[cfg(not(target_family = "wasm"))]
fn read_bounded(reader: impl std::io::Read, max: u64) -> std::io::Result<Option<Vec<u8>>> {
    use std::io::Read;
    let mut bytes = Vec::new();
    reader.take(max.saturating_add(1)).read_to_end(&mut bytes)?;
    Ok(u64::try_from(bytes.len())
        .ok()
        .filter(|&len| len <= max)
        .map(|_| bytes))
}

/// Whether `a` and `b` describe the same file: on Unix its device and inode, so a file swapped
/// in after `a` was taken is not taken for it. Elsewhere it cannot tell, and says yes.
#[cfg(all(not(target_family = "wasm"), unix))]
pub fn same_file(a: &std::fs::Metadata, b: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    a.dev() == b.dev() && a.ino() == b.ino()
}
/// Whether `a` and `b` describe the same file. Off Unix it cannot tell, and says yes.
#[cfg(all(not(target_family = "wasm"), not(unix)))]
pub fn same_file(_: &std::fs::Metadata, _: &std::fs::Metadata) -> bool {
    true
}

#[cfg(all(test, not(target_family = "wasm")))]
mod disk_tests {
    use super::*;

    #[test]
    fn matching_bytes_requires_a_live_known_path_and_keeps_the_baseline() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.scene.json");
        let mut known = KnownMapFiles::default();
        SceneDocument::new_template("A", 16)
            .save_to_path(&path)
            .unwrap();
        let mut first = std::fs::read(&path).unwrap();
        assert!(!known.matches_bytes(&path, &first));
        known.remember(&path, &first);
        first.extend_from_slice(b"\n");
        assert!(known.matches_bytes(&path, &first));
        let other = dir.path().join("b.scene.json");
        std::fs::write(&other, &first).unwrap();
        assert!(!known.matches_bytes(&other, &first));
        #[cfg(unix)]
        {
            let link = dir.path().join("link.scene.json");
            std::os::unix::fs::symlink(&path, &link).unwrap();
            assert!(known.matches_bytes(&link, &first));
        }
        SceneDocument::new_template("Changed", 16)
            .save_to_path(&path)
            .unwrap();
        assert!(!known.matches_bytes(&path, &std::fs::read(&path).unwrap()));
        assert!(
            known.matches_bytes(&path, &first),
            "compares the supplied bytes"
        );
        assert!(
            known.check(&path).is_err(),
            "did not adopt the external edit"
        );
        std::fs::remove_file(&path).unwrap();
        assert!(!known.matches_bytes(&path, &first));
    }

    /// What `KnownMapFiles` refuses: only a file it read or wrote that holds another map now. A
    /// file it never knew, one that is gone, another layout of the same map, and the same file
    /// through a link are not; a file that no longer parses is.
    #[test]
    fn known_map_files_refuse_only_another_map_in_a_file_they_read() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.scene.json");
        let first = SceneDocument::new_template("A", 16);
        first.save_to_path(&path).unwrap();
        let mut known = KnownMapFiles::default();
        let other = dir.path().join("b.scene.json");
        std::fs::write(&other, "not a map").unwrap();
        assert!(known.check(&other).is_ok(), "never read: the user's choice");
        let doc = known.load(&path).unwrap();
        assert!(known.check(&path).is_ok(), "unchanged");
        let mut text = std::fs::read(&path).unwrap();
        text.extend_from_slice(b"\n\n");
        std::fs::write(&path, &text).unwrap();
        assert!(known.check(&path).is_ok(), "the same map in another layout");
        SceneDocument::new_template("B", 16)
            .save_to_path(&path)
            .unwrap();
        let refused = known.save(&doc, &path).unwrap_err().to_string();
        assert!(refused.contains(MAP_CHANGED_ON_DISK), "{refused}");
        assert_eq!(load_map(&path).unwrap().name, "B", "nothing written");
        #[cfg(unix)]
        {
            let link = dir.path().join("link.scene.json");
            std::os::unix::fs::symlink(&path, &link).unwrap();
            assert!(known.check(&link).is_err(), "one file, every spelling");
        }
        std::fs::write(&path, "{ broken").unwrap();
        assert!(known.check(&path).is_err(), "no longer a map");
        std::fs::remove_file(&path).unwrap();
        assert!(known.check(&path).is_ok(), "gone: nothing to lose");
        known.save(&doc, &path).unwrap();
        assert!(known.check(&path).is_ok(), "its own save is known");
        assert_eq!(load_map(&path).unwrap().name, "A");

        // Moved with the file: checked at the new path, forgotten at the old one.
        let moved = dir.path().join("moved.scene.json");
        std::fs::rename(&path, &moved).unwrap();
        known.moved(&path, &moved);
        assert!(known.check(&moved).is_ok());
        SceneDocument::new_template("C", 16)
            .save_to_path(&moved)
            .unwrap();
        assert!(known.check(&moved).is_err(), "checked where it went");
        SceneDocument::new_template("D", 16)
            .save_to_path(&path)
            .unwrap();
        assert!(known.check(&path).is_ok(), "nothing known where it was");

        // Picked with no file there: a map made there later is another host's.
        let picked = dir.path().join("new.scene.json");
        known.expect(&picked);
        assert!(known.check(&picked).is_ok(), "still nothing there");
        SceneDocument::new_template("E", 16)
            .save_to_path(&picked)
            .unwrap();
        assert!(known.check(&picked).is_err(), "made by another host");
    }

    #[test]
    fn incomplete_replacement_preserves_the_last_complete_file() {
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("patina-scene-test-{}-{stamp}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("meadow.scene.json");
        let autosave = autosave_path_for(&path);
        for destination in [&path, &autosave] {
            write_replacement(destination, |f| f.write_all(b"previous complete revision")).unwrap();
            let error = write_replacement(destination, |f| {
                f.write_all(b"incomplete revision")?;
                Err(io::Error::other("simulated interrupted write"))
            })
            .unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::Other);
            assert_eq!(
                fs::read(destination).unwrap(),
                b"previous complete revision"
            );
            write_replacement(destination, |f| f.write_all(b"new complete revision")).unwrap();
            assert_eq!(fs::read(destination).unwrap(), b"new complete revision");
        }
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
        fs::remove_file(autosave).unwrap();
        fs::remove_file(path).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    /// A scene file that is a link is written through, and stays a link, however the folder
    /// before it is spelled: through folders the save makes (`newdir/../scenes/…`) as through
    /// folders that exist (`scenes/../scenes/…`) or none. It used to be replaced by a regular
    /// file through folders the save makes, as the link was looked for before they existed.
    /// The folders the path names are made as before, and the folder of a new file a link leads
    /// to, as through folders that exist. A path through a file, a path too long for the system
    /// and a file name with a NUL fail as before, making nothing.
    #[cfg(unix)]
    #[test]
    fn a_scene_link_is_written_through_however_its_folder_is_spelled() {
        use std::fs;
        use std::os::unix::fs::symlink;

        let entries = |root: &Path| {
            let mut found = Vec::new();
            let mut stack = vec![root.to_path_buf()];
            while let Some(dir) = stack.pop() {
                for entry in fs::read_dir(dir).unwrap() {
                    let path = entry.unwrap().path();
                    let meta = fs::symlink_metadata(&path).unwrap();
                    let rel = path.strip_prefix(root).unwrap().display().to_string();
                    if meta.is_symlink() {
                        found.push(format!(
                            "{rel} -> {}",
                            fs::read_link(&path).unwrap().display()
                        ));
                    } else if meta.is_dir() {
                        found.push(format!("{rel}/"));
                        stack.push(path);
                    } else {
                        found.push(format!("{rel}: {}", fs::read_to_string(&path).unwrap()));
                    }
                }
            }
            found.sort();
            found
        };
        // (where the link leads, relative to its folder or absolute) -> the file written
        for (target, written) in [
            ("real.scene.json", "scenes/real.scene.json"),
            ("ABSOLUTE", "scenes/real.scene.json"),
            ("new.scene.json", "scenes/new.scene.json"),
            ("sub/new.scene.json", "scenes/sub/new.scene.json"),
            ("../other/real.scene.json", "other/real.scene.json"),
        ] {
            let mut outcomes = Vec::new();
            for via in ["", "scenes/../", "newdir/../", "newdir/a/../../"] {
                let top = tempfile::tempdir().unwrap();
                let root = top.path();
                fs::create_dir_all(root.join("scenes")).unwrap();
                fs::create_dir_all(root.join("other")).unwrap();
                fs::write(root.join("scenes/real.scene.json"), "old").unwrap();
                fs::write(root.join("other/real.scene.json"), "old").unwrap();
                let target = if target == "ABSOLUTE" {
                    root.join("scenes/real.scene.json")
                } else {
                    PathBuf::from(target)
                };
                symlink(&target, root.join("scenes/linked.scene.json")).unwrap();
                let path = root.join(via).join("scenes/linked.scene.json");
                write_replacement(&path, |f| f.write_all(b"new")).unwrap();
                let case = format!("{} via `{via}`", target.display());
                assert_eq!(
                    fs::read_link(root.join("scenes/linked.scene.json")).unwrap(),
                    target,
                    "{case}"
                );
                assert_eq!(fs::read(root.join(written)).unwrap(), b"new", "{case}");
                let made: Vec<String> = entries(root)
                    .into_iter()
                    .filter(|entry| entry.starts_with("newdir/"))
                    .collect();
                let expected: &[&str] = match via {
                    "newdir/../" => &["newdir/"],
                    "newdir/a/../../" => &["newdir/", "newdir/a/"],
                    _ => &[],
                };
                assert_eq!(made, expected, "{case}");
                outcomes.push(
                    entries(root)
                        .into_iter()
                        .filter(|entry| !entry.starts_with("newdir"))
                        .map(|entry| entry.replace(&root.display().to_string(), "<root>"))
                        .collect::<Vec<_>>(),
                );
            }
            assert!(
                outcomes.windows(2).all(|pair| pair[0] == pair[1]),
                "{target}: {outcomes:#?}"
            );
        }

        // A path through a file fails as before, making no folder; so do a path whose folders
        // could be made but which is too long as a whole (over Linux's 4096-byte limit, only by
        // its file name; on Linux only, as the limit and its error number are Linux's) and a
        // file name with a NUL.
        let top = tempfile::tempdir().unwrap();
        let root = top.path();
        fs::write(root.join("file"), "old").unwrap();
        for path in ["file/x/../y.scene.json", "file/newdir/../y.scene.json"] {
            let error = write_replacement(&root.join(path), |f| f.write_all(b"new")).unwrap_err();
            assert_eq!(error.raw_os_error(), Some(20), "{path}: {error}");
            assert_eq!(entries(root), ["file: old"], "{path}");
        }
        #[cfg(target_os = "linux")]
        {
            let mut long = root.join("newdir");
            while long.as_os_str().len() < 3900 {
                long.push("d".repeat(200));
            }
            long.push(format!("{}.scene.json", "n".repeat(240)));
            assert!(long.as_os_str().len() > 4096);
            let error = write_replacement(&long, |f| f.write_all(b"new")).unwrap_err();
            assert_eq!(error.raw_os_error(), Some(36), "{error}");
            assert_eq!(entries(root), ["file: old"]);
        }
        let error = write_replacement(&root.join("newdir/a\0b.scene.json"), |f| {
            f.write_all(b"new")
        })
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput, "{error}");
        assert_eq!(entries(root), ["file: old"]);
    }

    /// A reader of endless bytes that fails the test if read past `limit`.
    struct Endless {
        pulled: u64,
        limit: u64,
    }
    impl std::io::Read for Endless {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = buf.len().min(4096);
            self.pulled += u64::try_from(n).unwrap();
            assert!(
                self.pulled <= self.limit + 4096,
                "read {} bytes",
                self.pulled
            );
            buf[..n].fill(b' ');
            Ok(n)
        }
    }

    /// The recovery read stops at the limit plus one byte however much the file holds, and
    /// refuses what is over the limit; what is at the limit is read whole.
    #[test]
    fn the_recovery_read_reads_at_most_the_limit_plus_one_byte() {
        let mut endless = Endless {
            pulled: 0,
            limit: 1001,
        };
        assert_eq!(read_bounded(&mut endless, 1000).unwrap(), None);
        assert!(endless.pulled <= 1001 + 4096);
        let exact = std::io::Read::take(std::io::repeat(b'x'), 1000);
        let exact = read_bounded(exact, 1000).unwrap();
        assert_eq!(exact.map(|b| b.len()), Some(1000));
    }

    /// A recovery copy swapped for a symlink to an over-limit file after its check is never
    /// read back: every copy read is the regular one that was checked. Unix only: the swap
    /// makes a link, which elsewhere needs a privilege a test cannot count on.
    #[cfg(unix)]
    #[test]
    fn a_recovery_copy_swapped_after_its_check_is_never_read() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("kit.prefab.json");
        std::fs::write(&file, "{}").unwrap();
        let copy = autosave_path_for(&file);
        let big = dir.path().join("big.bin");
        std::fs::File::create(&big)
            .unwrap()
            .set_len(MAX_DRAFT_RECOVERY_BYTES + 1)
            .unwrap();
        std::fs::write(&copy, "draft").unwrap();
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let swapper = {
            let (stop, copy, big) = (stop.clone(), copy.clone(), big.clone());
            let (small, link) = (dir.path().join("small.tmp"), dir.path().join("link.tmp"));
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    std::fs::write(&small, "draft").unwrap();
                    std::fs::rename(&small, &copy).unwrap();
                    let _ = std::fs::remove_file(&link);
                    std::os::unix::fs::symlink(&big, &link).unwrap();
                    std::fs::rename(&link, &copy).unwrap();
                }
            })
        };
        let mut offered = 0u32;
        // At least 20_000 tries, and on until the checked copy is read once, so the check above
        // has run however the threads are scheduled (bounded at a minute).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let mut tries = 0u32;
        while tries < 20_000 || (offered == 0 && std::time::Instant::now() < deadline) {
            tries = tries.saturating_add(1);
            if let Some(text) = read_draft_recovery(&file, &file) {
                assert_eq!(text, "draft", "only the checked copy is read");
                offered += 1;
            }
        }
        stop.store(true, Ordering::Relaxed);
        swapper.join().unwrap();
        assert!(offered > 0, "the regular copy is still offered");
    }

    /// Copies Studio does not offer are refused and left exactly as they were, as is the file
    /// they recover: over the limit, a folder, a symlink, unreadable, a FIFO, not UTF-8 or
    /// stale. A copy at the limit, and a good one, are read back whole. The symlink, unreadable
    /// and FIFO copies are Unix only: `std` sets permission bits only there, a link elsewhere
    /// needs a privilege a test cannot count on, and a FIFO is made with Unix's `mkfifo`.
    #[test]
    fn refused_recovery_copies_are_left_byte_identical() {
        #[cfg(unix)]
        use std::os::unix::fs::{PermissionsExt, symlink};
        use std::time::{Duration, SystemTime};
        type Make<'a> = &'a dyn Fn(&Path, &Path);
        let cases: Vec<(&str, Make)> = vec![
            ("over the limit", &|copy, _| {
                std::fs::File::create(copy)
                    .unwrap()
                    .set_len(MAX_DRAFT_RECOVERY_BYTES + 1)
                    .unwrap();
            }),
            ("a folder", &|copy, _| std::fs::create_dir(copy).unwrap()),
            #[cfg(unix)]
            ("a symlink", &|copy, file| {
                let real = file.with_file_name("real.json");
                std::fs::write(&real, "draft").unwrap();
                symlink(real, copy).unwrap();
            }),
            #[cfg(unix)]
            ("unreadable", &|copy, _| {
                std::fs::write(copy, "draft").unwrap();
                std::fs::set_permissions(copy, std::fs::Permissions::from_mode(0o000)).unwrap();
            }),
            #[cfg(unix)]
            ("a FIFO", &|copy, _| {
                let made = std::process::Command::new("mkfifo").arg(copy).status();
                assert!(made.unwrap().success());
            }),
            ("not UTF-8", &|copy, _| {
                std::fs::write(copy, [0xff, 0xfe]).unwrap()
            }),
            ("stale", &|copy, file| {
                std::fs::write(copy, "draft").unwrap();
                std::fs::File::options()
                    .write(true)
                    .open(file)
                    .unwrap()
                    .set_modified(SystemTime::now() + Duration::from_secs(60))
                    .unwrap();
            }),
        ];
        let state = |p: &Path| {
            std::fs::symlink_metadata(p)
                .ok()
                .map(|m| (m.len(), m.modified().unwrap(), m.file_type()))
        };
        for (what, make) in cases {
            let dir = tempfile::tempdir().unwrap();
            let file = dir.path().join("kit.prefab.json");
            std::fs::write(&file, "{}").unwrap();
            let copy = autosave_path_for(&file);
            make(&copy, &file);
            let (was_copy, was_file) = (state(&copy), state(&file));
            assert_eq!(read_draft_recovery(&file, &file), None, "{what}");
            assert_eq!((state(&copy), state(&file)), (was_copy, was_file), "{what}");
            assert_eq!(std::fs::read(&file).unwrap(), b"{}", "{what}");
            #[cfg(unix)]
            if copy.is_file() && !copy.is_symlink() {
                std::fs::set_permissions(&copy, std::fs::Permissions::from_mode(0o644)).unwrap();
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("kit.prefab.json");
        std::fs::write(&file, "{}").unwrap();
        let copy = autosave_path_for(&file);
        std::fs::File::create(&copy)
            .unwrap()
            .set_len(MAX_DRAFT_RECOVERY_BYTES)
            .unwrap();
        let at_limit = read_draft_recovery(&file, &file).map(|t| t.len());
        assert_eq!(
            at_limit,
            Some(usize::try_from(MAX_DRAFT_RECOVERY_BYTES).unwrap())
        );
        std::fs::write(&copy, "draft").unwrap();
        assert_eq!(read_draft_recovery(&file, &file).as_deref(), Some("draft"));
        assert_eq!(std::fs::read(&copy).unwrap(), b"draft");
    }

    /// A map's recovery copy that is not a regular file Studio can read whole is refused, with
    /// why, and left exactly as it was, as is the map: over the limit, a folder, a symlink,
    /// unreadable, a FIFO (refused before it is opened, so the read never waits on it), and not
    /// UTF-8. A copy at the limit, and a good one, read back whole; no copy reads as none. The
    /// symlink, unreadable and FIFO copies are Unix only, as above.
    #[test]
    fn refused_map_recovery_copies_are_left_byte_identical() {
        #[cfg(unix)]
        use std::os::unix::fs::{PermissionsExt, symlink};
        type Make<'a> = &'a dyn Fn(&Path, &Path);
        let cases: Vec<(&str, Make, &str)> = vec![
            (
                "over the limit",
                &|copy, _| {
                    std::fs::File::create(copy)
                        .unwrap()
                        .set_len(MAX_MAP_RECOVERY_BYTES + 1)
                        .unwrap();
                },
                "it is larger than 33554432 bytes",
            ),
            (
                "a folder",
                &|copy, _| std::fs::create_dir(copy).unwrap(),
                "it is not a regular file",
            ),
            #[cfg(unix)]
            (
                "a symlink",
                &|copy, scene| {
                    let real = scene.with_file_name("real.json");
                    std::fs::write(&real, "{}").unwrap();
                    symlink(real, copy).unwrap();
                },
                "it is not a regular file",
            ),
            #[cfg(unix)]
            (
                "unreadable",
                &|copy, _| {
                    std::fs::write(copy, "{}").unwrap();
                    std::fs::set_permissions(copy, std::fs::Permissions::from_mode(0o000)).unwrap();
                },
                "Permission denied (os error 13)",
            ),
            #[cfg(unix)]
            (
                "a FIFO",
                &|copy, _| {
                    let made = std::process::Command::new("mkfifo").arg(copy).status();
                    assert!(made.unwrap().success());
                },
                "it is not a regular file",
            ),
            (
                "not UTF-8",
                &|copy, _| std::fs::write(copy, [0xff, 0xfe]).unwrap(),
                NOT_UTF8,
            ),
        ];
        let state = |p: &Path| {
            std::fs::symlink_metadata(p)
                .ok()
                .map(|m| (m.len(), m.modified().unwrap(), m.file_type()))
        };
        for (what, make, why) in cases {
            let dir = tempfile::tempdir().unwrap();
            let scene = dir.path().join("level.scene.json");
            std::fs::write(&scene, "{}").unwrap();
            let copy = autosave_path_for(&scene);
            make(&copy, &scene);
            if what == "unreadable" && std::fs::read(&copy).is_ok() {
                eprintln!("skipped `unreadable`: this user can read a file with no permissions");
                continue;
            }
            let (was_copy, was_scene) = (state(&copy), state(&scene));
            assert_eq!(read_map_recovery(&scene), Err(why.to_owned()), "{what}");
            assert_eq!(
                (state(&copy), state(&scene)),
                (was_copy, was_scene),
                "{what}"
            );
            assert_eq!(std::fs::read(&scene).unwrap(), b"{}", "{what}");
        }
        let dir = tempfile::tempdir().unwrap();
        let scene = dir.path().join("level.scene.json");
        assert_eq!(read_map_recovery(&scene), Ok(None), "no copy");
        let copy = autosave_path_for(&scene);
        std::fs::File::create(&copy)
            .unwrap()
            .set_len(MAX_MAP_RECOVERY_BYTES)
            .unwrap();
        let at_limit = read_map_recovery(&scene).unwrap().map(|t| t.len());
        assert_eq!(
            at_limit,
            Some(usize::try_from(MAX_MAP_RECOVERY_BYTES).unwrap())
        );
        std::fs::write(&copy, "{}").unwrap();
        assert_eq!(read_map_recovery(&scene), Ok(Some("{}".to_owned())));
        assert_eq!(std::fs::read(&copy).unwrap(), b"{}");
    }

    /// A map's recovery copy swapped for a symlink to an over-limit file after its check is
    /// never read back: every copy read is the regular one that was checked. Unix only, as the
    /// swap makes a link.
    #[cfg(unix)]
    #[test]
    fn a_map_recovery_copy_swapped_after_its_check_is_never_read() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let dir = tempfile::tempdir().unwrap();
        let scene = dir.path().join("level.scene.json");
        let copy = autosave_path_for(&scene);
        let big = dir.path().join("big.bin");
        std::fs::File::create(&big)
            .unwrap()
            .set_len(MAX_MAP_RECOVERY_BYTES + 1)
            .unwrap();
        std::fs::write(&copy, "{}").unwrap();
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let swapper = {
            let (stop, copy, big) = (stop.clone(), copy.clone(), big.clone());
            let (small, link) = (dir.path().join("small.tmp"), dir.path().join("link.tmp"));
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    std::fs::write(&small, "{}").unwrap();
                    std::fs::rename(&small, &copy).unwrap();
                    let _ = std::fs::remove_file(&link);
                    std::os::unix::fs::symlink(&big, &link).unwrap();
                    std::fs::rename(&link, &copy).unwrap();
                }
            })
        };
        let mut read = 0u32;
        // At least 20_000 tries, and on until the checked copy is read once, so the check above
        // has run however the threads are scheduled (bounded at a minute).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let mut tries = 0u32;
        while tries < 20_000 || (read == 0 && std::time::Instant::now() < deadline) {
            tries = tries.saturating_add(1);
            if let Ok(Some(text)) = read_map_recovery(&scene) {
                assert_eq!(text, "{}", "only the checked copy is read");
                read += 1;
            }
        }
        stop.store(true, Ordering::Relaxed);
        swapper.join().unwrap();
        assert!(read > 0, "the regular copy is still read");
    }
}
