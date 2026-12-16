//! LDtk project model, JSON loader and spatial queries.
//!
//! Covers, from the LDtk JSON format: `defs.tilesets` (`relPath`, `tileGridSize`, `spacing`,
//! `padding`, `__cWid`, `customData`, `enumTags`), `defs.layers` (`intGridValues`), top-level
//! `levels` or multi-world `worlds[].levels`, `worldLayout` (linear layouts are laid out
//! end to end), `layerInstances` of type `Tiles`, `AutoLayer`, `IntGrid` and `Entities`
//! (`gridTiles` / `autoLayerTiles` with `px`, `src`, flip bits `f` and alpha `a`,
//! `intGridCsv`, `entityInstances` with typed `fieldInstances`), layer `__opacity`,
//! `visible` and `__pxTotalOffsetX/Y`, and level `fieldInstances`.
//!
//! Levels saved as separate files (`externalLevels`) keep `external_rel_path` and no layers;
//! IntGrid layers require a complete `intGridCsv`. Re-export legacy `intGrid` maps in LDtk.

use std::collections::HashMap;
use std::fmt;

use engine_assets::{Asset, TilemapAsset};
use engine_ecs::physics2d::{Aabb2d, Collider2d, CollisionKind, CollisionTiles};
use engine_render::SpriteRect;
use glam::{IVec2, UVec2, Vec2};
use serde::Deserialize;

/// Why an LDtk project could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LdtkError(pub String);

impl fmt::Display for LdtkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid LDtk JSON: {}", self.0)
    }
}

impl std::error::Error for LdtkError {}

/// Layer instance type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Integer grid (may also carry auto-layer tiles).
    IntGrid,
    /// Entity instances.
    Entities,
    /// Hand-placed tiles (`gridTiles`).
    Tiles,
    /// Rule-generated tiles (`autoLayerTiles`).
    AutoLayer,
}

impl LayerKind {
    fn parse(s: &str) -> Result<Self, LdtkError> {
        match s {
            "IntGrid" => Ok(Self::IntGrid),
            "Entities" => Ok(Self::Entities),
            "Tiles" => Ok(Self::Tiles),
            "AutoLayer" => Ok(Self::AutoLayer),
            other => Err(LdtkError(format!("unknown layer type `{other}`"))),
        }
    }
}

/// One tile placed in a layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileInstance {
    /// Top-left in layer pixels (before the layer offset).
    pub px: IVec2,
    /// Top-left of the tile in the tileset image.
    pub src: UVec2,
    /// Mirror horizontally (`f` bit 0).
    pub flip_x: bool,
    /// Mirror vertically (`f` bit 1).
    pub flip_y: bool,
    /// Tile id in the tileset.
    pub tile_id: i32,
    /// Tile opacity (`a`, LDtk 1.4+; `1` when absent).
    pub alpha: f32,
}

/// A rectangle in a tileset (entity tiles, `Tile` fields).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TilesetRect {
    /// Tileset definition uid.
    pub tileset_uid: i64,
    /// Rectangle in the tileset image.
    pub rect: SpriteRect,
}

/// A typed field value (`__value` interpreted with `__type`).
#[derive(Debug, Clone, PartialEq)]
pub enum FieldValue {
    /// `null`.
    Null,
    /// `Int`.
    Int(i64),
    /// `Float`.
    Float(f64),
    /// `Bool`.
    Bool(bool),
    /// `String`, `Multilines`, `FilePath`.
    String(String),
    /// `Color` as `#rrggbb`.
    Color(String),
    /// `LocalEnum.*` / `ExternEnum.*` value name.
    Enum(String),
    /// `Point` in grid cells.
    Point(IVec2),
    /// `EntityRef`.
    EntityRef {
        /// Referenced entity iid.
        entity_iid: String,
        /// Its layer iid.
        layer_iid: String,
        /// Its level iid.
        level_iid: String,
        /// Its world iid.
        world_iid: String,
    },
    /// `Tile`.
    Tile(TilesetRect),
    /// `Array<...>`.
    Array(Vec<FieldValue>),
    /// Anything else, kept as JSON.
    Other(serde_json::Value),
}

impl FieldValue {
    fn parse(type_name: &str, value: &serde_json::Value) -> Self {
        use serde_json::Value;
        if let Some(inner) = type_name
            .strip_prefix("Array<")
            .and_then(|t| t.strip_suffix('>'))
        {
            return match value {
                Value::Array(items) => {
                    Self::Array(items.iter().map(|v| Self::parse(inner, v)).collect())
                }
                Value::Null => Self::Null,
                other => Self::Other(other.clone()),
            };
        }
        if value.is_null() {
            return Self::Null;
        }
        let str_field = |key: &str| {
            value
                .get(key)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        let parsed = match type_name {
            "Int" => value.as_i64().map(Self::Int),
            "Float" => value.as_f64().map(Self::Float),
            "Bool" => value.as_bool().map(Self::Bool),
            "String" | "Multilines" | "FilePath" => value.as_str().map(|s| Self::String(s.into())),
            "Color" => value.as_str().map(|s| Self::Color(s.into())),
            "Point" => match (
                value.get("cx").and_then(Value::as_i64),
                value.get("cy").and_then(Value::as_i64),
            ) {
                (Some(x), Some(y)) => Some(Self::Point(IVec2::new(x as i32, y as i32))),
                _ => None,
            },
            "EntityRef" => Some(Self::EntityRef {
                entity_iid: str_field("entityIid"),
                layer_iid: str_field("layerIid"),
                level_iid: str_field("levelIid"),
                world_iid: str_field("worldIid"),
            }),
            "Tile" => serde_json::from_value::<RawTilesetRect>(value.clone())
                .ok()
                .map(|r| Self::Tile(r.into())),
            t if t.starts_with("LocalEnum.") || t.starts_with("ExternEnum.") => {
                value.as_str().map(|s| Self::Enum(s.into()))
            }
            _ => None,
        };
        parsed.unwrap_or_else(|| Self::Other(value.clone()))
    }

    /// The integer value of an `Int` field.
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            _ => None,
        }
    }

    /// The numeric value of an `Int` or `Float` field.
    pub fn as_float(&self) -> Option<f64> {
        match self {
            Self::Int(v) => Some(*v as f64),
            Self::Float(v) => Some(*v),
            _ => None,
        }
    }

    /// The text of a `String`, `Color` or enum field.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) | Self::Color(s) | Self::Enum(s) => Some(s),
            _ => None,
        }
    }

    /// The value of a `Bool` field.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// The cell of a `Point` field.
    pub fn as_point(&self) -> Option<IVec2> {
        match self {
            Self::Point(p) => Some(*p),
            _ => None,
        }
    }

    /// The items of an `Array<...>` field.
    pub fn as_array(&self) -> Option<&[FieldValue]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }
}

/// A field of an entity or level.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldInstance {
    /// Field identifier.
    pub identifier: String,
    /// LDtk type name (`Int`, `Array<Point>`, `LocalEnum.Kind`, ...).
    pub type_name: String,
    /// Typed value.
    pub value: FieldValue,
}

fn find_field<'a>(fields: &'a [FieldInstance], identifier: &str) -> Option<&'a FieldValue> {
    fields
        .iter()
        .find(|f| f.identifier == identifier)
        .map(|f| &f.value)
}

/// An entity instance.
#[derive(Debug, Clone, PartialEq)]
pub struct EntityInstance {
    /// Entity definition identifier.
    pub identifier: String,
    /// Unique instance id.
    pub iid: String,
    /// Grid cell of the pivot in its layer.
    pub grid: IVec2,
    /// Pivot (`0..1` of the size) placed at `px`.
    pub pivot: Vec2,
    /// Pivot position in layer pixels.
    pub px: IVec2,
    /// Pivot position in world pixels (level position + layer offset + `px`).
    pub world: Vec2,
    /// Size in pixels.
    pub size: UVec2,
    /// Definition tags.
    pub tags: Vec<String>,
    /// Editor tile, if any.
    pub tile: Option<TilesetRect>,
    /// Field instances.
    pub fields: Vec<FieldInstance>,
}

impl EntityInstance {
    /// Build a root collider relative to this instance's authored pivot. Spawn with a
    /// Transform at `self.world`. The game chooses the kind using its fields or tags.
    pub fn collider2d(&self, kind: CollisionKind) -> Option<Collider2d> {
        let size = self.size.as_vec2();
        let min = -self.pivot * size;
        Some(Collider2d {
            bounds: Aabb2d::new(min, min + size)?,
            kind,
        })
    }

    /// Field `identifier`.
    pub fn field(&self, identifier: &str) -> Option<&FieldValue> {
        find_field(&self.fields, identifier)
    }

    /// Top-left corner in world pixels.
    pub fn world_top_left(&self) -> Vec2 {
        self.world - self.pivot * self.size.as_vec2()
    }
}

/// One layer instance of a level.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    /// Layer identifier.
    pub identifier: String,
    /// Unique instance id.
    pub iid: String,
    /// Layer definition uid.
    pub layer_def_uid: i64,
    /// Instance type.
    pub kind: LayerKind,
    /// Cell size in pixels.
    pub grid_size: u32,
    /// Size in cells (`__cWid`, `__cHei`).
    pub size_cells: UVec2,
    /// Total pixel offset (`__pxTotalOffsetX/Y`: definition plus instance offsets).
    pub px_total_offset: IVec2,
    /// Layer opacity.
    pub opacity: f32,
    /// Visibility flag saved by the editor.
    pub visible: bool,
    /// Tileset used by the tiles (after any override).
    pub tileset_uid: Option<i64>,
    /// Tileset path relative to the project.
    pub tileset_rel_path: Option<String>,
    /// Tiles (`gridTiles` for `Tiles` layers, `autoLayerTiles` otherwise), in draw order.
    pub tiles: Vec<TileInstance>,
    /// `intGridCsv`, row-major, `0` = empty (IntGrid layers only).
    pub int_grid: Vec<i32>,
    /// Entities (Entities layers only).
    pub entities: Vec<EntityInstance>,
    /// World position of cell `(0, 0)`'s top-left corner (level position + offset).
    pub origin: Vec2,
}

impl Layer {
    /// Convert this IntGrid using game-specific terrain semantics. Zero is always empty.
    /// Returns `None` for non-IntGrid layers or invalid grid dimensions/data.
    pub fn collision_tiles(
        &self,
        mut classify: impl FnMut(i32) -> Option<CollisionKind>,
    ) -> Option<CollisionTiles> {
        let w = usize::try_from(self.size_cells.x).ok()?;
        let h = usize::try_from(self.size_cells.y).ok()?;
        if self.kind != LayerKind::IntGrid || self.int_grid.len() != w.checked_mul(h)? {
            return None;
        }
        let mut tiles = CollisionTiles::new(self.origin, self.grid_size)?;
        for (idx, &value) in self.int_grid.iter().enumerate() {
            if value != 0
                && let Some(kind) = classify(value)
            {
                let cell = IVec2::new(i32::try_from(idx % w).ok()?, i32::try_from(idx / w).ok()?);
                if !tiles.set(cell, Some(kind)) {
                    return None;
                }
            }
        }
        Some(tiles)
    }

    /// Cell containing world point `world`, floored, so points left of or above the layer give
    /// negative cells.
    pub fn world_to_tile(&self, world: Vec2) -> IVec2 {
        ((world - self.origin) / self.grid_size.max(1) as f32)
            .floor()
            .as_ivec2()
    }

    /// World position of the top-left corner of `tile`.
    pub fn tile_to_world(&self, tile: IVec2) -> Vec2 {
        self.origin + (tile * self.grid_size as i32).as_vec2()
    }

    /// Whether `tile` is inside the layer.
    pub fn contains_tile(&self, tile: IVec2) -> bool {
        tile.x >= 0
            && tile.y >= 0
            && (tile.x as u32) < self.size_cells.x
            && (tile.y as u32) < self.size_cells.y
    }

    /// IntGrid value at `tile` (`0` = empty); `None` outside the layer or when it has no grid.
    pub fn int_grid(&self, tile: IVec2) -> Option<i32> {
        if !self.contains_tile(tile) {
            return None;
        }
        let index = tile.y as usize * self.size_cells.x as usize + tile.x as usize;
        self.int_grid.get(index).copied()
    }

    /// IntGrid value under world point `world`.
    pub fn int_grid_at_world(&self, world: Vec2) -> Option<i32> {
        self.int_grid(self.world_to_tile(world))
    }
}

/// A level.
#[derive(Debug, Clone, PartialEq)]
pub struct Level {
    /// Level identifier.
    pub identifier: String,
    /// Unique instance id.
    pub iid: String,
    /// Level uid.
    pub uid: i64,
    /// Top-left in world pixels (computed for linear world layouts).
    pub world_position: IVec2,
    /// `worldDepth` (stacked levels).
    pub world_depth: i32,
    /// Size in pixels.
    pub size: UVec2,
    /// Background colour (`__bgColor`).
    pub bg_color: Option<String>,
    /// Layers in LDtk order: index `0` is the **top** layer.
    pub layers: Vec<Layer>,
    /// Level fields.
    pub fields: Vec<FieldInstance>,
    /// Separate level file when the project uses external levels (no layers are loaded).
    pub external_rel_path: Option<String>,
}

impl Level {
    /// Attaches layers from a matching standalone LDtk level, preserving the position
    /// computed by the owning project (including its linear world layout).
    /// If any layer fails to load, the entire level is left unchanged.
    pub fn load_external_layers(&mut self, json: &str) -> Result<(), LdtkError> {
        let raw: RawLevel = serde_json::from_str(json).map_err(|err| LdtkError(err.to_string()))?;
        if self.iid != raw.iid
            || self.uid != raw.uid
            || self.identifier != raw.identifier
            || self.size != UVec2::new(raw.px_wid, raw.px_hei)
        {
            return Err(LdtkError(format!(
                "external level does not match {}",
                self.identifier
            )));
        }
        let layers = raw
            .layer_instances
            .ok_or_else(|| LdtkError(format!("missing layerInstances for {}", self.identifier)))?;
        self.layers = layers
            .into_iter()
            .map(|layer| convert_layer(layer, self.world_position))
            .collect::<Result<_, _>>()?;
        self.fields = convert_fields(raw.field_instances);
        self.bg_color = raw.bg_color;
        Ok(())
    }

    /// Layer `identifier`.
    pub fn layer(&self, identifier: &str) -> Option<&Layer> {
        self.layers.iter().find(|l| l.identifier == identifier)
    }

    /// Level field `identifier`.
    pub fn field(&self, identifier: &str) -> Option<&FieldValue> {
        find_field(&self.fields, identifier)
    }

    /// Whether world point `world` lies inside the level.
    pub fn contains(&self, world: Vec2) -> bool {
        let min = self.world_position.as_vec2();
        let max = min + self.size.as_vec2();
        world.x >= min.x && world.y >= min.y && world.x < max.x && world.y < max.y
    }
}

/// A world (multi-world projects have several; others have one).
#[derive(Debug, Clone, PartialEq)]
pub struct LdtkWorld {
    /// World identifier (`"World"` for single-world projects).
    pub identifier: String,
    /// World iid.
    pub iid: String,
    /// Levels.
    pub levels: Vec<Level>,
}

/// A tileset definition.
#[derive(Debug, Clone, PartialEq)]
pub struct Tileset {
    /// Definition uid.
    pub uid: i64,
    /// Identifier.
    pub identifier: String,
    /// Image path relative to the project file (`None` for embedded atlases).
    pub rel_path: Option<String>,
    /// Tile size in pixels.
    pub tile_grid_size: u32,
    /// Pixels between tiles.
    pub spacing: u32,
    /// Pixels around the atlas.
    pub padding: u32,
    /// Image size.
    pub px_size: UVec2,
    /// Tiles per row (`__cWid`).
    pub columns: u32,
    /// Raw `customData` strings by tile id.
    pub custom_data: HashMap<i32, String>,
    /// Enum values tagged on each tile id (`enumTags`).
    pub enum_tags: HashMap<i32, Vec<String>>,
    /// Tileset tags.
    pub tags: Vec<String>,
}

impl Tileset {
    /// Atlas rectangle of tile `id`.
    pub fn tile_rect(&self, id: i32) -> SpriteRect {
        let id = id.max(0) as u32;
        let columns = self.columns.max(1);
        let step = self.tile_grid_size + self.spacing;
        SpriteRect::new(
            self.padding + (id % columns) * step,
            self.padding + (id / columns) * step,
            self.tile_grid_size,
            self.tile_grid_size,
        )
    }

    /// Custom data string of tile `id`.
    pub fn custom_data(&self, id: i32) -> Option<&str> {
        self.custom_data.get(&id).map(String::as_str)
    }

    /// Enum tags of tile `id`.
    pub fn enum_tags(&self, id: i32) -> &[String] {
        self.enum_tags.get(&id).map_or(&[], Vec::as_slice)
    }

    /// Whether tile `id` carries enum tag `value`.
    pub fn has_enum_tag(&self, id: i32, value: &str) -> bool {
        self.enum_tags(id).iter().any(|t| t == value)
    }
}

/// An IntGrid value definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntGridValueDef {
    /// The value.
    pub value: i32,
    /// Optional name.
    pub identifier: Option<String>,
    /// Editor colour.
    pub color: Option<String>,
}

/// A layer definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerDef {
    /// Definition uid.
    pub uid: i64,
    /// Identifier.
    pub identifier: String,
    /// Cell size.
    pub grid_size: u32,
    /// IntGrid value names.
    pub int_grid_values: Vec<IntGridValueDef>,
}

/// A parsed LDtk project. Also an asset, so it can live in the `AssetServer`.
#[derive(Debug, Clone, PartialEq)]
pub struct LdtkProject {
    /// `jsonVersion`.
    pub json_version: String,
    /// Directory of the project file (tileset paths are relative to it).
    pub base_dir: String,
    /// Worlds and their levels.
    pub worlds: Vec<LdtkWorld>,
    /// Tileset definitions.
    pub tilesets: Vec<Tileset>,
    /// Layer definitions.
    pub layer_defs: Vec<LayerDef>,
}

impl Asset for LdtkProject {}

impl LdtkProject {
    /// Parses `.ldtk` JSON; `base_dir` is the project file's directory.
    pub fn from_json(json: &str, base_dir: impl Into<String>) -> Result<Self, LdtkError> {
        let raw: RawProject = serde_json::from_str(json).map_err(|e| LdtkError(e.to_string()))?;
        let layout = raw.world_layout.as_deref().unwrap_or("Free");
        let mut worlds = Vec::new();
        if raw.worlds.is_empty() {
            let levels = raw.levels.ok_or_else(|| {
                LdtkError("missing levels: provide levels or worlds with levels".into())
            })?;
            worlds.push(LdtkWorld {
                identifier: "World".to_owned(),
                iid: raw.iid.clone(),
                levels: convert_levels(levels, layout)?,
            });
        } else {
            for w in raw.worlds {
                let layout = w.world_layout.as_deref().unwrap_or(layout);
                worlds.push(LdtkWorld {
                    identifier: w.identifier,
                    iid: w.iid,
                    levels: convert_levels(w.levels, layout)?,
                });
            }
        }
        let tilesets = raw
            .defs
            .tilesets
            .into_iter()
            .map(|t| {
                let step = (t.tile_grid_size + t.spacing).max(1);
                let columns = t
                    .c_wid
                    .unwrap_or_else(|| (t.px_wid.saturating_sub(2 * t.padding) + t.spacing) / step);
                let mut enum_tags: HashMap<i32, Vec<String>> = HashMap::new();
                for tag in t.enum_tags {
                    for id in tag.tile_ids {
                        enum_tags
                            .entry(id)
                            .or_default()
                            .push(tag.enum_value_id.clone());
                    }
                }
                Tileset {
                    uid: t.uid,
                    identifier: t.identifier,
                    rel_path: t.rel_path,
                    tile_grid_size: t.tile_grid_size,
                    spacing: t.spacing,
                    padding: t.padding,
                    px_size: UVec2::new(t.px_wid, t.px_hei),
                    columns,
                    custom_data: t
                        .custom_data
                        .into_iter()
                        .map(|c| (c.tile_id, c.data))
                        .collect(),
                    enum_tags,
                    tags: t.tags,
                }
            })
            .collect();
        let layer_defs = raw
            .defs
            .layers
            .into_iter()
            .map(|l| LayerDef {
                uid: l.uid,
                identifier: l.identifier,
                grid_size: l.grid_size,
                int_grid_values: l
                    .int_grid_values
                    .into_iter()
                    .map(|v| IntGridValueDef {
                        value: v.value,
                        identifier: v.identifier,
                        color: v.color,
                    })
                    .collect(),
            })
            .collect();
        Ok(Self {
            json_version: raw.json_version,
            base_dir: base_dir.into(),
            worlds,
            tilesets,
            layer_defs,
        })
    }

    /// Parses a loaded [`TilemapAsset`].
    pub fn from_asset(asset: &TilemapAsset) -> Result<Self, LdtkError> {
        Self::from_json(&asset.ldtk_json, asset.base_dir.clone())
    }

    /// Every level of every world.
    pub fn levels(&self) -> impl Iterator<Item = &Level> {
        self.worlds.iter().flat_map(|w| w.levels.iter())
    }

    /// Level `identifier` (first match across worlds).
    pub fn level(&self, identifier: &str) -> Option<&Level> {
        self.levels().find(|l| l.identifier == identifier)
    }

    /// First level containing world point `world`.
    pub fn level_at(&self, world: Vec2) -> Option<&Level> {
        self.levels().find(|l| l.contains(world))
    }

    /// Tileset `uid`.
    pub fn tileset(&self, uid: i64) -> Option<&Tileset> {
        self.tilesets.iter().find(|t| t.uid == uid)
    }

    /// Tileset `identifier`.
    pub fn tileset_named(&self, identifier: &str) -> Option<&Tileset> {
        self.tilesets.iter().find(|t| t.identifier == identifier)
    }

    /// Layer definition `identifier`.
    pub fn layer_def(&self, identifier: &str) -> Option<&LayerDef> {
        self.layer_defs.iter().find(|l| l.identifier == identifier)
    }

    /// IntGrid value of layer `layer` under world point `world`, searching the levels that
    /// contain the point (`None` when no level layer covers it).
    pub fn int_grid_at(&self, layer: &str, world: Vec2) -> Option<i32> {
        self.levels()
            .filter(|l| l.contains(world))
            .filter_map(|l| l.layer(layer))
            .find_map(|l| l.int_grid_at_world(world))
    }

    /// Every entity of every level, with its level.
    pub fn entities(&self) -> impl Iterator<Item = (&Level, &EntityInstance)> {
        self.levels().flat_map(|level| {
            level
                .layers
                .iter()
                .flat_map(|l| l.entities.iter())
                .map(move |e| (level, e))
        })
    }

    /// Entities whose identifier is `identifier`.
    pub fn entities_named<'a>(
        &'a self,
        identifier: &'a str,
    ) -> impl Iterator<Item = (&'a Level, &'a EntityInstance)> + 'a {
        self.entities()
            .filter(move |(_, e)| e.identifier == identifier)
    }
}

fn convert_levels(raw: Vec<RawLevel>, layout: &str) -> Result<Vec<Level>, LdtkError> {
    let mut cursor = IVec2::ZERO;
    let mut out = Vec::with_capacity(raw.len());
    for l in raw {
        let size = UVec2::new(l.px_wid, l.px_hei);
        let world_position = match layout {
            "LinearHorizontal" => {
                let p = cursor;
                cursor.x += size.x as i32;
                p
            }
            "LinearVertical" => {
                let p = cursor;
                cursor.y += size.y as i32;
                p
            }
            _ => IVec2::new(l.world_x, l.world_y),
        };
        let external = l
            .external_rel_path
            .as_deref()
            .is_some_and(|path| !path.trim().is_empty());
        if l.layer_instances.is_none() && !external {
            return Err(LdtkError(format!(
                "missing layerInstances for {}: provide layers or an externalRelPath",
                l.identifier
            )));
        }
        let mut layers = Vec::new();
        for layer in l.layer_instances.unwrap_or_default() {
            layers.push(convert_layer(layer, world_position)?);
        }
        out.push(Level {
            identifier: l.identifier,
            iid: l.iid,
            uid: l.uid,
            world_position,
            world_depth: l.world_depth,
            size,
            bg_color: l.bg_color,
            layers,
            fields: convert_fields(l.field_instances),
            external_rel_path: l.external_rel_path,
        });
    }
    Ok(out)
}

fn convert_layer(l: RawLayer, level_position: IVec2) -> Result<Layer, LdtkError> {
    let kind = LayerKind::parse(&l.kind)?;
    if kind == LayerKind::IntGrid {
        // Two u32 dimensions multiply exactly in u64, even on 32-bit targets.
        let expected = u64::from(l.c_wid) * u64::from(l.c_hei);
        if u64::try_from(l.int_grid_csv.len()) != Ok(expected) {
            return Err(LdtkError(format!(
                "{}.intGridCsv: expected {expected} cells ({} x {}), got {}. Re-export the level in LDtk.",
                l.identifier,
                l.c_wid,
                l.c_hei,
                l.int_grid_csv.len()
            )));
        }
    }
    let offset = IVec2::new(l.px_total_offset_x, l.px_total_offset_y);
    let origin = (level_position + offset).as_vec2();
    let raw_tiles = if kind == LayerKind::Tiles {
        l.grid_tiles
    } else {
        l.auto_layer_tiles
    };
    let tiles = raw_tiles
        .into_iter()
        .map(|t| TileInstance {
            px: IVec2::new(t.px[0], t.px[1]),
            src: UVec2::new(t.src[0].max(0) as u32, t.src[1].max(0) as u32),
            flip_x: t.f & 1 != 0,
            flip_y: t.f & 2 != 0,
            tile_id: t.t,
            alpha: t.a,
        })
        .collect();
    let entities = l
        .entity_instances
        .into_iter()
        .map(|e| {
            let px = IVec2::new(e.px[0], e.px[1]);
            EntityInstance {
                identifier: e.identifier,
                iid: e.iid,
                grid: IVec2::new(e.grid[0], e.grid[1]),
                pivot: Vec2::new(e.pivot[0], e.pivot[1]),
                px,
                world: origin + px.as_vec2(),
                size: UVec2::new(e.width, e.height),
                tags: e.tags,
                tile: e.tile.map(Into::into),
                fields: convert_fields(e.field_instances),
            }
        })
        .collect();
    Ok(Layer {
        identifier: l.identifier,
        iid: l.iid,
        layer_def_uid: l.layer_def_uid,
        kind,
        grid_size: l.grid_size,
        size_cells: UVec2::new(l.c_wid, l.c_hei),
        px_total_offset: offset,
        opacity: l.opacity,
        visible: l.visible,
        tileset_uid: l.tileset_def_uid.or(l.override_tileset_uid),
        tileset_rel_path: l.tileset_rel_path,
        tiles,
        int_grid: l.int_grid_csv,
        entities,
        origin,
    })
}

fn convert_fields(raw: Vec<RawField>) -> Vec<FieldInstance> {
    raw.into_iter()
        .map(|f| FieldInstance {
            value: FieldValue::parse(&f.type_name, &f.value),
            identifier: f.identifier,
            type_name: f.type_name,
        })
        .collect()
}

fn one() -> f32 {
    1.0
}

fn yes() -> bool {
    true
}

#[derive(Deserialize)]
struct RawTilesetRect {
    #[serde(rename = "tilesetUid")]
    tileset_uid: i64,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

impl From<RawTilesetRect> for TilesetRect {
    fn from(r: RawTilesetRect) -> Self {
        Self {
            tileset_uid: r.tileset_uid,
            rect: SpriteRect::new(r.x, r.y, r.w, r.h),
        }
    }
}

#[derive(Deserialize)]
struct RawField {
    #[serde(rename = "__identifier")]
    identifier: String,
    #[serde(rename = "__type", default)]
    type_name: String,
    #[serde(rename = "__value", default)]
    value: serde_json::Value,
}

#[derive(Deserialize)]
struct RawTile {
    px: [i32; 2],
    src: [i32; 2],
    #[serde(default)]
    f: u8,
    #[serde(default)]
    t: i32,
    #[serde(default = "one")]
    a: f32,
}

#[derive(Deserialize)]
struct RawEntity {
    #[serde(rename = "__identifier")]
    identifier: String,
    #[serde(rename = "__grid", default)]
    grid: [i32; 2],
    #[serde(rename = "__pivot", default)]
    pivot: [f32; 2],
    #[serde(rename = "__tags", default)]
    tags: Vec<String>,
    #[serde(rename = "__tile", default)]
    tile: Option<RawTilesetRect>,
    #[serde(default)]
    iid: String,
    #[serde(default)]
    width: u32,
    #[serde(default)]
    height: u32,
    px: [i32; 2],
    #[serde(rename = "fieldInstances", default)]
    field_instances: Vec<RawField>,
}

#[derive(Deserialize)]
struct RawLayer {
    #[serde(rename = "__identifier")]
    identifier: String,
    #[serde(rename = "__type")]
    kind: String,
    #[serde(rename = "__cWid")]
    c_wid: u32,
    #[serde(rename = "__cHei")]
    c_hei: u32,
    #[serde(rename = "__gridSize")]
    grid_size: u32,
    #[serde(rename = "__opacity", default = "one")]
    opacity: f32,
    #[serde(rename = "__pxTotalOffsetX", default)]
    px_total_offset_x: i32,
    #[serde(rename = "__pxTotalOffsetY", default)]
    px_total_offset_y: i32,
    #[serde(rename = "__tilesetDefUid", default)]
    tileset_def_uid: Option<i64>,
    #[serde(rename = "__tilesetRelPath", default)]
    tileset_rel_path: Option<String>,
    #[serde(default)]
    iid: String,
    #[serde(rename = "layerDefUid", default)]
    layer_def_uid: i64,
    #[serde(default = "yes")]
    visible: bool,
    #[serde(rename = "intGridCsv", default)]
    int_grid_csv: Vec<i32>,
    #[serde(rename = "autoLayerTiles", default)]
    auto_layer_tiles: Vec<RawTile>,
    #[serde(rename = "gridTiles", default)]
    grid_tiles: Vec<RawTile>,
    #[serde(rename = "entityInstances", default)]
    entity_instances: Vec<RawEntity>,
    #[serde(rename = "overrideTilesetUid", default)]
    override_tileset_uid: Option<i64>,
}

#[derive(Deserialize)]
struct RawLevel {
    identifier: String,
    #[serde(default)]
    iid: String,
    #[serde(default)]
    uid: i64,
    #[serde(rename = "worldX", default)]
    world_x: i32,
    #[serde(rename = "worldY", default)]
    world_y: i32,
    #[serde(rename = "worldDepth", default)]
    world_depth: i32,
    #[serde(rename = "pxWid")]
    px_wid: u32,
    #[serde(rename = "pxHei")]
    px_hei: u32,
    #[serde(rename = "__bgColor", default)]
    bg_color: Option<String>,
    #[serde(rename = "layerInstances", default)]
    layer_instances: Option<Vec<RawLayer>>,
    #[serde(rename = "externalRelPath", default)]
    external_rel_path: Option<String>,
    #[serde(rename = "fieldInstances", default)]
    field_instances: Vec<RawField>,
}

#[derive(Deserialize)]
struct RawWorld {
    #[serde(default)]
    identifier: String,
    #[serde(default)]
    iid: String,
    #[serde(rename = "worldLayout", default)]
    world_layout: Option<String>,
    levels: Vec<RawLevel>,
}

#[derive(Deserialize)]
struct RawCustomData {
    data: String,
    #[serde(rename = "tileId")]
    tile_id: i32,
}

#[derive(Deserialize)]
struct RawEnumTag {
    #[serde(rename = "enumValueId")]
    enum_value_id: String,
    #[serde(rename = "tileIds", default)]
    tile_ids: Vec<i32>,
}

#[derive(Deserialize)]
struct RawTileset {
    uid: i64,
    identifier: String,
    #[serde(rename = "relPath", default)]
    rel_path: Option<String>,
    #[serde(rename = "tileGridSize")]
    tile_grid_size: u32,
    #[serde(default)]
    spacing: u32,
    #[serde(default)]
    padding: u32,
    #[serde(rename = "pxWid", default)]
    px_wid: u32,
    #[serde(rename = "pxHei", default)]
    px_hei: u32,
    #[serde(rename = "__cWid", default)]
    c_wid: Option<u32>,
    #[serde(rename = "customData", default)]
    custom_data: Vec<RawCustomData>,
    #[serde(rename = "enumTags", default)]
    enum_tags: Vec<RawEnumTag>,
    #[serde(default)]
    tags: Vec<String>,
}

#[derive(Deserialize)]
struct RawIntGridValue {
    value: i32,
    #[serde(default)]
    identifier: Option<String>,
    #[serde(default)]
    color: Option<String>,
}

#[derive(Deserialize)]
struct RawLayerDef {
    uid: i64,
    identifier: String,
    #[serde(rename = "gridSize", default)]
    grid_size: u32,
    #[serde(rename = "intGridValues", default)]
    int_grid_values: Vec<RawIntGridValue>,
}

#[derive(Deserialize, Default)]
struct RawDefs {
    #[serde(default)]
    tilesets: Vec<RawTileset>,
    #[serde(default)]
    layers: Vec<RawLayerDef>,
}

#[derive(Deserialize)]
struct RawProject {
    #[serde(rename = "jsonVersion", default)]
    json_version: String,
    #[serde(default)]
    iid: String,
    #[serde(rename = "worldLayout", default)]
    world_layout: Option<String>,
    #[serde(default)]
    defs: RawDefs,
    #[serde(default, deserialize_with = "present_levels")]
    levels: Option<Vec<RawLevel>>,
    #[serde(default)]
    worlds: Vec<RawWorld>,
}

// Multi-world files can omit top-level levels. An explicit null is still invalid.
fn present_levels<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> Result<Option<Vec<RawLevel>>, D::Error> {
    Vec::deserialize(de).map(Some)
}
