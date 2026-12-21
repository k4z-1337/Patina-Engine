//! Pure-JSON LDtk (`*.ldtk`) -> [`SceneDocument`] (`*.scene.json`) importer (`editor-scene-authoring`):
//! - Preserves signed world/tile coordinates (`div_euclid`/`rem_euclid`), sub-tile pixel offsets,
//!   and explicit bounded grid dimensions (`origin_tile`, `size_cells`).
//! - Preserves `IntGrid` terrain codes (`0` = empty/floor, `>= 1` = raw IntGrid value) and
//!   `intGridValues` legends alongside `1`-based (`t + 1`) visual `Tiles` / `AutoLayer` indices
//!   so atlas tile `t = 0` (`src = [0, 0]`) is never pruned.
//! - Preserves stable entity identities (`iid` + deterministic `SceneEntityId`, with `iid`-matched
//!   ID & custom component retention on `reimport_ldtk_json`) and all typed custom `fieldInstances`.
//! - Zero `wgpu` / renderer dependencies so headless servers and `wasm32` targets consume it directly.

use std::collections::{BTreeMap, HashMap};

use engine_core::{Entity, World};
use glam::IVec2;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::document::{
    EntityRecord, SCENE_SCHEMA_VERSION, SceneDocument, SceneEntityId, SceneLayerKind, TileLayerDoc,
};
use crate::registry::{
    ComponentDescriptor, FieldKind, FieldRefusal, FieldSpec, LdtkPropertyRefusal, SceneSdkError,
};

/// Game-agnostic LDtk entity metadata component (`"engine.ldtk_entity"`) attached to imported entities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LdtkEntityMeta {
    /// LDtk entity definition identifier (e.g. `"PlayerSpawn"`, `"Prop"`, `"Portal"`).
    pub identifier: String,
    /// Persistent LDtk instance UUID (`iid`).
    pub iid: String,
    /// Source LDtk layer identifier (e.g. `"Entities"`).
    pub layer: String,
    /// Signed world-tile coordinate `[gx, gy]` of the entity's pivot cell.
    pub grid: [i32; 2],
    /// Normalized pivot `[px, py]` in `0.0..=1.0`.
    pub pivot: [f32; 2],
    /// Entity pixel bounds `[width, height]`.
    pub size: [i32; 2],
    /// Definition tags (`__tags`).
    pub tags: Vec<String>,
    /// Optional editor tileset rectangle (`{"tileset_uid", "x", "y", "w", "h"}` or `null`).
    pub tile: Value,
    /// Typed custom properties from LDtk `fieldInstances` (`identifier -> JSON value`).
    pub fields: BTreeMap<String, Value>,
}

impl Default for LdtkEntityMeta {
    fn default() -> Self {
        Self {
            identifier: "Entity".to_owned(),
            iid: String::new(),
            layer: "Entities".to_owned(),
            grid: [0, 0],
            pivot: [0.5, 1.0],
            size: [32, 32],
            tags: Vec::new(),
            tile: Value::Null,
            fields: BTreeMap::new(),
        }
    }
}

fn def_ident() -> Value {
    json!("Entity")
}
fn def_empty_str() -> Value {
    json!("")
}
fn def_layer_str() -> Value {
    json!("Entities")
}
fn def_ivec2_zero() -> Value {
    json!([0, 0])
}
fn def_pivot() -> Value {
    json!([0.5, 1.0])
}
fn def_size() -> Value {
    json!([32, 32])
}
fn def_empty_array() -> Value {
    json!([])
}
fn def_null() -> Value {
    Value::Null
}
fn def_empty_obj() -> Value {
    json!({})
}

static LDTK_ENTITY_FIELDS: &[FieldSpec] = &[
    FieldSpec {
        name: "identifier",
        label: "Entity kind",
        tooltip: "Authored entity definition identifier (e.g. PlayerSpawn, Prop, Portal).",
        category: "Identity",
        default_value: def_ident,
        step: None,
        hidden: false,
        kind: FieldKind::String,
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "iid",
        label: "Instance IID",
        tooltip: "Persistent unique instance identifier preserved across LDtk re-imports.",
        category: "Identity",
        default_value: def_empty_str,
        step: None,
        hidden: true,
        kind: FieldKind::String,
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "layer",
        label: "Source layer",
        tooltip: "Entity layer identifier.",
        category: "Identity",
        default_value: def_layer_str,
        step: None,
        hidden: true,
        kind: FieldKind::String,
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "grid",
        label: "Grid cell (X, Y)",
        tooltip: "Signed world-grid tile coordinates [gx, gy].",
        category: "Spatial",
        default_value: def_ivec2_zero,
        step: Some(1.0),
        hidden: false,
        kind: FieldKind::IVec2,
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "pivot",
        label: "Pivot (X, Y)",
        tooltip: "Normalized anchor within entity size (0..1).",
        category: "Spatial",
        default_value: def_pivot,
        step: Some(0.25),
        hidden: false,
        kind: FieldKind::Vec2,
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "size",
        label: "Size (W, H)",
        tooltip: "Entity pixel dimensions [width, height].",
        category: "Spatial",
        default_value: def_size,
        step: Some(1.0),
        hidden: false,
        kind: FieldKind::IVec2,
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "tags",
        label: "Tags",
        tooltip: "Entity definition tags.",
        category: "Metadata",
        default_value: def_empty_array,
        step: None,
        hidden: true,
        kind: FieldKind::Json,
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "tile",
        label: "Tileset rect",
        tooltip: "Optional editor tile rectangle.",
        category: "Metadata",
        default_value: def_null,
        step: None,
        hidden: true,
        kind: FieldKind::Json,
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "fields",
        label: "Custom properties",
        tooltip: "Authored custom properties (key/value JSON object).",
        category: "Properties",
        default_value: def_empty_obj,
        step: None,
        hidden: false,
        kind: FieldKind::Json,
        ..FieldSpec::BASE
    },
];

/// Returns the built-in `"engine.ldtk_entity"` [`ComponentDescriptor`] registered in [`crate::ComponentRegistry::with_engine_defaults`].
pub fn builtin_ldtk_entity_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "engine.ldtk_entity",
        display_name: "Scene Entity Metadata",
        category: "Metadata",
        fields: LDTK_ENTITY_FIELDS,
        default_json: || {
            serde_json::to_value(LdtkEntityMeta::default()).unwrap_or_else(|_| json!({}))
        },
        serialize_entity: |world: &World, entity: Entity| {
            let meta = world.get::<&LdtkEntityMeta>(entity).ok()?;
            serde_json::to_value(&*meta).ok()
        },
        apply_to_entity: |world: &mut World, entity: Entity, val: &Value| {
            let mut merged =
                serde_json::to_value(LdtkEntityMeta::default()).unwrap_or_else(|_| json!({}));
            if let (Some(dst), Some(src)) = (merged.as_object_mut(), val.as_object()) {
                for (k, v) in src {
                    dst.insert(k.clone(), v.clone());
                }
            }
            let parsed: LdtkEntityMeta =
                serde_json::from_value(merged).map_err(|e| e.to_string())?;
            let _ = world.insert_one(entity, parsed);
            Ok(())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

impl SceneDocument {
    /// Imports a single LDtk level (`level_identifier`, or the first level when `None`) from `.ldtk` JSON.
    pub fn from_ldtk_json(
        ldtk_json: &str,
        level_identifier: Option<&str>,
    ) -> Result<Self, SceneSdkError> {
        import_ldtk_internal(ldtk_json, level_identifier, None)
    }

    /// Re-imports an LDtk level over `self`, preserving existing [`SceneEntityId`]s (and any extra
    /// Studio-attached components such as `"patina.behavior"`) wherever `iid` matches!
    pub fn reimport_ldtk_json(
        &self,
        ldtk_json: &str,
        level_identifier: Option<&str>,
    ) -> Result<Self, SceneSdkError> {
        import_ldtk_internal(ldtk_json, level_identifier, Some(self))
    }

    /// Imports every embedded level across all worlds in an `.ldtk` JSON project.
    pub fn all_from_ldtk_json(ldtk_json: &str) -> Result<Vec<Self>, SceneSdkError> {
        let raw: RawLdtkProject = serde_json::from_str(ldtk_json)?;
        let (legend_by_uid, legend_by_ident) = build_legend_maps(&raw.defs.layers);
        let default_grid = raw.default_grid_size.unwrap_or(32).max(1);
        let levels = collect_positioned_levels(&raw)?;
        let mut docs = Vec::with_capacity(levels.len());
        for (level, world_pos) in levels {
            docs.push(convert_level_to_scene(
                &level,
                world_pos,
                default_grid,
                &legend_by_uid,
                &legend_by_ident,
                None,
            )?);
        }
        Ok(docs)
    }

    /// Imports an LDtk level from disk (`desktop`).
    #[cfg(not(target_family = "wasm"))]
    pub fn import_ldtk_from_path(
        path: &std::path::Path,
        level_identifier: Option<&str>,
    ) -> Result<Self, SceneSdkError> {
        let text = std::fs::read_to_string(path).map_err(|e| SceneSdkError::Io(e.to_string()))?;
        Self::from_ldtk_json(&text, level_identifier)
    }
}

fn import_ldtk_internal(
    ldtk_json: &str,
    level_identifier: Option<&str>,
    existing: Option<&SceneDocument>,
) -> Result<SceneDocument, SceneSdkError> {
    let raw: RawLdtkProject = serde_json::from_str(ldtk_json)?;
    let (legend_by_uid, legend_by_ident) = build_legend_maps(&raw.defs.layers);
    let default_grid = raw.default_grid_size.unwrap_or(32).max(1);
    let levels = collect_positioned_levels(&raw)?;
    if levels.is_empty() {
        return Err(SceneSdkError::Io(
            "LDtk project contains no levels".to_owned(),
        ));
    }
    let chosen = match level_identifier {
        Some(target) => levels
            .iter()
            .find(|(l, _)| l.identifier == target)
            .ok_or_else(|| {
                SceneSdkError::Io(format!("LDtk level `{target}` not found in project"))
            })?,
        None => &levels[0],
    };
    convert_level_to_scene(
        &chosen.0,
        chosen.1,
        default_grid,
        &legend_by_uid,
        &legend_by_ident,
        existing,
    )
}

type LegendMaps = (
    HashMap<i64, BTreeMap<i32, String>>,
    HashMap<String, BTreeMap<i32, String>>,
);

fn build_legend_maps(layer_defs: &[RawLayerDef]) -> LegendMaps {
    let mut by_uid = HashMap::with_capacity(layer_defs.len());
    let mut by_ident = HashMap::with_capacity(layer_defs.len());
    for def in layer_defs {
        let mut legend = BTreeMap::new();
        for v in &def.int_grid_values {
            if let Some(ref ident) = v.identifier
                && !ident.is_empty()
            {
                legend.insert(v.value, ident.clone());
            }
        }
        by_uid.insert(def.uid, legend.clone());
        by_ident.insert(def.identifier.clone(), legend);
    }
    (by_uid, by_ident)
}

fn collect_positioned_levels(
    raw: &RawLdtkProject,
) -> Result<Vec<(RawLevel, IVec2)>, SceneSdkError> {
    let root_layout = raw.world_layout.as_deref().unwrap_or("Free");
    let mut out = Vec::new();
    if raw.worlds.is_empty() {
        layout_levels(&raw.levels, root_layout, &mut out)?;
    } else {
        for w in &raw.worlds {
            let layout = w.world_layout.as_deref().unwrap_or(root_layout);
            layout_levels(&w.levels, layout, &mut out)?;
        }
    }
    Ok(out)
}

fn layout_levels(
    levels: &[RawLevel],
    layout: &str,
    out: &mut Vec<(RawLevel, IVec2)>,
) -> Result<(), SceneSdkError> {
    let mut cursor = IVec2::ZERO;
    for l in levels {
        let world_pos = match layout {
            "LinearHorizontal" => {
                let p = cursor;
                cursor.x = advance(cursor.x, l.px_wid).ok_or_else(|| {
                    out_of_range(
                        &l.identifier,
                        "pxWid in a horizontal layout",
                        cursor.x,
                        l.px_wid,
                    )
                })?;
                p
            }
            "LinearVertical" => {
                let p = cursor;
                cursor.y = advance(cursor.y, l.px_hei).ok_or_else(|| {
                    out_of_range(
                        &l.identifier,
                        "pxHei in a vertical layout",
                        cursor.y,
                        l.px_hei,
                    )
                })?;
                p
            }
            _ => IVec2::new(l.world_x, l.world_y),
        };
        out.push((l.clone(), world_pos));
    }
    Ok(())
}

/// `at + by`, or `None` when the sum does not fit an `i32` pixel coordinate.
fn advance(at: i32, by: u32) -> Option<i32> {
    i32::try_from(i64::from(at) + i64::from(by)).ok()
}

/// The refusal for a sum `a + b` (or a single value) that a Patina map cannot hold.
fn out_of_range(
    level: &str,
    field: &str,
    a: impl std::fmt::Display,
    b: impl std::fmt::Display,
) -> SceneSdkError {
    SceneSdkError::LdtkOutOfRange {
        level: level.to_owned(),
        field: field.to_owned(),
        value: format!("{a} + {b}"),
    }
}

/// `a + b` per axis, refused with [`SceneSdkError::LdtkOutOfRange`] when it overflows.
fn checked_px(level: &str, field: &str, a: IVec2, b: IVec2) -> Result<IVec2, SceneSdkError> {
    match (a.x.checked_add(b.x), a.y.checked_add(b.y)) {
        (Some(x), Some(y)) => Ok(IVec2::new(x, y)),
        _ => Err(out_of_range(level, field, a, b)),
    }
}

/// A layer's grid size as a divisor: at least 1, refused when past `i32::MAX`.
fn grid_divisor(level: &str, layer: &RawLayer) -> Result<i32, SceneSdkError> {
    i32::try_from(layer.grid_size.max(1)).map_err(|_| SceneSdkError::LdtkOutOfRange {
        level: level.to_owned(),
        field: format!("layer {} gridSize", layer.identifier),
        value: layer.grid_size.to_string(),
    })
}

fn convert_level_to_scene(
    level: &RawLevel,
    level_world_pos: IVec2,
    default_grid: u32,
    legend_by_uid: &HashMap<i64, BTreeMap<i32, String>>,
    legend_by_ident: &HashMap<String, BTreeMap<i32, String>>,
    existing: Option<&SceneDocument>,
) -> Result<SceneDocument, SceneSdkError> {
    // A level holds 2D tiles and pixel positions, so it cannot be built into a 3D map.
    if let Some(existing) = existing {
        existing.require_2d()?;
    }
    if let Some(ref ext) = level.external_rel_path
        && level.layer_instances.is_none()
    {
        return Err(SceneSdkError::Io(format!(
            "LDtk level `{}` uses unloaded external level file `{ext}`",
            level.identifier
        )));
    }

    let raw_layers = level.layer_instances.as_deref().unwrap_or(&[]);
    let tile_size = raw_layers
        .iter()
        .map(|l| l.grid_size)
        .find(|&gs| gs > 0)
        .unwrap_or(default_grid)
        .max(1);

    let mut properties = BTreeMap::new();
    if !level.iid.is_empty() {
        properties.insert(
            "ldtk_level_iid".to_owned(),
            Value::String(level.iid.clone()),
        );
    }
    if let Some(ref bg) = level.bg_color {
        properties.insert("bg_color".to_owned(), Value::String(bg.clone()));
    }
    if level.world_depth != 0 {
        properties.insert("world_depth".to_owned(), json!(level.world_depth));
    }
    for f in &level.field_instances {
        properties.insert(
            f.identifier.clone(),
            parse_ldtk_field_json(&f.type_name, &f.value),
        );
    }

    // A creation-only property (such as `space`) is chosen here and no edit can change it
    // afterwards: a level field that writes one must give a value its spec allows, and a
    // reimport keeps the value the scene was created with, refusing a source that changes it.
    for (spec, detail) in crate::metadata::creation_only() {
        // A level holds 2D tiles, so a new map's `space` can only say so.
        let kind = if existing.is_none() && spec.name == crate::metadata::SPACE.name {
            FieldKind::Enum(&["2d"])
        } else {
            spec.kind
        };
        if let Some(got) = properties.get(spec.name)
            && (FieldSpec { kind, ..*spec })
                .validate("scene.properties", got)
                .is_err()
        {
            return Err(SceneSdkError::LdtkPropertyInvalid(Box::new(
                LdtkPropertyRefusal {
                    level: level.identifier.clone(),
                    field: spec.name.into(),
                    kind,
                    got: got.clone(),
                },
            )));
        }
        let Some(previous) = existing else { continue };
        match (
            previous.properties.get(spec.name),
            properties.get(spec.name),
        ) {
            (Some(kept), None) => {
                properties.insert(spec.name.into(), kept.clone());
            }
            (kept, got) if kept != got => {
                return Err(SceneSdkError::FieldInvalid(Box::new(FieldRefusal {
                    component: "scene.properties".into(),
                    field: spec.name.into(),
                    index: None,
                    kind: spec.kind,
                    detail,
                    got: got.cloned().unwrap_or(Value::Null),
                    cause: None,
                })));
            }
            _ => {}
        }
    }

    // Preserve explicitly authored metadata when the LDtk source does not supply that
    // field. Source-owned LDtk level fields continue to update on each reimport.
    if let Some(previous) = existing {
        for name in [
            "scene_id",
            "navigation",
            "autotiles",
            crate::metadata::GAME_PROJECTION.name,
        ] {
            if let Some(value) = previous.properties.get(name) {
                properties
                    .entry(name.into())
                    .or_insert_with(|| value.clone());
            }
        }
    }

    crate::metadata::read_game_projection(
        SCENE_SCHEMA_VERSION,
        properties.get(crate::metadata::GAME_PROJECTION.name),
    )?;

    // Build lookup of existing `iid -> (SceneEntityId, EntityRecord)` when re-importing!
    let mut existing_by_iid: HashMap<String, (SceneEntityId, &EntityRecord)> = HashMap::new();
    let mut next_entity_id: u64 = existing.map_or(1, |doc| doc.next_entity_id.max(1));
    if let Some(prev) = existing {
        for (&eid, rec) in &prev.entities {
            next_entity_id = next_entity_id.max(eid.0.saturating_add(1));
            if let Some(iid) = rec
                .components
                .get("engine.ldtk_entity")
                .and_then(|c| c.get("iid"))
                .and_then(Value::as_str)
                && !iid.is_empty()
            {
                existing_by_iid.insert(iid.to_owned(), (eid, rec));
            }
        }
    }

    // LDtk stores layers top-to-bottom (`0` = topmost); `SceneDocument::tile_layers` is bottom-to-top.
    let mut tile_layers = Vec::new();
    let level_name = level.identifier.as_str();
    for raw_layer in raw_layers.iter().rev() {
        let gs = grid_divisor(level_name, raw_layer)?;
        let layer_field = format!("layer {} pxTotalOffset", raw_layer.identifier);
        let tile_field = format!("layer {} tile px", raw_layer.identifier);
        let layer_world_px = checked_px(
            level_name,
            &layer_field,
            level_world_pos,
            IVec2::new(raw_layer.px_total_offset_x, raw_layer.px_total_offset_y),
        )?;
        let origin_tile = IVec2::new(
            layer_world_px.x.div_euclid(gs),
            layer_world_px.y.div_euclid(gs),
        );
        let px_rem = [
            layer_world_px.x.rem_euclid(gs),
            layer_world_px.y.rem_euclid(gs),
        ];

        match raw_layer.kind.as_str() {
            "Tiles" | "AutoLayer" => {
                let mut tdoc = TileLayerDoc::new(&raw_layer.identifier, 0.0);
                tdoc.kind = if raw_layer.kind == "AutoLayer" {
                    SceneLayerKind::AutoLayer
                } else {
                    SceneLayerKind::Tiles
                };
                tdoc.int_grid_size =
                    (raw_layer.grid_size != tile_size).then_some(raw_layer.grid_size);
                tdoc.origin_tile = Some([origin_tile.x, origin_tile.y]);
                tdoc.size_cells = Some([raw_layer.c_wid, raw_layer.c_hei]);
                tdoc.px_offset = px_rem;
                tdoc.tileset_rel_path = raw_layer.tileset_rel_path.clone();
                tdoc.visible = raw_layer.visible;

                let src_tiles = if raw_layer.kind == "Tiles" {
                    &raw_layer.grid_tiles
                } else {
                    &raw_layer.auto_layer_tiles
                };
                for tile in src_tiles {
                    if tile.t < 0 {
                        continue;
                    }
                    let world_px = checked_px(
                        level_name,
                        &tile_field,
                        layer_world_px,
                        IVec2::new(tile.px[0], tile.px[1]),
                    )?;
                    let cell = IVec2::new(world_px.x.div_euclid(gs), world_px.y.div_euclid(gs));
                    // Store `t + 1` (`1`-based) so atlas tile `t = 0` (`src = [0, 0]`) is never pruned!
                    tdoc.set_tile(cell, tile.t.saturating_add(1))?;
                }
                tile_layers.push(tdoc);
            }
            "IntGrid" => {
                // If an IntGrid layer ALSO carries visual `autoLayerTiles` (e.g. `small.ldtk` Collision),
                // emit the companion visual AutoLayer underneath the logic IntGrid layer!
                if !raw_layer.auto_layer_tiles.is_empty() {
                    let mut auto_doc =
                        TileLayerDoc::new(format!("{}_AutoTiles", raw_layer.identifier), 0.0);
                    auto_doc.kind = SceneLayerKind::AutoLayer;
                    auto_doc.int_grid_size =
                        (raw_layer.grid_size != tile_size).then_some(raw_layer.grid_size);
                    auto_doc.origin_tile = Some([origin_tile.x, origin_tile.y]);
                    auto_doc.size_cells = Some([raw_layer.c_wid, raw_layer.c_hei]);
                    auto_doc.px_offset = px_rem;
                    auto_doc.tileset_rel_path = raw_layer.tileset_rel_path.clone();
                    auto_doc.visible = raw_layer.visible;
                    for tile in &raw_layer.auto_layer_tiles {
                        if tile.t < 0 {
                            continue;
                        }
                        let world_px = checked_px(
                            level_name,
                            &tile_field,
                            layer_world_px,
                            IVec2::new(tile.px[0], tile.px[1]),
                        )?;
                        let cell = IVec2::new(world_px.x.div_euclid(gs), world_px.y.div_euclid(gs));
                        auto_doc.set_tile(cell, tile.t.saturating_add(1))?;
                    }
                    tile_layers.push(auto_doc);
                }

                let mut idoc = TileLayerDoc::new_int_grid(&raw_layer.identifier, 0.0);
                idoc.int_grid_size =
                    (raw_layer.grid_size != tile_size).then_some(raw_layer.grid_size);
                idoc.origin_tile = Some([origin_tile.x, origin_tile.y]);
                idoc.size_cells = Some([raw_layer.c_wid, raw_layer.c_hei]);
                idoc.px_offset = px_rem;
                idoc.tileset_rel_path = raw_layer.tileset_rel_path.clone();
                idoc.visible = raw_layer.visible;
                if let Some(legend) = legend_by_uid
                    .get(&raw_layer.layer_def_uid)
                    .filter(|m| !m.is_empty())
                    .or_else(|| legend_by_ident.get(&raw_layer.identifier))
                {
                    idoc.int_grid_legend = legend.clone();
                }

                let cell_field = format!("layer {} intGridCsv cell", raw_layer.identifier);
                let w = u64::from(raw_layer.c_wid);
                for (idx, &val) in raw_layer.int_grid_csv.iter().enumerate() {
                    if val == 0 || w == 0 {
                        continue;
                    }
                    let idx = u64::try_from(idx)
                        .map_err(|_| out_of_range(level_name, &cell_field, "index", "past u64"))?;
                    let (Ok(lx), Ok(ly)) = (i32::try_from(idx % w), i32::try_from(idx / w)) else {
                        return Err(out_of_range(level_name, &cell_field, origin_tile, idx));
                    };
                    let cell =
                        checked_px(level_name, &cell_field, origin_tile, IVec2::new(lx, ly))?;
                    idoc.set_tile(cell, val)?;
                }
                tile_layers.push(idoc);
            }
            "Entities" => {}
            other => {
                return Err(SceneSdkError::Io(format!(
                    "Unsupported LDtk layer type `{other}`"
                )));
            }
        }
    }

    // Collect entities in deterministic top-to-bottom LDtk layer order.
    let mut entities = BTreeMap::new();
    for raw_layer in raw_layers {
        if raw_layer.kind != "Entities" {
            continue;
        }
        let gs = grid_divisor(level_name, raw_layer)?;
        let layer_world_px = checked_px(
            level_name,
            &format!("layer {} pxTotalOffset", raw_layer.identifier),
            level_world_pos,
            IVec2::new(raw_layer.px_total_offset_x, raw_layer.px_total_offset_y),
        )?;
        let entity_field = format!("layer {} entity", raw_layer.identifier);
        let layer_origin_tile = IVec2::new(
            layer_world_px.x.div_euclid(gs),
            layer_world_px.y.div_euclid(gs),
        );

        for ent in &raw_layer.entity_instances {
            let (assigned_id, preserved_rec) = match existing_by_iid.get(&ent.iid).copied() {
                Some((eid, prev_rec)) if !entities.contains_key(&eid) => (eid, Some(prev_rec)),
                _ => {
                    let fresh = SceneEntityId(next_entity_id);
                    next_entity_id += 1;
                    (fresh, None)
                }
            };

            let world_px = checked_px(
                level_name,
                &entity_field,
                layer_world_px,
                IVec2::new(ent.px[0], ent.px[1]),
            )?;
            // Pixel positions in an authored level, as the transform's `f32` holds them.
            #[allow(clippy::cast_precision_loss)]
            let world_xy = [world_px.x as f32, world_px.y as f32];
            let signed_grid = checked_px(
                level_name,
                &entity_field,
                layer_origin_tile,
                IVec2::new(ent.grid[0], ent.grid[1]),
            )?;
            let signed_grid = [signed_grid.x, signed_grid.y];
            let (Ok(width), Ok(height)) = (i32::try_from(ent.width), i32::try_from(ent.height))
            else {
                return Err(SceneSdkError::LdtkOutOfRange {
                    level: level_name.to_owned(),
                    field: format!("{entity_field} {} size", ent.identifier),
                    value: format!("{} x {}", ent.width, ent.height),
                });
            };

            let mut field_map = BTreeMap::new();
            for f in &ent.field_instances {
                field_map.insert(
                    f.identifier.clone(),
                    parse_ldtk_field_json(&f.type_name, &f.value),
                );
            }

            let tile_val = ent.tile.as_ref().map_or(Value::Null, |r| {
                json!({
                    "tileset_uid": r.tileset_uid,
                    "x": r.x,
                    "y": r.y,
                    "w": r.w,
                    "h": r.h,
                })
            });

            let meta = LdtkEntityMeta {
                identifier: ent.identifier.clone(),
                iid: ent.iid.clone(),
                layer: raw_layer.identifier.clone(),
                grid: signed_grid,
                pivot: ent.pivot,
                size: [width, height],
                tags: ent.tags.clone(),
                tile: tile_val,
                fields: field_map,
            };

            let mut comps = preserved_rec
                .map(|r| r.components.clone())
                .unwrap_or_default();
            comps.insert("engine.name".to_owned(), json!({ "value": ent.identifier }));
            comps.insert(
                "engine.transform".to_owned(),
                json!({
                    "xy": world_xy,
                    "z": 0.0,
                    "rotation_deg": 0.0,
                    "scale_xy": [1.0, 1.0]
                }),
            );
            comps.insert(
                "engine.ldtk_entity".to_owned(),
                serde_json::to_value(&meta)?,
            );

            entities.insert(
                assigned_id,
                EntityRecord {
                    extra: Default::default(),
                    id: assigned_id,
                    prefab: preserved_rec.and_then(|r| r.prefab.clone()),
                    components: comps,
                },
            );
        }
    }

    Ok(SceneDocument {
        extra: Default::default(),
        schema_version: SCENE_SCHEMA_VERSION,
        name: level.identifier.clone(),
        tile_size,
        next_entity_id,
        origin_px: Some([level_world_pos.x, level_world_pos.y]),
        size_px: Some([level.px_wid, level.px_hei]),
        properties,
        tile_layers,
        entities,
    })
}

fn parse_ldtk_field_json(type_name: &str, value: &Value) -> Value {
    if let Some(inner) = type_name
        .strip_prefix("Array<")
        .and_then(|t| t.strip_suffix('>'))
    {
        return match value {
            Value::Array(items) => Value::Array(
                items
                    .iter()
                    .map(|v| parse_ldtk_field_json(inner, v))
                    .collect(),
            ),
            Value::Null => Value::Null,
            other => other.clone(),
        };
    }
    if value.is_null() {
        return Value::Null;
    }
    match type_name {
        "Point" => match (
            value.get("cx").and_then(Value::as_i64),
            value.get("cy").and_then(Value::as_i64),
        ) {
            (Some(x), Some(y)) => json!([x, y]),
            _ => value.clone(),
        },
        "EntityRef" => {
            let mut m = Map::new();
            for (src_k, dst_k) in [
                ("entityIid", "entity_iid"),
                ("layerIid", "layer_iid"),
                ("levelIid", "level_iid"),
                ("worldIid", "world_iid"),
            ] {
                m.insert(
                    dst_k.to_owned(),
                    Value::String(
                        value
                            .get(src_k)
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned(),
                    ),
                );
            }
            Value::Object(m)
        }
        "Tile" => match serde_json::from_value::<RawTilesetRect>(value.clone()) {
            Ok(r) => json!({
                "tileset_uid": r.tileset_uid,
                "x": r.x,
                "y": r.y,
                "w": r.w,
                "h": r.h,
            }),
            Err(_) => value.clone(),
        },
        _ => value.clone(),
    }
}

// ---------------- Minimal Serde Wire Types for `.ldtk` JSON ----------------

#[derive(Clone, Deserialize)]
struct RawLdtkProject {
    #[serde(rename = "worldLayout")]
    world_layout: Option<String>,
    #[serde(rename = "defaultGridSize")]
    default_grid_size: Option<u32>,
    #[serde(default)]
    defs: RawDefs,
    #[serde(default)]
    levels: Vec<RawLevel>,
    #[serde(default)]
    worlds: Vec<RawWorld>,
}

#[derive(Clone, Default, Deserialize)]
struct RawDefs {
    #[serde(default)]
    layers: Vec<RawLayerDef>,
}

#[derive(Clone, Deserialize)]
struct RawLayerDef {
    uid: i64,
    #[serde(default)]
    identifier: String,
    #[serde(rename = "intGridValues", default)]
    int_grid_values: Vec<RawIntGridValueDef>,
}

#[derive(Clone, Deserialize)]
struct RawIntGridValueDef {
    value: i32,
    identifier: Option<String>,
}

#[derive(Clone, Deserialize)]
struct RawWorld {
    #[serde(rename = "worldLayout")]
    world_layout: Option<String>,
    #[serde(default)]
    levels: Vec<RawLevel>,
}

#[derive(Clone, Deserialize)]
struct RawLevel {
    identifier: String,
    #[serde(default)]
    iid: String,
    #[serde(rename = "worldX", default)]
    world_x: i32,
    #[serde(rename = "worldY", default)]
    world_y: i32,
    #[serde(rename = "worldDepth", default)]
    world_depth: i32,
    #[serde(rename = "pxWid", default)]
    px_wid: u32,
    #[serde(rename = "pxHei", default)]
    px_hei: u32,
    #[serde(rename = "__bgColor")]
    bg_color: Option<String>,
    #[serde(rename = "externalRelPath")]
    external_rel_path: Option<String>,
    #[serde(rename = "fieldInstances", default)]
    field_instances: Vec<RawField>,
    #[serde(rename = "layerInstances")]
    layer_instances: Option<Vec<RawLayer>>,
}

const fn default_true() -> bool {
    true
}

#[derive(Clone, Deserialize)]
struct RawLayer {
    #[serde(rename = "__identifier")]
    identifier: String,
    #[serde(rename = "__type")]
    kind: String,
    #[serde(rename = "__cWid", default)]
    c_wid: u32,
    #[serde(rename = "__cHei", default)]
    c_hei: u32,
    #[serde(rename = "__gridSize", default)]
    grid_size: u32,
    #[serde(rename = "__pxTotalOffsetX", default)]
    px_total_offset_x: i32,
    #[serde(rename = "__pxTotalOffsetY", default)]
    px_total_offset_y: i32,
    #[serde(rename = "__tilesetRelPath")]
    tileset_rel_path: Option<String>,
    #[serde(rename = "layerDefUid", default)]
    layer_def_uid: i64,
    #[serde(default = "default_true")]
    visible: bool,
    #[serde(rename = "intGridCsv", default)]
    int_grid_csv: Vec<i32>,
    #[serde(rename = "gridTiles", default)]
    grid_tiles: Vec<RawTile>,
    #[serde(rename = "autoLayerTiles", default)]
    auto_layer_tiles: Vec<RawTile>,
    #[serde(rename = "entityInstances", default)]
    entity_instances: Vec<RawEntity>,
}

#[derive(Clone, Deserialize)]
struct RawTile {
    px: [i32; 2],
    t: i32,
}

#[derive(Clone, Deserialize)]
struct RawEntity {
    #[serde(rename = "__identifier")]
    identifier: String,
    #[serde(default)]
    iid: String,
    #[serde(rename = "__grid", default)]
    grid: [i32; 2],
    #[serde(rename = "__pivot", default)]
    pivot: [f32; 2],
    #[serde(rename = "__tags", default)]
    tags: Vec<String>,
    #[serde(rename = "__tile")]
    tile: Option<RawTilesetRect>,
    #[serde(default)]
    width: u32,
    #[serde(default)]
    height: u32,
    #[serde(default)]
    px: [i32; 2],
    #[serde(rename = "fieldInstances", default)]
    field_instances: Vec<RawField>,
}

#[derive(Clone, Deserialize)]
struct RawTilesetRect {
    #[serde(rename = "tilesetUid")]
    tileset_uid: i64,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

#[derive(Clone, Deserialize)]
struct RawField {
    #[serde(rename = "__identifier")]
    identifier: String,
    #[serde(rename = "__type", default)]
    type_name: String,
    #[serde(rename = "__value", default)]
    value: Value,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PrefabRegistry;
    use crate::preview::{PreviewSession, validate_scene};
    use crate::registry::ComponentRegistry;

    const SAMPLE_SIGNED_LDTK: &str = r##"{
      "jsonVersion": "1.5.3",
      "worldLayout": "Free",
      "defaultGridSize": 32,
      "defs": {
        "layers": [
          { "identifier": "Entities", "uid": 10, "gridSize": 32, "type": "Entities", "intGridValues": [] },
          { "identifier": "Collision", "uid": 11, "gridSize": 32, "type": "IntGrid", "intGridValues": [
            { "value": 1, "identifier": "Solid" },
            { "value": 2, "identifier": "TallGrass" },
            { "value": 3, "identifier": "Water" }
          ]},
          { "identifier": "Ground", "uid": 12, "gridSize": 32, "type": "Tiles", "intGridValues": [] }
        ]
      },
      "levels": [
        {
          "identifier": "CanalCrossing",
          "iid": "lvl-canal-01",
          "worldX": -64,
          "worldY": -32,
          "pxWid": 128,
          "pxHei": 96,
          "__bgColor": "#666778",
          "fieldInstances": [
            { "__identifier": "zone", "__type": "String", "__value": "slice_2" },
            { "__identifier": "title", "__type": "String", "__value": "Canal Crossing" }
          ],
          "layerInstances": [
            {
              "__identifier": "Entities",
              "__type": "Entities",
              "__cWid": 4,
              "__cHei": 3,
              "__gridSize": 32,
              "layerDefUid": 10,
              "visible": true,
              "entityInstances": [
                {
                  "__identifier": "PlayerSpawn",
                  "iid": "ent-spawn-uuid",
                  "width": 32,
                  "height": 32,
                  "px": [32, 64],
                  "__grid": [1, 2],
                  "__pivot": [0.5, 1.0],
                  "fieldInstances": [
                    { "__identifier": "facing", "__type": "String", "__value": "N" }
                  ]
                },
                {
                  "__identifier": "Portal",
                  "iid": "ent-portal-uuid",
                  "width": 32,
                  "height": 32,
                  "px": [96, 0],
                  "__grid": [3, 0],
                  "__pivot": [0.5, 1.0],
                  "fieldInstances": [
                    { "__identifier": "target_scene", "__type": "String", "__value": "meadowbrook" },
                    { "__identifier": "points", "__type": "Array<Point>", "__value": [{"cx": -1, "cy": 0}, {"cx": 2, "cy": 1}] }
                  ]
                }
              ]
            },
            {
              "__identifier": "Collision",
              "__type": "IntGrid",
              "__cWid": 4,
              "__cHei": 3,
              "__gridSize": 32,
              "layerDefUid": 11,
              "visible": false,
              "intGridCsv": [
                1, 0, 2, 3,
                0, 0, 2, 3,
                0, 0, 0, 0
              ]
            },
            {
              "__identifier": "Ground",
              "__type": "Tiles",
              "__cWid": 4,
              "__cHei": 3,
              "__gridSize": 32,
              "__tilesetRelPath": "../tiles/canal.png",
              "layerDefUid": 12,
              "visible": true,
              "gridTiles": [
                { "px": [0, 0], "t": 0 },
                { "px": [64, 32], "t": 15 }
              ]
            }
          ]
        }
      ]
    }"##;

    #[test]
    fn ldtk_preserves_an_authored_game_projection_unless_the_source_supplies_it() {
        use crate::metadata::GAME_PROJECTION;
        use crate::viewport::GridProjection;
        let mut map = SceneDocument::from_ldtk_json(SAMPLE_SIGNED_LDTK, None).unwrap();
        assert_eq!(map.game_projection().unwrap(), GridProjection::Orthogonal);
        map.properties
            .insert(GAME_PROJECTION.name.into(), json!("isometric_2_to_1"));
        let kept = map.reimport_ldtk_json(SAMPLE_SIGNED_LDTK, None).unwrap();
        assert_eq!(
            kept.game_projection().unwrap(),
            GridProjection::Isometric2to1
        );
        let source = |value: &str| {
            let mut raw: Value = serde_json::from_str(SAMPLE_SIGNED_LDTK).unwrap();
            raw["levels"][0]["fieldInstances"][0] = json!({
                "__identifier": GAME_PROJECTION.name, "__type":"String", "__value":value
            });
            raw.to_string()
        };
        let changed = map.reimport_ldtk_json(&source("orthogonal"), None).unwrap();
        assert_eq!(changed.properties[GAME_PROJECTION.name], "orthogonal");
        assert!(matches!(
            SceneDocument::from_ldtk_json(&source("unknown"), None),
            Err(SceneSdkError::ValidationFailed { field, .. }) if field == GAME_PROJECTION.name
        ));
        assert!(SceneDocument::all_from_ldtk_json(&source("unknown")).is_err());
    }

    /// A level field named like a creation-only scene property (`space`) is chosen at import
    /// and no edit can change it afterwards, so import checks it against the property's spec
    /// and refuses a value it does not allow, naming the level and field. An allowed value is
    /// kept, and a reimport keeps it: a source that changes it is refused like an edit.
    #[test]
    fn ldtk_checks_a_creation_only_property_at_import_and_reimport_keeps_it() {
        use crate::{metadata::SPACE, registry::FieldDetail};
        let source = |value: Value| {
            let mut raw: Value = serde_json::from_str(SAMPLE_SIGNED_LDTK).unwrap();
            raw["levels"][0]["fieldInstances"][0] =
                json!({"__identifier": SPACE.name, "__type":"String", "__value":value});
            raw.to_string()
        };
        for bad in [json!("interior"), json!(null), json!(3), json!("3d")] {
            let refused = SceneDocument::from_ldtk_json(&source(bad.clone()), None)
                .expect_err("a level field cannot write a value `space` does not allow");
            assert!(refused.to_string().contains("space"), "{refused}");
            assert!(
                matches!(
                    &refused,
                    SceneSdkError::LdtkPropertyInvalid(r)
                        if r.level == "CanalCrossing" && r.field == SPACE.name
                            && r.kind == FieldKind::Enum(&["2d"]) && r.got == bad
                ),
                "{refused:?}"
            );
            assert!(matches!(
                SceneDocument::all_from_ldtk_json(&source(bad)),
                Err(SceneSdkError::LdtkPropertyInvalid(_))
            ));
        }

        let map = SceneDocument::from_ldtk_json(&source(json!("2d")), None).unwrap();
        assert_eq!(map.properties[SPACE.name], "2d");
        // The source no longer names it: the reimport keeps the space the scene was created in.
        let kept = map.reimport_ldtk_json(SAMPLE_SIGNED_LDTK, None).unwrap();
        assert_eq!(kept.properties[SPACE.name], "2d");
        assert_eq!(
            map.reimport_ldtk_json(&source(json!("2d")), None).unwrap(),
            map
        );
        assert!(matches!(
            SceneDocument::new_3d("Sky").reimport_ldtk_json(SAMPLE_SIGNED_LDTK, None),
            Err(SceneSdkError::Space(r)) if r.code == "scene_space_unsupported"
        ));
        // A source that changes it, or names it for a scene created without it, is refused
        // the way an edit is.
        let plain = SceneDocument::from_ldtk_json(SAMPLE_SIGNED_LDTK, None).unwrap();
        for (scene, got) in [(&map, json!("3d")), (&plain, json!("2d"))] {
            let refused = scene.reimport_ldtk_json(&source(got.clone()), None);
            assert!(
                matches!(
                    &refused,
                    Err(SceneSdkError::FieldInvalid(r))
                        if r.detail == FieldDetail::SceneSpaceImmutable
                            && r.field == SPACE.name && r.got == got
                ),
                "{refused:?}"
            );
        }
    }

    /// A hostile or corrupt LDtk file with sizes or positions past what `i32` holds is refused
    /// with `ldtk_out_of_range`, naming the level and field. It used to panic (a grid size of
    /// `u32::MAX` became a divisor of -1, and `i32::MIN / -1` overflows even in release) or wrap
    /// silently in release, moving tiles and entities across the map.
    #[test]
    fn out_of_range_sizes_and_positions_are_refused_not_panicked_or_wrapped() {
        type Edit = fn(&mut Value);
        let cases: [(&str, &str, Edit); 9] = [
            ("grid size past i32", "layer Ground gridSize", |v| {
                v["levels"][0]["layerInstances"][2]["__gridSize"] = json!(u32::MAX);
                v["levels"][0]["worldX"] = json!(i32::MIN);
            }),
            (
                "entity grid size past i32",
                "layer Entities gridSize",
                |v| {
                    v["levels"][0]["layerInstances"][0]["__gridSize"] = json!(u32::MAX);
                },
            ),
            ("layer offset", "layer Ground pxTotalOffset", |v| {
                v["levels"][0]["worldX"] = json!(i32::MAX);
                v["levels"][0]["layerInstances"][2]["__pxTotalOffsetX"] = json!(1);
            }),
            ("tile position", "layer Ground tile px", |v| {
                v["levels"][0]["worldX"] = json!(i32::MAX - 10);
            }),
            ("auto-layer tile position", "layer Collision tile px", |v| {
                v["levels"][0]["worldY"] = json!(i32::MIN);
                v["levels"][0]["layerInstances"][1]["autoLayerTiles"] =
                    json!([{ "px": [0, -1], "t": 1 }]);
            }),
            ("entity position", "layer Entities entity", |v| {
                v["levels"][0]["worldX"] = json!(10);
                v["levels"][0]["layerInstances"][0]["entityInstances"][0]["px"] =
                    json!([i32::MAX, 0]);
            }),
            ("entity grid", "layer Entities entity", |v| {
                v["levels"][0]["worldX"] = json!(64);
                v["levels"][0]["layerInstances"][0]["entityInstances"][0]["__grid"] =
                    json!([i32::MAX, 0]);
            }),
            (
                "entity size past i32",
                "layer Entities entity PlayerSpawn size",
                |v| {
                    v["levels"][0]["layerInstances"][0]["entityInstances"][0]["width"] =
                        json!(u32::MAX);
                },
            ),
            ("horizontal layout", "pxWid in a horizontal layout", |v| {
                v["worldLayout"] = json!("LinearHorizontal");
                let mut second = v["levels"][0].clone();
                second["identifier"] = json!("Second");
                let mut third = second.clone();
                third["identifier"] = json!("Third");
                v["levels"][0]["pxWid"] = json!(u32::MAX);
                v["levels"].as_array_mut().unwrap().extend([second, third]);
            }),
        ];
        for (case, field, edit) in cases {
            let mut raw: Value = serde_json::from_str(SAMPLE_SIGNED_LDTK).unwrap();
            edit(&mut raw);
            let text = raw.to_string();
            let level = raw["levels"][0]["identifier"].as_str().unwrap().to_owned();
            let result =
                std::panic::catch_unwind(|| SceneDocument::from_ldtk_json(&text, Some(&level)));
            let result = result.unwrap_or_else(|_| panic!("{case}: panicked"));
            match result {
                Err(SceneSdkError::LdtkOutOfRange {
                    level: got,
                    field: got_field,
                    ..
                }) => {
                    assert_eq!(got, level, "{case}");
                    assert_eq!(got_field, field, "{case}");
                }
                other => panic!("{case}: {:?}", other.map(|doc| doc.name)),
            }
            assert!(
                SceneDocument::all_from_ldtk_json(&text).is_err(),
                "{case}: every-level import"
            );
        }
        // The same file at the edge of range still imports.
        let mut raw: Value = serde_json::from_str(SAMPLE_SIGNED_LDTK).unwrap();
        raw["levels"][0]["worldX"] = json!(i32::MAX - 128);
        let doc = SceneDocument::from_ldtk_json(&raw.to_string(), None).unwrap();
        assert_eq!(doc.origin_px, Some([i32::MAX - 128, -32]));
    }

    #[test]
    fn imports_signed_coords_atlas_tile_zero_intgrid_trailing_zeros_entities_and_reimports_stably()
    {
        let registry = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();

        let doc = SceneDocument::from_ldtk_json(SAMPLE_SIGNED_LDTK, Some("CanalCrossing")).unwrap();
        assert_eq!(doc.name, "CanalCrossing");
        assert_eq!(doc.tile_size, 32);
        assert_eq!(doc.origin_px, Some([-64, -32]));
        assert_eq!(doc.size_px, Some([128, 96]));
        assert_eq!(doc.properties.get("zone"), Some(&json!("slice_2")));
        assert_eq!(doc.properties.get("title"), Some(&json!("Canal Crossing")));

        // Ground layer: level worldX=-64, worldY=-32 -> cell (-2, -1) has atlas tile t=0 stored as 1!
        let ground = doc.layer("Ground").unwrap();
        assert_eq!(ground.kind, SceneLayerKind::Tiles);
        assert_eq!(ground.get_tile(IVec2::new(-2, -1)), 1);
        assert_eq!(ground.get_atlas_tile(IVec2::new(-2, -1)), Some(0));
        assert_eq!(ground.get_atlas_tile(IVec2::new(0, 0)), Some(15));
        assert_eq!(ground.get_atlas_tile(IVec2::new(-1, -1)), None);

        // Collision IntGrid: preserves signed origin (-2, -1), 4x3 size (including trailing all-zero bottom row!),
        // and Solid=1, TallGrass=2, Water=3 legend & values.
        let (origin, w, h, cells) = doc.extract_layer_grid("Collision").unwrap();
        assert_eq!(origin, IVec2::new(-2, -1));
        assert_eq!((w, h), (4, 3));
        assert_eq!(cells, vec![1, 0, 2, 3, 0, 0, 2, 3, 0, 0, 0, 0]);
        let col = doc.layer("Collision").unwrap();
        assert_eq!(
            col.int_grid_legend.get(&2).map(String::as_str),
            Some("TallGrass")
        );

        // Entities: deterministic IDs 1 & 2, signed world coordinates & custom fields.
        assert_eq!(doc.entities.len(), 2);
        let spawn = &doc.entities[&SceneEntityId(1)];
        assert_eq!(
            spawn.components["engine.transform"]["xy"],
            json!([-32.0, 32.0])
        );
        assert_eq!(
            spawn.components["engine.ldtk_entity"]["grid"],
            json!([-1, 1])
        );
        assert_eq!(
            spawn.components["engine.ldtk_entity"]["fields"]["facing"],
            json!("N")
        );

        let portal = &doc.entities[&SceneEntityId(2)];
        assert_eq!(
            portal.components["engine.ldtk_entity"]["fields"]["points"],
            json!([[-1, 0], [2, 1]])
        );

        // Validation passes with 0 errors and PreviewSession forks cleanly!
        assert!(validate_scene(&doc, &registry, &prefabs, &[]).is_empty());
        let preview = PreviewSession::start(&doc, &registry, &prefabs).unwrap();
        let portal_ecs = preview.map.scene_to_ecs[&SceneEntityId(2)];
        {
            let live_meta = preview.world().get::<&LdtkEntityMeta>(portal_ecs).unwrap();
            assert_eq!(live_meta.identifier, "Portal");
            assert_eq!(live_meta.iid, "ent-portal-uuid");
        }
        preview.stop();

        // JSON round-trip preserves exact SceneDocument equality.
        let json_str = doc.to_json_pretty().unwrap();
        let reopened = SceneDocument::from_json(&json_str).unwrap();
        assert_eq!(reopened, doc);

        // Re-import after first entity is removed in LDtk preserves Portal's SceneEntityId(2)!
        let removed_first = SAMPLE_SIGNED_LDTK.replace(
            r#"{
                  "__identifier": "PlayerSpawn",
                  "iid": "ent-spawn-uuid",
                  "width": 32,
                  "height": 32,
                  "px": [32, 64],
                  "__grid": [1, 2],
                  "__pivot": [0.5, 1.0],
                  "fieldInstances": [
                    { "__identifier": "facing", "__type": "String", "__value": "N" }
                  ]
                },"#,
            "",
        );
        let reimported = reopened
            .reimport_ldtk_json(&removed_first, Some("CanalCrossing"))
            .unwrap();
        assert_eq!(reimported.entities.len(), 1);
        assert!(reimported.entities.contains_key(&SceneEntityId(2)));
        assert_eq!(
            reimported.entities[&SceneEntityId(2)].components["engine.ldtk_entity"]["iid"],
            json!("ent-portal-uuid")
        );
    }
}
