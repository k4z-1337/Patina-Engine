//! Autotile bindings connect an authoritative IntGrid of terrain IDs to a visual atlas
//! layer. The display is always derived, including after loading a manually edited scene.
use crate::{
    FieldKind, FieldSpec, SceneDocument, SceneLayerKind, SceneSdkError, TileLayerDoc,
    registry::JsonField,
};
pub use engine_terrain::{AutotileLayer, Changes, TerrainDef, TerrainSet, affected_cells};
use glam::IVec2;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

mod live;
pub use live::LiveTerrain;

pub const PROPERTY: FieldSpec = FieldSpec {
    name: "autotiles",
    label: "Autotile layers",
    category: "Terrain",
    tooltip: "Paint terrain IDs on an IntGrid. Its dedicated display layer receives weighted Blob47 or Wang atlas tiles. Collision and navigation use terrain ground metadata.",
    default_value: || json!({}),
    step: None,
    hidden: false,
    kind: FieldKind::ValidatedJson(&JsonField {
        id: "scene.properties.autotiles",
        schema: || serde_json::from_str(include_str!("schema.json")).expect("autotile schema"),
        validate: |v| bindings(v).map(|_| ()),
    }),
    ..FieldSpec::BASE
};
pub(crate) fn error(reason: impl Into<String>) -> SceneSdkError {
    SceneSdkError::ValidationFailed {
        component: "scene.properties".into(),
        field: PROPERTY.name.into(),
        reason: reason.into(),
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BindingDef {
    display: String,
    seed: String,
    set: TerrainDef,
}
struct Binding {
    display: String,
    seed: u64,
    set: TerrainSet,
}
type Bindings = BTreeMap<String, Binding>;

fn bindings(raw: &Value) -> Result<Bindings, String> {
    let defs: BTreeMap<String, BindingDef> =
        serde_json::from_value(raw.clone()).map_err(|e| e.to_string())?;
    if defs.len() > 32 {
        return Err("autotiles accepts up to 32 layer bindings".into());
    }
    let mut used = BTreeSet::new();
    let mut out = BTreeMap::new();
    for (name, def) in defs {
        if [&name, &def.display]
            .into_iter()
            .any(|s| s.trim().is_empty() || !used.insert(s.clone()))
        {
            return Err("each terrain source and display must have a unique layer name".into());
        }
        let seed: u64 = def
            .seed
            .parse()
            .map_err(|_| "terrain seed must be an unsigned decimal string")?;
        if seed.to_string() != def.seed {
            return Err("terrain seed must use canonical decimal digits".into());
        }
        out.insert(
            name,
            Binding {
                display: def.display,
                seed,
                set: def.set.compile()?,
            },
        );
    }
    Ok(out)
}

impl Binding {
    fn check<'a>(&self, doc: &'a SceneDocument, name: &str) -> Result<&'a TileLayerDoc, String> {
        let src = doc
            .layer(name)
            .ok_or_else(|| format!("missing terrain source {name}"))?;
        let view = doc
            .layer(&self.display)
            .ok_or_else(|| format!("missing terrain display {}", self.display))?;
        if src.kind != SceneLayerKind::IntGrid || view.kind == SceneLayerKind::IntGrid {
            return Err("terrain needs an IntGrid source and a visual display layer".into());
        }
        if doc.tile_size == 0
            || [src, view].iter().any(|l| {
                l.int_grid_size.unwrap_or(doc.tile_size) != doc.tile_size || l.px_offset != [0, 0]
            })
        {
            return Err(
                "terrain source and display must use the scene grid and pixel origin".into(),
            );
        }
        Ok(src)
    }
    fn bake(&self, doc: &SceneDocument, name: &str) -> Result<(AutotileLayer, Changes), String> {
        let src = self.check(doc, name)?;
        let mut edits = Vec::new();
        // Bound asset expansion before allocating either the source map or derived atlas.
        const LIMIT: usize = 131_072;
        for (key, chunk) in &src.chunks {
            let (x, y) = key.split_once(',').ok_or("invalid terrain chunk key")?;
            let parse = |s: &str| -> Result<i32, String> {
                let c: i32 = s.parse().map_err(|_| "invalid terrain chunk coordinate")?;
                if c.to_string() != s {
                    return Err("invalid terrain chunk coordinate".into());
                }
                c.checked_mul(crate::TILE_CHUNK_SIDE)
                    .ok_or_else(|| "terrain chunk coordinate overflows".into())
            };
            let (x, y) = (parse(x)?, parse(y)?);
            if chunk.len() != 256 {
                return Err("invalid terrain chunk length".into());
            }
            for (i, &raw) in chunk.iter().enumerate().filter(|(_, v)| **v != 0) {
                let id = u16::try_from(raw).map_err(|_| "terrain IDs must fit u16")?;
                if edits.len() == LIMIT {
                    return Err("terrain source exceeds 131072 painted cells".into());
                }
                let i = i32::try_from(i).expect("16x16 chunk");
                edits.push(([x + i % 16, y + i / 16], id));
            }
        }
        let mut layer = AutotileLayer::new(self.set.clone(), self.seed);
        let changes = layer.paint(edits)?;
        Ok((layer, changes))
    }
}
pub(crate) type Chunks = BTreeMap<String, Vec<i32>>;
pub(crate) type Displays = BTreeMap<String, Chunks>;
type PreviousPaint = BTreeMap<(i32, i32), i32>;
pub(crate) fn bake_displays(
    doc: &SceneDocument,
    value: Option<&Value>,
) -> Result<BTreeMap<String, Chunks>, String> {
    let mut result = BTreeMap::new();
    if let Some(value) = value {
        for (name, binding) in bindings(value)? {
            let (_, changes) = binding.bake(doc, &name)?;
            let mut display = TileLayerDoc::new(&binding.display, 0.);
            for (p, tile) in changes.tiles {
                display
                    .set_tile(p.into(), tile)
                    .map_err(|e| e.to_string())?;
            }
            result.insert(binding.display, display.chunks);
        }
    }
    Ok(result)
}
pub(crate) fn install(
    doc: &mut SceneDocument,
    displays: BTreeMap<String, Chunks>,
) -> BTreeMap<String, Chunks> {
    displays
        .into_iter()
        .map(|(name, chunks)| {
            let l = doc.layer_mut(&name).expect("validated display");
            (name, std::mem::replace(&mut l.chunks, chunks))
        })
        .collect()
}
pub fn rebuild_displays(doc: &mut SceneDocument) -> Result<(), SceneSdkError> {
    let displays = bake_displays(doc, doc.properties.get(PROPERTY.name)).map_err(error)?;
    install(doc, displays);
    Ok(())
}

/// True when a layer stores authoritative terrain IDs.
pub fn is_source(doc: &SceneDocument, name: &str) -> bool {
    doc.properties
        .get(PROPERTY.name)
        .and_then(|v| v.get(name))
        .is_some()
}
pub fn display_for<'a>(doc: &'a SceneDocument, source: &str) -> Option<&'a str> {
    doc.properties
        .get(PROPERTY.name)?
        .get(source)?
        .get("display")?
        .as_str()
}
pub fn is_display(doc: &SceneDocument, name: &str) -> bool {
    doc.properties
        .get(PROPERTY.name)
        .and_then(Value::as_object)
        .is_some_and(|m| {
            m.values()
                .any(|v| v.get("display").and_then(Value::as_str) == Some(name))
        })
}
/// Registered terrain IDs and names for the normal Studio brush.
pub fn palette(doc: &SceneDocument, name: &str) -> Option<Vec<(u16, String)>> {
    let def = doc
        .properties
        .get(PROPERTY.name)?
        .get(name)?
        .get("set")?
        .get("terrains")?
        .as_object()?;
    let mut list: Vec<_> = def
        .iter()
        .filter_map(|(key, v)| Some((key.parse::<u16>().ok()?, v.get("name")?.as_str()?.into())))
        .collect();
    list.sort_by_key(|v| v.0);
    Some(list)
}

/// How a paint naming a terrain its set does not have is refused, so a host can point at the
/// value painted rather than the layer.
pub const UNKNOWN_TERRAIN: &str = "unknown terrain ID";

/// Run a shared Studio/MCP brush. Only the edited cells and their one-cell halo are touched.
pub(crate) fn paint(
    doc: &mut SceneDocument,
    name: &str,
    edits: &[(IVec2, i32)],
) -> Result<Option<PreviousPaint>, SceneSdkError> {
    let Some(value) = doc.properties.get(PROPERTY.name) else {
        return Ok(None);
    };
    let Some(raw) = value.get(name) else {
        if value
            .as_object()
            .is_some_and(|m| m.values().any(|v| v["display"].as_str() == Some(name)))
        {
            return Err(error(
                "paint the authoritative terrain layer instead of its derived display",
            ));
        }
        return Ok(None);
    };
    let mut selected = bindings(&json!({(name):raw})).map_err(error)?;
    let bind = selected.remove(name).expect("selected binding");
    bind.check(doc, name).map_err(error)?;
    let mut orig = BTreeMap::new();
    for &(p, v) in edits {
        if v != 0
            && u16::try_from(v)
                .ok()
                .is_none_or(|id| bind.set.terrain(id).is_none())
        {
            return Err(error(format!("{UNKNOWN_TERRAIN} {v}")));
        }
        orig.entry((p.x, p.y))
            .or_insert_with(|| doc.layer(name).unwrap().get_tile(p));
    }
    let cells = affected_cells(orig.keys().map(|&(x, y)| [x, y]));
    // Every chunk written is checked first, source and display, so a refusal changes nothing.
    for &(p, _) in edits {
        doc.layer(name).unwrap().check_chunk_at(p)?;
    }
    for &p in &cells {
        if let Some(display) = doc.layer(&bind.display) {
            display.check_chunk_at(p.into())?;
        }
    }
    let src = doc.layer_mut(name).unwrap();
    for &(p, v) in edits {
        src.set_tile(p, v)?;
    }
    let atlas: Vec<_> = cells
        .into_iter()
        .map(|p| {
            let tile = bind.set.resolve(bind.seed, p, |q| {
                u16::try_from(src.get_tile(q.into())).unwrap_or(0)
            });
            (p, tile)
        })
        .collect();
    let display = doc.layer_mut(&bind.display).unwrap();
    for (p, v) in atlas {
        display.set_tile(p.into(), v)?;
    }
    Ok(Some(orig))
}

pub(crate) fn with_navigation(
    doc: &SceneDocument,
    mut def: crate::navigation::NavigationDefinition,
) -> Result<crate::navigation::NavigationDefinition, String> {
    let Some(raw) = doc.properties.get(PROPERTY.name) else {
        return Ok(def);
    };
    let mut costs = BTreeMap::new();
    for (name, bind) in bindings(raw)? {
        bind.check(doc, &name)?;
        let mut rule = crate::navigation::LayerRule {
            name: name.clone(),
            solid: Default::default(),
            terrain: Default::default(),
        };
        if let Some(i) = def.layers.iter().position(|r| r.name == name) {
            rule = def.layers.remove(i);
        }
        for (&id, t) in &bind.set.definition().terrains {
            if t.ground.solid {
                rule.solid.insert(i32::from(id));
            }
            rule.terrain.insert(i32::from(id), id);
            if costs
                .insert(id, t.ground.nav_cost)
                .is_some_and(|old| old != t.ground.nav_cost)
            {
                return Err(format!(
                    "terrain {id} has conflicting navigation costs across layers"
                ));
            }
        }
        def.layers.push(rule);
    }
    for (id, cost) in costs {
        def.traversal.costs.0.entry(id).or_insert(cost);
    }
    Ok(def)
}
