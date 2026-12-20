//! Scene-authored navigation in signed tile coordinates. Solids cover every overlapping
//! navigation cell. Ground terrain is sampled at cell centres; later configured layers win.
//! Author links, spawn-time blockers and traversal costs in `properties.navigation`.
use crate::{FieldKind, FieldSpec, SceneDocument, registry::JsonField};
pub use engine_nav::Cell;
use engine_nav::{Bounds, Link, NavGrid, NavSource, Tile, Traversal};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

mod layers;
pub use layers::{NavigationLayers, SourceCell};

/// Upper bound on overlap work for one bake, including overlapping source layers.
pub const MAX_BAKE_CELLS: u64 = 1_048_576;
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerRule {
    pub name: String,
    #[serde(default)]
    pub solid: BTreeSet<i32>,
    #[serde(default)]
    pub terrain: BTreeMap<i32, u16>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NavigationDefinition {
    pub min: Cell,
    pub max: Cell,
    #[serde(default)]
    pub layers: Vec<LayerRule>,
    #[serde(default)]
    pub links: Vec<Link>,
    #[serde(default)]
    pub blockers: BTreeSet<Cell>,
    #[serde(default)]
    pub traversal: Traversal,
}
impl NavigationDefinition {
    fn bounds(&self) -> Result<Bounds, String> {
        Bounds::new(self.min, self.max).ok_or_else(|| "navigation minimum exceeds maximum".into())
    }
    pub fn validate(&self) -> Result<(), String> {
        let bounds = self.bounds()?;
        let mut seen = BTreeSet::new();
        for rule in &self.layers {
            if rule.name.trim().is_empty() || !seen.insert(&rule.name) {
                return Err("navigation layers need unique, nonempty names".into());
            }
            if rule.solid.contains(&0) || rule.terrain.contains_key(&0) {
                return Err(
                    "painted zero denotes an empty cell; use terrain 0 for base terrain cost"
                        .into(),
                );
            }
        }
        if self.blockers.iter().any(|p| !bounds.contains(*p)) {
            return Err("navigation blocker lies outside map bounds".into());
        }
        let mut grid = NavGrid::new(bounds, Tile::default());
        for link in &self.links {
            if grid.link(&link.id).is_some() {
                return Err(format!("duplicate navigation link {}", link.id));
            }
            grid.set_link(link.clone())?;
        }
        Ok(())
    }
}

pub const PROPERTY: FieldSpec = FieldSpec {
    name: "navigation",
    label: "Navigation",
    category: "Navigation",
    tooltip: "Signed map bounds, ordered painted terrain/solid layers, stable directed links, dynamic blockers and agent traversal costs.",
    default_value: || json!({"min":[0,0],"max":[15,15],"layers":[]}),
    step: None,
    hidden: false,
    kind: FieldKind::ValidatedJson(&JsonField {
        id: "scene.properties.navigation",
        schema: || serde_json::from_str(include_str!("schema.json")).expect("navigation schema"),
        validate: |v| {
            let def: NavigationDefinition =
                serde_json::from_value(v.clone()).map_err(|e| e.to_string())?;
            def.validate()
        },
    }),
    ..FieldSpec::BASE
};

/// Owned source used to build a GPU-free grid or replace individual 16×16 dirty chunks.
pub struct SceneNav {
    definition: NavigationDefinition,
    cell_size: u32,
    tiles: BTreeMap<Cell, Tile>,
    chunks: BTreeSet<Cell>,
}
impl NavSource for SceneNav {
    fn tile(&self, cell: Cell) -> Tile {
        self.tiles.get(&cell).copied().unwrap_or_default()
    }
}

impl SceneNav {
    pub fn from_document(doc: &SceneDocument) -> Result<Self, String> {
        let value = doc
            .properties
            .get(PROPERTY.name)
            .ok_or("scene has no navigation property")?;
        Self::from_value(doc, value)
    }
    pub(crate) fn from_value(
        doc: &SceneDocument,
        value: &serde_json::Value,
    ) -> Result<Self, String> {
        Self::from_source(doc, doc.tile_size, Self::definition(doc, value)?)
    }
    fn definition(
        doc: &SceneDocument,
        value: &serde_json::Value,
    ) -> Result<NavigationDefinition, String> {
        let def = serde_json::from_value(value.clone()).map_err(|e| format!("navigation: {e}"))?;
        #[cfg(feature = "terrain")]
        {
            crate::terrain::with_navigation(doc, def)
        }
        #[cfg(not(feature = "terrain"))]
        {
            let _ = doc;
            Ok(def)
        }
    }
    pub fn from_source(
        source: &impl NavigationLayers,
        cell_size: u32,
        definition: NavigationDefinition,
    ) -> Result<Self, String> {
        definition.validate()?;
        if cell_size == 0 {
            return Err("navigation cell size must be positive".into());
        }
        let bounds = definition.bounds()?;
        let mut tiles = BTreeMap::<Cell, Tile>::new();
        let mut remaining = MAX_BAKE_CELLS;
        for rule in &definition.layers {
            source.visit_layer(&rule.name, &mut |sample| {
                let solid = rule.solid.contains(&sample.code);
                let terrain = rule.terrain.get(&sample.code).copied();
                if !solid && terrain.is_none() {
                    return Ok(());
                }
                let Some((lo, hi)) = sample.overlap(bounds, cell_size)? else {
                    return Ok(());
                };
                let cells = (i64::from(hi.0[0]) - i64::from(lo.0[0]) + 1)
                    .unsigned_abs()
                    .checked_mul((i64::from(hi.0[1]) - i64::from(lo.0[1]) + 1).unsigned_abs())
                    .ok_or("navigation raster area overflows")?;
                remaining = remaining
                    .checked_sub(cells)
                    .ok_or("navigation bake exceeds the overlap budget")?;
                for y in lo.0[1]..=hi.0[1] {
                    for x in lo.0[0]..=hi.0[0] {
                        let p = Cell::new(x, y);
                        let paint = terrain.filter(|_| sample.contains_center(p, cell_size));
                        if solid || paint.is_some() {
                            let t = tiles.entry(p).or_default();
                            t.solid |= solid;
                            if let Some(terrain) = paint {
                                t.terrain = terrain;
                            }
                        }
                    }
                }
                Ok(())
            })?;
        }
        let chunks: BTreeSet<_> = tiles
            .keys()
            .map(|&Cell([x, y])| Cell::new(x.div_euclid(16), y.div_euclid(16)))
            .collect();
        if u64::try_from(chunks.len()).unwrap_or(u64::MAX) > MAX_BAKE_CELLS / 256 {
            return Err("navigation bake exceeds the resident chunk budget".into());
        }
        Ok(Self {
            definition,
            cell_size,
            tiles,
            chunks,
        })
    }
    /// Re-read only the source tiles overlapping one navigation chunk after a paint edit.
    /// Existing link and blocker state survives; changed map definitions require a full bake.
    pub fn refresh_chunk(
        &mut self,
        doc: &SceneDocument,
        grid: &mut NavGrid,
        chunk: Cell,
    ) -> Result<bool, String> {
        self.refresh_chunks(doc, grid, [chunk])
    }
    /// Stage all dirty chunk bakes before publishing any change. A malformed source or
    /// exceeded budget leaves the entire live grid, dynamic state and source cache intact.
    pub fn refresh_chunks(
        &mut self,
        doc: &SceneDocument,
        grid: &mut NavGrid,
        chunks: impl IntoIterator<Item = Cell>,
    ) -> Result<bool, String> {
        let def = Self::definition(
            doc,
            doc.properties
                .get(PROPERTY.name)
                .ok_or("missing navigation property")?,
        )?;
        if def != self.definition
            || self.cell_size != doc.tile_size
            || grid.bounds() != def.bounds()?
        {
            return Err("navigation definition changed; rebuild the map".into());
        }
        let mut prepared = Vec::new();
        let mut count = self.chunks.len();
        for chunk in chunks.into_iter().collect::<BTreeSet<_>>() {
            let base = |v: i32| {
                v.checked_mul(16)
                    .ok_or("navigation chunk coordinate overflows")
            };
            let x = base(chunk.0[0])?;
            let y = base(chunk.0[1])?;
            let min = Cell::new(x.max(def.min.0[0]), y.max(def.min.0[1]));
            let max = Cell::new((x + 15).min(def.max.0[0]), (y + 15).min(def.max.0[1]));
            let Some(bounds) = Bounds::new(min, max) else {
                continue;
            };
            let local = NavigationDefinition {
                min,
                max,
                links: Vec::new(),
                blockers: BTreeSet::new(),
                traversal: Default::default(),
                layers: def.layers.clone(),
            };
            let updated = Self::from_source(&layers::Window { doc, bounds }, doc.tile_size, local)?;
            count = count - usize::from(self.chunks.contains(&chunk))
                + usize::from(!updated.tiles.is_empty());
            prepared.push((chunk, bounds, updated));
        }
        if u64::try_from(count).unwrap_or(u64::MAX) > MAX_BAKE_CELLS / 256 {
            return Err("navigation bake exceeds the resident chunk budget".into());
        }
        let mut changed = false;
        for (chunk, bounds, updated) in prepared {
            changed |= grid.rebuild_chunk(chunk, &updated);
            for y in bounds.min.0[1]..=bounds.max.0[1] {
                for x in bounds.min.0[0]..=bounds.max.0[0] {
                    self.tiles.remove(&Cell::new(x, y));
                }
            }
            if updated.tiles.is_empty() {
                self.chunks.remove(&chunk);
            } else {
                self.chunks.insert(chunk);
            }
            self.tiles.extend(updated.tiles);
        }
        Ok(changed)
    }

    pub fn traversal(&self) -> &Traversal {
        &self.definition.traversal
    }
    pub fn build(&self) -> Result<NavGrid, String> {
        let mut grid = NavGrid::new(self.definition.bounds()?, Tile::default());
        for &c in &self.chunks {
            grid.rebuild_chunk(c, self);
        }
        for &p in &self.definition.blockers {
            grid.set_blocked(p, true);
        }
        for l in &self.definition.links {
            grid.set_link(l.clone())?;
        }
        Ok(grid)
    }
}

/// Uses the physics grid's own cell coordinates. Sensor cells remain traversable.
pub fn from_collision_tiles(
    bounds: Bounds,
    tiles: &engine_ecs::physics2d::CollisionTiles,
) -> NavGrid {
    let mut grid = NavGrid::new(bounds, Tile::default());
    for (cell, kind) in tiles.occupied_cells() {
        if kind == engine_ecs::physics2d::CollisionKind::Solid {
            grid.set_tile(
                Cell(cell.to_array()),
                Tile {
                    solid: true,
                    terrain: 0,
                },
            );
        }
    }
    grid
}
