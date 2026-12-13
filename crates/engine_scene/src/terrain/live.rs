use super::*;
use crate::navigation::{Cell, SceneNav};
use engine_ecs::physics2d::{CollisionKind, CollisionTiles, CollisionWorld2d};
use engine_nav::{NavGrid, Traversal};
use glam::Vec2;

/// Fixed-step editable terrain with a dedicated collision layer in the game's physics
/// world. Other colliders, live navigation blockers and links survive a stroke.
pub struct LiveTerrain {
    source: String,
    display: String,
    layer: AutotileLayer,
    collision_layer: u32,
    settings: Value,
    nav_source: SceneNav,
    grid: NavGrid,
}
impl LiveTerrain {
    pub fn new(
        doc: &mut SceneDocument,
        name: &str,
        world: &mut CollisionWorld2d,
        collision_layer: u32,
    ) -> Result<Self, String> {
        if world.tiles.contains_key(&collision_layer) {
            return Err(format!(
                "collision layer {collision_layer} is already occupied"
            ));
        }
        let raw = doc
            .properties
            .get(PROPERTY.name)
            .ok_or("scene has no autotiles")?;
        let settings = raw.clone();
        let binding = bindings(raw)?
            .remove(name)
            .ok_or_else(|| format!("missing terrain binding {name}"))?;
        let (layer, changes) = binding.bake(doc, name)?;
        let nav_source = SceneNav::from_document(doc)?;
        let grid = nav_source.build()?;
        let mut tiles =
            CollisionTiles::new(Vec2::ZERO, doc.tile_size).ok_or("invalid collision grid")?;
        for (p, id) in layer.cells() {
            let ground = &binding.set.terrain(id).expect("validated terrain").ground;
            if !tiles.set(p.into(), ground.solid.then_some(CollisionKind::Solid)) {
                return Err("terrain cell is outside the collision coordinate range".into());
            }
        }
        let view = doc.layer_mut(&binding.display).expect("validated display");
        view.chunks.clear();
        for (p, v) in changes.tiles {
            view.set_tile(p.into(), v).map_err(|e| e.to_string())?;
        }
        world.tiles.insert(collision_layer, tiles);
        Ok(Self {
            source: name.into(),
            display: binding.display,
            layer,
            collision_layer,
            settings,
            nav_source,
            grid,
        })
    }
    pub fn grid(&self) -> &NavGrid {
        &self.grid
    }
    pub fn grid_mut(&mut self) -> &mut NavGrid {
        &mut self.grid
    }
    pub fn traversal(&self) -> &Traversal {
        self.nav_source.traversal()
    }
    pub fn tile_at(&self, p: [i32; 2]) -> i32 {
        self.layer.tile_at(p)
    }
    pub fn terrain_at(&self, p: [i32; 2]) -> u16 {
        self.layer.terrain_at(p)
    }
    pub fn terrain_set(&self) -> &TerrainSet {
        self.layer.terrain_set()
    }
    pub fn paint(
        &mut self,
        doc: &mut SceneDocument,
        world: &mut CollisionWorld2d,
        edits: impl IntoIterator<Item = ([i32; 2], u16)>,
    ) -> Result<Changes, String> {
        if doc.properties.get(PROPERTY.name) != Some(&self.settings) {
            return Err("terrain configuration changed; rebuild live terrain".into());
        }
        let collision = world
            .tiles
            .get_mut(&self.collision_layer)
            .ok_or("live terrain collision layer was removed")?;
        if doc.layer(&self.source).is_none() || doc.layer(&self.display).is_none() {
            return Err("live terrain layer was removed".into());
        }
        let mut brush = BTreeMap::new();
        let mut original = Vec::new();
        let mut probe =
            CollisionTiles::new(Vec2::ZERO, doc.tile_size).ok_or("invalid collision grid")?;
        for (p, id) in edits {
            if !self.grid.bounds().contains(Cell(p)) || !probe.set(p.into(), None) {
                return Err("paint cell lies outside live terrain bounds".into());
            }
            brush.insert(p, id);
        }
        for p in brush.keys() {
            original.push((*p, self.layer.terrain_at(*p)));
        }
        let changes = self.layer.paint(brush)?;
        if let Err(e) = self.write(doc, &changes) {
            // Refused before writing anything: the live layer goes back as it was.
            self.layer
                .paint(original)
                .expect("captured original terrain");
            return Err(e);
        }
        let chunks = changes.dirty_chunks(std::num::NonZeroU16::new(16).unwrap());
        if let Err(e) =
            self.nav_source
                .refresh_chunks(doc, &mut self.grid, chunks.into_iter().map(Cell))
        {
            let restore = self
                .layer
                .paint(original)
                .expect("captured original terrain");
            self.write(doc, &restore)?;
            return Err(e);
        }
        for (&p, &id) in &changes.terrain {
            let solid = self
                .layer
                .terrain_set()
                .terrain(id)
                .is_some_and(|t| t.ground.solid);
            collision.set(p.into(), solid.then_some(CollisionKind::Solid));
        }
        Ok(changes)
    }
    /// Writes `changes` into the source and display layers, refused before writing anything
    /// when a chunk written is not whole ([`crate::TileLayerDoc::check_chunk_at`]).
    fn write(&self, doc: &mut SceneDocument, changes: &Changes) -> Result<(), String> {
        let refused = |e: SceneSdkError| e.to_string();
        let src = doc.layer(&self.source).expect("validated source");
        for &p in changes.terrain.keys() {
            src.check_chunk_at(p.into()).map_err(refused)?;
        }
        let view = doc.layer(&self.display).expect("validated display");
        for &p in changes.tiles.keys() {
            view.check_chunk_at(p.into()).map_err(refused)?;
        }
        let src = doc.layer_mut(&self.source).expect("validated source");
        for (&p, &id) in &changes.terrain {
            src.set_tile(p.into(), i32::from(id)).map_err(refused)?;
        }
        let view = doc.layer_mut(&self.display).expect("validated display");
        for (&p, &id) in &changes.tiles {
            view.set_tile(p.into(), id).map_err(refused)?;
        }
        Ok(())
    }
}
