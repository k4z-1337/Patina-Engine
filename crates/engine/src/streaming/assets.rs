//! Typed bundle acquisition and atomic publication of ready area content.
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use super::{AreaCollisionRules, SceneTileAtlases, painted::PaintedTiles};
use engine_assets::{Asset, AssetLoadState, AssetServer, Handle, ImageAsset, TilemapAsset};
use engine_core::{Entity, World};
use engine_ecs::physics2d::{CollisionTiles, TileCollider2d};
use engine_scene::{ComponentRegistry, PrefabDocument, PrefabRegistry, SceneDocument};
use engine_tilemap::{LdtkProject, Tilemap, TilemapConfig};

struct SceneFile(Arc<SceneDocument>, String);
#[derive(Default)]
pub(super) struct ActiveBundle {
    pub(super) entities: Vec<Entity>,
    #[cfg(feature = "save")]
    pub(super) scenes: BTreeMap<String, engine_scene::persistence::PersistentScene>,
}
impl Asset for SceneFile {}
struct PrefabFile(PrefabDocument);
impl Asset for PrefabFile {}

trait ResidentFile: Send + Sync {
    fn state(&self, server: &AssetServer) -> AssetLoadState;
    fn release(&self, server: &mut AssetServer);
    fn retry(&self, server: &mut AssetServer);
}

impl<T: Asset> ResidentFile for Handle<T> {
    fn state(&self, server: &AssetServer) -> AssetLoadState {
        server.state(self)
    }
    fn retry(&self, server: &mut AssetServer) {
        server.retry_failed_on_next_load(self);
    }
    fn release(&self, server: &mut AssetServer) {
        server.release_when_unused(self);
    }
}

type LoadFile = Box<dyn Fn(&mut AssetServer, &str) -> Box<dyn ResidentFile> + Send + Sync>;

/// Maps logical filename suffixes to the normal typed asset loaders. A longer suffix wins,
/// so `.palette.png` and a game's custom JSON format can coexist with ordinary art.
pub struct BundleLoaders(BTreeMap<String, LoadFile>);

impl Default for BundleLoaders {
    fn default() -> Self {
        let mut loaders = Self(BTreeMap::new());
        loaders.register(".png", AssetServer::load_image);
        loaders.register(".palette.png", AssetServer::load_palette);
        loaders.register(".indexed.png", AssetServer::load_indexed_image);
        loaders.register(".aseprite.json", AssetServer::load_animation_set);
        loaders.register(".fnt", AssetServer::load_font);
        loaders.register(".ogg", AssetServer::load_audio);
        loaders.register(".wav", AssetServer::load_audio);
        #[cfg(feature = "sprites")]
        for suffix in [".proxy.json", ".lighting.json"] {
            loaders.register(suffix, engine_sprite::ProxySidecarAsset::load);
        }
        loaders
    }
}

impl BundleLoaders {
    /// Registers a typed loader. Scene, prefab, and LDtk files have built-in activation logic.
    pub fn register<T: Asset>(
        &mut self,
        suffix: &str,
        loader: fn(&mut AssetServer, &str) -> Handle<T>,
    ) {
        self.0.insert(
            suffix.to_ascii_lowercase(),
            Box::new(move |server, path| Box::new(loader(server, path))),
        );
    }

    fn find(&self, lowercase: &str) -> Option<&LoadFile> {
        self.0
            .iter()
            .filter(|(suffix, _)| lowercase.ends_with(suffix.as_str()))
            .max_by_key(|(suffix, _)| suffix.len())
            .map(|(_, load)| load)
    }
}

struct MapFile {
    source: Handle<TilemapAsset>,
    revision: Option<u64>,
    project: Option<LdtkProject>,
    external: BTreeMap<String, Handle<TilemapAsset>>,
    built: Option<Tilemap>,
    tilesets: Vec<Handle<ImageAsset>>,
}

impl MapFile {
    fn prepare(
        &mut self,
        server: &mut AssetServer,
        config: &TilemapConfig,
        selected: &BTreeSet<String>,
    ) -> Result<bool, String> {
        let revision = server.revision(&self.source);
        if self.revision != revision {
            let source = server.get(&self.source).expect("loaded map");
            let mut project =
                LdtkProject::from_asset(source).map_err(|err| format!("{}: {err}", source.path))?;
            for h in self.external.values() {
                server.release_when_unused(h);
            }
            self.external.clear();
            for h in self.tilesets.drain(..) {
                server.release_when_unused(&h);
            }
            let base = &project.base_dir;
            for world in &mut project.worlds {
                world.levels.retain(|level| {
                    let Some(rel) = &level.external_rel_path else {
                        return true;
                    };
                    let path = engine_assets::relative_asset_path(base, rel);
                    if !selected.is_empty() && !selected.contains(&path) {
                        return false;
                    }
                    self.external
                        .entry(path.clone())
                        .or_insert_with(|| server.load_tilemap(&path));
                    true
                });
            }
            self.project = Some(project);
            self.built = None;
            self.revision = revision;
        }
        for h in self.external.values() {
            if !loaded(server.state(h))? {
                return Ok(false);
            }
        }
        if let Some(mut project) = self.project.take() {
            for world in &mut project.worlds {
                for level in &mut world.levels {
                    if let Some(path) = &level.external_rel_path {
                        let path = engine_assets::relative_asset_path(&project.base_dir, path);
                        let asset = server
                            .get(&self.external[&path])
                            .expect("ready external level");
                        level
                            .load_external_layers(&asset.ldtk_json)
                            .map_err(|err| format!("{path}: {err}"))?;
                    }
                }
            }
            let mut built = Tilemap::new(Arc::new(project), config.clone());
            built.load_missing_tileset_images(server);
            let ids: BTreeSet<_> = built.layers().iter().map(|l| l.tileset_uid).collect();
            for id in ids {
                self.tilesets.push(
                    built
                        .tileset_image(id)
                        .ok_or_else(|| format!("missing image for tileset {id}"))?
                        .clone(),
                );
            }
            self.built = Some(built);
        }
        for image in &self.tilesets {
            if !loaded(server.state(image))? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// All typed handles are retained until eviction. Shared paths resolve to the same asset.
#[derive(Default)]
pub(super) struct Bundle {
    files: Vec<Box<dyn ResidentFile>>,
    scenes: Vec<(Handle<SceneFile>, PaintedTiles)>,
    prefabs: Vec<Handle<PrefabFile>>,
    maps: Vec<MapFile>,
    selected_levels: BTreeSet<String>,
}

impl Bundle {
    pub(super) fn request(
        name: &str,
        server: &mut AssetServer,
        loaders: &BundleLoaders,
    ) -> Result<Self, String> {
        let paths: BTreeSet<_> = server
            .manifest()
            .bundles
            .get(name)
            .ok_or_else(|| format!("unknown manifest bundle {name}"))?
            .iter()
            .cloned()
            .collect();
        // Reject unsupported types before starting a partial bundle.
        for path in &paths {
            let p = path.to_ascii_lowercase();
            if !p.ends_with(".scene.json")
                && !p.ends_with(".prefab.json")
                && !p.ends_with(".ldtk")
                && !p.ends_with(".ldtkl")
                && loaders.find(&p).is_none()
            {
                return Err(format!("no bundle loader for {path}"));
            }
        }
        let mut bundle = Self::default();
        for path in paths {
            let p = path.to_ascii_lowercase();
            if p.ends_with(".ldtkl") {
                bundle.selected_levels.insert(path);
                continue;
            }
            let file: Box<dyn ResidentFile> = if p.ends_with(".scene.json") {
                let h = server.load_with_decoder(&path, None, |bytes, _, logical| {
                    let text = std::str::from_utf8(&bytes).map_err(|err| err.to_string())?;
                    // Refused at decode, so a retry or reload reads the file again.
                    SceneDocument::from_json(text)
                        .and_then(|scene| scene.require_2d().map(|()| scene))
                        .map(|scene| SceneFile(Arc::new(scene), logical.to_owned()))
                        .map_err(|err| err.to_string())
                });
                bundle.scenes.push((h.clone(), PaintedTiles::default()));
                Box::new(h)
            } else if p.ends_with(".prefab.json") {
                let h = server.load_with_decoder(&path, None, |bytes, _, _| {
                    let text = std::str::from_utf8(&bytes).map_err(|err| err.to_string())?;
                    PrefabDocument::from_json(text)
                        .and_then(|prefab| prefab.require_2d().map(|()| prefab))
                        .map(PrefabFile)
                        .map_err(|err| err.to_string())
                });
                bundle.prefabs.push(h.clone());
                Box::new(h)
            } else if p.ends_with(".ldtk") {
                let h = server.load_tilemap(&path);
                bundle.maps.push(MapFile {
                    source: h.clone(),
                    revision: None,
                    project: None,
                    external: BTreeMap::new(),
                    built: None,
                    tilesets: Vec::new(),
                });
                Box::new(h)
            } else {
                loaders
                    .find(&p)
                    .expect("suffix checked before starting loads")(server, &path)
            };
            bundle.files.push(file);
        }
        Ok(bundle)
    }

    pub(super) fn ready(
        &mut self,
        server: &mut AssetServer,
        config: &TilemapConfig,
        atlases: &SceneTileAtlases,
    ) -> Result<bool, String> {
        let mut ready = true;
        for file in &self.files {
            ready &= loaded(file.state(server))?;
        }
        if !ready {
            return Ok(false);
        }
        for (scene, painted) in &mut self.scenes {
            let SceneFile(doc, logical) = server.get(scene).expect("ready scene");
            let (doc, dir) = (
                Arc::clone(doc),
                logical
                    .rsplit_once('/')
                    .map_or("", |(dir, _)| dir)
                    .to_owned(),
            );
            ready &= painted.prepare(server, &doc, &dir, atlases, config)?;
        }
        for map in &mut self.maps {
            ready &= map.prepare(server, config, &self.selected_levels)?;
        }
        if let Some(orphan) = self
            .selected_levels
            .iter()
            .find(|path| !self.maps.iter().any(|map| map.external.contains_key(*path)))
        {
            return Err(format!(
                "external level {orphan} has no matching LDtk project entry in this bundle"
            ));
        }
        Ok(ready)
    }

    pub(super) fn activate(
        &mut self,
        world: &mut World,
        server: &AssetServer,
        terrain: &AreaCollisionRules,
        registry: &ComponentRegistry,
        defaults: &PrefabRegistry,
        #[cfg(feature = "save")] saved: Option<&BTreeMap<String, engine_save::AreaDelta>>,
    ) -> Result<ActiveBundle, String> {
        // Validate all terrain before publishing any scene entities, visual chunks or colliders.
        let fields = self.terrain(server, terrain)?;
        let mut prefabs = defaults.clone();
        for handle in &self.prefabs {
            prefabs.register(server.get(handle).expect("ready prefab").0.clone());
        }
        let mut active = ActiveBundle::default();
        for (handle, _) in &self.scenes {
            let file = server.get(handle).expect("ready scene");
            #[cfg(not(feature = "save"))]
            let result = file
                .0
                .instantiate(world, registry, &prefabs)
                .map(|instance| active.entities.extend(instance.scene_to_ecs.into_values()))
                .map_err(|err| err.to_string());
            #[cfg(feature = "save")]
            let result = (|| {
                let key = file.0.persistent_key(&file.1).map_err(|e| e.to_string())?;
                if active.scenes.contains_key(key) {
                    return Err(format!("duplicate scene ID {key} in bundle"));
                }
                let scene = engine_scene::persistence::PersistentScene::instantiate(
                    &file.0,
                    saved.and_then(|areas| areas.get(key)),
                    world,
                    registry,
                    &prefabs,
                )?;
                active.entities.extend(scene.bindings().values().copied());
                active.scenes.insert(key.to_owned(), scene);
                Ok(())
            })();
            if let Err(err) = result {
                for entity in active.entities {
                    let _ = world.despawn(entity);
                }
                return Err(err);
            }
        }
        for (_, painted) in &mut self.scenes {
            if let Some(map) = painted.take() {
                active.entities.push(world.spawn((map,)));
            }
        }
        for map in &mut self.maps {
            active
                .entities
                .push(world.spawn((map.built.take().expect("ready tilemap"),)));
        }
        for field in fields {
            active
                .entities
                .push(world.spawn((TileCollider2d(Arc::new(field)),)));
        }
        Ok(active)
    }

    fn terrain(
        &self,
        server: &AssetServer,
        rules: &AreaCollisionRules,
    ) -> Result<Vec<CollisionTiles>, String> {
        let mut fields = Vec::new();
        if rules.layers.is_empty() {
            return Ok(fields);
        }
        for (handle, _) in &self.scenes {
            let scene = &server.get(handle).expect("ready scene").0;
            for (name, values) in &rules.layers {
                if scene.layer(name).is_some() {
                    let field = scene
                        .collision_tiles(name, |v| values.get(&v).copied())
                        .ok_or_else(|| {
                            format!("invalid collision layer {name} in scene {}", scene.name)
                        })?;
                    fields.push(field);
                }
            }
        }
        for map in &self.maps {
            let tilemap = map.built.as_ref().expect("ready tilemap");
            for level in tilemap.project().levels() {
                if tilemap
                    .config()
                    .levels
                    .as_ref()
                    .is_some_and(|names| !names.contains(&level.identifier))
                {
                    continue;
                }
                for layer in &level.layers {
                    if let Some(values) = rules.layers.get(&layer.identifier) {
                        let field = layer
                            .collision_tiles(|v| values.get(&v).copied())
                            .ok_or_else(|| {
                                format!(
                                    "invalid collision layer {} in level {}",
                                    layer.identifier, level.identifier
                                )
                            })?;
                        fields.push(field);
                    }
                }
            }
        }
        Ok(fields)
    }

    pub(super) fn retry_failed(&self, server: &mut AssetServer) {
        for (_, painted) in &self.scenes {
            painted.retry(server);
        }
        for file in &self.files {
            file.retry(server);
        }
        for map in &self.maps {
            for h in map.external.values() {
                server.retry_failed_on_next_load(h);
            }
            for image in &map.tilesets {
                server.retry_failed_on_next_load(image);
            }
        }
    }

    pub(super) fn release(self, server: &mut AssetServer) {
        for (_, painted) in &self.scenes {
            painted.release(server);
        }
        for map in self.maps {
            for h in map.external.values() {
                server.release_when_unused(h);
            }
            for h in map.tilesets {
                server.release_when_unused(&h);
            }
        }
        for file in self.files {
            file.release(server);
        }
    }
}

fn loaded(state: AssetLoadState) -> Result<bool, String> {
    match state {
        AssetLoadState::Loaded => Ok(true),
        AssetLoadState::Loading => Ok(false),
        AssetLoadState::Failed(err) => Err(err),
        AssetLoadState::NotFound => Err("bundle asset was explicitly unloaded".into()),
    }
}
