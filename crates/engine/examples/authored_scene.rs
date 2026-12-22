//! Generic player for Studio's exported, authored 2D sprite scenes (Web and desktop).
use engine::{
    assets::{Asset, AssetManifest},
    audio::{AudioPlugin, AudioSettings},
    core::GridProjection,
    glam::{UVec2, Vec2},
    physics2d::{Physics2dPlugin, TileCollider2d},
    prelude::*,
    render::{
        Camera2d, LookQuality, LookSettings, PointLight2d, ProjectedEntity2d, RenderPlugin,
        Rig2dPlugin, SplineTerrain2dPlugin,
        lighting::SpotLight,
        material::{MaterialInstance2d, TileFilterTarget, TileSurfaceFilter},
        particles::ParticlePlugin,
    },
    scene_sdk::{
        ComponentRegistry, PrefabRegistry, SceneDocument, sprite_source::COMPONENT, starter,
    },
    script::{
        camera::SceneCamera,
        scene_play::{self, ScenePlay},
    },
    sprite::{
        SpriteAnimationPlugin,
        starter_play::{drive_player, spawn_starter_actors, speaker_name, step_starter_npcs},
        stop_actor,
    },
    text::{BmFont, FixedGridFont, Font, Fonts, Text2d, TextPlugin},
    tilemap::{self, TilemapPlugin},
    ui::UiPlugin,
};
#[cfg(not(target_family = "wasm"))]
use engine::{physics2d::ColliderParts2d, tilemap::Tilemap};
#[cfg(test)]
#[path = "authored_scene/diamond_tests.rs"]
mod diamond_tests;
#[cfg(feature = "profiling")]
#[path = "common/frame_budget.rs"]
mod frame_budget;
#[path = "common/pixel_glyphs.rs"]
mod pixel_glyphs;
#[path = "common/scene_menu.rs"]
mod scene_menu;
#[path = "authored_scene/sprite_startup.rs"]
mod sprite_startup;

#[derive(serde::Deserialize)]
struct Project {
    scene: SceneDocument,
    manifest: AssetManifest,
    /// `.pscript` sources by path, for the scene's `patina.behavior`s.
    #[serde(default)]
    scripts: std::collections::BTreeMap<String, String>,
}
impl Asset for Project {}
struct Loading(Handle<Project>);

/// Only the interactive player samples the OS or browser. Native smoke runs omit it.
struct ReducedMotion(bool);

struct Cast {
    actors: Vec<Entity>,
    active: usize,
    /// The player made from a starter scene's player spawn, which walks at its own speed.
    starter_player: Option<(Entity, f32)>,
    #[cfg(not(target_family = "wasm"))]
    ticks: u64,
}

fn asset_base_dir() -> String {
    #[cfg(not(target_family = "wasm"))]
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let beside = dir.join("assets");
        if beside.join("scene.json").is_file() {
            return beside.to_string_lossy().into_owned();
        }
        if let Some(contents) = dir.parent() {
            let bundle = contents.join("Resources").join("assets");
            if bundle.join("scene.json").is_file() {
                return bundle.to_string_lossy().into_owned();
            }
        }
    }
    "assets".into()
}

#[cfg(not(target_family = "wasm"))]
fn smoke_ticks_arg() -> Option<u64> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--smoke-ticks" {
            return args.next().and_then(|v| v.parse::<u64>().ok());
        }
    }
    None
}

/// One talk per `--smoke-interact`, on separate script ticks while someone is in reach.
#[cfg(not(target_family = "wasm"))]
struct SmokeInteract {
    remaining: u64,
    last_tick: Option<u64>,
}

/// `--smoke-move X,Y`: hold this movement direction for the whole smoke run.
#[cfg(not(target_family = "wasm"))]
struct SmokeMove(Vec2);

#[cfg(not(target_family = "wasm"))]
fn smoke_move_arg() -> Result<Option<Vec2>, &'static str> {
    const INVALID: &str = "code=invalid_input path=--smoke-move expected two finite axes, pass X,Y";
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--smoke-move" {
            let value = args.next().ok_or(INVALID)?;
            let (x, y) = value.split_once(',').ok_or(INVALID)?;
            let movement = Vec2::new(
                x.parse().map_err(|_| INVALID)?,
                y.parse().map_err(|_| INVALID)?,
            );
            return movement
                .is_finite()
                .then_some(Some(movement))
                .ok_or(INVALID);
        }
    }
    Ok(None)
}

fn begin(_: &mut World, res: &mut Resources) {
    let scene = res
        .get_mut::<AssetServer>()
        .unwrap()
        .load_with_bounded_decoder("scene.json", None, [8 << 20, 0], |bytes, _, _| {
            serde_json::from_slice::<Project>(&bytes).map_err(|e| e.to_string())
        });
    res.insert(Loading(scene));
}
fn load(world: &mut World, res: &mut Resources) {
    // The cooked structures the game carries load before the scene is instantiated, so its
    // destructibles still stand before the first fixed tick.
    #[cfg(feature = "destruction-2d")]
    if !destruction::structures_loaded(res) {
        return;
    }
    let Some(loading) = res.get::<Loading>() else {
        return;
    };
    let Some(Project {
        scene: doc,
        manifest,
        scripts,
    }) = res.get::<AssetServer>().and_then(|s| s.get(&loading.0))
    else {
        return;
    };
    if let Err(error) = doc.require_2d() {
        eprintln!("2D player refused non-2D scene: {error}");
        res.remove::<Loading>();
        return;
    }
    let projection = match doc.game_projection() {
        Ok(projection) => projection,
        Err(error) => {
            eprintln!("Could not load scene.properties.game_projection: {error}");
            res.remove::<Loading>();
            return;
        }
    };
    let mut registry = ComponentRegistry::with_engine_defaults();
    let mut prefabs = PrefabRegistry::default();
    starter::register_starter_pack(&mut registry, &mut prefabs);
    registry.register(engine::script::patina_behavior_descriptor());
    match doc.instantiate(world, &registry, &prefabs) {
        Ok(live) => {
            let mut actor_ids = doc
                .entities
                .iter()
                .filter(|(_, rec)| rec.components.contains_key(COMPONENT))
                .map(|(id, _)| live.scene_to_ecs[id])
                .collect::<Vec<_>>();
            #[cfg(feature = "destruction-2d")]
            let destructibles = destruction::ids(doc, &live.scene_to_ecs);
            // Destructibles are structures the runtime moves, never driven actors.
            #[cfg(feature = "destruction-2d")]
            actor_ids.retain(|e| !destructibles.values().any(|d| d == e));
            // Dynamic and fixed bodies are moved by the solver, as in Studio's Play, never
            // driven actors.
            #[cfg(feature = "dynamic-physics")]
            actor_ids.retain(|&e| dynamics::drivable(world, e));
            let origin_id = actor_ids
                .first()
                .copied()
                .or_else(|| doc.entities.keys().next().map(|id| live.scene_to_ecs[id]));
            let center = origin_id
                .and_then(|id| {
                    world
                        .get::<&Transform>(id)
                        .ok()
                        .map(|t| t.position.truncate())
                })
                .unwrap_or_default();
            let painted = PaintedTiles::from_doc(doc);
            let scene_order: Vec<_> = doc
                .entities
                .keys()
                .map(|id| live.scene_to_ecs[id])
                .collect();
            let own_tilesets = OwnTilesets::from_doc(doc, world, &scene_order);
            let attachments = if scripts.is_empty() {
                Ok(Vec::new())
            } else {
                scene_play::attachments(doc, &registry, &prefabs)
            };
            let scripts = scripts.clone();
            let tile_size = doc.tile_size;
            let shakes = engine::scene_sdk::camera_shakes::profile(doc);
            let menu = doc.properties.get("accessible_menu").map(|value| {
                (
                    value.clone(),
                    engine::scene_sdk::menu_cue_sounds::sounds(doc),
                )
            });
            let bounds = starter::game_bounds_px(doc, projection);
            let diamond = projection == GridProjection::Isometric2to1;
            let starter_placements = if diamond {
                place_diamond_entities(world, doc, &live)
            } else {
                Vec::new()
            };
            let manifest = manifest.clone();
            let assets = res.get_mut::<AssetServer>().unwrap();
            let uses_starter_art = manifest.files.contains_key(starter::STARTER_ATLAS_ASSET);
            assets.set_manifest(manifest);
            let atlas = uses_starter_art.then(|| assets.load_image(starter::STARTER_ATLAS_ASSET));
            let own_tilesets = own_tilesets.map(|o| o.load(assets));
            let mut starter_player = None;
            // Collision is authored independently of the presence of an atlas.
            if diamond || atlas.is_some() {
                painted.spawn(world, atlas.as_ref());
            }
            if let Some(atlas) = &atlas {
                let cast = spawn_starter_actors(world, scene_order, atlas, tile_size);
                for placement in starter_placements {
                    placement.apply(world);
                }
                if let Some(player) = cast.player {
                    actor_ids.insert(0, player);
                    starter_player = Some((player, cast.player_speed));
                }
            }
            let camera = StarterCamera {
                tile_size,
                bounds,
                projection,
            };
            let mut center = center;
            if diamond || starter_player.is_some() {
                center = camera.initial_center(world, actor_ids.first().copied(), center);
                res.insert(camera);
            }
            res.insert(projection);
            if let Some(own) = own_tilesets {
                res.insert(own);
            }
            world.spawn((Camera2d::new(center),));
            // Point and spot lights glow through the additive PostLights pass, on WebGPU and
            // WebGL2 alike; a spot's glow is bounded by its cone.
            if world.query::<&PointLight2d>().iter().next().is_some()
                || world.query::<&SpotLight>().iter().next().is_some()
            {
                let mut look = LookSettings {
                    quality: LookQuality::Medium,
                    gl_quality_cap: LookQuality::Medium,
                    ..LookSettings::default()
                };
                look.lights.enabled = true;
                res.insert(look);
            }
            // Sound sources and listeners both live on the unprojected game map.
            let listener = projection.to_logical(center);
            res.insert(AudioListener2d::from_xy(listener.x, listener.y));
            if let Some((menu, sounds)) = menu {
                install_font(res);
                scene_menu::install(
                    res,
                    &menu,
                    engine::audio::MenuSounds::new(sounds),
                    "patina-ui",
                );
            }
            match attachments {
                Ok(attachments) if !attachments.is_empty() => {
                    let map = engine::scene_sdk::InstantiatedScene {
                        scene_to_ecs: live.scene_to_ecs.clone(),
                        ecs_to_scene: live.ecs_to_scene.clone(),
                    };
                    start_scripts(
                        world,
                        res,
                        &scripts,
                        &attachments,
                        starter_player,
                        tile_size,
                        (registry.clone(), map, shakes),
                    );
                }
                Ok(_) => {}
                Err(e) => eprintln!("Could not read the scene's scripts: {e}"),
            }
            // The scene stands in a fresh solver, before destructibles stand in it; authored
            // bodies and hinges stand at its first step.
            #[cfg(feature = "dynamic-physics")]
            dynamics::start(world, res);
            // Destructibles stand now, before the scene's first fixed tick, as in Studio's Play
            // and MCP's debug_session; only their art may arrive later.
            #[cfg(feature = "destruction-2d")]
            destruction::start(world, res, destructibles);
            if diamond {
                sprite_startup::begin(world, res);
            }
            res.insert(Cast {
                actors: actor_ids,
                active: 0,
                starter_player,
                #[cfg(not(target_family = "wasm"))]
                ticks: 0,
            });
        }
        Err(e) => eprintln!("Could not instantiate authored scene: {e}"),
    }
    res.remove::<Loading>();
}
/// Painted tile layers drawn from their own tileset images, as Studio draws them, once those
/// images have loaded: their size says where each tile is. Drawing only; never simulation.
struct OwnTilesets {
    /// The scene's tile layers (its entities left out).
    layers: SceneDocument,
    images: std::collections::BTreeMap<String, Handle<engine::assets::ImageAsset>>,
    /// The single painted selection, resolved in stable scene order before loading art.
    surface_owner: Option<Entity>,
}

impl OwnTilesets {
    fn from_doc(doc: &SceneDocument, world: &World, scene_order: &[Entity]) -> Option<Self> {
        if !doc
            .tile_layers
            .iter()
            .any(tilemap::starter::draws_with_own_tileset)
        {
            return None;
        }
        let mut layers = doc.clone();
        layers.entities.clear();
        let surface_owner = scene_order.iter().copied().find(|&id| {
            world
                .get::<&TileSurfaceFilter>(id)
                .is_ok_and(|filter| filter.target == TileFilterTarget::PaintedMap)
        });
        Some(Self {
            layers,
            images: std::collections::BTreeMap::new(),
            surface_owner,
        })
    }

    fn load(mut self, assets: &mut AssetServer) -> Self {
        for layer in &self.layers.tile_layers {
            if tilemap::starter::draws_with_own_tileset(layer)
                && let Some(path) = &layer.tileset_rel_path
            {
                self.images
                    .insert(layer.name.clone(), assets.load_image(path));
            }
        }
        self
    }
}

/// Resolve the authored target onto the one runtime map. Hiding the owner disables
/// the dye, never the map itself. The original component stays on the scene entity.
fn painted_surface(
    world: &World,
    owner: Entity,
) -> Option<(MaterialInstance2d, TileSurfaceFilter)> {
    if world.get::<&Visibility>(owner).is_ok_and(|v| !v.visible)
        || world.get::<&InheritedVisibility>(owner).is_ok_and(|v| !v.0)
    {
        return None;
    }
    let material = world.get::<&MaterialInstance2d>(owner).ok()?;
    let filter = world.get::<&TileSurfaceFilter>(owner).ok()?;
    if filter.target != TileFilterTarget::PaintedMap {
        return None;
    }
    Some((
        (*material).clone(),
        TileSurfaceFilter {
            target: TileFilterTarget::Entity,
            ..(*filter).clone()
        },
    ))
}

#[test]
fn painted_binding_preserves_the_author_and_respects_visibility() {
    let mut world = World::new();
    let material = MaterialInstance2d {
        material: "materials/ink.material.json".into(),
        ..Default::default()
    };
    let selection = TileSurfaceFilter {
        target: TileFilterTarget::PaintedMap,
        layer: "Decor".into(),
        tile_id: 0,
    };
    let owner = world.spawn((material.clone(), selection.clone()));
    let (bound, local) = painted_surface(&world, owner).unwrap();
    assert_eq!(bound, material);
    assert_eq!(local.target, TileFilterTarget::Entity);
    assert!(local.matches("Decor", 0));
    assert!(!local.matches("Ground", 0));
    assert!(!local.matches("Decor", 1));
    assert_eq!(*world.get::<&TileSurfaceFilter>(owner).unwrap(), selection);
    for (visible, inherited) in [(true, false), (false, true)] {
        let hidden = world.spawn((
            material.clone(),
            selection.clone(),
            Visibility { visible },
            InheritedVisibility(inherited),
        ));
        assert!(painted_surface(&world, hidden).is_none());
    }
    let entity = world.spawn((material, local));
    assert!(painted_surface(&world, entity).is_none());
}

/// Draws the [`OwnTilesets`] once every image has loaded, or says why it cannot.
fn spawn_own_tilesets(world: &mut World, res: &mut Resources) {
    let Some(own) = res.get::<OwnTilesets>() else {
        return;
    };
    let Some(assets) = res.get::<AssetServer>() else {
        return;
    };
    let mut sizes = std::collections::BTreeMap::new();
    for (name, image) in &own.images {
        match assets.state(image) {
            engine::assets::AssetLoadState::Loading => return,
            engine::assets::AssetLoadState::Loaded => {
                if let Some(art) = assets.get(image) {
                    sizes.insert(name.clone(), UVec2::new(art.width, art.height));
                }
            }
            state => {
                eprintln!("Could not load the tileset of layer {name}: {state:?}");
            }
        }
    }
    let drawn = tilemap::starter::own_tileset_project(&own.layers, &sizes).and_then(|project| {
        project
            .map(|p| tilemap::starter::own_tileset_tilemap(&own.layers, p, &own.images))
            .transpose()
    });
    match drawn {
        Ok(Some(map)) => {
            if let Some((material, filter)) =
                own.surface_owner.and_then(|id| painted_surface(world, id))
            {
                world.spawn((map, Transform::default(), material, filter));
            } else {
                world.spawn((map, Transform::default()));
            }
        }
        Ok(None) => {}
        Err(e) => eprintln!("Could not draw the painted tiles: {e}"),
    }
    res.remove::<OwnTilesets>();
}

/// Painted tile layers drawn with the starter art, and the Collision layer's solid cells.
struct PaintedTiles {
    project: Option<(tilemap::LdtkProject, tilemap::TilemapConfig)>,
    collision: Option<engine::physics2d::CollisionTiles>,
}

impl PaintedTiles {
    fn from_doc(doc: &SceneDocument) -> Self {
        let project = tilemap::starter::starter_project(doc)
            .and_then(|project| {
                project
                    .map(|p| tilemap::starter::starter_config(doc, &p).map(|config| (p, config)))
                    .transpose()
            })
            .unwrap_or_else(|e| {
                eprintln!("Could not draw the painted tiles: {e}");
                None
            });
        let collision = doc.layer("Collision").and_then(|layer| {
            doc.collision_tiles("Collision", |v| starter::collision_kind(layer, v))
                .filter(|tiles| tiles.occupied_cells().next().is_some())
        });
        Self { project, collision }
    }

    fn spawn(self, world: &mut World, atlas: Option<&Handle<engine::assets::ImageAsset>>) {
        if let (Some((project, config)), Some(atlas)) = (self.project, atlas) {
            // Layers in Studio's order, so an own-tileset map stacks between them as in Studio.
            let mut map = tilemap::Tilemap::new(std::sync::Arc::new(project), config);
            map.set_tileset_image(tilemap::starter::STARTER_TILESET_UID, atlas.clone());
            world.spawn((map, Transform::default()));
        }
        if let Some(tiles) = self.collision {
            world.spawn((TileCollider2d(std::sync::Arc::new(tiles)),));
        }
    }
}

/// The starter atlas stores a sprite offset for a top-left cell origin.
/// In a diamond scene the cell centre itself is the projected pivot. Retain
/// any explicitly authored layer and depth when installing the starter cast.
struct StarterPlacement {
    entity: Entity,
    layer: RenderLayer,
    depth: Option<YSort>,
}

impl StarterPlacement {
    fn apply(self, world: &mut World) {
        if let Ok(mut sprite) = world.get::<&mut engine::render::Sprite>(self.entity)
            && let Some(rect) = sprite.source_rect
        {
            let size = rect.size().as_vec2();
            sprite.pivot = Vec2::new(size.x * 0.5, size.y);
        }
        let _ = world.insert_one(self.entity, self.layer);
        if let Some(depth) = self.depth {
            let _ = world.insert_one(self.entity, depth);
        } else {
            // The generated top-down Y sort would otherwise move the anchor.
            let _ = world.remove_one::<YSort>(self.entity);
        }
    }
}

fn place_diamond_entities(
    world: &mut World,
    doc: &SceneDocument,
    live: &engine::scene_sdk::InstantiatedScene,
) -> Vec<StarterPlacement> {
    let mut starter_placements = Vec::new();
    #[allow(
        clippy::cast_precision_loss,
        reason = "authored tile sides are below 2^24"
    )]
    let size = doc.tile_size.max(1) as f32;
    let foot = starter::game_foot_offset(GridProjection::Isometric2to1, size);
    for id in doc.entities.keys() {
        let entity = live.scene_to_ecs[id];
        let starter = world.get::<&starter::PlayerSpawn>(entity).is_ok()
            || world.get::<&starter::SampleNpc>(entity).is_ok()
            || world.get::<&starter::SampleProp>(entity).is_ok();
        if starter {
            starter_placements.push(StarterPlacement {
                entity,
                layer: world
                    .get::<&RenderLayer>(entity)
                    .map_or(RenderLayer::ACTORS, |l| *l),
                depth: world.get::<&YSort>(entity).ok().map(|s| *s),
            });
        }
        let _ = world.insert_one(
            entity,
            ProjectedEntity2d {
                scene_id: id.0,
                foot_offset: if starter { foot } else { Vec2::ZERO },
            },
        );
    }
    starter_placements
}

fn game_projection(res: &Resources) -> GridProjection {
    res.get::<GridProjection>().copied().unwrap_or_default()
}

/// Camera positions and shake are view pixels. Movement and map bounds stay logical.
struct StarterCamera {
    tile_size: u32,
    bounds: Option<(Vec2, Vec2)>,
    projection: GridProjection,
}

impl StarterCamera {
    fn initial_center(&self, world: &World, actor: Option<Entity>, fallback: Vec2) -> Vec2 {
        if let Some(actor) = actor {
            return self.target(world, actor);
        }
        let center = self.bounds.map_or(fallback, |(min, max)| (min + max) * 0.5);
        self.projection.to_view(center)
    }

    fn target(&self, world: &World, actor: Entity) -> Vec2 {
        let foot = if self.projection == GridProjection::Isometric2to1 {
            world
                .get::<&ProjectedEntity2d>(actor)
                .map_or(Vec2::ZERO, |p| p.foot_offset)
        } else {
            #[allow(
                clippy::cast_precision_loss,
                reason = "authored tile sides are below 2^24"
            )]
            let size = self.tile_size.max(1) as f32;
            starter::foot_offset(size)
        };
        let logical = world
            .get::<&Transform>(actor)
            .map(|t| t.position.truncate() + foot)
            .unwrap_or_default();
        starter::game_camera_center(
            self.projection,
            logical,
            self.bounds,
            Vec2::new(160.0, 90.0),
        )
    }
}

fn follow_camera(world: &mut World, res: &mut Resources) {
    let (Some(camera), Some(cast)) = (res.get::<StarterCamera>(), res.get::<Cast>()) else {
        return;
    };
    let Some(&active) = cast.actors.get(cast.active) else {
        return;
    };
    let target = camera.target(world, active);
    let dt = res.get::<Time>().map_or(0.0, |t| t.delta_secs());
    let alpha = (dt * 8.0).clamp(0.0, 1.0);
    let shake = res.get::<CameraShake>().map_or(Vec2::ZERO, |s| s.0);
    for cam in world.query::<&mut Camera2d>().iter() {
        cam.position = GridProjection::follow_center(cam.position - shake, target, alpha) + shake;
    }
}

fn patrol(world: &mut World, res: &mut Resources) {
    let (Some(camera), Some(time)) = (res.get::<StarterCamera>(), res.get::<Time>()) else {
        return;
    };
    step_starter_npcs(world, camera.tile_size, time.fixed_delta_secs());
}

/// The scene's running scripts and who can be talked to.
struct Scripts {
    play: ScenePlay,
    /// Tweens the scripts play (`patina.play_tween`), through the same shared host as Studio's
    /// Play, on the scene's live entities.
    tweens: engine::scene_sdk::tween::SceneTweens,
    registry: ComponentRegistry,
    map: engine::scene_sdk::InstantiatedScene,
    /// Nanoseconds of fixed time not yet spent on a 20 Hz script tick.
    pending_ns: u64,
    /// Scripted entities by scene ID.
    scripted: Vec<(u64, Entity)>,
    player: Entity,
    tile_size: f32,
    /// The scene's camera shakes, played on the player's camera through the same shared host
    /// as Studio's Play, stepped once per script tick.
    camera: SceneCamera,
}

/// The script shake (world px) last added to the camera, taken back off before the follow so
/// the follow never sees it. Nothing in simulation reads the camera.
#[derive(Default)]
struct CameraShake(Vec2);

/// The dialogue banner: the line on screen, until which script tick, and its entities.
struct Banner {
    line: Option<String>,
    until_tick: u64,
    hint: Option<String>,
    backing: Entity,
    text: Entity,
}

const BANNER_TICKS: u64 = 4 * scene_play::SCRIPT_HZ as u64;
const SCRIPT_TICK_NS: u64 = 1_000_000_000 / scene_play::SCRIPT_HZ as u64;

fn start_scripts(
    world: &mut World,
    res: &mut Resources,
    sources: &std::collections::BTreeMap<String, String>,
    attachments: &[scene_play::Attachment],
    starter_player: Option<(Entity, f32)>,
    tile_size: u32,
    (registry, map, shakes): (
        ComponentRegistry,
        engine::scene_sdk::InstantiatedScene,
        Result<engine::camera::ShakeProfile, String>,
    ),
) {
    // Scene IDs in the document's order.
    let mut scene_ids: Vec<(u64, Entity)> =
        map.scene_to_ecs.iter().map(|(id, e)| (id.0, *e)).collect();
    scene_ids.sort_unstable_by_key(|(id, _)| *id);
    // Only a starter scene has a player to talk to scripts.
    let Some((player, _)) = starter_player else {
        eprintln!("This scene's scripts need a player spawn to talk to");
        return;
    };
    let Some(&(player_id, _)) = scene_ids.iter().find(|(_, e)| *e == player) else {
        return;
    };
    let play = match ScenePlay::start(sources, attachments, player_id) {
        Ok(play) => play,
        Err(e) => {
            eprintln!("Scripts did not start: {e}");
            return;
        }
    };
    let scripted = scene_ids
        .iter()
        .copied()
        .filter(|(id, _)| play.is_scripted(*id))
        .collect();
    install_font(res);
    let assets = res.get_mut::<AssetServer>().unwrap();
    let backing = assets.insert(engine::assets::ImageAsset::solid(
        304,
        34,
        [20, 24, 36, 230],
    ));
    let hidden = Visibility { visible: false };
    let backing = world.spawn((
        engine::render::Sprite::new(backing),
        Transform::default(),
        RenderLayer::VFX,
        hidden,
    ));
    let mut text = Text2d::new("", "patina-ui");
    text.options.max_width = Some(292);
    let text = world.spawn((
        text,
        Transform::default(),
        RenderLayer(RenderLayer::VFX.0 + 1),
        hidden,
    ));
    #[allow(clippy::cast_precision_loss, reason = "tile sizes are far below 2^24")]
    let tile_size = tile_size.max(1) as f32;
    res.insert(Scripts {
        play,
        tweens: engine::scene_sdk::tween::SceneTweens::default(),
        registry,
        map,
        pending_ns: 0,
        scripted,
        player,
        tile_size,
        camera: SceneCamera::with_profile(shakes, player_id)
            .with_reduced_motion(res.get::<ReducedMotion>().map(|motion| motion.0)),
    });
    res.insert(CameraShake::default());
    res.insert(Banner {
        line: None,
        until_tick: 0,
        hint: None,
        backing,
        text,
    });
}

/// The pixel font the dialogue banner uses (printable ASCII, 6 x 10 cells).
fn install_font(res: &mut Resources) {
    const W: usize = 96;
    const H: usize = 60;
    let mut rgba8 = vec![0; W * H * 4];
    for (index, rows) in pixel_glyphs::GLYPHS.iter().enumerate() {
        let cell = index + 1;
        for (y, row) in rows.iter().enumerate() {
            for x in 0..5 {
                if row & (16 >> x) != 0 {
                    let p = 4 * ((cell / 16 * 10 + y) * W + cell % 16 * 6 + x);
                    rgba8[p..p + 4].fill(255);
                }
            }
        }
    }
    let image = res
        .get_mut::<AssetServer>()
        .unwrap()
        .insert(engine::assets::ImageAsset {
            width: 96,
            height: 60,
            rgba8,
        });
    // Glyphs are left-aligned in their cells; each is as wide as its rightmost lit column.
    let mut widths = vec![3]; // space
    widths.extend(pixel_glyphs::GLYPHS.iter().map(|rows| {
        let lit = rows.iter().fold(0u8, |acc, row| acc | row);
        (0..5u32)
            .rev()
            .find(|x| lit & (16 >> x) != 0)
            .map_or(1, |x| x + 1)
    }));
    let Ok(font) = BmFont::fixed_grid(&FixedGridFont {
        page: "patina-ui".into(),
        cell_size: UVec2::new(6, 10),
        columns: 16,
        glyph_widths: Some(widths),
        spacing: 1,
        ..Default::default()
    }) else {
        return;
    };
    if let Some(fonts) = res.get_mut::<Fonts>() {
        fonts.insert("patina-ui", Font::new(font, vec![image]));
    }
}

/// The scripted entity the player can talk to now, if any.
fn in_reach(world: &World, scripts: &Scripts) -> Option<(u64, Entity)> {
    let at = |e: Entity| {
        world
            .get::<&Transform>(e)
            .ok()
            .map(|t| t.position.truncate())
    };
    let player = at(scripts.player)?;
    let near = scene_play::nearest_interactable(
        player,
        scripts
            .scripted
            .iter()
            .filter_map(|&(id, e)| Some((id, at(e)?))),
        scripts.tile_size,
    )?;
    scripts.scripted.iter().copied().find(|(id, _)| *id == near)
}

/// E or Space talks to the nearest scripted entity in reach, on the next script tick.
fn talk(world: &mut World, res: &mut Resources) {
    if scene_menu::is_open(res) {
        return;
    }
    let pressed = res.get::<InputState>().is_some_and(|i| {
        i.key_just_pressed(KeyCode::KeyE)
            || i.key_just_pressed(KeyCode::Space)
            || (game_projection(res) == GridProjection::Isometric2to1
                && res
                    .get::<ActionMap>()
                    .is_some_and(|map| i.action_just_pressed(map, "confirm")))
    });
    let Some(scripts) = res.get::<Scripts>() else {
        return;
    };
    let target = in_reach(world, scripts);
    #[cfg(not(target_family = "wasm"))]
    let tick = scripts.play.ticks();
    let hint = target.map(|(id, e)| format!("E: talk to {}", speaker_name(world, e, id)));
    if let Some(banner) = res.get_mut::<Banner>() {
        banner.hint = hint;
    }
    let Some((id, _)) = target else { return };
    #[cfg(not(target_family = "wasm"))]
    let pressed = pressed
        || res.get_mut::<SmokeInteract>().is_some_and(|smoke| {
            if smoke.remaining == 0 || smoke.last_tick == Some(tick) {
                return false;
            }
            smoke.remaining -= 1;
            smoke.last_tick = Some(tick);
            true
        });
    if pressed {
        res.get_mut::<Scripts>().unwrap().play.interact(id);
    }
}

/// Run the scripts' 20 Hz ticks for this fixed step and show what was said.
fn run_scripts(world: &mut World, res: &mut Resources) {
    let step_ns = res.get::<Time>().map_or(0, |t| {
        u64::try_from(t.fixed_delta().as_nanos()).unwrap_or(u64::MAX)
    });
    let Some(scripts) = res.get_mut::<Scripts>() else {
        return;
    };
    scripts.pending_ns = scripts.pending_ns.saturating_add(step_ns);
    let mut said = Vec::new();
    // Each script tick's destructible hits, landed after the ticks run, in order.
    let mut damage = Vec::new();
    while scripts.pending_ns >= SCRIPT_TICK_NS {
        scripts.pending_ns -= SCRIPT_TICK_NS;
        scripts.play.set_player_cell(scene_play::player_cell(
            world,
            scripts.player,
            scripts.tile_size,
        ));
        let out = scripts.play.step();
        let tick = scripts.play.ticks();
        let hits = engine::script::damage::destruction_damage(&out);
        if !hits.is_empty() {
            damage.push(hits);
        }
        // Tweens advance once per script tick, as in Studio's Play.
        let tweens = engine::script::tween::step(
            &out,
            &mut scripts.tweens,
            &scripts.registry,
            &scripts.map,
            world,
        );
        for shake in scripts.camera.play(&out) {
            report_camera_shake(&shake.to_string());
        }
        for n in engine::script::unplayed::tween_failures(out.tick, tweens.errors)
            .into_iter()
            .chain(engine::script::unplayed::not_played(&out, &scripts.camera))
        {
            report_not_played(&n.to_string());
        }
        said.extend(
            out.dialogue
                .into_iter()
                .map(|cue| (cue.from, cue.text, tick)),
        );
    }
    let mut latest = None;
    for (from, text, tick) in said {
        let speaker = scripts
            .scripted
            .iter()
            .find(|(id, _)| *id == from)
            .map_or_else(
                || format!("Entity #{from}"),
                |&(id, e)| speaker_name(world, e, id),
            );
        let line = format!("{speaker}: {text}");
        #[cfg(not(target_family = "wasm"))]
        println!("PATINA_DIALOGUE {line}");
        #[cfg(target_family = "wasm")]
        engine::log::info!("PATINA_DIALOGUE {line}");
        latest = Some((line, tick));
    }
    for hits in damage {
        land_script_damage(res, hits);
    }
    let Some((line, tick)) = latest else {
        return;
    };
    if let Some(banner) = res.get_mut::<Banner>() {
        banner.line = Some(line);
        banner.until_tick = tick + BANNER_TICKS;
    }
}

/// Print one line about a camera shake a script started (`engine_script::camera`).
fn report_camera_shake(line: &str) {
    #[cfg(not(target_family = "wasm"))]
    println!("PATINA_CAMERA_SHAKE {line}");
    #[cfg(target_family = "wasm")]
    engine::log::info!("PATINA_CAMERA_SHAKE {line}");
}

/// Move the camera by the script shake after the last script tick, as Studio's Play does.
fn shake_camera(world: &mut World, res: &mut Resources) {
    let shown = res
        .get::<Scripts>()
        .map_or(Vec2::ZERO, |s| s.camera.shown());
    let Some(applied) = res.get_mut::<CameraShake>() else {
        return;
    };
    let delta = shown - applied.0;
    applied.0 = shown;
    for cam in world.query::<&mut Camera2d>().iter() {
        cam.position += delta;
    }
}

#[test]
fn exported_sentry_samples_the_dodge_on_the_sweep_and_the_counter_on_interact() {
    use engine::scene_sdk::{InstantiatedScene, SceneEntityId};
    let mut world = World::new();
    let player = world.spawn((Transform::from_xy(-32., 0.),));
    let mut map = InstantiatedScene::default();
    map.scene_to_ecs.insert(SceneEntityId(1), player);
    map.scene_to_ecs
        .insert(SceneEntityId(2), world.spawn((Transform::default(),)));
    let mut res = Resources::new();
    res.insert(AssetServer::default());
    let sentry = scene_play::Attachment {
        entity: 2,
        asset: "sentry.pscript".into(),
        params: Default::default(),
    };
    let source =
        include_str!("../../../tools/distribution/recipes/combat/behaviors/sentry.pscript");
    start_scripts(
        &mut world,
        &mut res,
        &[(sentry.asset.clone(), source.into())].into(),
        &[sentry],
        Some((player, 0.)),
        32,
        (ComponentRegistry::default(), map, Ok(Default::default())),
    );
    let mut step = |x, y, ticks, interact| {
        *world.get::<&mut Transform>(player).unwrap() = Transform::from_xy(x, y);
        let scripts = res.get_mut::<Scripts>().unwrap();
        if interact {
            let (target, _) = in_reach(&world, scripts).unwrap();
            scripts.play.interact(target);
        }
        scripts.pending_ns = SCRIPT_TICK_NS * ticks;
        run_scripts(&mut world, &mut res);
        res.get_mut::<Banner>()
            .unwrap()
            .line
            .take()
            .unwrap_or_default()
    };
    assert!(step(-32., 0., 1, true).contains("Top right flowers"));
    assert!(step(-32., 0., 59, false).is_empty());
    assert!(step(32., -32., 1, false).is_empty());
    assert!(step(32., 0., 1, true).contains("Strike only"));
    assert!(step(32., -32., 1, true).contains("Hit! Bottom right"));
    assert!(step(32., -32., 60, false).is_empty());
    assert!(step(32., 32., 1, true).contains("One heart left"));
}

#[test]
fn exported_player_applies_motion_preference_to_the_view() {
    use engine::scene_sdk::{InstantiatedScene, SceneEntityId};

    for preference in [None, Some(false), Some(true)] {
        let mut world = World::new();
        let player = world.spawn((Transform::default(),));
        let view = world.spawn((Camera2d::new(Vec2::ZERO),));
        let mut map = InstantiatedScene::default();
        map.scene_to_ecs.insert(SceneEntityId(1), player);
        map.scene_to_ecs
            .insert(SceneEntityId(2), world.spawn((Transform::default(),)));
        let mut res = Resources::new();
        res.insert(AssetServer::default());
        if let Some(reduced) = preference {
            res.insert(ReducedMotion(reduced));
        }
        let bell = scene_play::Attachment {
            entity: 2,
            asset: "bell.pscript".into(),
            params: Default::default(),
        };
        let source = r#"object Bell
  on interact(player)
    do patina.camera_shake(to: player, preset: "bump")
  end
end
"#;
        let shakes =
            serde_json::from_str(r#"{"bump":{"kind":"kick","x":[3],"hold_ticks":2}}"#).unwrap();
        start_scripts(
            &mut world,
            &mut res,
            &[(bell.asset.clone(), source.into())].into(),
            &[bell],
            Some((player, 0.)),
            16,
            (ComponentRegistry::default(), map, Ok(shakes)),
        );
        let scripts = res.get_mut::<Scripts>().unwrap();
        let (target, _) = in_reach(&world, scripts).unwrap();
        scripts.play.interact(target);
        scripts.pending_ns = SCRIPT_TICK_NS;
        run_scripts(&mut world, &mut res);
        shake_camera(&mut world, &mut res);
        let expected = if preference == Some(true) {
            Vec2::ZERO
        } else {
            Vec2::new(3., 0.)
        };
        assert_eq!(world.get::<&Camera2d>(view).unwrap().position, expected);
        assert_eq!(res.get::<Scripts>().unwrap().play.ticks(), 1);
    }
}

/// Print one line about a script effect this game did not play (`engine_script::unplayed`).
fn report_not_played(line: &str) {
    #[cfg(not(target_family = "wasm"))]
    println!("PATINA_SCRIPT_NOT_PLAYED {line}");
    #[cfg(target_family = "wasm")]
    engine::log::info!("PATINA_SCRIPT_NOT_PLAYED {line}");
}

/// Print one line of what became of a script's destructible hit (`patina.destruction_damage`).
fn report_damage(line: &str) {
    #[cfg(not(target_family = "wasm"))]
    println!("PATINA_DESTRUCTION_DAMAGE {line}");
    #[cfg(target_family = "wasm")]
    engine::log::info!("PATINA_DESTRUCTION_DAMAGE {line}");
}

/// Land one script tick's destructible hits through the destruction runtime, as Studio's
/// Play does, and report each one.
fn land_script_damage(
    res: &mut Resources,
    hits: Vec<
        Result<engine::script::damage::ScriptDamage, engine::script::damage::MalformedDamage>,
    >,
) {
    let mut wanted = Vec::new();
    for hit in hits {
        match hit {
            Ok(hit) => wanted.push(hit),
            Err(m) => report_damage(&format!(
                "refused code=script.damage_arguments path={} delivery={}: the argument is missing or of the wrong type",
                m.argument, m.delivery_id
            )),
        }
    }
    #[cfg(feature = "destruction-2d")]
    destruction::land_script_damage(res, &wanted);
    #[cfg(not(feature = "destruction-2d"))]
    {
        let _ = res;
        for hit in wanted {
            report_damage(&format!(
                "refused entity={} code=destruction.not_built: this game is built without destruction, so the hit changes nothing",
                hit.entity
            ));
        }
    }
}

/// Keep the banner at the bottom of the view, showing the latest line or the talk hint.
fn draw_banner(world: &mut World, res: &mut Resources) {
    let (Some(banner), Some(scripts)) = (res.get::<Banner>(), res.get::<Scripts>()) else {
        return;
    };
    let line = banner
        .line
        .as_ref()
        .filter(|_| scripts.play.ticks() < banner.until_tick)
        .or(banner.hint.as_ref());
    let camera = world.query::<&Camera2d>().iter().next().map(|c| c.position);
    let Some(camera) = camera else {
        return;
    };
    // The banner stays still while the view shakes.
    let camera = camera - res.get::<CameraShake>().map_or(Vec2::ZERO, |s| s.0);
    // The 320 x 180 view's bottom edge is 90 px below the camera; the banner sits 4 px above it.
    let origin = (camera + Vec2::new(-152.0, 52.0)).round();
    for (entity, offset) in [
        (banner.backing, Vec2::ZERO),
        (banner.text, Vec2::new(6.0, 4.0)),
    ] {
        if let Ok(mut t) = world.get::<&mut Transform>(entity) {
            // The backing is extracted with world sprites. Text glyphs are
            // already laid out in view pixels by the text plugin.
            let pos = if entity == banner.backing {
                game_projection(res).to_logical(origin + offset)
            } else {
                origin + offset
            };
            t.position = pos.extend(0.0);
        }
        if let Ok(mut v) = world.get::<&mut Visibility>(entity) {
            v.visible = line.is_some();
        }
    }
    if let (Some(line), Ok(mut text)) = (line, world.get::<&mut Text2d>(banner.text))
        && text.text != *line
    {
        text.text.clone_from(line);
    }
}

/// Input is in view directions. Convert it once at the controller boundary,
/// preserving analog strength and leaving all physics and scripts in map pixels.
fn actor_movement(res: &Resources) -> Vec2 {
    let projection = game_projection(res);
    #[cfg(not(target_family = "wasm"))]
    if let Some(movement) = res.get::<SmokeMove>() {
        return projection.logical_direction(movement.0.normalize_or_zero());
    }
    let Some(input) = res.get::<InputState>() else {
        return Vec2::ZERO;
    };
    let axis = |positive, negative| {
        f32::from(input.key_pressed(positive)) - f32::from(input.key_pressed(negative))
    };
    let keys = Vec2::new(
        axis(KeyCode::ArrowRight, KeyCode::ArrowLeft) + axis(KeyCode::KeyD, KeyCode::KeyA),
        axis(KeyCode::ArrowDown, KeyCode::ArrowUp) + axis(KeyCode::KeyS, KeyCode::KeyW),
    )
    .normalize_or_zero();
    let direction = if projection == GridProjection::Isometric2to1
        && keys == Vec2::ZERO
        && let Some(map) = res.get::<ActionMap>()
    {
        input.movement_axis(map)
    } else {
        keys
    };
    projection.logical_direction(direction)
}

fn interact(world: &mut World, res: &mut Resources) {
    let movement = actor_movement(res);
    let dt = res.get::<Time>().unwrap().fixed_delta_secs();
    let Some(cast) = res.get_mut::<Cast>() else {
        return;
    };
    #[cfg(not(target_family = "wasm"))]
    {
        cast.ticks = cast.ticks.saturating_add(1);
    }
    if cast.actors.is_empty() {
        return;
    }
    let active_actor = cast.actors[cast.active];
    // Actors with solid hitboxes or colliders move through physics, so walls stop them.
    for (i, &actor) in cast.actors.iter().enumerate() {
        if i != cast.active {
            stop_actor(world, actor);
        }
    }
    let speed = match cast.starter_player {
        Some((player, speed)) if player == active_actor => speed,
        _ => 96.,
    };
    drive_player(world, active_actor, movement * speed, dt);
    let listener_pos = world
        .get::<&Transform>(active_actor)
        .ok()
        .map(|t| (t.position.x, t.position.y));
    if let Some((lx, ly)) = listener_pos {
        res.insert(AudioListener2d::from_xy(lx, ly));
    }
}

fn select_actor(world: &mut World, res: &mut Resources) {
    if scene_menu::is_open(res) {
        return;
    }
    if !res
        .get::<InputState>()
        .is_some_and(|i| i.key_just_pressed(KeyCode::Tab))
    {
        return;
    }
    let Some(cast) = res.get_mut::<Cast>() else {
        return;
    };
    if cast.actors.is_empty() {
        return;
    }
    cast.active = (cast.active + 1) % cast.actors.len();
    let actor = cast.actors[cast.active];
    let position = world
        .get::<&Transform>(actor)
        .ok()
        .map(|t| t.position.truncate());
    if let Some(position) = position {
        let position = match res.get::<StarterCamera>() {
            Some(camera) if camera.projection == GridProjection::Isometric2to1 => {
                camera.target(world, actor)
            }
            _ => position,
        };
        let shake = res.get::<CameraShake>().map_or(Vec2::ZERO, |s| s.0);
        for cam in world.query::<&mut Camera2d>().iter() {
            cam.position = position + shake;
        }
    }
}
/// 2D destruction, in the player built with it (`authored_scene_destruction`, which Studio and
/// MCP export use for scenes with `engine.destructible`). The scene's destructibles stand when
/// it is instantiated, before its first fixed tick, through the same runtime Studio's Play and
/// MCP's `debug_session` run; each is drawn piece by piece from its own art once that loads.
#[cfg(feature = "destruction-2d")]
mod destruction {
    // The smoke hit and report are native-only, like the rest of the smoke flags.
    use engine::assets::{AssetLoadState, EnrolledBytes};
    #[cfg(not(target_family = "wasm"))]
    use engine::destruction::StructureId;
    use engine::destruction2d;
    #[cfg(not(target_family = "wasm"))]
    use engine::destruction2d::Destruction2d;
    use engine::destruction2d::{MAX_STRUCTURE_BYTES, StructureFiles};
    #[cfg(not(target_family = "wasm"))]
    use engine::dynamics::DynamicsWorld;
    use engine::prelude::*;
    use engine::scene_sdk::{SceneDocument, SceneEntityId};
    use std::collections::{BTreeMap, HashMap};

    pub const COMPONENT: &str = "engine.destructible";

    /// Frames to keep looking for destructibles' art. Only drawing waits: the simulation
    /// runs from the first tick whenever the art arrives.
    const ART_WAIT_FRAMES: u32 = 600;

    /// Destructibles whose art has not loaded yet.
    struct WaitingArt {
        ids: BTreeMap<u64, Entity>,
        frames: u32,
    }

    /// The cooked structure files the game carries, loading or loaded, by the path the scene
    /// names.
    struct Structures(BTreeMap<String, Option<Handle<EnrolledBytes>>>);

    /// Request the cooked structure files the scene's destructibles name, once the scene has
    /// loaded; `true` once each has loaded or failed (a destructible whose file failed is
    /// skipped when destruction starts, as `destruction.structure_missing`).
    pub fn structures_loaded(res: &mut Resources) -> bool {
        if !res.contains::<Structures>() {
            let Some(project) = res
                .get::<super::Loading>()
                .and_then(|l| res.get::<AssetServer>()?.get(&l.0))
            else {
                return false;
            };
            let paths: Vec<String> = project
                .scene
                .entities
                .values()
                .filter_map(|r| r.components.get(COMPONENT)?.get("structure")?.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            let manifest = project.manifest.clone();
            let assets = res.get_mut::<AssetServer>().unwrap();
            assets.set_manifest(manifest);
            let limit = usize::try_from(MAX_STRUCTURE_BYTES).unwrap_or(usize::MAX);
            let mut handles = BTreeMap::new();
            for path in paths {
                let handle = match assets.load_enrolled_bytes(&path, limit) {
                    Ok(h) => Some(h),
                    Err(e) => {
                        log::warn!("Cooked structure {path} does not load: {e}");
                        None
                    }
                };
                handles.insert(path, handle);
            }
            res.insert(Structures(handles));
        }
        let (Some(s), Some(assets)) = (res.get::<Structures>(), res.get::<AssetServer>()) else {
            return false;
        };
        // One that failed is reported when destruction skips its destructible.
        s.0.values().all(|h| {
            h.as_ref()
                .is_none_or(|h| !matches!(assets.state(h), AssetLoadState::Loading))
        })
    }

    /// The scene's destructibles, by scene entity ID.
    pub fn ids(
        doc: &SceneDocument,
        live: &HashMap<SceneEntityId, Entity>,
    ) -> BTreeMap<u64, Entity> {
        doc.entities
            .iter()
            .filter(|(_, record)| record.components.contains_key(COMPONENT))
            .map(|(id, _)| (id.0, live[id]))
            .collect()
    }

    /// Destruction's plugins, after the solver's ([`super::dynamics::plugins`]).
    pub fn plugins(app: &mut App) {
        app.add_plugin(destruction2d::Destruction2dPlugin)
            .add_plugin(destruction2d::DestructionSpritesPlugin)
            .add_system(Stage::Update, take_art);
    }

    /// Land one script tick's hits, in order, and report each: the destruction tick and
    /// bonds broken, or the refusal's code, path, expected and got.
    pub fn land_script_damage(res: &mut Resources, hits: &[engine::script::damage::ScriptDamage]) {
        let wanted: Vec<destruction2d::ScriptHit> = hits
            .iter()
            .map(|h| destruction2d::ScriptHit {
                entity: h.entity,
                at_px: h.at_px,
                kind: h.kind.clone(),
                amount_j: h.amount_j,
            })
            .collect();
        let out =
            destruction2d::land_script_hits(res.get_mut::<destruction2d::Destruction2d>(), &wanted);
        for (hit, result) in wanted.iter().zip(out) {
            let head = format!(
                "entity={} at={},{} kind={} amount={}",
                hit.entity, hit.at_px[0], hit.at_px[1], hit.kind, hit.amount_j
            );
            super::report_damage(&match result {
                Ok((tick, events)) => format!(
                    "landed {head} tick={tick} broke={}",
                    events
                        .iter()
                        .filter(|e| matches!(
                            e,
                            engine::destruction::JournalEvent::BondBroken { .. }
                        ))
                        .count()
                ),
                Err(i) => format!(
                    "refused {head} code={} path={} expected={} got={}: {}",
                    i.code, i.path, i.expected, i.got, i.hint
                ),
            });
        }
    }

    /// Stand the scene's destructibles now.
    pub fn start(world: &mut World, res: &mut Resources, ids: BTreeMap<u64, Entity>) {
        // The bytes move out of the asset server, which then lets them go: only the stood
        // structure stays in memory.
        let handles = res.remove::<Structures>().map(|s| s.0).unwrap_or_default();
        let mut carried: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        if let Some(assets) = res.get_mut::<AssetServer>() {
            for (path, handle) in handles {
                let Some(handle) = handle else { continue };
                if let Some(bytes) = assets.get_mut(&handle) {
                    carried.insert(path, std::mem::take(&mut bytes.0));
                }
                assets.release_when_unused(&handle);
            }
        }
        if ids.is_empty() {
            return;
        }
        match destruction2d::start_from(world, res, &ids, StructureFiles::Carried(&carried)) {
            Ok(skipped) => {
                for k in skipped {
                    log::warn!(
                        "Destructible {} does not stand: {} at {} ({}). {}",
                        k.entity,
                        k.code,
                        k.path,
                        k.message,
                        k.hint
                    );
                }
            }
            Err(i) => {
                log::warn!(
                    "Destruction did not start: {}: {} ({})",
                    i.code,
                    i.got,
                    i.hint
                );
                return;
            }
        }
        #[cfg(not(target_family = "wasm"))]
        if let Some(hit) = res.remove::<SmokeHit>()
            && let Some(d) = res.get_mut::<Destruction2d>()
            && let Err(i) = d.hit(StructureId(hit.entity), hit.kind, hit.amount, hit.at_px, 0)
        {
            eprintln!("--smoke-hit refused: {}: {} ({})", i.code, i.got, i.hint);
        }
        res.insert(WaitingArt { ids, frames: 0 });
    }

    /// Draw each destructible piece by piece once its art has loaded.
    fn take_art(world: &mut World, res: &mut Resources) {
        let Some(mut waiting) = res.remove::<WaitingArt>() else {
            return;
        };
        let left = destruction2d::take_loaded_art(world, res, &waiting.ids);
        waiting.frames = waiting.frames.saturating_add(1);
        if left == 0 {
            return;
        }
        if waiting.frames > ART_WAIT_FRAMES {
            log::warn!("{left} destructible(s) never loaded their art; they stand undrawn.");
            return;
        }
        res.insert(waiting);
    }

    /// `--smoke-hit ENTITY,X,Y,KIND,AMOUNT`: hit destructible scene entity `ENTITY` at world
    /// pixel (X, Y) with AMOUNT joules of KIND (`melee`, `explosive`, ...) as it stands.
    #[cfg(not(target_family = "wasm"))]
    pub struct SmokeHit {
        entity: u64,
        at_px: [f32; 2],
        kind: engine::destruction::journal::DamageKind,
        amount: f32,
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn smoke_hit_arg() -> Option<SmokeHit> {
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            if arg == "--smoke-hit" {
                let value = args.next()?;
                let v: Vec<&str> = value.split(',').collect();
                let [entity, x, y, kind, amount] = v.as_slice() else {
                    return None;
                };
                return Some(SmokeHit {
                    entity: entity.parse().ok()?,
                    at_px: [x.parse().ok()?, y.parse().ok()?],
                    kind: serde_json::from_value(serde_json::Value::String((*kind).to_owned()))
                        .ok()?,
                    amount: amount.parse().ok()?,
                });
            }
        }
        None
    }

    /// Whether `limit` of destruction's ticks have run, once it has started.
    #[cfg(not(target_family = "wasm"))]
    pub fn ready(res: &Resources, limit: u64) -> Option<bool> {
        res.get::<Destruction2d>().map(|d| d.tick() >= limit)
    }

    /// The smoke report's destruction fields: the runtime's digest and its sections.
    #[cfg(not(target_family = "wasm"))]
    pub fn report(res: &Resources) -> String {
        let (Some(d), Some(sim)) = (res.get::<Destruction2d>(), res.get::<DynamicsWorld>()) else {
            return " destruction=none".into();
        };
        let (mut intact, mut falling, mut rubble) = (0, 0, 0);
        for s in d.summary() {
            intact += s.intact;
            falling += s.falling;
            rubble += s.rubble;
        }
        format!(
            " destruction={:#018x} destruction_tick={} intact={intact} falling={falling} rubble={rubble}",
            d.digest(sim),
            d.tick()
        )
    }
}

/// Authored dynamic physics, in the players built with the solver: `authored_scene_dynamics`,
/// which Studio and MCP export use for scenes with `engine.rigid_body_2d` or `engine.joint_2d`
/// and no destructibles, and `authored_scene_destruction`. The solver is the one Studio's Play
/// and MCP's `debug_session` step (`DynamicsPlugin`), at the same fixed 60 Hz step, and the
/// transforms it writes back are what the player draws. Scripts reach bodies only as Play's do.
#[cfg(feature = "dynamic-physics")]
mod dynamics {
    use engine::dynamics::{
        BodyKind, DynamicsPlugin, DynamicsWorld, Joint2d, RigidBody2d, Settings,
    };
    use engine::prelude::*;

    /// The scene has authored bodies or hinges, which the player reports on.
    struct Start;

    /// The smoke run's step count, and the report at exactly that many steps.
    #[cfg(not(target_family = "wasm"))]
    pub struct Smoke {
        pub limit: u64,
        /// The bodies and digest at exactly `limit` steps.
        pub at_limit: Option<(u32, u64)>,
    }

    /// The solver, before any plugin that stands bodies in it (destruction's).
    pub fn plugins(app: &mut App) {
        app.add_plugin(DynamicsPlugin::default());
    }

    /// Whether `e` is an actor the player may drive: not a dynamic or fixed body, which the
    /// solver moves (or holds).
    pub fn drivable(world: &World, e: Entity) -> bool {
        world
            .get::<&RigidBody2d>(e)
            .map_or(true, |b| b.kind == BodyKind::Kinematic)
    }

    /// Stand the scene in a fresh solver, as Studio's Play and MCP's `debug_session` do. The
    /// plugin's solver has stepped empty since the first frame, and its broad phase counts those
    /// steps, so keeping it could step the scene unlike Play. Then count the solver's steps from
    /// here, if the scene has authored bodies or hinges.
    pub fn start(world: &mut World, res: &mut Resources) {
        match DynamicsWorld::new(Settings::default()) {
            Ok(sim) => {
                res.insert(sim);
            }
            Err(e) => eprintln!("Could not start the physics solver: {e}"),
        }
        let authored = world.query::<&RigidBody2d>().iter().next().is_some()
            || world.query::<&Joint2d>().iter().next().is_some();
        if authored {
            res.insert(Start);
            // A smoke run of no ticks reports the scene as it stands.
            #[cfg(not(target_family = "wasm"))]
            if let (Some(sim), Some(0)) = (
                res.get::<DynamicsWorld>()
                    .map(|s| (s.body_count(), s.digest())),
                res.get::<Smoke>().map(|s| s.limit),
            ) && let Some(smoke) = res.get_mut::<Smoke>()
            {
                smoke.at_limit = Some(sim);
            }
        }
    }

    /// After every fixed step's solver step (and destruction's): one line each second of
    /// simulated time for the first ten, `PATINA_DYNAMICS steps=N bodies=B digest=0x…`, on the
    /// web as natively, which a check compares with Studio's Play and MCP's `debug_session`
    /// after as many steps (`DynamicsWorld::digest`).
    pub fn report(_: &mut World, res: &mut Resources) {
        let (true, Some(sim)) = (res.contains::<Start>(), res.get::<DynamicsWorld>()) else {
            return;
        };
        let steps = sim.tick;
        let (bodies, digest) = (sim.body_count(), sim.digest());
        if steps > 0 && steps % 60 == 0 && steps <= 600 {
            let line = format!("steps={steps} bodies={bodies} digest={digest:#018x}");
            #[cfg(not(target_family = "wasm"))]
            println!("PATINA_DYNAMICS {line}");
            #[cfg(target_family = "wasm")]
            engine::log::info!("PATINA_DYNAMICS {line}");
        }
        #[cfg(not(target_family = "wasm"))]
        if let Some(smoke) = res.get_mut::<Smoke>()
            && steps == smoke.limit
        {
            smoke.at_limit = Some((bodies, digest));
        }
    }

    /// Whether the smoke run's steps are done, for a scene with authored bodies or hinges.
    #[cfg(not(target_family = "wasm"))]
    pub fn ready(res: &Resources) -> Option<bool> {
        res.contains::<Start>()
            .then(|| res.get::<Smoke>().is_some_and(|s| s.at_limit.is_some()))
    }

    /// The smoke report's dynamics fields, for a scene with authored bodies or hinges.
    #[cfg(not(target_family = "wasm"))]
    pub fn report_fields(res: &Resources) -> String {
        match res.get::<Smoke>() {
            Some(Smoke {
                limit,
                at_limit: Some((bodies, digest)),
            }) if res.contains::<Start>() => {
                format!(" dynamics={digest:#018x} dynamics_steps={limit} bodies={bodies}")
            }
            _ => String::new(),
        }
    }
}

/// Extra evidence for local single-player benchmarks. The regular examples
/// share their unchanged receipt and thresholds in common/frame_budget.rs.
#[cfg(feature = "profiling")]
fn install_player_budget(app: &mut App) {
    use engine::{
        core::profiling::FrameProfiler,
        render::{ExtractedView, RenderFrameStats},
    };
    let mut presented = 0u32;
    app.add_render_system(move |world, res, render| {
        let Some(stats) = render.get::<RenderFrameStats>().filter(|s| s.rendered) else {
            return;
        };
        presented = presented.saturating_add(1);
        // At presentation 125, the shared profiler reads the previous 60
        // completed CPU frames. Log just outside that window, never per tick.
        if !matches!(presented, 64 | 125) {
            return;
        }
        let cast = res.get::<Cast>();
        let camera = world
            .get::<ExtractedView>()
            .map(|v| v.camera.position.to_array());
        let worst = res
            .get::<FrameProfiler>()
            .filter(|_| presented == 125)
            .and_then(|profile| {
                profile
                    .reports()
                    .iter()
                    .max_by_key(|frame| frame.elapsed_ns)
            })
            .map(|frame| {
                serde_json::json!({
                    "frame": frame.frame,
                    "elapsed_ns": frame.elapsed_ns,
                    "fixed_steps": frame.fixed_steps,
                    "omitted": frame.omitted_calls,
                    "largest_scope": frame.systems.iter().max_by_key(|scope| scope.total_ns),
                })
            });
        // Keep the first maximum in completion order, like the raw window's
        // parallel columns. A missing split cannot borrow a neighbour's cost.
        let gpu_worst = render
            .get::<engine::render::Renderer>()
            .filter(|_| presented == 125)
            .and_then(|r| {
                r.gpu_samples()
                    .min_by_key(|s| std::cmp::Reverse(s.duration_ns))
            })
            .map(|sample| {
                let intervals = sample.phase_ns.map(|values| {
                    engine::render::RenderPhase::ORDERED
                        .iter()
                        .zip(values)
                        .map(|(phase, ns)| (format!("{phase:?}"), ns))
                        .collect::<std::collections::BTreeMap<_, _>>()
                });
                serde_json::json!({
                    "submitted_frame":sample.submitted_frame,
                    "elapsed_ns":sample.duration_ns,
                    "readback_gap_frames":sample.readback_gap_frames,
                    "intervals_ns":intervals,
                })
            });
        let marker = serde_json::json!({
            "presented": presented,
            "actors": cast.and_then(|c| u32::try_from(c.actors.len()).ok()),
            "active": cast.is_some_and(|c| c.actors.get(c.active).is_some()),
            "projection": game_projection(res),
            "camera": camera,
            "output_size": stats.output_size.to_array(),
            "sprites_drawn": stats.sprites.drawn,
            "cpu_worst": worst,
            "gpu_worst": gpu_worst,
        });
        engine::log::info!("PATINA_PLAYER_WINDOW {marker}");
    });
    frame_budget::install(
        app,
        env!("CARGO_CRATE_NAME"),
        &["authored.interact", "authored.follow_camera"],
    );
}

pub(crate) fn main() {
    const SIZE: UVec2 = UVec2::new(320, 180);
    let mut app = App::new(AppConfig {
        title: "Patina 2D scene".into(),
        viewport: ViewportConfig {
            internal_size: SIZE,
            ..Default::default()
        },
        ..Default::default()
    });
    #[cfg(not(target_family = "wasm"))]
    let smoke_ticks = smoke_ticks_arg();
    #[cfg(target_family = "wasm")]
    let smoke_ticks: Option<u64> = None;

    if smoke_ticks.is_none() {
        if let Some(reduced) = prefers_reduced_motion() {
            app.resources.insert(ReducedMotion(reduced));
        }
        app.add_plugin(PlatformPlugin {
            window: WindowConfig {
                initial_size: SIZE * 3,
                ..Default::default()
            },
        });
    }
    app.add_plugin(AssetPlugin {
        base_dir: asset_base_dir(),
    })
    .add_plugin(InputPlugin);
    if smoke_ticks.is_none() {
        app.add_plugin(RenderPlugin::default());
    }
    app.add_plugin(ParticlePlugin)
        .add_plugin(Rig2dPlugin)
        .add_plugin(SplineTerrain2dPlugin)
        .add_plugin(AudioPlugin {
            settings: AudioSettings {
                enabled: smoke_ticks.is_none(),
                ..AudioSettings::default()
            },
        })
        .add_plugin(TilemapPlugin)
        .add_plugin(TextPlugin)
        .add_plugin(UiPlugin)
        .add_plugin(engine::render::material::MaterialPlugin)
        .add_plugin(SpriteAnimationPlugin)
        .add_plugin(Physics2dPlugin)
        .add_system(
            Stage::FixedPostUpdate,
            starter::platformer::resolve_contacts,
        )
        .add_system(Stage::Startup, begin)
        // After input and native sprite binding, before this frame's fixed steps.
        .add_system(Stage::PreUpdate, sprite_startup::controls)
        .add_system(Stage::Update, load)
        .add_system(Stage::Update, spawn_own_tilesets)
        .add_system(Stage::Update, select_actor)
        .add_named_system(Stage::Update, "authored.follow_camera", follow_camera)
        .add_system(Stage::Update, shake_camera)
        .add_system(Stage::Update, talk)
        .add_system(Stage::Update, draw_banner)
        // After the UI's update, which reports the menu's pressed buttons.
        .add_system(Stage::Update, scene_menu::pages)
        .add_system(Stage::FixedUpdate, run_scripts)
        .add_named_system(Stage::FixedUpdate, "authored.interact", interact)
        .add_system(Stage::FixedUpdate, patrol);
    #[cfg(feature = "dynamic-physics")]
    dynamics::plugins(&mut app);
    #[cfg(feature = "destruction-2d")]
    destruction::plugins(&mut app);
    #[cfg(feature = "dynamic-physics")]
    app.add_system(Stage::FixedUpdate, dynamics::report);
    #[cfg(feature = "profiling")]
    if smoke_ticks.is_none() {
        install_player_budget(&mut app);
    }
    #[cfg(not(target_family = "wasm"))]
    if let Some(limit) = smoke_ticks {
        #[cfg(feature = "dynamic-physics")]
        app.resources.insert(dynamics::Smoke {
            limit,
            at_limit: None,
        });
        // A liveness guard, not a speed gate: the hosted macOS runner ran the destruction wall at
        // about 28 ms a frame, 539 of 600 ticks in 15 s, so the deadline leaves room for that.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        match smoke_move_arg() {
            Ok(Some(direction)) => {
                app.resources.insert(SmokeMove(direction));
            }
            Ok(None) => {}
            Err(error) => {
                eprintln!("{error}");
                std::process::exit(2);
            }
        }
        let talks = std::env::args().filter(|a| a == "--smoke-interact").count();
        if talks != 0 {
            let Ok(remaining) = u64::try_from(talks) else {
                eprintln!("Too many --smoke-interact arguments");
                std::process::exit(2);
            };
            app.resources.insert(SmokeInteract {
                remaining,
                last_tick: None,
            });
        }
        if std::env::args().any(|a| a == "--smoke-menu") {
            app.resources
                .insert(scene_menu::SmokeMenu { frames_open: 0 });
        }
        #[cfg(feature = "destruction-2d")]
        if let Some(hit) = destruction::smoke_hit_arg() {
            app.resources.insert(hit);
        }
        app.run_startup_if_needed();
        let mut frames: u64 = 0;
        loop {
            app.tick_frame_with_dt(std::time::Duration::from_millis(17));
            frames = frames.saturating_add(1);
            if let Some(failure) = app.resources.get::<sprite_startup::Failure>() {
                eprintln!("{}", failure.0);
                std::process::exit(1);
            }
            let ready = app
                .resources
                .get::<Cast>()
                .is_some_and(|c| c.ticks >= limit);
            // A scene with authored bodies reports after `limit` of the solver's steps since it
            // stood, and a destructible scene after `limit` of destruction's own ticks, so the
            // report does not depend on how long its art took to load.
            #[cfg(feature = "dynamic-physics")]
            let ready = dynamics::ready(&app.resources).unwrap_or(ready);
            #[cfg(feature = "destruction-2d")]
            let ready = destruction::ready(&app.resources, limit).unwrap_or(ready);
            if ready {
                let hitboxes: usize = app
                    .world
                    .query::<&ColliderParts2d>()
                    .iter()
                    .map(|p| p.0.len())
                    .sum();
                let tilemaps = app.world.query::<&Tilemap>().iter().count();
                let tile_colliders = app.world.query::<&TileCollider2d>().iter().count();
                let actors = app.resources.get::<Cast>().map_or(0, |c| c.actors.len());
                let player = app
                    .resources
                    .get::<Cast>()
                    .and_then(|c| match game_projection(&app.resources) {
                        GridProjection::Isometric2to1 => c.actors.get(c.active).copied(),
                        GridProjection::Orthogonal => c.starter_player.map(|(player, _)| player),
                    })
                    .and_then(|p| app.world.get::<&Transform>(p).ok().map(|t| t.position))
                    .map_or_else(|| "none".to_owned(), |p| format!("{},{}", p.x, p.y));
                let sprites = app.world.query::<&engine::render::Sprite>().iter().count();
                let particles = app
                    .resources
                    .get::<engine::render::particles::ParticleSystem>()
                    .map_or(0, |s| s.live_count());
                // A destructible scene reports once its ticks are done, whatever else it has.
                #[cfg(feature = "destruction-2d")]
                let destruction_done = destruction::ready(&app.resources, limit).is_some();
                #[cfg(not(feature = "destruction-2d"))]
                let destruction_done = false;
                #[cfg(feature = "dynamic-physics")]
                let dynamics_done = dynamics::ready(&app.resources).is_some();
                #[cfg(not(feature = "dynamic-physics"))]
                let dynamics_done = false;
                if destruction_done
                    || dynamics_done
                    || (hitboxes > 0 && tilemaps > 0)
                    || app.resources.get::<Cast>().is_some_and(|c| {
                        // Starter actors have their collision shapes on spawn. Waiting for
                        // imported sprite hitboxes here walks a starter 120 ticks too far.
                        (c.starter_player.is_some()
                            && c.actors.len() == 1
                            && app.resources.get::<OwnTilesets>().is_none())
                            || c.ticks
                                .checked_sub(limit)
                                .is_some_and(|elapsed| elapsed >= 120)
                    })
                {
                    // Where each scripted entity ended up, so tweens can be checked.
                    if let Some(scripts) = app.resources.get::<Scripts>() {
                        for &(id, e) in &scripts.scripted {
                            if let Ok(t) = app.world.get::<&Transform>(e) {
                                println!(
                                    "PATINA_SCRIPTED entity={id} at={},{}",
                                    t.position.x, t.position.y
                                );
                            }
                        }
                    }
                    #[cfg(not(feature = "destruction-2d"))]
                    let destruction = "";
                    #[cfg(feature = "destruction-2d")]
                    let destruction = destruction::report(&app.resources);
                    #[cfg(not(feature = "dynamic-physics"))]
                    let dynamics = "";
                    #[cfg(feature = "dynamic-physics")]
                    let dynamics = dynamics::report_fields(&app.resources);
                    let point_lights = app.world.query::<&PointLight2d>().iter().count();
                    let spot_lights = app.world.query::<&SpotLight>().iter().count();
                    println!(
                        "PATINA_AUTHORED_SCENE_READY actors={actors} hitboxes={hitboxes} tilemaps={tilemaps} tile_colliders={tile_colliders} particles={particles} sprites={sprites} player={player} point_lights={point_lights} spot_lights={spot_lights}{destruction}{dynamics}"
                    );
                    return;
                }
            }
            if std::time::Instant::now() >= deadline {
                eprintln!("Timed out waiting for authored scene assets and hitboxes to load");
                // How far it got, so a timeout on a machine nobody can log into says why.
                let ticks = app
                    .resources
                    .get::<Cast>()
                    .map_or_else(|| "none".to_owned(), |c| c.ticks.to_string());
                #[cfg(feature = "destruction-2d")]
                let destruction = app
                    .resources
                    .get::<engine::destruction2d::Destruction2d>()
                    .map_or_else(|| "not started".to_owned(), |d| d.tick().to_string());
                #[cfg(not(feature = "destruction-2d"))]
                let destruction = "not built in";
                eprintln!(
                    "after {frames} frames: scene ticks {ticks} of {limit}, destruction ticks {destruction}"
                );
                std::process::exit(1);
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
    app.run();
}
