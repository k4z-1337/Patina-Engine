#![cfg(all(feature = "scene", feature = "tilemap", not(target_family = "wasm")))]

use engine::{
    assets::{AssetManifest, AssetPlugin, AssetServer},
    camera::{CameraCommand, CameraRig, StampedCommand},
    core::{App, AppConfig, Color, ViewportConfig},
    ecs::Name,
    render::{Camera2d, CameraRigComponent},
    scene_sdk::{EntityRecord, PrefabDocument, SceneDocument},
    streaming::{AreaBounds, AreaState, AreaStreamer, AreaStreamingPlugin},
    tilemap::Tilemap,
};
use glam::{UVec2, Vec2, Vec3};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

struct Fixture(PathBuf);
impl Fixture {
    fn new(name: &str) -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("stream-{name}-{}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn write(&self, name: &str, data: impl AsRef<[u8]>) {
        fs::write(self.0.join(name), data).unwrap();
    }
    fn setup(&self, manifest: AssetManifest) -> App {
        let mut app = App::new(AppConfig::default());
        app.add_plugin(AssetPlugin {
            base_dir: self.0.to_string_lossy().into_owned(),
        });
        app.resources
            .get_mut::<AssetServer>()
            .unwrap()
            .set_manifest(manifest);
        app.insert_resource(ViewportConfig {
            internal_size: UVec2::splat(16),
            clear_color: Color::BLACK,
            ..Default::default()
        });
        let regions = [
            ("west", -50.0, 20.0),
            ("east", 40.0, 90.0),
            ("far", 120.0, 170.0),
        ]
        .into_iter()
        .map(|(name, min, max)| {
            (
                name.to_owned(),
                AreaBounds::new(Vec2::new(min, -30.0), Vec2::new(max, 30.0)).unwrap(),
            )
        })
        .collect();
        app.add_plugin(AreaStreamingPlugin::new(regions, 4.0, 16.0).unwrap());
        app
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
fn frame(app: &mut App) {
    app.tick_frame_with_dt(Duration::from_millis(17));
}
fn status<'a>(app: &'a App, name: &str) -> &'a AreaState {
    app.resources
        .get::<AreaStreamer>()
        .unwrap()
        .state(name)
        .unwrap()
}
fn scene(prefab: Option<&str>, name: &str) -> SceneDocument {
    let mut doc = SceneDocument::new_template("room", 16);
    let id = doc.allocate_entity_id();
    let components = if prefab.is_some() {
        BTreeMap::new()
    } else {
        BTreeMap::from([("engine.name".into(), json!({"value":name}))])
    };
    doc.entities.insert(
        id,
        EntityRecord {
            extra: Default::default(),
            id,
            prefab: prefab.map(str::to_owned),
            components,
        },
    );
    doc
}
fn bundle(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| s.to_string()).collect()
}

#[test]
fn prefetches_on_the_rig_and_evicts_region_entities_chunks_and_orphan_assets() {
    let dir = Fixture::new("traverse");
    let prefab = PrefabDocument::new("tree", "Tree", "Props")
        .with_component("engine.name", json!({"value":"west oak"}));
    prefab
        .save_to_path(&dir.0.join("tree.prefab.json"))
        .unwrap();
    dir.write(
        "west.scene.json",
        scene(Some("tree"), "").to_json_pretty().unwrap(),
    );
    dir.write(
        "east.scene.json",
        scene(None, "east gate").to_json_pretty().unwrap(),
    );
    dir.write(
        "west.ldtk",
        include_bytes!("../../engine_tilemap/tests/fixtures/small.ldtk"),
    );
    dir.write(
        "terrain.hash.png",
        include_bytes!("../../engine_scene/assets/starter/signpost.png"),
    );
    let mut manifest = AssetManifest::default();
    manifest
        .files
        .insert("terrain.png".into(), "terrain.hash.png".into());
    manifest.bundles.insert(
        "west".into(),
        bundle(&["west.scene.json", "tree.prefab.json", "west.ldtk"]),
    );
    manifest
        .bundles
        .insert("east".into(), bundle(&["east.scene.json", "terrain.png"]));
    manifest.bundles.insert("far".into(), vec![]);
    let mut app = dir.setup(manifest);
    let e = app.world.spawn((Camera2d::default(),));
    frame(&mut app);
    assert_eq!(status(&app, "west"), &AreaState::Loading);
    frame(&mut app);
    assert_eq!(status(&app, "west"), &AreaState::Loading); // dependency discovered from the map
    frame(&mut app);
    assert_eq!(status(&app, "west"), &AreaState::Active);
    assert_eq!(status(&app, "east"), &AreaState::Dormant);
    let west_entities = app
        .resources
        .get::<AreaStreamer>()
        .unwrap()
        .entities("west")
        .unwrap()
        .to_vec();
    assert_eq!(west_entities.len(), 2);
    assert_eq!(app.world.query::<&Tilemap>().iter().count(), 1);
    assert_eq!(
        app.world.query::<&Name>().iter().next().unwrap().0,
        "west oak"
    );
    let tiles = app
        .resources
        .get_mut::<AssetServer>()
        .unwrap()
        .load_image("terrain.png");
    let initial_id = tiles.id();
    // The camera stays west; only the rig's projected focus points east.
    let mut rig = CameraRig::default();
    rig.command(StampedCommand::now(CameraCommand::Cut {
        focus: Vec3::new(58.0, 8.0, 8.0),
    }));
    app.world.insert_one(e, CameraRigComponent(rig)).unwrap();
    frame(&mut app);
    frame(&mut app);
    assert_eq!(status(&app, "east"), &AreaState::Active);
    assert_eq!(status(&app, "west"), &AreaState::Active);
    app.world.remove_one::<CameraRigComponent>(e).unwrap();
    app.world.get::<&mut Camera2d>(e).unwrap().position = Vec2::new(58.0, 0.0);
    frame(&mut app);
    assert_eq!(status(&app, "west"), &AreaState::Dormant);
    assert!(west_entities.iter().all(|&e| !app.world.contains(e)));
    assert_eq!(app.world.query::<&Tilemap>().iter().count(), 0);
    app.world.get::<&mut Camera2d>(e).unwrap().position = Vec2::new(140.0, 0.0);
    frame(&mut app);
    frame(&mut app);
    assert_eq!(status(&app, "east"), &AreaState::Dormant);
    assert!(
        app.resources
            .get::<AssetServer>()
            .unwrap()
            .get(&tiles)
            .is_some()
    );
    drop(tiles);
    frame(&mut app);
    let next = app
        .resources
        .get_mut::<AssetServer>()
        .unwrap()
        .load_image("terrain.png");
    assert_ne!(next.id(), initial_id);
}

#[test]
fn failed_incoming_scene_rolls_back_keeps_previous_area_and_can_retry() {
    let dir = Fixture::new("rollback");
    dir.write(
        "west.scene.json",
        scene(None, "west sentinel").to_json_pretty().unwrap(),
    );
    let mut invalid = scene(None, "must roll back");
    let id = invalid.allocate_entity_id();
    invalid.entities.insert(
        id,
        EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            components: BTreeMap::from([("unknown".into(), json!({}))]),
        },
    );
    dir.write("broken.scene.json", invalid.to_json_pretty().unwrap());
    let mut manifest = AssetManifest::default();
    manifest
        .bundles
        .insert("west".into(), bundle(&["west.scene.json"]));
    manifest
        .bundles
        .insert("east".into(), bundle(&["broken.scene.json"]));
    manifest
        .bundles
        .insert("far".into(), bundle(&["missing.scene.json"]));
    let mut app = dir.setup(manifest);
    app.insert_resource(Camera2d::default());
    frame(&mut app);
    frame(&mut app);
    assert_eq!(app.world.len(), 1);
    app.resources.get_mut::<Camera2d>().unwrap().position.x = 58.0;
    frame(&mut app);
    frame(&mut app);
    assert!(
        matches!(status(&app,"east"),AreaState::Failed(message) if message.contains("unknown"))
    );
    assert_eq!(status(&app, "west"), &AreaState::Active);
    assert_eq!(app.world.len(), 1);
    app.resources.get_mut::<Camera2d>().unwrap().position.x = 140.0;
    frame(&mut app);
    frame(&mut app);
    assert!(matches!(status(&app, "far"), AreaState::Failed(_)));
    assert_eq!(status(&app, "west"), &AreaState::Active);
    dir.write(
        "missing.scene.json",
        scene(None, "far gate").to_json_pretty().unwrap(),
    );
    app.resources
        .get_mut::<AreaStreamer>()
        .unwrap()
        .retry("far");
    for _ in 0..4 {
        frame(&mut app);
    }
    assert_eq!(status(&app, "far"), &AreaState::Active);
    assert_eq!(status(&app, "west"), &AreaState::Dormant);
    assert_eq!(app.world.len(), 1);
    assert_eq!(
        app.world.query::<&Name>().iter().next().unwrap().0,
        "far gate"
    );
}

/// A 3D map fails when it is read, not when its area starts, so retrying one area reads the
/// repaired file even while another area still holds the refused one.
#[test]
fn a_3d_map_two_areas_share_is_refused_at_decode_and_a_retry_reads_the_repair() {
    let dir = Fixture::new("space");
    let sky = SceneDocument::new_3d("Sky").to_json_pretty().unwrap();
    dir.write("sky.3d.json", sky);
    let mut manifest = AssetManifest::default();
    let file = |to: &str| ("sky.scene.json".to_owned(), to.to_owned());
    manifest.files.extend([file("sky.3d.json")]);
    for area in ["west", "east"] {
        manifest
            .bundles
            .insert(area.into(), bundle(&["sky.scene.json"]));
    }
    let mut app = dir.setup(manifest.clone());
    app.insert_resource(Camera2d::default());
    app.resources.get_mut::<Camera2d>().unwrap().position.x = 30.0;
    let refused = |app: &App, area: &str| matches!(status(app, area), AreaState::Failed(why) if why.contains("scene_space_unsupported"));
    for _ in 0..3 {
        frame(&mut app);
    }
    assert!(refused(&app, "west") && refused(&app, "east"));
    // A new file under the same name, as a web build ships one, so no file watcher reloads it.
    dir.write(
        "sky.2d.json",
        scene(None, "sky gate").to_json_pretty().unwrap(),
    );
    manifest.files.extend([file("sky.2d.json")]);
    app.resources
        .get_mut::<AssetServer>()
        .unwrap()
        .set_manifest(manifest);
    app.resources
        .get_mut::<AreaStreamer>()
        .unwrap()
        .retry("west");
    for _ in 0..4 {
        frame(&mut app);
    }
    assert_eq!(status(&app, "west"), &AreaState::Active);
    assert!(refused(&app, "east"), "east was not retried");
}

#[test]
fn shared_ldtk_header_streams_only_the_selected_external_level() {
    let dir = Fixture::new("external");
    let mut header: serde_json::Value = serde_json::from_str(include_str!(
        "../../engine_tilemap/tests/fixtures/small.ldtk"
    ))
    .unwrap();
    header["externalLevels"] = json!(true);
    for (i, level) in header["levels"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        if i == 0 {
            dir.write("west.level.hash", level.to_string());
            // Point the east manifest member at the wrong level. This must fail closed.
            dir.write("east.level.hash", level.to_string());
        }
        level["layerInstances"] = serde_json::Value::Null;
        level["externalRelPath"] = json!(if i == 0 { "west.ldtkl" } else { "east.ldtkl" });
    }
    dir.write("world.ldtk", header.to_string());
    dir.write(
        "terrain.png",
        include_bytes!("../../engine_scene/assets/starter/signpost.png"),
    );
    let mut manifest = AssetManifest::default();
    manifest
        .files
        .insert("west.ldtkl".into(), "west.level.hash".into());
    manifest
        .files
        .insert("east.ldtkl".into(), "east.level.hash".into());
    manifest
        .bundles
        .insert("west".into(), bundle(&["world.ldtk", "west.ldtkl"]));
    manifest
        .bundles
        .insert("east".into(), bundle(&["world.ldtk", "east.ldtkl"]));
    let mut app = dir.setup(manifest);
    app.insert_resource(Camera2d::default());
    for _ in 0..5 {
        frame(&mut app);
    }
    assert_eq!(status(&app, "west"), &AreaState::Active);
    {
        let mut q = app.world.query::<&Tilemap>();
        let map = q.iter().next().unwrap();
        assert_eq!(map.project().levels().count(), 1);
        assert_eq!(
            map.project().level("Level_0").unwrap().world_position,
            glam::ivec2(-16, -8)
        );
        assert!(!map.layers().is_empty());
    }
    app.resources.get_mut::<Camera2d>().unwrap().position.x = 58.0;
    for _ in 0..4 {
        frame(&mut app);
    }
    assert!(
        matches!(status(&app,"east"),AreaState::Failed(err) if err.contains("does not match Level_1"))
    );
    assert_eq!(status(&app, "west"), &AreaState::Active);
}

#[test]
fn streamed_ldtk_and_studio_terrain_participate_in_fixed_collision_and_leave_with_the_area() {
    use engine::physics2d::{Aabb2d, ColliderId, CollisionKind, CollisionWorld2d, Physics2dPlugin};
    use engine::streaming::AreaCollisionRules;
    let dir = Fixture::new("terrain");
    dir.write(
        "west.ldtk",
        include_bytes!("../../engine_tilemap/tests/fixtures/small.ldtk"),
    );
    dir.write(
        "terrain.png",
        include_bytes!("../../engine_scene/assets/starter/signpost.png"),
    );
    let mut east = SceneDocument::new_template("east", 8);
    east.layer_mut("Collision")
        .unwrap()
        .set_tile(glam::IVec2::new(6, 0), 2)
        .unwrap();
    dir.write("east.scene.json", east.to_json_pretty().unwrap());
    let mut manifest = AssetManifest::default();
    manifest
        .bundles
        .insert("west".into(), bundle(&["west.ldtk"]));
    manifest
        .bundles
        .insert("east".into(), bundle(&["east.scene.json"]));
    let mut app = dir.setup(manifest);
    app.add_plugin(Physics2dPlugin);
    app.resources
        .get_mut::<AreaCollisionRules>()
        .unwrap()
        .set_layer(
            "Collision",
            [(1, CollisionKind::Solid), (2, CollisionKind::Sensor)],
        );
    let camera = app.world.spawn((Camera2d::default(),));
    for _ in 0..4 {
        frame(&mut app);
    }
    let query = |x: f32, y: f32| Aabb2d::new(Vec2::new(x, y), Vec2::new(x + 1., y + 1.)).unwrap();
    let space = app.resources.get::<CollisionWorld2d>().unwrap();
    let hit = space
        .raycast(
            Vec2::new(-20., -4.),
            Vec2::new(0., -4.),
            Some(CollisionKind::Solid),
            None,
        )
        .unwrap();
    let ColliderId::EntityTile { entity: west, .. } = hit.collider else {
        panic!("expected streamed field");
    };
    assert_eq!(hit.fraction, 0.2);
    assert!(
        space
            .raycast(
                Vec2::new(-20., -4.),
                Vec2::new(0., -4.),
                Some(CollisionKind::Solid),
                Some(west)
            )
            .is_none()
    );
    assert_eq!(
        space
            .overlap(query(9., -4.), Some(CollisionKind::Sensor))
            .len(),
        1
    );
    app.world.get::<&mut Camera2d>(camera).unwrap().position = Vec2::new(51., 2.);
    for _ in 0..4 {
        frame(&mut app);
    }
    let space = app.resources.get::<CollisionWorld2d>().unwrap();
    assert!(!app.world.contains(west));
    assert!(space.overlap(query(-15., -4.), None).is_empty());
    assert!(space.overlap(query(9., -4.), None).is_empty());
    assert!(matches!(
        space
            .overlap(query(50., 2.), Some(CollisionKind::Sensor))
            .as_slice(),
        [ColliderId::EntityTile { .. }]
    ));
    assert!(
        space
            .overlap(query(50., 2.), Some(CollisionKind::Solid))
            .is_empty()
    );
}

#[test]
fn saved_paint_layers_resolve_scene_relative_atlases_extract_in_order_and_render() {
    use engine::core::Resources;
    use engine::render::{ExtractedSprites, extract_sprites};
    use engine::streaming::SceneTileAtlases;
    use engine::tilemap::extract_tilemaps;
    let dir = Fixture::new("painted");
    fs::create_dir_all(dir.0.join("scenes")).unwrap();
    let mut doc = SceneDocument::new_template("garden", 2);
    let ground = doc.layer_mut("Ground").unwrap();
    ground.tileset_rel_path = Some("../art/tiles.png".into());
    ground.px_offset = [1, 2];
    for (x, tile) in [(-1, 2), (0, 1), (1, 2)] {
        ground.set_tile(glam::IVec2::new(x, 0), tile).unwrap();
    }
    ground.set_tile(glam::IVec2::new(0, 1), 1).unwrap();
    let decor = doc.layer_mut("Decor").unwrap();
    decor.set_tile(glam::IVec2::new(0, 0), 2).unwrap();
    decor.px_offset = [1, 2];
    decor.elevation = 0.5;
    doc.save_to_path(&dir.0.join("scenes/garden.scene.json"))
        .unwrap();
    dir.write(
        "atlas.hash.png",
        include_bytes!("fixtures/studio_tiles.png"),
    );
    let mut manifest = AssetManifest::default();
    manifest
        .bundles
        .insert("west".into(), bundle(&["scenes/garden.scene.json"]));
    manifest
        .files
        .insert("art/tiles.png".into(), "atlas.hash.png".into());
    let mut app = dir.setup(manifest);
    app.resources
        .get_mut::<SceneTileAtlases>()
        .unwrap()
        .0
        .insert("Decor".into(), "art/tiles.png".into());
    app.world.spawn((Camera2d::new(Vec2::splat(8.)),));
    for _ in 0..4 {
        frame(&mut app);
    }
    assert_eq!(status(&app, "west"), &AreaState::Active);
    let tilemap = app.world.query::<&Tilemap>().iter().next().unwrap().clone();
    assert_eq!(
        tilemap
            .layers()
            .iter()
            .map(|l| (&*l.identifier, l.settings.elevation))
            .collect::<Vec<_>>(),
        [("Ground", 0.), ("Decor", 0.5)]
    );
    assert_eq!(tilemap.chunk_count(), 3); // negative Ground chunk + nonnegative Ground and Decor
    assert_eq!(tilemap.tileset_image(1), tilemap.tileset_image(2)); // both resolve to the same hashed asset
    let mut rw = Resources::new();
    extract_sprites(&app.world, &app.resources, &mut rw);
    extract_tilemaps(&app.world, &app.resources, &mut rw);
    assert_eq!(rw.get::<ExtractedSprites>().unwrap().sprites.len(), 5);
    // GPU CI asks for the pixel half: `PATINA_EXPECT_GPU_BACKEND` is present, or
    // `ENGINE_GPU_TESTS` is `1`/`true` (any case, as the GPU crates' build scripts read it).
    // Then a missing adapter or the wrong backend fails. CPU runs still cover discovery,
    // extraction, sort order, sparse chunks, and manifest deduplication.
    let expected = std::env::var_os("PATINA_EXPECT_GPU_BACKEND").map(|raw| {
        let raw = raw.into_string().unwrap_or_else(|raw| {
            panic!("PATINA_EXPECT_GPU_BACKEND={raw:?} is not UTF-8; name vulkan or gl")
        });
        let name = raw.trim().to_ascii_lowercase();
        assert!(
            !name.is_empty(),
            "PATINA_EXPECT_GPU_BACKEND={raw:?} is set but blank; name vulkan or gl"
        );
        name
    });
    let gpu_tests = std::env::var("ENGINE_GPU_TESTS").ok();
    let requested = expected.is_some()
        || gpu_tests
            .as_deref()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    if requested {
        use engine::render::{
            ExternalTarget, GpuContext, RenderTarget, Renderer, read_texture_rgba8,
        };
        let backend = expected
            .clone()
            .or_else(|| {
                std::env::var("WGPU_BACKEND")
                    .ok()
                    .map(|v| v.trim().to_ascii_lowercase())
                    .filter(|v| !v.is_empty())
            })
            .unwrap_or_else(|| {
                panic!(
                    "GPU pixel half requested (ENGINE_GPU_TESTS={gpu_tests:?}) but no backend is \
                     named: set PATINA_EXPECT_GPU_BACKEND and WGPU_BACKEND to vulkan or gl"
                )
            });
        let gpu = GpuContext::new_headless_blocking(&Default::default()).unwrap_or_else(|e| {
            panic!(
                "GPU pixel half requested (PATINA_EXPECT_GPU_BACKEND={expected:?}, \
                 ENGINE_GPU_TESTS={gpu_tests:?}): expected a {backend:?} adapter but got none: {e}"
            )
        });
        assert!(
            gpu.backend().to_str().eq_ignore_ascii_case(&backend),
            "the GPU pixel half expected backend {backend:?} but wgpu picked {:?}; set \
             PATINA_EXPECT_GPU_BACKEND and WGPU_BACKEND to the same backend, exactly vulkan or gl",
            gpu.backend()
        );
        let viewport = app.resources.get::<ViewportConfig>().unwrap();
        let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("studio_painted_tiles"),
            size: wgpu::Extent3d {
                width: 16,
                height: 16,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = RenderTarget::External(ExternalTarget {
            view: tex.create_view(&Default::default()),
            size: UVec2::splat(16),
            format: tex.format(),
        });
        let mut renderer = Renderer::new(gpu, None, viewport);
        renderer.render_frame(&rw, &app.resources, &target);
        let bytes = read_texture_rgba8(renderer.gpu(), &tex).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                let expected = if (2..4).contains(&y) && x < 5 {
                    [16, 155, 72, 255]
                } else if (4..6).contains(&y) && (1..3).contains(&x) {
                    [204, 34, 68, 255]
                } else {
                    [0, 0, 0, 255]
                };
                assert_eq!(
                    &bytes[(y * 16 + x) * 4..(y * 16 + x + 1) * 4],
                    &expected,
                    "screen ({x},{y})"
                );
            }
        }
    } else {
        eprintln!("skipped: GPU checks not requested (ENGINE_GPU_TESTS unset)");
    }
}

#[cfg(feature = "save")]
#[test]
fn unload_reload_and_cold_import_keep_stable_entities_across_scene_file_renames() {
    use engine::save::EntityChange;
    use engine::scene_sdk::{ComponentRegistry, SceneEntityId};
    let dir = Fixture::new("save-delta");
    let mut doc = scene(None, "Hook");
    doc.properties.insert("scene_id".into(), json!("gatehouse"));
    dir.write("west.scene.json", doc.to_json_pretty().unwrap());
    dir.write(
        "annex.scene.json",
        scene(None, "Annex").to_json_pretty().unwrap(),
    );
    let manifest = |path: &str| {
        let mut m = AssetManifest::default();
        m.bundles
            .insert("west".into(), bundle(&[path, "annex.scene.json"]));
        m.bundles.insert("east".into(), vec![]);
        m
    };
    let mut app = dir.setup(manifest("west.scene.json"));
    app.insert_resource(Camera2d::default());
    let capture = |app: &App| {
        app.resources
            .get::<AreaStreamer>()
            .unwrap()
            .capture_areas(
                &app.world,
                app.resources.get::<ComponentRegistry>().unwrap(),
            )
            .unwrap()
    };
    let lookup = |app: &App, scene: &str, id| {
        app.resources
            .get::<AreaStreamer>()
            .unwrap()
            .persistent_entity("west", scene, SceneEntityId(id))
    };
    frame(&mut app);
    frame(&mut app);
    let original = lookup(&app, "gatehouse", 1).unwrap();
    app.world.get::<&mut Name>(original).unwrap().0 = "Empty hook".into();
    app.world
        .despawn(lookup(&app, "annex.scene.json", 1).unwrap())
        .unwrap();
    let key = app.world.spawn((Name("Key".into()),));
    app.resources
        .get_mut::<AreaStreamer>()
        .unwrap()
        .adopt_entity(
            "west",
            "gatehouse",
            SceneEntityId(u64::MAX),
            key,
            &app.world,
        )
        .unwrap();
    let before = capture(&app);
    assert_eq!(
        before["west"]["annex.scene.json"].entities[&1],
        EntityChange::Removed
    );
    app.resources.get_mut::<Camera2d>().unwrap().position.x = 58.;
    frame(&mut app);
    frame(&mut app);
    assert_eq!(status(&app, "west"), &AreaState::Dormant);
    assert!(!app.world.contains(key));
    assert_eq!(capture(&app), before);
    app.resources.get_mut::<Camera2d>().unwrap().position.x = 0.;
    frame(&mut app);
    frame(&mut app);
    assert_eq!(capture(&app), before);
    assert!(!app.world.contains(original));
    assert_eq!(
        app.world
            .get::<&Name>(lookup(&app, "gatehouse", 1).unwrap())
            .unwrap()
            .0,
        "Empty hook"
    );
    assert!(lookup(&app, "annex.scene.json", 1).is_none());

    dir.write(
        "gatehouse.renamed.scene.json",
        doc.to_json_pretty().unwrap(),
    );
    let mut fresh = dir.setup(manifest("gatehouse.renamed.scene.json"));
    fresh
        .resources
        .get_mut::<AreaStreamer>()
        .unwrap()
        .restore_areas(before.clone())
        .unwrap();
    frame(&mut fresh);
    frame(&mut fresh);
    assert_eq!(capture(&fresh), before);
    assert_eq!(
        fresh
            .world
            .get::<&Name>(lookup(&fresh, "gatehouse", u64::MAX).unwrap())
            .unwrap()
            .0,
        "Key"
    );
    assert!(
        fresh
            .resources
            .get_mut::<AreaStreamer>()
            .unwrap()
            .restore_areas(Default::default())
            .is_err()
    );
    assert_eq!(capture(&fresh), before);
}

#[cfg(feature = "save")]
#[test]
fn failed_capture_preserves_modified_world_until_repaired() {
    use engine::{core::Transform, scene_sdk::SceneEntityId};
    let dir = Fixture::new("save-repair");
    let mut west = scene(None, "Chest");
    west.entities
        .get_mut(&SceneEntityId(1))
        .unwrap()
        .components
        .insert("engine.transform".into(), json!({"xy":[3,4]}));
    dir.write("west.scene.json", west.to_json_pretty().unwrap());
    let mut m = AssetManifest::default();
    m.bundles
        .insert("west".into(), bundle(&["west.scene.json"]));
    m.bundles.insert("east".into(), vec![]);
    let mut app = dir.setup(m);
    app.insert_resource(Camera2d::default());
    frame(&mut app);
    frame(&mut app);
    let id = app
        .resources
        .get::<AreaStreamer>()
        .unwrap()
        .persistent_entity("west", "west.scene.json", SceneEntityId(1))
        .unwrap();
    app.world.get::<&mut Transform>(id).unwrap().position.z = 10001.;
    app.resources.get_mut::<Camera2d>().unwrap().position.x = 58.;
    frame(&mut app);
    frame(&mut app);
    assert_eq!(status(&app, "west"), &AreaState::Active);
    assert!(app.world.contains(id));
    assert!(
        app.resources
            .get::<AreaStreamer>()
            .unwrap()
            .persistence_error("west")
            .unwrap()
            .contains("engine.transform.z")
    );
    app.world.get::<&mut Transform>(id).unwrap().position.z = 9.;
    frame(&mut app);
    assert_eq!(status(&app, "west"), &AreaState::Dormant);
    assert!(!app.world.contains(id));
    app.resources.get_mut::<Camera2d>().unwrap().position.x = 0.;
    frame(&mut app);
    frame(&mut app);
    let restored = app
        .resources
        .get::<AreaStreamer>()
        .unwrap()
        .persistent_entity("west", "west.scene.json", SceneEntityId(1))
        .unwrap();
    assert_eq!(
        app.world.get::<&Transform>(restored).unwrap().position.z,
        9.
    );
}
