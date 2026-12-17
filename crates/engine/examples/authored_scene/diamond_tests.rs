//! The exported player, including its normal fixed-step character controller.
use super::*;
use engine::glam::IVec2;
use engine::scene_sdk::SceneEntityId;
use serde_json::json;
use std::time::Duration;

const ISO: GridProjection = GridProjection::Isometric2to1;

fn input() -> Resources {
    let mut res = Resources::new();
    res.insert(InputState::default());
    res.insert(ActionMap::default_navigation());
    res.insert(ISO);
    res
}

#[test]
fn diamond_gamepad_and_keys_keep_screen_direction_and_stick_strength() {
    let mut res = input();
    res.get_mut::<InputState>()
        .unwrap()
        .set_left_stick(Vec2::new(0.0, -0.5));
    let step = actor_movement(&res);
    assert!(step.abs_diff_eq(-Vec2::ONE.normalize() * 0.5, 1e-6));
    res.get_mut::<InputState>().unwrap().set_binding_state(
        InputBinding::Gamepad(GamepadButtonKind::DPadRight),
        true,
        ActiveInputDevice::Gamepad,
    );
    assert!(
        ISO.to_view(actor_movement(&res))
            .normalize()
            .abs_diff_eq(Vec2::X, 1e-6)
    );
    res.get_mut::<InputState>().unwrap().set_binding_state(
        InputBinding::key(KeyCode::KeyS),
        true,
        ActiveInputDevice::KeyboardMouse,
    );
    assert!(
        ISO.to_view(actor_movement(&res))
            .normalize()
            .abs_diff_eq(Vec2::Y, 1e-6)
    );
    res.remove::<GridProjection>();
    assert_eq!(actor_movement(&res), Vec2::Y);
}

#[test]
fn diamond_project_loads_collision_without_starter_art_and_centres_a_map_without_actors() {
    let mut doc = SceneDocument::new_template("Collision", 32);
    doc.properties
        .insert("game_projection".into(), json!("isometric_2_to_1"));
    let layer = doc.layer_mut("Collision").unwrap();
    layer.int_grid_size = Some(16);
    layer.px_offset = [-3, 5];
    layer.set_tile(IVec2::new(12, 2), 1).unwrap();
    let mut res = Resources::new();
    let mut assets = AssetServer::default();
    res.insert(Loading(assets.insert(Project {
        scene: doc,
        manifest: AssetManifest::default(),
        scripts: Default::default(),
    })));
    res.insert(assets);
    let mut world = World::new();
    load(&mut world, &mut res);
    assert_eq!(game_projection(&res), ISO);
    assert_eq!(world.query::<&TileCollider2d>().iter().count(), 1);
    let camera = *world.query::<&Camera2d>().iter().next().unwrap();
    assert_eq!(camera.position, ISO.to_view(Vec2::new(197.0, 45.0)));
}

fn hold_right(app: &mut App, player: Entity, speed: f32) {
    let mut input = InputState::default();
    input.set_binding_state(
        InputBinding::key(KeyCode::ArrowRight),
        true,
        ActiveInputDevice::KeyboardMouse,
    );
    app.resources.insert(input);
    app.resources.insert(ISO);
    app.resources.insert(Cast {
        actors: vec![player],
        active: 0,
        starter_player: Some((player, speed)),
        #[cfg(not(target_family = "wasm"))]
        ticks: 0,
    });
}

#[test]
fn diamond_hidden_int_grid_stops_both_axes_at_its_own_cell_size_and_signed_offset() {
    let mut doc = SceneDocument::new_template("Fine collision", 32);
    doc.properties
        .insert("game_projection".into(), json!("isometric_2_to_1"));
    let grid = doc.layer_mut("Collision").unwrap();
    grid.visible = false;
    grid.int_grid_size = Some(16);
    grid.px_offset = [5, -3];
    // With a legend, even value 2 can be solid. The character must cross
    // the floor cell on the way to the inside corner at logical (101,-67).
    grid.int_grid_legend.insert(2, "Rock".into());
    grid.int_grid_legend.insert(7, "Stone floor".into());
    grid.set_tile(IVec2::new(3, -2), 7).unwrap();
    for (x, y) in [(6, -4), (5, -5), (6, -5)] {
        grid.set_tile(IVec2::new(x, y), 2).unwrap();
    }

    let mut app = App::new(AppConfig {
        fixed_hz: 60.0,
        worker_threads: Some(1),
        ..Default::default()
    });
    app.add_plugin(Physics2dPlugin)
        .add_system(Stage::FixedUpdate, interact);
    PaintedTiles::from_doc(&doc).spawn(&mut app.world, None);
    let player = app
        .world
        .spawn((Transform::default(), starter::PlayerSpawn::default()));
    let atlas = AssetServer::default().insert(ImageAsset::solid(512, 256, [255; 4]));
    let cast = spawn_starter_actors(&mut app.world, [player], &atlas, doc.tile_size);
    hold_right(&mut app, player, cast.player_speed);
    for _ in 0..60 {
        app.tick_frame_with_dt(Duration::from_micros(16_667));
    }
    // Actor stays 32px-grid sized. Its box occupies (8,8)..(24,24).
    let pos = app.world.get::<&Transform>(player).unwrap().xy();
    assert_eq!(pos.x + 24.0, 5.0 + 6.0 * 16.0);
    assert_eq!(pos.y + 8.0, -3.0 - 4.0 * 16.0);
    assert_eq!(ISO.to_view(pos), Vec2::new(76.0, 0.5));
}

#[test]
fn diamond_starter_keeps_depth_and_walks_a_fixed_tick_path_on_the_logical_grid() {
    let mut doc = SceneDocument::new_template("Bridge", 32);
    doc.properties
        .insert("game_projection".into(), json!("isometric_2_to_1"));
    doc.entities = serde_json::from_value(json!({
        "1": {"id":1,"prefab":"player.spawn","components":{"engine.transform":{"xy":[0,0]}}},
        "2": {"id":2,"prefab":"prop.oak_tree","components":{
            "engine.transform":{"xy":[-32,32]},
            "engine.render_layer":{"layer":8},
            "engine.ysort":{"foot_offset_y":12.0,"z_bias":3,"elevation":1.0}
        }}
    }))
    .unwrap();
    let wall = doc.layer_mut("Collision").unwrap();
    wall.px_offset = [5, 0];
    for y in -6..1 {
        wall.set_tile(IVec2::new(3, y), 1).unwrap();
    }

    let mut registry = ComponentRegistry::with_engine_defaults();
    let mut prefabs = PrefabRegistry::default();
    starter::register_starter_pack(&mut registry, &mut prefabs);
    let mut app = App::new(AppConfig {
        fixed_hz: 60.0,
        worker_threads: Some(1),
        ..Default::default()
    });
    app.add_plugin(Physics2dPlugin)
        .add_system(Stage::FixedUpdate, interact);
    let live = doc
        .instantiate(&mut app.world, &registry, &prefabs)
        .unwrap();
    let player = live.scene_to_ecs[&SceneEntityId(1)];
    let tree = live.scene_to_ecs[&SceneEntityId(2)];
    let placements = place_diamond_entities(&mut app.world, &doc, &live);
    let atlas = AssetServer::default().insert(ImageAsset::solid(512, 256, [255; 4]));
    PaintedTiles::from_doc(&doc).spawn(&mut app.world, Some(&atlas));
    let cast = spawn_starter_actors(&mut app.world, [player, tree], &atlas, doc.tile_size);
    for p in placements {
        p.apply(&mut app.world);
    }
    assert_eq!(cast.player, Some(player));
    assert_eq!(
        app.world
            .get::<&engine::render::Sprite>(player)
            .unwrap()
            .pivot,
        Vec2::new(15.5, 66.0)
    );
    assert!(app.world.get::<&YSort>(player).is_err());
    assert_eq!(app.world.get::<&RenderLayer>(tree).unwrap().0, 8);
    assert_eq!(app.world.get::<&YSort>(tree).unwrap().foot_offset_y, 12.0);
    let camera = StarterCamera {
        projection: ISO,
        tile_size: 32,
        bounds: None,
    };
    assert_eq!(camera.target(&app.world, player), Vec2::new(0.0, 8.0));
    hold_right(&mut app, player, cast.player_speed);
    let walk = |app: &mut App| {
        for _ in 0..30 {
            app.tick_frame_with_dt(Duration::from_micros(16_667));
        }
        app.world.get::<&Transform>(player).unwrap().xy()
    };
    let before_wall = walk(&mut app);
    assert!(before_wall.x > 50.0 && before_wall.x < 52.0);
    assert_eq!(before_wall.x, -before_wall.y);
    assert_eq!(camera.target(&app.world, player).y, 8.0);
    let at_wall = walk(&mut app);
    assert_eq!(
        at_wall.x, 77.0,
        "5px offset + 3 cells - 24px player right edge"
    );
    assert!(at_wall.y < -100.0, "the other axis slides along the wall");
}

#[test]
fn camera_follow_keeps_stationary_axes_exact_on_both_projections() {
    let goal = Vec2::new(96.0, 128.0);
    for projection in [GridProjection::Orthogonal, ISO] {
        let mut world = World::new();
        let pos = match projection {
            // The lit export's spawn. Its foot at x=80 is clamped to x=96.
            GridProjection::Orthogonal => Vec2::new(64.0, 96.0),
            GridProjection::Isometric2to1 => ISO.to_logical(goal),
        };
        let actor = world.spawn((Transform::from_xy(pos.x, pos.y),));
        let cam = world.spawn((Camera2d::new(goal),));
        let mut res = Resources::new();
        res.insert(Cast {
            actors: vec![actor],
            active: 0,
            starter_player: None,
            #[cfg(not(target_family = "wasm"))]
            ticks: 0,
        });
        res.insert(StarterCamera {
            tile_size: 32,
            projection,
            bounds: (projection == GridProjection::Orthogonal)
                .then_some((Vec2::splat(-64.0), Vec2::new(768.0, 448.0))),
        });
        // 16.730 ms made a stationary 96 become 96.00000762939453.
        let mut time = Time::new(60.0);
        time.advance_by(Duration::from_micros(16_730));
        res.insert(time);
        follow_camera(&mut world, &mut res);
        assert_eq!(world.get::<&Camera2d>(cam).unwrap().position, goal);
        world.get::<&mut Camera2d>(cam).unwrap().position.y = 0.0;
        follow_camera(&mut world, &mut res);
        let moved = world.get::<&Camera2d>(cam).unwrap().position;
        assert_eq!(moved.x, goal.x);
        assert!(moved.y > 0.0 && moved.y < goal.y);
    }
}

#[test]
fn diamond_actor_switch_and_follow_clamp_before_view_shake() {
    let mut world = World::new();
    let first = world.spawn((Transform::default(),));
    let second = world.spawn((Transform::from_xy(1000.0, -1000.0),));
    let cam = world.spawn((Camera2d::default(),));
    let mut res = input();
    res.insert(Cast {
        actors: vec![first, second],
        active: 0,
        starter_player: None,
        #[cfg(not(target_family = "wasm"))]
        ticks: 0,
    });
    res.insert(StarterCamera {
        tile_size: 32,
        projection: ISO,
        bounds: Some((Vec2::splat(-512.0), Vec2::splat(512.0))),
    });
    res.insert(CameraShake(Vec2::new(3.0, -4.0)));
    res.get_mut::<InputState>().unwrap().set_binding_state(
        InputBinding::key(KeyCode::Tab),
        true,
        ActiveInputDevice::KeyboardMouse,
    );
    select_actor(&mut world, &mut res);
    assert_eq!(res.get::<Cast>().unwrap().active, 1);
    let mut time = Time::new(60.0);
    time.advance_by(Duration::from_micros(16_730));
    res.insert(time);
    follow_camera(&mut world, &mut res);
    // Projected span [-512,512]. A 320px viewport stops at 352.
    assert_eq!(
        world.get::<&Camera2d>(cam).unwrap().position,
        Vec2::new(355.0, -4.0)
    );
    assert_eq!(
        world.get::<&Transform>(second).unwrap().xy(),
        Vec2::new(1000.0, -1000.0)
    );
}

fn pending_flag(world: &mut World, scene_id: u64, x: f32) -> Entity {
    world.spawn((
        Transform::from_xy(x, 0.0),
        ProjectedEntity2d {
            scene_id,
            foot_offset: Vec2::ZERO,
        },
        engine::scene_sdk::sprite_source::SpriteSource {
            source: "flags.sprite.json".into(),
            ..Default::default()
        },
    ))
}

fn bind_flag(app: &mut App, entity: Entity) {
    use engine::sprite::{
        AnimationPlayer,
        import::{Recipe, cook_with_images},
        png_import::build_animation_set,
    };
    let recipe: Recipe = serde_json::from_value(json!({
        "version": 1, "id": "flags", "name": "Flags",
        "sources": [{"id": "flag", "path": "flags.png"}], "layout": {"kind": "images"},
        "clips": [{"id": "default", "name": "Wave", "frames": [{"frame": "flag", "pivot": [16,56]}]}],
        "hitboxes": {"clips": {"default": [{"id": 7, "rect": [8,48,16,16]}]}}
    })).unwrap();
    let image = ImageAsset::solid(32, 64, [222, 47, 99, 255]);
    let cooked = cook_with_images(&recipe, |_| Some(&image)).unwrap();
    let assets = app.resources.get_or_insert_default::<AssetServer>();
    let set = build_animation_set(cooked, assets);
    let sprite = set.sprite_for_clip("Wave").unwrap();
    let player = AnimationPlayer::new(assets.insert(set)).with_clip("Wave");
    app.world.insert(entity, (player, sprite)).unwrap();
}

#[test]
fn diamond_first_collision_tick_replays_with_a_late_actor_or_obstacle() {
    use engine::sprite::{SpriteAnimationEvent, advance_animations, sync_hitboxes};
    let replay = |late: Option<u64>| {
        let mut app = App::new(AppConfig {
            worker_threads: Some(1),
            ..Default::default()
        });
        // Bind explicitly instead of scheduling file I/O. Run the same fixed
        // systems and plugin order as the player on the resulting animation sets.
        app.add_event::<SpriteAnimationEvent>()
            .add_system(Stage::FixedUpdate, advance_animations)
            .add_system(Stage::FixedUpdate, sync_hitboxes)
            .add_plugin(Physics2dPlugin)
            .add_system(Stage::PreUpdate, sprite_startup::controls)
            .add_system(Stage::FixedUpdate, run_scripts)
            .add_system(Stage::FixedUpdate, interact);
        let actor = pending_flag(&mut app.world, 1, 0.);
        let obstacle = pending_flag(&mut app.world, 2, 16.);
        hold_right(&mut app, actor, 96.0);
        app.resources.get_mut::<Cast>().unwrap().starter_player = None;
        if late != Some(1) {
            bind_flag(&mut app, actor);
        }
        if late != Some(2) {
            bind_flag(&mut app, obstacle);
        }
        sprite_startup::begin(&app.world, &mut app.resources);
        if let Some(id) = late {
            for _ in 0..5 {
                app.tick_frame_with_dt(Duration::from_millis(50));
            }
            assert_eq!(app.resources.get::<Time>().unwrap().fixed_tick_count(), 0);
            assert_eq!(app.world.get::<&Transform>(actor).unwrap().xy(), Vec2::ZERO);
            bind_flag(&mut app, if id == 1 { actor } else { obstacle });
        }
        app.tick_frame_with_dt(Duration::ZERO);
        let mut trace = Vec::new();
        for tick in 1..=8 {
            app.tick_frame_with_dt(Duration::from_nanos(16_666_667));
            assert_eq!(
                app.resources.get::<Time>().unwrap().fixed_tick_count(),
                tick
            );
            let pos = app.world.get::<&Transform>(actor).unwrap().xy();
            // The 16px solids touch. Input slides along the edge immediately.
            assert_eq!(pos.x, 0.);
            assert!(pos.y < 0.);
            trace.push(pos);
        }
        trace
    };
    let ready = replay(None);
    assert_eq!(replay(Some(1)), ready);
    assert_eq!(replay(Some(2)), ready);
}

#[test]
fn diamond_sprite_startup_retains_external_pause_and_reports_binding_failure() {
    let mut app = App::new(AppConfig {
        worker_threads: Some(1),
        ..Default::default()
    });
    let flag = pending_flag(&mut app.world, 3, 0.);
    engine::platform::hold_game_pause(&mut app.resources, true);
    sprite_startup::begin(&app.world, &mut app.resources);
    bind_flag(&mut app, flag);
    sprite_startup::controls(&mut app.world, &mut app.resources);
    assert!(engine::core::GamePause::is_active(&app.resources));
    assert!(app.resources.get::<Time>().unwrap().is_paused());
    engine::platform::hold_game_pause(&mut app.resources, false);

    let broken = pending_flag(&mut app.world, 4, 48.);
    app.world
        .insert_one(
            broken,
            engine::sprite::png_import::PngRecipeStatus {
                error: Some("missing flags.png".to_owned()),
            },
        )
        .unwrap();
    sprite_startup::begin(&app.world, &mut app.resources);
    sprite_startup::controls(&mut app.world, &mut app.resources);
    let failure = &app.resources.get::<sprite_startup::Failure>().unwrap().0;
    assert!(failure.contains("scene/entities/4/components/engine.sprite_source/source"));
    assert!(failure.contains("missing flags.png"));
    assert!(app.resources.get::<Time>().unwrap().is_paused());
}
