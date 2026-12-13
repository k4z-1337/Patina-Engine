//! A starter scene plays in a game the way it plays in Studio: the player is stopped by solid
//! props and the Collision layer, and characters walk their patrols.
#![cfg(all(feature = "scene", not(target_family = "wasm")))]

use engine_assets::{AssetServer, ImageAsset};
use engine_core::{App, AppConfig, Entity, Transform};
use engine_ecs::physics2d::{Physics2dPlugin, TileCollider2d};
use engine_render::Sprite;
use engine_scene::{ComponentRegistry, PrefabRegistry, SceneDocument, starter};
use engine_sprite::{
    drive_actor,
    starter_play::{spawn_starter_actors, step_starter_npcs},
};
use glam::Vec2;
use std::{sync::Arc, time::Duration};

const SCENE: &str = r#"{
  "schema_version": 1, "name": "Yard", "tile_size": 32, "next_entity_id": 6,
  "tile_layers": [
    {"name": "Ground", "elevation": 0.0, "chunks": {}},
    {"name": "Collision", "elevation": 0.0, "kind": "int_grid", "chunks": {}}
  ],
  "entities": {
    "1": {"id": 1, "prefab": "player.spawn", "components": {"engine.transform": {"xy": [0.0, 0.0]}}},
    "2": {"id": 2, "prefab": "prop.oak_tree", "components": {"engine.transform": {"xy": [0.0, 128.0]}}},
    "3": {"id": 3, "prefab": "npc.villager", "components": {
      "engine.transform": {"xy": [320.0, 320.0]},
      "sample.npc": {"walk_speed": 2.0, "patrol_mode": "ping_pong", "patrol_span_tiles": 1}}},
    "4": {"id": 4, "prefab": "player.spawn", "components": {"engine.transform": {"xy": [64.0, 0.0]}}},
    "5": {"id": 5, "prefab": "prop.cottage", "components": {
      "engine.transform": {"xy": [-320.0, 0.0]},
      "engine.collider2d": {"offset": [-32, -64], "size": [96, 96], "sensor": false}}}
  }
}"#;

fn pos(app: &App, e: Entity) -> Vec2 {
    app.world.get::<&Transform>(e).unwrap().position.truncate()
}

#[test]
fn the_player_is_stopped_by_props_and_walls_and_characters_patrol() {
    let mut doc = SceneDocument::from_json(SCENE).unwrap();
    // A wall three tiles right of the player.
    for y in -2..3 {
        doc.layer_mut("Collision")
            .unwrap()
            .set_tile(glam::IVec2::new(3, y), 8)
            .unwrap();
    }
    let mut registry = ComponentRegistry::with_engine_defaults();
    let mut prefabs = PrefabRegistry::default();
    starter::register_starter_pack(&mut registry, &mut prefabs);

    let mut app = App::new(AppConfig {
        fixed_hz: 60.0,
        worker_threads: Some(1),
        ..Default::default()
    });
    app.add_plugin(Physics2dPlugin);
    let live = doc
        .instantiate(&mut app.world, &registry, &prefabs)
        .unwrap();
    let layer = doc.layer("Collision").unwrap();
    let tiles = doc
        .collision_tiles("Collision", |v| starter::collision_kind(layer, v))
        .unwrap();
    app.world.spawn((TileCollider2d(Arc::new(tiles)),));
    let atlas = AssetServer::new(".").insert(ImageAsset::solid(1, 1, [255; 4]));
    let order: Vec<_> = doc
        .entities
        .keys()
        .map(|id| live.scene_to_ecs[id])
        .collect();
    let cast = spawn_starter_actors(&mut app.world, order.iter().copied(), &atlas, 32);

    let player = cast.player.expect("a player");
    assert_eq!(
        player, order[0],
        "the first spawn in scene order is the player"
    );
    assert_eq!(cast.player_speed, 4.5 * 32.0, "move_speed tiles/s");
    assert_eq!(cast.solid_props, [order[1], order[4]]);
    // The cottage's authored collider wins over the starter prop box.
    let cottage = app
        .world
        .get::<&engine_ecs::physics2d::Collider2d>(order[4])
        .unwrap();
    assert_eq!(cottage.bounds.min(), glam::DVec2::new(-32.0, -64.0));
    drop(cottage);
    assert_eq!(cast.npcs, [order[2]]);
    let sprite = app.world.get::<&Sprite>(player).unwrap();
    let rect = sprite.source_rect.unwrap();
    assert_eq!(
        [rect.x, rect.y, rect.width, rect.height],
        starter::sprite_rects::PLAYER_SOUTH
    );
    // The 31 x 66 explorer stands on the bottom centre of its 32 px tile.
    assert_eq!(sprite.pivot, Vec2::new(-1.0, 34.0));
    drop(sprite);
    assert!(
        app.world.get::<&Sprite>(order[3]).is_err(),
        "a second spawn is only a marker"
    );

    let dt = 1.0 / 60.0;
    let walk = |app: &mut App, dir: Vec2, ticks: u32| {
        for _ in 0..ticks {
            drive_actor(&mut app.world, player, dir * cast.player_speed, dt);
            step_starter_npcs(&mut app.world, 32, dt);
            app.tick_frame_with_dt(Duration::from_micros(16_667));
        }
    };
    // Right into the Collision wall at x = 96: the player's box (8..24) stops at its edge.
    walk(&mut app, Vec2::X, 60);
    assert_eq!(pos(&app, player).x, 72.0, "stopped by the Collision layer");
    // Back left, then down into the oak at y = 128: its box (128 + 4..28) stops the player's.
    walk(&mut app, -Vec2::X, 60);
    assert!(pos(&app, player).x < 0.0);
    let mut start = pos(&app, player);
    // Line up with the oak's column first.
    start.x = 0.0;
    app.world.get::<&mut Transform>(player).unwrap().position = start.extend(0.0);
    walk(&mut app, Vec2::Y, 60);
    // The oak's box reaches 0.37 tiles (11.84 px) from its tile centre at y = 144.
    let y = pos(&app, player).y;
    assert!(
        (y - (144.0 - 11.84 - 24.0)).abs() < 0.01,
        "stopped by the solid oak at {y}"
    );

    // The villager walked 2 tiles/s for 3 s, turning round a tile either side of 320.
    let npc = pos(&app, order[2]).x;
    assert!(
        (288.0..=352.0).contains(&npc),
        "patrol stays in its span: {npc}"
    );
}
