//! Studio's Play-mode rules for starter scenes, run by exported games.
//!
//! A scene built from Patina's starter pack ([`engine_scene::starter`]) has a player spawn,
//! characters (`sample.npc`) and scenery (`sample.prop`) but no sprites of its own: Studio draws
//! them from the starter art atlas. [`spawn_starter_actors`] gives them the same sprites in a
//! game, makes solid props block, and turns the first player spawn into a physics-driven player.
//! [`step_starter_npcs`] walks characters along their patrols exactly as Play mode does.
#![forbid(unsafe_code)]

use engine_assets::{Handle, ImageAsset};
use engine_core::{Color, Entity, RenderLayer, Transform, World, YSort};
use engine_ecs::physics2d::{Aabb2d, Collider2d, CollisionKind};
use engine_render::{Sprite, SpriteRect};
use engine_scene::starter::{
    self, AtlasRect, PROP_BLOCK_RADIUS_TILES, PlayerSpawn, SampleNpc, SampleProp, sprite_rects,
};
use glam::Vec2;

/// Half the width of the player's foot box, in tiles, centred on the cell.
pub const PLAYER_HALF_TILES: f32 = 0.25;

/// Where a character is on its patrol: the tile it started on and the way it is walking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NpcPatrol {
    /// Starting position.
    pub origin: Vec2,
    /// `1.0` walking right, `-1.0` walking left.
    pub direction: f32,
}

/// The playable cast of a starter scene.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StarterCast {
    /// The player, made from the first player spawn in scene order.
    pub player: Option<Entity>,
    /// Player speed in world pixels per second (`move_speed` tiles/s).
    pub player_speed: f32,
    /// Characters that patrol.
    pub npcs: Vec<Entity>,
    /// Props that block movement.
    pub solid_props: Vec<Entity>,
}

/// Pivot in starter atlas pixels relative to the cell's top left. Pick
/// the middle column of odd-width art once, before translating the cell.
/// Studio and the exported player then snap the same world-space origin.
#[must_use]
pub fn top_down_pivot(size: Vec2, tile_size: f32) -> Vec2 {
    let foot = starter::foot_offset(tile_size);
    Vec2::new((size.x * 0.5 - foot.x).floor(), size.y - foot.y)
}

fn sprite(
    atlas: &Handle<ImageAsset>,
    [x, y, width, height]: AtlasRect,
    tint: [f32; 4],
    ts: f32,
) -> Sprite {
    let mut sprite = Sprite::new(atlas.clone());
    sprite.source_rect = Some(SpriteRect {
        x,
        y,
        width,
        height,
    });
    let [r, g, b, a] = tint;
    sprite.tint = Color::rgba(r, g, b, a);
    // Atlas rectangles are at most 512 px, so these dimensions are exact.
    sprite.pivot = top_down_pivot(glam::UVec2::new(width, height).as_vec2(), ts);
    sprite
}

fn tile_box(ts: f32, half_tiles: f32) -> Option<Aabb2d> {
    let centre = Vec2::splat(ts * 0.5);
    let half = Vec2::splat(ts * half_tiles);
    Aabb2d::new(centre - half, centre + half)
}

/// Both Studio and the native/web game use this fixed-tick input adapter.
/// Ordinary players continue to use their full two-axis movement.
pub fn drive_player(world: &mut World, actor: Entity, requested: Vec2, dt: f32) {
    let velocity = world
        .get::<&mut starter::platformer::Platformer>(actor)
        .map_or(requested, |mut motor| motor.velocity(requested, dt));
    crate::drive_actor(world, actor, velocity, dt);
}

/// Give a starter scene's player spawn, characters and props their sprites from `atlas` (the
/// starter art), and their collision. `entities` lists the scene's live entities in scene
/// order, which decides the player when a scene has more than one spawn.
pub fn spawn_starter_actors(
    world: &mut World,
    entities: impl IntoIterator<Item = Entity>,
    atlas: &Handle<ImageAsset>,
    tile_size: u32,
) -> StarterCast {
    setup_starter_actors(world, entities, Some(atlas), tile_size)
}

/// Share exported player and prop bodies with a Studio preview that draws
/// its own artwork. The caller passes entities in stable scene order.
pub fn install_starter_colliders(
    world: &mut World,
    entities: impl IntoIterator<Item = Entity>,
    tile_size: u32,
) {
    setup_starter_actors(world, entities, None, tile_size);
}

fn setup_starter_actors(
    world: &mut World,
    entities: impl IntoIterator<Item = Entity>,
    atlas: Option<&Handle<ImageAsset>>,
    tile_size: u32,
) -> StarterCast {
    // Tile sizes are small whole numbers, so the conversion is exact.
    #[allow(clippy::cast_precision_loss, reason = "tile sizes are far below 2^24")]
    let ts = tile_size.max(1) as f32;
    let mut cast = StarterCast::default();
    let ysort = YSort {
        foot_offset_y: ts,
        ..YSort::default()
    };
    for entity in entities {
        let spawn = world.get::<&PlayerSpawn>(entity).ok().map(|p| (*p).clone());
        let npc = world.get::<&SampleNpc>(entity).ok().map(|n| (*n).clone());
        let prop = world.get::<&SampleProp>(entity).ok().map(|p| (*p).clone());
        let position = world
            .get::<&Transform>(entity)
            .ok()
            .map(|t| t.position.truncate());
        let Some(position) = position else {
            continue;
        };
        if let Some(spawn) = spawn {
            if cast.player.is_some() {
                continue;
            }
            if let Some(atlas) = atlas {
                let look = sprite(atlas, sprite_rects::PLAYER_SOUTH, spawn.tint, ts);
                let _ = world.insert(entity, (look, ysort, RenderLayer::ACTORS));
            }
            // An authored `engine.collider2d` wins over the default foot box.
            if world.get::<&Collider2d>(entity).is_err() {
                let bounds = if world
                    .get::<&starter::platformer::Platformer>(entity)
                    .is_ok()
                {
                    // On a platform the soles touch the tile edge, rather than
                    // colliding at the top-down foot box's centre.
                    Aabb2d::new(Vec2::new(0.25, 0.125) * ts, Vec2::new(0.75, 1.) * ts)
                } else {
                    tile_box(ts, PLAYER_HALF_TILES)
                };
                if let Some(bounds) = bounds {
                    let _ = world.insert_one(
                        entity,
                        Collider2d {
                            bounds,
                            kind: CollisionKind::Solid,
                        },
                    );
                }
            }
            cast.player = Some(entity);
            cast.player_speed = spawn.move_speed.max(0.0) * ts;
        } else if let Some(npc) = npc {
            let Some(atlas) = atlas else {
                continue;
            };
            let (rect, tint) = starter::npc_sprite(&npc.look);
            let patrol = NpcPatrol {
                origin: position,
                direction: 1.0,
            };
            let _ = world.insert(
                entity,
                (
                    sprite(atlas, rect, tint, ts),
                    ysort,
                    RenderLayer::ACTORS,
                    patrol,
                ),
            );
            cast.npcs.push(entity);
        } else if let Some(prop) = prop {
            if let Some(atlas) = atlas
                && let Some(rect) = starter::prop_sprite_rect(&prop.sprite_kind)
            {
                let look = sprite(atlas, rect, [1.0; 4], ts);
                let _ = world.insert(entity, (look, ysort, RenderLayer::ACTORS));
            }
            // Play mode stops the player's centre within 0.62 tiles of a solid prop's centre;
            // with the player's box that is a prop box reaching 0.37 tiles from its centre.
            // An authored `engine.collider2d` wins over the prop's `solid` flag.
            let authored = world.get::<&Collider2d>(entity).ok().map(|c| c.kind);
            if let Some(kind) = authored {
                if kind == CollisionKind::Solid {
                    cast.solid_props.push(entity);
                }
            } else if prop.solid
                && let Some(bounds) = tile_box(ts, PROP_BLOCK_RADIUS_TILES - PLAYER_HALF_TILES)
            {
                let _ = world.insert_one(
                    entity,
                    Collider2d {
                        bounds,
                        kind: CollisionKind::Solid,
                    },
                );
                cast.solid_props.push(entity);
            }
        }
    }
    cast
}

/// Walk every patrolling character for `dt` seconds with Play mode's rules: `ping_pong` turns
/// round `patrol_span_tiles` either side of its start, `loop` walks right and wraps back.
pub fn step_starter_npcs(world: &mut World, tile_size: u32, dt: f32) {
    #[allow(clippy::cast_precision_loss, reason = "tile sizes are far below 2^24")]
    let ts = tile_size.max(1) as f32;
    for (transform, npc, patrol) in world
        .query_mut::<(&mut Transform, &SampleNpc, &mut NpcPatrol)>()
        .into_iter()
    {
        // The span is clamped to 1..=12 tiles by its schema; the conversion is exact.
        #[allow(clippy::cast_precision_loss, reason = "patrol spans are small")]
        let span = npc.patrol_span_tiles.max(1) as f32 * ts;
        let speed = npc.walk_speed.max(0.0) * ts;
        let x = &mut transform.position.x;
        match npc.patrol_mode.as_str() {
            "ping_pong" if speed > 0.0 => {
                *x += patrol.direction * speed * dt;
                if *x > patrol.origin.x + span {
                    *x = patrol.origin.x + span;
                    patrol.direction = -1.0;
                } else if *x < patrol.origin.x - span {
                    *x = patrol.origin.x - span;
                    patrol.direction = 1.0;
                }
            }
            "loop" if speed > 0.0 => {
                *x += speed * dt;
                if *x > patrol.origin.x + span {
                    *x = patrol.origin.x - span;
                }
            }
            _ => {}
        }
    }
}

/// Who is speaking in dialogue: a character's display name, else the entity's name, else
/// `Entity #id` (`id` is the stable scene ID).
pub fn speaker_name(world: &World, entity: Entity, id: u64) -> String {
    if let Ok(npc) = world.get::<&SampleNpc>(entity) {
        return npc.display_name.clone();
    }
    if let Ok(name) = world.get::<&engine_ecs::Name>(entity) {
        return name.0.clone();
    }
    format!("Entity #{id}")
}
