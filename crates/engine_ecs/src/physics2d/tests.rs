use super::*;
use engine_core::{App, AppConfig, Time, Transform};
use std::time::Duration;

fn rect(x: f32, y: f32, w: f32, h: f32) -> Aabb2d {
    Aabb2d::new(Vec2::new(x, y), Vec2::new(x + w, y + h)).unwrap()
}
fn setup() -> App {
    let mut app = App::new(AppConfig {
        fixed_hz: 100.0,
        worker_threads: Some(1),
        ..AppConfig::default()
    });
    app.add_plugin(Physics2dPlugin);
    app
}

#[test]
fn character_carry_keeps_subpixels_across_a_fresh_world_without_contacts() {
    let mut a = setup();
    let velocity = Vec2::new(54.125, -8.375);
    let id = character(&mut a, Vec2::ZERO, velocity);
    a.tick_frame_with_dt(Duration::from_millis(10));
    let position = a.world.get::<&Transform>(id).unwrap().xy();
    let carry = a.world.get::<&Character2d>(id).unwrap().carry();
    let mut b = setup();
    let resumed = character(&mut b, position, velocity);
    let mut fresh = Character2d::from_carry(carry).unwrap();
    assert_eq!(fresh.movement, Movement2d::default());
    fresh.velocity = velocity;
    b.world.insert_one(resumed, fresh).unwrap();
    for _ in 0..32 {
        a.tick_frame_with_dt(Duration::from_millis(10));
        b.tick_frame_with_dt(Duration::from_millis(10));
        assert_eq!(
            a.world.get::<&Character2d>(id).unwrap().carry(),
            b.world.get::<&Character2d>(resumed).unwrap().carry()
        );
    }
}
fn character(app: &mut App, pos: Vec2, velocity: Vec2) -> Entity {
    app.world.spawn((
        Transform::from_xyz(pos.x, pos.y, 7.0),
        Collider2d {
            bounds: rect(0., 0., 2., 2.),
            kind: CollisionKind::Solid,
        },
        Character2d::new(velocity),
    ))
}
fn events(app: &App) -> Vec<SensorEvent2d> {
    app.resources
        .events::<SensorEvent2d>()
        .unwrap()
        .iter_all_live()
        .copied()
        .collect()
}

#[test]
fn swept_box_slides_to_first_face_and_ties_prefer_lowest_id() {
    let mut space = CollisionWorld2d::default();
    let mut field = CollisionTiles::new(Vec2::new(-10., -10.), 10).unwrap();
    for y in -2..4 {
        field.set(IVec2::new(2, y), Some(CollisionKind::Solid));
    }
    space.tiles.insert(19, field.clone());
    space.tiles.insert(3, field);
    let result = space.move_and_slide(rect(-5., 0., 2., 2.), Vec2::new(10000., 9.), None);
    assert_eq!(result.applied, DVec2::new(13., 9.));
    assert_eq!(
        result.contacts,
        [
            Some(ColliderId::Tile {
                layer: 3,
                x: 2,
                y: 1
            }),
            None
        ]
    );
    // Exact edge contact gives zero overlap, movement away and parallel movement are free.
    let at_wall = rect(8., 1., 2., 2.);
    assert!(space.overlap(at_wall, None).is_empty());
    assert_eq!(
        space
            .move_and_slide(at_wall, Vec2::new(-7., 12.), None)
            .applied,
        DVec2::new(-7., 12.)
    );
    assert_eq!(
        space
            .move_and_slide(rect(25., 1., 2., 2.), Vec2::new(-15., 0.), None)
            .applied
            .x,
        -5.
    );
    assert_eq!(
        space
            .move_and_slide(rect(9., 1., 2., 2.), Vec2::new(-15., 0.), None)
            .applied
            .x,
        -15.
    );
}

#[test]
fn segment_queries_find_nearest_solid_or_sensor_and_handle_parallel_and_point_cases() {
    let mut s = CollisionWorld2d::default();
    let mut field = CollisionTiles::new(Vec2::new(-1., 0.), 4).unwrap();
    field.set(IVec2::new(-2, 1), Some(CollisionKind::Sensor));
    field.set(IVec2::new(0, 1), Some(CollisionKind::Solid));
    s.tiles.insert(4, field);
    let start = Vec2::new(-12., 6.);
    let end = Vec2::new(12., 6.);
    let hit = s.raycast(start, end, None, None).unwrap();
    assert_eq!(
        hit,
        RayHit2d {
            collider: ColliderId::Tile {
                layer: 4,
                x: -2,
                y: 1
            },
            fraction: 3. / 24.,
            normal: IVec2::NEG_X
        }
    );
    assert_eq!(
        s.raycast(end, start, Some(CollisionKind::Solid), None)
            .unwrap()
            .normal,
        IVec2::X
    );
    assert!(
        s.raycast(Vec2::new(start.x, 3.), Vec2::new(end.x, 3.), None, None)
            .is_none()
    );
    let inside = Vec2::new(0., 5.);
    assert_eq!(
        s.raycast(inside, inside, None, None).unwrap().normal,
        IVec2::ZERO
    );
    assert!(s.raycast(inside, Vec2::NAN, None, None).is_none());
    assert!(Aabb2d::new(Vec2::NAN, Vec2::ONE).is_none());
    assert!(Aabb2d::new(Vec2::ZERO, Vec2::splat(0.0001)).is_none());
}

#[test]
fn triggers_follow_actual_sliding_path_and_release_on_unload_or_despawn() {
    let mut app = setup();
    let actor = character(&mut app, Vec2::ZERO, Vec2::new(2000., 1000.));
    let mut field = CollisionTiles::new(Vec2::ZERO, 2).unwrap();
    // The X path crosses sensor 2 and stops at x=10. The Y path crosses sensor (5,2)
    // and ends inside (5,5). Cell (2,2) lies in the broadphase box, outside the actual path.
    for cell in [(2, 0), (2, 2), (5, 2), (5, 5)] {
        field.set(IVec2::new(cell.0, cell.1), Some(CollisionKind::Sensor));
    }
    field.set(IVec2::new(6, 0), Some(CollisionKind::Solid));
    app.resources
        .get_mut::<CollisionWorld2d>()
        .unwrap()
        .tiles
        .insert(1, field);
    app.tick_frame_with_dt(Duration::from_millis(10));
    assert_eq!(
        app.world.get::<&Transform>(actor).unwrap().position,
        glam::Vec3::new(10., 10., 7.)
    );
    let e = events(&app);
    let tile = |x, y| ColliderId::Tile { layer: 1, x, y };
    let phases: Vec<_> = e.iter().map(|e| (e.sensor, e.phase)).collect();
    use SensorPhase::*;
    assert_eq!(
        phases,
        [
            (tile(2, 0), Enter),
            (tile(2, 0), Exit),
            (tile(5, 2), Enter),
            (tile(5, 2), Exit),
            (tile(5, 5), Enter)
        ]
    );
    assert!(e.iter().all(|e| e.character == actor && e.tick == 1));
    app.world.get::<&mut Character2d>(actor).unwrap().velocity = Vec2::ZERO;
    app.resources
        .get_mut::<CollisionWorld2d>()
        .unwrap()
        .tiles
        .clear();
    let door = app.world.spawn((
        Transform::from_xy(10., 10.),
        Collider2d {
            bounds: rect(0., 0., 4., 4.),
            kind: CollisionKind::Sensor,
        },
    ));
    app.tick_frame_with_dt(Duration::from_millis(10));
    assert_eq!(
        events(&app)
            .iter()
            .map(|e| (e.sensor, e.phase))
            .collect::<Vec<_>>(),
        [(tile(5, 5), Exit), (ColliderId::Entity(door), Enter)]
    );
    app.world.despawn(actor).unwrap();
    app.tick_frame_with_dt(Duration::from_millis(10));
    assert_eq!(
        events(&app),
        [SensorEvent2d {
            tick: 3,
            character: actor,
            sensor: ColliderId::Entity(door),
            phase: Exit
        }]
    );
}

#[test]
fn replay_preserves_subpixel_motion_across_frame_partitions_and_large_world_coordinates() {
    fn run(frame_ms: u64) -> (u64, [u32; 2]) {
        let mut app = setup();
        app.add_plugin(Physics2dPlugin);
        let actor = character(&mut app, Vec2::new(131072., 0.), Vec2::new(0.375, -0.125));
        for _ in 0..(1000 / frame_ms) {
            app.tick_frame_with_dt(Duration::from_millis(frame_ms));
        }
        let p = app.world.get::<&Transform>(actor).unwrap().xy();
        (
            app.resources.get::<Time>().unwrap().fixed_tick_count(),
            [p.x.to_bits(), p.y.to_bits()],
        )
    }
    let pin = (
        100,
        [(131_072.0_f32 + 0.375).to_bits(), (-0.125_f32).to_bits()],
    );
    assert_eq!(run(5), pin);
    assert_eq!(run(40), pin);
}

#[test]
fn entity_colliders_block_later_movers_and_support_ignoring_self() {
    let mut app = setup();
    let a = character(&mut app, Vec2::ZERO, Vec2::new(400., 0.));
    let b = character(&mut app, Vec2::new(6., 0.), Vec2::new(-400., 0.));
    app.tick_frame_with_dt(Duration::from_millis(10));
    let first = app.world.get::<&Character2d>(a).unwrap();
    let second = app.world.get::<&Character2d>(b).unwrap();
    assert_eq!(first.movement.applied, DVec2::new(4., 0.));
    assert_eq!(second.movement.applied, DVec2::ZERO);
    assert_eq!(second.movement.contacts[0], Some(ColliderId::Entity(a)));
    let space = app.resources.get::<CollisionWorld2d>().unwrap();
    let hit = space
        .raycast(Vec2::new(5., 1.), Vec2::new(9., 1.), None, Some(a))
        .unwrap();
    assert_eq!(hit.collider, ColliderId::Entity(b));
}

#[test]
fn collider_parts_block_trigger_sensors_ignore_owner_and_move_with_character() {
    let mut app = setup();
    let actor = character(&mut app, Vec2::ZERO, Vec2::new(400., 0.));
    // Attach a self-overlapping sensor part (must not self-trigger) and a forward sword sensor.
    app.world
        .insert_one(
            actor,
            ColliderParts2d(vec![
                (
                    1,
                    Collider2d {
                        bounds: rect(0., 0., 2., 2.),
                        kind: CollisionKind::Sensor,
                    },
                ),
                (
                    2,
                    Collider2d {
                        bounds: rect(2., 0., 4., 2.),
                        kind: CollisionKind::Sensor,
                    },
                ),
            ]),
        )
        .unwrap();
    let prop = app.world.spawn((
        Transform::from_xy(10., 0.),
        ColliderParts2d(vec![
            (
                7,
                Collider2d {
                    bounds: rect(0., 0., 4., 4.),
                    kind: CollisionKind::Solid,
                },
            ),
            (
                9,
                Collider2d {
                    bounds: rect(-4., 0., 4., 4.),
                    kind: CollisionKind::Sensor,
                },
            ),
        ]),
    ));
    // Tick 1: actor moves x: 0 -> 4 (bounds [4, 6]), touching prop sensor [6, 10] only on face.
    app.tick_frame_with_dt(Duration::from_millis(10));
    assert!(events(&app).is_empty());
    // Actor's own sensor part moved along with it to [6, 10].
    let space = app.resources.get::<CollisionWorld2d>().unwrap();
    let hit = space
        .raycast(
            Vec2::new(5., 1.),
            Vec2::new(15., 1.),
            Some(CollisionKind::Solid),
            Some(actor),
        )
        .unwrap();
    assert_eq!(
        hit.collider,
        ColliderId::Part {
            entity: prop,
            part: 7
        }
    );
    assert!(
        space
            .overlap(rect(6.5, 0.5, 1.0, 1.0), Some(CollisionKind::Sensor))
            .contains(&ColliderId::Part {
                entity: actor,
                part: 2
            })
    );
    // Tick 2: actor moves x: 4 -> 8 (bounds [8, 10]), enters prop sensor 9 and hits solid part 7.
    app.tick_frame_with_dt(Duration::from_millis(10));
    let body = *app.world.get::<&Character2d>(actor).unwrap();
    assert_eq!(body.movement.applied, DVec2::new(4., 0.));
    assert_eq!(
        body.movement.contacts[0],
        Some(ColliderId::Part {
            entity: prop,
            part: 7
        })
    );
    assert_eq!(
        events(&app),
        [SensorEvent2d {
            tick: 2,
            character: actor,
            sensor: ColliderId::Part {
                entity: prop,
                part: 9
            },
            phase: SensorPhase::Enter,
        }]
    );
    // Removing the sensor part while actor stands still emits Exit cleanly.
    app.world.get::<&mut Character2d>(actor).unwrap().velocity = Vec2::ZERO;
    app.world.get::<&mut ColliderParts2d>(prop).unwrap().0.pop();
    app.tick_frame_with_dt(Duration::from_millis(10));
    assert_eq!(
        events(&app),
        [SensorEvent2d {
            tick: 3,
            character: actor,
            sensor: ColliderId::Part {
                entity: prop,
                part: 9
            },
            phase: SensorPhase::Exit,
        }]
    );
}

#[test]
fn published_static_boxes_block_characters_persist_across_steps_and_can_be_replaced() {
    let mut app = setup();
    // A 4 px step of rubble at x 10..14, standing on a floor at y 20.
    let solid = |bounds| Collider2d {
        bounds,
        kind: CollisionKind::Solid,
    };
    app.resources
        .get_mut::<CollisionWorld2d>()
        .unwrap()
        .set_statics(
            0x4445_5354,
            vec![
                solid(rect(-100., 20., 300., 4.)),
                solid(rect(10., 16., 4., 4.)),
            ],
        )
        .unwrap();
    // Walking right on the floor (gravity is the game's job: a small downward velocity),
    // the character stops at the step's face.
    let walker = character(&mut app, Vec2::new(0., 17.), Vec2::new(100., 50.));
    for _ in 0..10 {
        app.tick_frame_with_dt(Duration::from_millis(10));
    }
    let at = app.world.get::<&Transform>(walker).unwrap().xy();
    assert_eq!(
        at,
        Vec2::new(8., 18.),
        "blocked by the step and standing on the floor"
    );
    let moved = app.world.get::<&Character2d>(walker).unwrap().movement;
    assert_eq!(
        moved.contacts,
        [
            Some(ColliderId::Static {
                layer: 0x4445_5354,
                index: 1
            }),
            Some(ColliderId::Static {
                layer: 0x4445_5354,
                index: 0
            })
        ]
    );
    // Jumping up and over, it lands on top of the step: rubble is climbable.
    app.world.get::<&mut Character2d>(walker).unwrap().velocity = Vec2::new(0., -1000.);
    app.tick_frame_with_dt(Duration::from_millis(10));
    app.world.get::<&mut Character2d>(walker).unwrap().velocity = Vec2::new(300., 0.);
    app.tick_frame_with_dt(Duration::from_millis(10));
    app.world.get::<&mut Character2d>(walker).unwrap().velocity = Vec2::new(0., 1000.);
    app.tick_frame_with_dt(Duration::from_millis(10));
    let top = app.world.get::<&Transform>(walker).unwrap().xy();
    assert_eq!(top.y, 14., "standing on the step at y 16: {top}");
    assert!((10. ..14.).contains(&(top.x + 1.)), "{top}");
    let space = app.resources.get::<CollisionWorld2d>().unwrap();
    assert_eq!(space.statics(0x4445_5354).len(), 2);
    assert_eq!(
        space.overlap(rect(11., 17., 1., 1.), Some(CollisionKind::Solid)),
        [ColliderId::Static {
            layer: 0x4445_5354,
            index: 1
        }]
    );
    // An empty list removes the layer.
    let space = app.resources.get_mut::<CollisionWorld2d>().unwrap();
    space.set_statics(0x4445_5354, Vec::new()).unwrap();
    assert!(space.statics(0x4445_5354).is_empty());
    assert!(space.overlap(rect(11., 17., 1., 1.), None).is_empty());
}
