//! The shared runtime: scene destructibles stand in the solver, a hit through `Destruction2d`
//! breaks what it reaches, and the fixed-tick system drops and settles what comes loose.
#![cfg(feature = "ecs")]
use engine_core::{Resources, Transform, World};
use engine_destruction::{
    JournalEvent, MaterialPreset, Preset, Recipe, StructureId, journal::DamageKind,
};
use engine_destruction_2d::{
    PieceState,
    runtime::{
        Destruction2d, DestructionEvents, MAX_SCRIPT_HIT_J, MAX_SCRIPT_HIT_PX,
        MAX_SCRIPT_HITS_PER_TICK, ScriptHit, land_script_hits, step_destruction,
    },
};
use engine_physics_rapier2d::{BodyKind, Collider2d, DynamicsWorld, RigidBody2d, Settings, Shape};
use engine_scene::destruction::Destructible;
use std::collections::BTreeMap;

fn wall() -> Destructible {
    Destructible {
        preset: Preset::Structural,
        material: MaterialPreset::Brick,
        structure: String::new(),
        recipe: Some(Recipe::BrickWall {
            size_m: [4.0, 2.0, 0.2],
            brick_m: [0.4, 0.1],
        }),
    }
}

/// A world with a ground, a wall at (320, 200) as scene entity 5, and an uncooked
/// destructible as entity 6.
fn scene() -> (World, BTreeMap<u64, engine_core::Entity>, DynamicsWorld) {
    let mut world = World::new();
    let mut ids = BTreeMap::new();
    ids.insert(5, world.spawn((wall(), Transform::from_xy(320.0, 200.0))));
    let mut uncooked = wall();
    uncooked.recipe = None;
    ids.insert(6, world.spawn((uncooked, Transform::from_xy(0.0, 0.0))));
    let mut sim = DynamicsWorld::new(Settings::default()).unwrap();
    let ground = RigidBody2d {
        id: "ground".into(),
        kind: BodyKind::Fixed,
        collider: Collider2d {
            shape: Shape::Box {
                half: [400.0, 16.0],
            },
            ..Collider2d::default()
        },
        ..RigidBody2d::default()
    };
    sim.spawn(&ground, [320.0, 216.0], 0.0).unwrap();
    (world, ids, sim)
}

fn run(ticks: u32) -> (Destruction2d, DynamicsWorld, Vec<JournalEvent>) {
    let (mut world, ids, mut sim) = scene();
    let d = Destruction2d::build(&world, &ids, &mut sim, None);
    let mut res = Resources::default();
    res.insert(sim);
    res.insert(d);
    let mut journal = Vec::new();
    for tick in 0..ticks {
        if tick == 30 || tick == 31 || tick == 32 {
            // Sledgehammer blows at the wall's middle, 1 m up: pixel (320, 168).
            let d = res.get_mut::<Destruction2d>().unwrap();
            journal.extend(
                d.hit(StructureId(5), DamageKind::Melee, 400.0, [320.0, 168.0], 9)
                    .unwrap(),
            );
        }
        res.get_mut::<DynamicsWorld>().unwrap().step();
        step_destruction(&mut world, &mut res);
        let out = res.remove::<DestructionEvents>().unwrap();
        assert!(out.issue.is_none(), "{:?}", out.issue);
        journal.extend(out.events);
    }
    (
        res.remove::<Destruction2d>().unwrap(),
        res.remove::<DynamicsWorld>().unwrap(),
        journal,
    )
}

/// A destructible with no transform has nowhere to stand: the runtime (Studio's Play, MCP's
/// `debug_session` and the game) lists it once, with the finding the inspector and the
/// `destruction` tool give (validation's code, `scene.destructible_no_transform`), adds
/// no body for it and does not judge its structure, here a good wall and an uncooked one alike.
/// It skipped them without a word (hub #2746). The placed wall beside them still stands.
#[test]
fn a_destructible_with_no_transform_is_listed_once_and_stands_nothing() {
    let (mut world, mut ids, mut sim) = scene();
    ids.insert(7, world.spawn((wall(),)));
    let mut uncooked = wall();
    uncooked.recipe = None;
    ids.insert(8, world.spawn((uncooked,)));
    let d = Destruction2d::build(&world, &ids, &mut sim, None);
    // 210 bricks plus the ground, as without them.
    assert_eq!(sim.ids().count(), 211);
    assert!(d.view(StructureId(5)).is_some());
    assert!(d.view(StructureId(7)).is_none());
    let listed: Vec<_> = d
        .skipped()
        .iter()
        .map(|k| {
            (
                k.entity,
                k.code,
                k.path.as_str(),
                k.message.as_str(),
                k.hint.as_str(),
            )
        })
        .collect();
    let unplaced = |id| {
        (
            id,
            engine_scene::preview::DESTRUCTIBLE_NO_TRANSFORM,
            if id == 7 {
                "scene/entities/7/components/engine.transform"
            } else {
                "scene/entities/8/components/engine.transform"
            },
            "expected an engine.transform, got none",
            "Give it a position.",
        )
    };
    assert_eq!(listed.len(), 3, "{listed:?}");
    assert_eq!((listed[0].0, listed[0].1), (6, "destruction.not_cooked"));
    assert_eq!(listed[1..], [unplaced(7), unplaced(8)]);
    // The same finding the inspector and the `destruction` tool give.
    let f = engine_scene::destruction::no_place(7);
    assert_eq!(
        (f.code, f.path.as_str(), f.hint.as_str()),
        (listed[1].1, listed[1].2, listed[1].4)
    );
}

#[test]
fn scene_destructibles_stand_and_unusable_ones_are_listed_not_fatal() {
    let (world, ids, mut sim) = scene();
    let d = Destruction2d::build(&world, &ids, &mut sim, None);
    assert!(!d.is_empty());
    let view = d.view(StructureId(5)).unwrap();
    assert_eq!(
        view.state(engine_destruction::PieceId(1)),
        Some(PieceState::Intact)
    );
    // 210 bricks plus the ground.
    assert_eq!(sim.ids().count(), 211);
    assert_eq!(d.skipped().len(), 1);
    assert_eq!(
        (d.skipped()[0].entity, d.skipped()[0].code),
        (6, "destruction.not_cooked")
    );
    // The wall is drawn where it stands: its lowest bricks sit on the ground at y = 200.
    let lowest = d
        .bodies(&sim)
        .iter()
        .map(|b| b.position[1] + b.boxes[0].half[1])
        .fold(f32::MIN, f32::max);
    assert!((lowest - 200.0).abs() < 1e-3, "{lowest}");
}

#[test]
fn sledgehammer_blows_knock_bricks_out_that_fall_and_settle_as_rubble() {
    let (d, sim, journal) = run(900);
    let damage = journal
        .iter()
        .filter(|e| matches!(e, JournalEvent::Damage { .. }))
        .count();
    assert_eq!(damage, 3);
    let loose: usize = journal
        .iter()
        .map(|e| match e {
            JournalEvent::Detached { island, .. } => island.len(),
            _ => 0,
        })
        .sum();
    assert!(loose > 0, "{journal:?}");
    let view = d.view(StructureId(5)).unwrap();
    assert_eq!((view.active(), view.waiting()), (0, 0));
    assert!(view.rubble() > 0);
    // Loose bricks with intact bricks under them settle where they are: the side view's
    // hammer strikes into the screen, so nothing knocks them out sideways. They are rubble,
    // no longer part of the wall, and none rose above the wall's top (pixel y 136).
    for b in d.bodies(&sim) {
        if b.state == PieceState::Rubble {
            assert!(
                b.position[1] > 136.0 && b.position[1] < 200.0,
                "{} at {:?}",
                b.id,
                b.position
            );
            assert!(b.rotation.abs() < 0.05, "{} tipped: {}", b.id, b.rotation);
        }
    }
    let (len, _) = d.journal();
    assert_eq!(len, u64::try_from(journal.len()).unwrap());
    assert!(d.recent().count() <= 64);
}

#[test]
fn hits_on_unknown_destructibles_are_refused_and_the_system_is_free_when_unused() {
    let (world, ids, mut sim) = scene();
    let mut d = Destruction2d::build(&world, &ids, &mut sim, None);
    let e = d
        .hit(StructureId(6), DamageKind::Melee, 1.0, [0.0, 0.0], 0)
        .unwrap_err();
    assert_eq!(e.code, "destruction.unknown_structure");
    let mut res = Resources::default();
    res.insert(sim);
    let mut world = world;
    step_destruction(&mut world, &mut res);
    assert!(res.contains::<DynamicsWorld>(), "the solver is left alone");
    assert!(!res.contains::<DestructionEvents>());
}

#[test]
fn the_same_blows_give_the_same_digest_on_every_target() {
    let (a, sa, ja) = run(600);
    let (b, sb, jb) = run(600);
    assert_eq!(ja, jb);
    assert_eq!(a.digest(&sa), b.digest(&sb));
    assert_eq!(a.digest(&sa), RUNTIME_DIGEST, "{:#x}", a.digest(&sa));
}
/// Pinned from native x86_64; `wasm32-wasip1` must give the same.
const RUNTIME_DIGEST: u64 = 0x9411_ad0c_fed8_f49b;

#[test]
fn characters_collide_with_the_standing_wall_and_stand_on_its_rubble() {
    use engine_destruction_2d::runtime::{COLLISION_LAYER, publish_collision};
    use engine_ecs::physics2d::{Aabb2d, CollisionWorld2d};
    use glam::Vec2;
    let (mut world, ids, mut sim) = scene();
    let d = Destruction2d::build(&world, &ids, &mut sim, None);
    let mut res = Resources::default();
    res.insert(sim);
    res.insert(d);
    publish_collision(&mut res).unwrap();
    let boxes = |res: &Resources| {
        res.get::<CollisionWorld2d>()
            .unwrap()
            .statics(COLLISION_LAYER)
            .len()
    };
    assert_eq!(boxes(&res), 210, "every standing brick");
    // A 16 px character walking right along the ground stops at the wall's face (x 256).
    let walker = Aabb2d::new(Vec2::new(200.0, 180.0), Vec2::new(216.0, 196.0)).unwrap();
    let space = res.get::<CollisionWorld2d>().unwrap();
    let moved = space.move_and_slide(walker, Vec2::new(200.0, 0.0), None);
    assert!((moved.applied.x - 40.0).abs() < 1e-3, "{:?}", moved.applied);
    assert!(moved.contacts[0].is_some());

    // Knock the middle out; once everything settles, the rubble is published in its place.
    for tick in 0..900 {
        if (30..33).contains(&tick) {
            res.get_mut::<Destruction2d>()
                .unwrap()
                .hit(StructureId(5), DamageKind::Melee, 400.0, [320.0, 168.0], 9)
                .unwrap();
        }
        res.get_mut::<DynamicsWorld>().unwrap().step();
        step_destruction(&mut world, &mut res);
    }
    let d = res.get::<Destruction2d>().unwrap();
    let view = d.view(StructureId(5)).unwrap();
    assert!(view.rubble() > 0);
    let sim = res.get::<DynamicsWorld>().unwrap();
    let expected: usize = d
        .bodies(sim)
        .iter()
        .filter(|b| b.state != PieceState::Falling)
        .map(|b| b.boxes.len())
        .sum();
    assert_eq!(
        boxes(&res),
        expected,
        "republished: standing bricks plus rubble"
    );
    // Dropped from above the wall, a character lands on top of it, not through it.
    let space = res.get::<CollisionWorld2d>().unwrap();
    let falling = Aabb2d::new(Vec2::new(312.0, 40.0), Vec2::new(328.0, 56.0)).unwrap();
    let landed = space.move_and_slide(falling, Vec2::new(0.0, 400.0), None);
    assert!(landed.contacts[1].is_some(), "it lands on something");
    assert!(
        landed.applied.y < 200.0 - 56.0,
        "above the ground: {:?}",
        landed.applied
    );
    // Nothing changed, so nothing is republished.
    let (sim, mut d) = (
        res.remove::<DynamicsWorld>().unwrap(),
        res.remove::<Destruction2d>().unwrap(),
    );
    let space = res.get_mut::<CollisionWorld2d>().unwrap();
    assert!(!d.publish_collision(&sim, space).unwrap());
}

/// Run the scene for `ticks`, landing what `hits` gives on each tick before the solver steps.
fn run_with(
    ticks: u32,
    mut hits: impl FnMut(u32, &mut Destruction2d) -> Vec<JournalEvent>,
) -> (Destruction2d, DynamicsWorld, Vec<JournalEvent>) {
    let (mut world, ids, mut sim) = scene();
    let d = Destruction2d::build(&world, &ids, &mut sim, None);
    let mut res = Resources::default();
    res.insert(sim);
    res.insert(d);
    let mut journal = Vec::new();
    for tick in 0..ticks {
        journal.extend(hits(tick, res.get_mut::<Destruction2d>().unwrap()));
        res.get_mut::<DynamicsWorld>().unwrap().step();
        step_destruction(&mut world, &mut res);
        journal.extend(res.remove::<DestructionEvents>().unwrap().events);
    }
    (
        res.remove::<Destruction2d>().unwrap(),
        res.remove::<DynamicsWorld>().unwrap(),
        journal,
    )
}

fn script(entity: u64, at_px: [i64; 2], kind: &str, amount_j: i64) -> ScriptHit {
    ScriptHit {
        entity,
        at_px,
        kind: kind.into(),
        amount_j,
    }
}

/// A script's hit (`patina.destruction_damage`) is the hit Studio's Play and MCP's
/// `debug_session` send: the same journal and digest, on every target.
#[test]
fn script_hits_land_as_play_and_debug_session_hits_do() {
    let blows = [30, 31, 32];
    let (a, sa, ja) = run_with(600, |tick, d| {
        if !blows.contains(&tick) {
            return Vec::new();
        }
        let landed = land_script_hits(Some(d), &[script(5, [320, 168], "melee", 400)]);
        assert_eq!(landed.len(), 1);
        let (at, events) = landed.into_iter().next().unwrap().unwrap();
        assert_eq!(at, u64::from(tick));
        events
    });
    let (b, sb, jb) = run_with(600, |tick, d| {
        if blows.contains(&tick) {
            d.hit(StructureId(5), DamageKind::Melee, 400.0, [320.0, 168.0], 0)
                .unwrap()
        } else {
            Vec::new()
        }
    });
    assert_eq!(ja, jb);
    assert_eq!(a.digest(&sa), b.digest(&sb));
    assert!(a.view(StructureId(5)).unwrap().rubble() > 0);
    assert_eq!(a.digest(&sa), SCRIPT_DIGEST, "{:#x}", a.digest(&sa));
}
/// Pinned from native x86_64; `wasm32-wasip1` must give the same.
const SCRIPT_DIGEST: u64 = 0x128f_57ed_bcca_39e2;

/// Every refused script hit names why and changes nothing; at most
/// `MAX_SCRIPT_HITS_PER_TICK` land in one script tick.
#[test]
fn refused_script_hits_change_nothing_and_a_script_tick_lands_at_most_the_cap() {
    let (world, ids, mut sim) = scene();
    let mut d = Destruction2d::build(&world, &ids, &mut sim, None);
    let before = (d.digest(&sim), d.journal());
    let bad = [
        (
            script(5, [320, 168], "pebble", 400),
            "destruction.damage_kind_unknown",
            "kind",
        ),
        (
            script(5, [MAX_SCRIPT_HIT_PX + 1, 168], "melee", 400),
            "destruction.hit_out_of_range",
            "x",
        ),
        (
            script(5, [320, -MAX_SCRIPT_HIT_PX - 1], "melee", 400),
            "destruction.hit_out_of_range",
            "y",
        ),
        (
            script(5, [320, 168], "melee", -1),
            "destruction.hit_out_of_range",
            "amount",
        ),
        (
            script(5, [320, 168], "melee", MAX_SCRIPT_HIT_J + 1),
            "destruction.hit_out_of_range",
            "amount",
        ),
        (
            script(6, [0, 0], "melee", 400),
            "destruction.unknown_structure",
            "entity 6",
        ),
        (
            script(99, [0, 0], "melee", 400),
            "destruction.unknown_structure",
            "entity 99",
        ),
    ];
    for (hit, code, path) in &bad {
        let out = land_script_hits(Some(&mut d), std::slice::from_ref(hit));
        let e = out[0].as_ref().unwrap_err();
        assert_eq!((e.code, e.path.as_str()), (*code, *path), "{e:?}");
        assert!(!e.expected.is_empty() && !e.hint.is_empty());
    }
    assert_eq!(
        (d.digest(&sim), d.journal()),
        before,
        "refusals changed nothing"
    );
    // The edges of each range land.
    for hit in [
        script(5, [320, 168], "explosive", 0),
        script(5, [MAX_SCRIPT_HIT_PX, -MAX_SCRIPT_HIT_PX], "bullet", 1),
    ] {
        assert!(land_script_hits(Some(&mut d), &[hit])[0].is_ok());
    }
    // No destruction standing: refused, with the debug session's code.
    let out = land_script_hits(None, &[script(5, [320, 168], "melee", 400)]);
    assert_eq!(
        out[0].as_ref().unwrap_err().code,
        "destruction.none_standing"
    );
    // One script tick asking for more than the cap: the first ones land, the rest do not.
    let cap = usize::try_from(MAX_SCRIPT_HITS_PER_TICK).unwrap();
    let many = vec![script(5, [320, 190], "melee", 1); cap + 2];
    let out = land_script_hits(Some(&mut d), &many);
    assert!(out[..cap].iter().all(Result::is_ok));
    for e in &out[cap..] {
        assert_eq!(e.as_ref().unwrap_err().code, "destruction.too_many_hits");
    }
}
