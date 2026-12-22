use super::*;
use engine_core::Entity;
use glam::Quat;

struct Run {
    world: World,
    resources: Resources,
    clock: SceneClock,
    pacer: ScenePacer3d,
    mover: Entity,
}

fn motion(id: u64) -> LinearMotion3d {
    LinearMotion3d::new(
        SceneEntityId(id),
        Vec3::new(-6., 2., 1.),
        Vec3::new(12., -4., 3.),
        120,
    )
    .unwrap()
}

impl Run {
    fn new() -> Self {
        let mut world = World::new();
        let m = motion(1);
        let start = Transform {
            position: m.origin_m(),
            rotation: Quat::from_xyzw(0.5, 0.5, 0.5, 0.5),
            scale: Vec3::new(2., 3., 4.),
        };
        let mover = world.spawn((
            m,
            m.scene_id(),
            start,
            PreviousTransform(start),
            GlobalTransform::from(start),
        ));
        Self {
            world,
            resources: Resources::new(),
            clock: SceneClock::default(),
            pacer: ScenePacer3d::default(),
            mover,
        }
    }

    fn step(&mut self) -> Result<u64, SceneSdkError> {
        step_scene_3d(&mut self.world, &mut self.resources, &mut self.clock)
    }

    fn present(&mut self, ns: u64, playing: bool) -> Result<PaceReport3d, SceneSdkError> {
        self.pacer.present_ns(
            &mut self.world,
            &mut self.resources,
            &mut self.clock,
            ns,
            playing,
        )
    }

    fn pose(&self) -> Transform {
        *self.world.get::<&Transform>(self.mover).unwrap()
    }

    fn previous(&self) -> Transform {
        self.world.get::<&PreviousTransform>(self.mover).unwrap().0
    }

    fn global(&self) -> GlobalTransform {
        *self.world.get::<&GlobalTransform>(self.mover).unwrap()
    }
}

#[test]
fn ticks_0_60_120_preserve_rotation_scale_and_freeze_the_completed_pose() {
    let mut run = Run::new();
    let start = run.pose();
    assert_eq!(run.clock.completed_ticks(), 0);
    assert_eq!(start.position, Vec3::new(-6., 2., 1.));
    for k in 1..=121 {
        let previous = run.pose();
        assert_eq!(run.step().unwrap(), k);
        assert_eq!(run.clock.completed_ticks(), k);
        assert_eq!(run.previous(), previous);
        let pose = run.pose();
        assert_eq!(pose.rotation, start.rotation);
        assert_eq!(pose.scale, start.scale);
        assert_eq!(run.global(), GlobalTransform::from(pose));
        match k {
            60 => {
                assert_eq!(pose.position, Vec3::new(0., 0., 2.5));
                freeze_scene_3d(&mut run.world);
                assert_eq!(run.previous(), pose);
                assert_eq!(run.clock.completed_ticks(), k);
            }
            120 | 121 => assert_eq!(pose.position, Vec3::new(6., -2., 4.)),
            _ => {}
        }
    }
}

#[test]
fn full_width_duration_and_ticks_round_once_from_the_frozen_origin() {
    let m = LinearMotion3d::new(
        SceneEntityId(u64::MAX),
        Vec3::splat(-10_000.),
        Vec3::splat(20_000.),
        u32::MAX,
    )
    .unwrap();
    assert_eq!(m.position_at(0), Vec3::splat(-10_000.));
    // The first tick past the midpoint is about 2.328e-6. A phase rounded
    // to f32 before the multiply instead yields exactly zero.
    assert_eq!(m.position_at(1 << 31).x.to_bits(), 0x361c_4000);
    assert_eq!(m.position_at(1 << 32), Vec3::splat(10_000.));
    assert_eq!(m.position_at(u64::MAX), Vec3::splat(10_000.));

    let mut run = Run::new();
    run.world.get::<&mut Transform>(run.mover).unwrap().position = Vec3::splat(300.);
    run.step().unwrap();
    assert_eq!(run.pose().position, Vec3::new(-5.9, 1.966_666_7, 1.025));
}

#[test]
fn validates_both_authored_and_canonical_endpoints() {
    let id = SceneEntityId(3);
    for (origin, delta, field) in [
        (10_000.000_01, -1.0, "origin_m"),
        (-10_000.0, -0.000_01, "endpoint_m"),
        // In f64 the sum is 10,000 but rounding each input to f32 makes
        // the sum of the canonical values exceed the limit.
        (9_999.9, 0.1, "endpoint_m"),
        (f64::NAN, 0.0, "origin_m"),
        (0.0, f64::INFINITY, "endpoint_m"),
    ] {
        let error =
            LinearMotion3d::from_authored(id, [0., origin, 0.], [0., delta, 0.], 1).unwrap_err();
        let location = error.field_location().unwrap();
        assert_eq!(location.index, Some(1));
        assert!(location.field.ends_with(field));
    }
    assert!(LinearMotion3d::new(id, Vec3::ZERO, Vec3::X, 0).is_err());
    let full = LinearMotion3d::from_authored(id, [10_000.; 3], [-20_000.; 3], 1).unwrap();
    assert_eq!(full.position_at(1), Vec3::splat(-10_000.));
}

#[test]
fn failures_are_ordered_by_scene_id_and_publish_no_earlier_writes() {
    for ids in [[9, 4], [4, 9]] {
        let mut run = Run::new();
        let before = (run.pose(), run.previous(), run.global());
        for id in ids {
            run.world.spawn((motion(id),));
        }
        let err = run.present(100_000_000, true).unwrap_err();
        assert!(err.to_string().contains("missing_transform"));
        assert_eq!(err.field_location().unwrap().field, "entities[4].transform");
        assert_eq!(run.clock, SceneClock::default());
        assert_eq!(run.pacer, ScenePacer3d::default());
        assert_eq!((run.pose(), run.previous(), run.global()), before);
    }
    let mut run = Run::new();
    let extra = run.world.spawn((motion(1), Transform::IDENTITY));
    assert!(
        run.step()
            .unwrap_err()
            .to_string()
            .contains("duplicate_motion")
    );
    run.world.despawn(extra).unwrap();
    *run.world.get::<&mut SceneEntityId>(run.mover).unwrap() = SceneEntityId(7);
    assert!(
        run.step()
            .unwrap_err()
            .to_string()
            .contains("motion_id_mismatch")
    );
    assert_eq!(run.clock.completed_ticks(), 0);
}

#[test]
fn different_present_partitions_reach_the_same_fixed_pose() {
    let mut a = Run::new();
    let mut b = Run::new();
    for _ in 0..100 {
        a.present(10_000_000, true).unwrap();
    }
    for _ in 0..10 {
        for ms in [1, 32, 14, 53] {
            b.pacer
                .present(
                    &mut b.world,
                    &mut b.resources,
                    &mut b.clock,
                    Duration::from_millis(ms),
                    true,
                )
                .unwrap();
        }
    }
    assert_eq!(a.clock.completed_ticks(), 60);
    assert_eq!(a.clock, b.clock);
    assert_eq!((a.pose(), a.previous()), (b.pose(), b.previous()));
    assert_eq!(a.pacer, ScenePacer3d::default());
    assert_eq!(a.pacer, b.pacer);
}

#[test]
fn cap_reports_dropped_time_pause_holds_debt_and_stepping_does_not_spend_it() {
    let mut run = Run::new();
    assert_eq!(
        run.present(u64::MAX, true).unwrap(),
        PaceReport3d {
            steps: 8,
            dropped_ns: u64::MAX - 250_000_000,
            backlog_ticks: 7,
        }
    );
    let debt = run.pacer;
    let paused = run.present(u64::MAX, false).unwrap();
    assert_eq!(
        (paused.steps, paused.dropped_ns, paused.backlog_ticks),
        (0, 0, 7)
    );
    assert_eq!(run.clock.completed_ticks(), 8);
    let tick = run
        .pacer
        .single_step(&mut run.world, &mut run.resources, &mut run.clock)
        .unwrap();
    assert_eq!(tick, 9);
    assert_eq!(run.previous(), run.pose());
    assert_eq!(run.pacer, debt);
    assert_eq!(run.present(0, true).unwrap().steps, 7);
    assert_eq!(run.clock.completed_ticks(), 16);
    assert_eq!(run.present(16_666_666, true).unwrap().steps, 0);
    assert_eq!(run.present(1, true).unwrap().steps, 1);
}

#[test]
fn restore_resumes_from_original_origin_without_fractional_time_or_old_debt() {
    let mut source = Run::new();
    for _ in 0..60 {
        source.step().unwrap();
    }
    let snapshot = source.pose();
    let m = *source.world.get::<&LinearMotion3d>(source.mover).unwrap();
    let frozen =
        LinearMotion3d::new(m.scene_id(), m.origin_m(), m.delta_m(), m.duration_ticks()).unwrap();
    let mut loaded = Run::new();
    loaded.present(250_000_000, true).unwrap();
    loaded.present(200_000_001, true).unwrap();
    loaded
        .world
        .insert(
            loaded.mover,
            (snapshot, GlobalTransform::from(snapshot), frozen),
        )
        .unwrap();
    loaded
        .pacer
        .restore(&mut loaded.clock, source.clock.completed_ticks());
    freeze_scene_3d(&mut loaded.world);
    assert_eq!(loaded.previous(), snapshot);
    assert_eq!(loaded.present(16_666_666, true).unwrap().steps, 0);
    assert_eq!(loaded.present(1, true).unwrap().steps, 1);
    source.step().unwrap();
    assert_eq!(loaded.clock, source.clock);
    assert_eq!(loaded.pose(), source.pose());
    assert_eq!(
        loaded.pose().position,
        Vec3::new(0.1, -0.033_333_335, 2.525)
    );
}

#[test]
fn overflow_refuses_before_motion_or_pacing_changes() {
    let mut run = Run::new();
    let start = run.pose();
    run.clock = SceneClock::from_completed_ticks(u64::MAX - 1);
    assert!(run.present(40_000_000, true).is_err());
    assert_eq!(run.clock.completed_ticks(), u64::MAX - 1);
    assert_eq!(run.pose(), start);
    assert_eq!(run.step().unwrap(), u64::MAX);
    let previous = run.previous();
    assert!(
        run.step()
            .unwrap_err()
            .to_string()
            .contains("tick_overflow")
    );
    assert_eq!(run.previous(), previous);
    assert_eq!(run.clock.completed_ticks(), u64::MAX);
    run.clock = SceneClock::default();
    assert!(
        run.pacer
            .present(
                &mut run.world,
                &mut run.resources,
                &mut run.clock,
                Duration::MAX,
                true
            )
            .is_err()
    );
    run.pacer.pending = u64::MAX - 59;
    assert!(run.present(1, true).is_err());
    assert_eq!(run.pacer.pending, u64::MAX - 59);
    assert_eq!(run.clock.completed_ticks(), 0);
}

#[test]
fn invalid_pose_cannot_publish_an_earlier_transform_or_global_matrix() {
    for (position, scale, field) in [
        (Vec3::splat(10_001.), Vec3::ONE, "position_m"),
        (Vec3::splat(f32::NAN), Vec3::ONE, "position_m"),
        (Vec3::ZERO, Vec3::new(1., 1., 0.0009), "scale"),
        (Vec3::ZERO, Vec3::new(1., f32::MAX, 1.), "scale"),
        (Vec3::ZERO, Vec3::new(f32::INFINITY, 1., 1.), "scale"),
    ] {
        let mut run = Run::new();
        let before = (run.pose(), run.previous(), run.global());
        let bad = Transform {
            position,
            scale,
            ..Transform::IDENTITY
        };
        run.world.spawn((motion(2), bad, GlobalTransform::IDENTITY));
        let err = run.step().unwrap_err();
        assert_eq!(
            err.field_location().unwrap().field,
            format!("entities[2].{field}")
        );
        assert_eq!(run.clock.completed_ticks(), 0);
        assert_eq!((run.pose(), run.previous(), run.global()), before);
    }
    let mut run = Run::new();
    run.world.get::<&mut Transform>(run.mover).unwrap().scale = Vec3::new(0.001, 1., 10_000.);
    run.step().unwrap();
    assert_eq!(run.global(), GlobalTransform::from(run.pose()));
    assert!(run.global().0.is_finite());
}

#[test]
fn squared_quaternion_tolerance_rejects_both_sides_without_normalizing() {
    // Both magnitudes are within 0.0001 of one. Their squares are outside.
    for w in [0.999_925, 1.000_075, f32::INFINITY] {
        let mut run = Run::new();
        let before = (run.pose(), run.previous(), run.global());
        let q = Quat::from_xyzw(0., 0., 0., w);
        let bad = run.world.spawn((
            motion(2),
            Transform {
                rotation: q,
                ..Transform::IDENTITY
            },
        ));
        let err = run.step().unwrap_err();
        assert_eq!(
            err.field_location().unwrap().field,
            "entities[2].rotation_xyzw"
        );
        assert_eq!(run.clock.completed_ticks(), 0);
        assert_eq!(run.world.get::<&Transform>(bad).unwrap().rotation, q);
        assert_eq!((run.pose(), run.previous(), run.global()), before);
    }
}

#[test]
fn instantiate_3d_freezes_authored_motion_origin_propagates_hierarchy_and_rolls_back_on_error() {
    use crate::{ComponentRegistry, EntityRecord, PrefabRegistry, SceneDocument};
    use std::collections::BTreeMap;

    let reg = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::new();

    let mut doc = SceneDocument::new_3d("Motion3d");
    doc.entities.insert(
        SceneEntityId(10),
        EntityRecord {
            id: SceneEntityId(10),
            prefab: None,
            components: BTreeMap::from([
                (
                    "engine.linear_motion3d".into(),
                    json!({ "delta_m": [6.0, 0.0, -3.0], "duration_ticks": 60 }),
                ),
                (
                    "engine.transform".into(),
                    json!({
                        "xy": [1.0, 2.0],
                        "z": 4.0,
                        "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
                        "scale_xy": [1.0, 1.0],
                        "scale_z": 1.0
                    }),
                ),
            ]),
            extra: BTreeMap::new(),
        },
    );

    let mut world = World::new();
    let mut res = Resources::new();
    let inst = doc
        .instantiate_with_resources(&mut world, &mut res, &reg, &prefabs)
        .unwrap();
    assert!(res.get::<engine_core::RenderOrderContract3d>().is_some());
    let parent_e = inst.scene_to_ecs[&SceneEntityId(10)];
    let child_e = world.spawn((
        engine_core::RenderOrderKey3d::glb(10, 0, 0),
        Parent(parent_e),
        Transform::from_xyz(0.5, 1.0, -0.5),
        PreviousTransform(Transform::from_xyz(0.5, 1.0, -0.5)),
        GlobalTransform::IDENTITY,
    ));
    engine_ecs::propagate_hierarchy_3d(&mut world, engine_mesh::MAX_HIERARCHY_DEPTH_3D).unwrap();

    let mut clock = SceneClock::default();
    for _ in 0..30 {
        step_scene_3d(&mut world, &mut res, &mut clock).unwrap();
    }
    assert_eq!(clock.completed_ticks(), 30);
    assert_eq!(
        world.get::<&Transform>(parent_e).unwrap().position,
        Vec3::new(4.0, 2.0, 2.5)
    );
    assert_eq!(
        world
            .get::<&GlobalTransform>(child_e)
            .unwrap()
            .0
            .w_axis
            .truncate(),
        Vec3::new(4.5, 3.0, 2.0)
    );

    // Out-of-range endpoint (9_500 + 1_000 > 10_000) rolls back spawned entities cleanly:
    let mut bad_doc = SceneDocument::new_3d("BadEndpoint");
    bad_doc.entities.insert(
        SceneEntityId(1),
        EntityRecord {
            id: SceneEntityId(1),
            prefab: None,
            components: BTreeMap::from([
                (
                    "engine.linear_motion3d".into(),
                    json!({ "delta_m": [1000.0, 0.0, 0.0], "duration_ticks": 60 }),
                ),
                (
                    "engine.transform".into(),
                    json!({
                        "xy": [9500.0, 0.0],
                        "z": 0.0,
                        "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
                        "scale_xy": [1.0, 1.0],
                        "scale_z": 1.0
                    }),
                ),
            ]),
            extra: BTreeMap::new(),
        },
    );
    let mut clean_world = World::new();
    assert!(
        bad_doc
            .instantiate(&mut clean_world, &reg, &prefabs)
            .is_err()
    );
    assert_eq!(clean_world.len(), 0);
}
