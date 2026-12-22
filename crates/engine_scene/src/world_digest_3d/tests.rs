use super::*;
use crate::step_scene_3d;
use engine_core::{Resources, World};
use glam::{Quat, Vec3};

const CONTENT: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31,
];

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn simulation(id: u64, parent: Option<u64>) -> DigestEntity3d {
    DigestEntity3d::Simulation {
        id: Some(SceneEntityId(id)),
        parent: parent.map(SceneEntityId),
        local: Transform::IDENTITY,
        motion: None,
    }
}

fn pose(local: Transform, motion: Option<LinearMotion3d>) -> DigestEntity3d {
    DigestEntity3d::Simulation {
        id: Some(SceneEntityId(7)),
        parent: None,
        local,
        motion,
    }
}

fn motion(origin_x: f32, delta_x: f32, duration: u32) -> LinearMotion3d {
    LinearMotion3d::new(
        SceneEntityId(7),
        Vec3::X * origin_x,
        Vec3::X * delta_x,
        duration,
    )
    .unwrap()
}

fn digest(entities: &[DigestEntity3d]) -> [u8; 32] {
    world_digest_3d(CONTENT, &SceneClock::default(), entities).unwrap()
}

fn refused(entities: &[DigestEntity3d]) -> WorldDigestError3d {
    world_digest_3d(CONTENT, &SceneClock::default(), entities).unwrap_err()
}

#[test]
fn canonical_bytes_and_sha256_at_completed_ticks_0_60_120() {
    // Independent LE fixture for one box moving two metres in 120 ticks.
    const PREFIX: &str =
        "776f726c6433642f31000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
    const COUNT_ID_TAGS: &str = "010000000000000007000000000000000001";
    const SUFFIX: &str = "00000000000000000000000000000000000000000000803f0000803f0000803f0000803f0100000000000000000000000000000040000000000000000078000000";
    let mut world = World::new();
    let mut resources = Resources::new();
    let mut clock = SceneClock::default();
    let m = motion(0., 2., 120);
    let entity = world.spawn((m.scene_id(), m, Transform::IDENTITY));
    for (tick, tick_le, x_le, expected) in [
        (
            0,
            "0000000000000000",
            "00000000",
            "0fae110870ac436d9fd23af17805fda38cc3868385c7c600d548806e158ef62b",
        ),
        (
            60,
            "3c00000000000000",
            "0000803f",
            "48e9c800b57efd7bc97060a65c513bf00489a44a93bab9ae9bb8fed4f3cccce9",
        ),
        (
            120,
            "7800000000000000",
            "00000040",
            "65aa62f56beb0cf9edcba53739e2762a724122e30e6da9363a8d6ae654154753",
        ),
    ] {
        while clock.completed_ticks() < tick {
            step_scene_3d(&mut world, &mut resources, &mut clock).unwrap();
        }
        let rows = [pose(*world.get::<&Transform>(entity).unwrap(), Some(m))];
        let bytes = world_bytes_3d(CONTENT, &clock, &rows).unwrap();
        assert_eq!(
            hex(&bytes),
            format!("{PREFIX}{tick_le}{COUNT_ID_TAGS}{x_le}{SUFFIX}")
        );
        assert_eq!(
            hex(&world_digest_3d(CONTENT, &clock, &rows).unwrap()),
            expected
        );
    }
}

#[test]
fn mixed_profiles_use_numeric_order_and_the_authored_overlay_without_trig() {
    let root = simulation(0, None);
    let middle = simulation(1 << 32, None);
    let overlay = DigestEntity3d::Overlay {
        id: Some(SceneEntityId(u64::MAX)),
        parent: Some(SceneEntityId(0)),
        xy: [-3., 2.],
        z: 0.5,
        rotation_deg: -60.,
        scale_xy: [2., -0.5],
    };
    let rows = [overlay, DigestEntity3d::VisualOnly, middle, root];
    assert_eq!(digest(&rows), digest(&[root, overlay, middle]));
    let bytes = world_bytes_3d(CONTENT, &SceneClock::default(), &rows).unwrap();
    assert_eq!(&bytes[49..57], &3u64.to_le_bytes());
    assert_eq!(&bytes[57..65], &0u64.to_le_bytes());
    assert_eq!(&bytes[108..116], &(1u64 << 32).to_le_bytes());
    assert_eq!(
        hex(&bytes[159..]),
        "ffffffffffffffff01000000000000000002000040c0000000400000003f000070c200000040000000bf00"
    );
    assert_ne!(
        digest(&[root, middle]),
        digest(&[root, simulation(1 << 32, Some(0))])
    );
    assert_ne!(digest(&rows), digest(&[root, middle]));
    assert_eq!(digest(&[DigestEntity3d::VisualOnly]), digest(&[]));
}

#[test]
fn sign_of_zero_is_erased_and_quaternion_sign_and_near_unit_bits_survive() {
    let signed = Transform {
        position: Vec3::splat(-0.),
        rotation: Quat::from_xyzw(-0., 0., -0., 1.),
        scale: Vec3::ONE,
    };
    let base = digest(&[pose(Transform::IDENTITY, None)]);
    assert_eq!(digest(&[pose(signed, None)]), base);
    assert_eq!(
        digest(&[pose(signed, Some(motion(-0., -0., 5)))]),
        digest(&[pose(Transform::IDENTITY, Some(motion(0., 0., 5)))])
    );
    for w in [-1., 1.00004] {
        let pose3d = Transform {
            rotation: Quat::from_xyzw(0., 0., 0., w),
            ..signed
        };
        assert_ne!(digest(&[pose(pose3d, None)]), base);
    }
    let pose3d = Transform {
        position: Vec3::new(1., 2., 3.),
        rotation: Quat::from_xyzw(0.5, -0.5, 0.5, -0.5),
        scale: Vec3::new(4., 5., 6.),
    };
    let bytes = world_bytes_3d(CONTENT, &SceneClock::default(), &[pose(pose3d, None)]).unwrap();
    assert_eq!(
        hex(&bytes[67..]),
        "0000803f00000040000040400000003f000000bf0000003f000000bf000080400000a0400000c04000"
    );
}

#[test]
fn content_tick_and_every_motion_field_affect_an_otherwise_identical_pose() {
    let at = |m| [pose(Transform::IDENTITY, m)];
    let rows = at(Some(motion(0., 2., 120)));
    let expected = digest(&rows);
    for m in [
        None,
        Some(motion(1., 2., 120)),
        Some(motion(0., 3., 120)),
        Some(motion(0., 2., 121)),
    ] {
        assert_ne!(expected, digest(&at(m)));
    }
    let mut other = CONTENT;
    other[31] ^= 1;
    assert_ne!(
        expected,
        world_digest_3d(other, &SceneClock::default(), &rows).unwrap()
    );
    let future = SceneClock::from_completed_ticks(1 << 32);
    assert_ne!(expected, world_digest_3d(CONTENT, &future, &rows).unwrap());
    let end = world_bytes_3d(CONTENT, &SceneClock::from_completed_ticks(u64::MAX), &[]).unwrap();
    assert_eq!(&end[41..49], &u64::MAX.to_le_bytes());
    let max = at(Some(motion(0., 2., u32::MAX)));
    let bytes = world_bytes_3d(CONTENT, &future, &max).unwrap();
    assert!(bytes.ends_with(&u32::MAX.to_le_bytes()));
}

#[test]
fn missing_duplicate_and_mismatched_bindings_are_errors_in_any_order() {
    let missing = DigestEntity3d::Simulation {
        id: None,
        parent: None,
        local: Transform::IDENTITY,
        motion: None,
    };
    let a = simulation(8, None);
    let b = simulation(5, None);
    assert_eq!(refused(&[a, missing]).code, "unbound_simulation_entity");
    assert_eq!(refused(&[missing, a]), refused(&[a, missing]));
    let duplicate = refused(&[a, b, a, b]);
    assert_eq!(duplicate.code, "duplicate_scene_id");
    assert_eq!(duplicate.path, "entities[5].id");
    assert_eq!(duplicate, refused(&[b, a, b, a]));
    let other = LinearMotion3d::new(SceneEntityId(3), Vec3::ZERO, Vec3::X, 1).unwrap();
    assert_eq!(
        refused(&[pose(Transform::IDENTITY, Some(other))]).code,
        "motion_id_mismatch"
    );
}

#[test]
fn parent_chains_are_checked_without_recursion() {
    let mut rows: Vec<_> = (0u64..4096)
        .map(|id| simulation(id, Some(id + 1)))
        .collect();
    let error = refused(&rows);
    assert_eq!(error.code, "missing_parent");
    assert_eq!(error.path, "entities[4095].parent");
    rows.push(simulation(4096, None));
    let before = digest(&rows);
    rows.reverse();
    assert_eq!(before, digest(&rows));
    rows[0] = simulation(4096, Some(2048));
    let cycle = refused(&rows);
    assert_eq!(cycle.code, "parent_cycle");
    assert_eq!(cycle.path, "entities[4096].parent");
    assert_eq!(cycle.got, "2048");
    assert_eq!(refused(&[simulation(1, Some(1))]).code, "parent_cycle");
}

#[test]
fn invalid_local_and_overlay_values_refuse_with_field_and_axis() {
    let mut local = Transform::IDENTITY;
    local.position.y = f32::NEG_INFINITY;
    let bad = refused(&[pose(local, None)]);
    assert_eq!(bad.code, "non_finite");
    assert_eq!(bad.path, "entities[7].position_m");
    assert_eq!(bad.index, Some(1));
    local = Transform::IDENTITY;
    local.rotation = Quat::from_xyzw(0., 0., 0., f32::NAN);
    assert_eq!(refused(&[pose(local, None)]).index, Some(3));
    local.rotation = Quat::from_xyzw(0., 0., 0., 1.000075);
    assert_eq!(refused(&[pose(local, None)]).code, "quat_not_unit");
    local = Transform::IDENTITY;
    local.scale.z = 0.;
    assert_eq!(refused(&[pose(local, None)]).code, "out_of_range");
    let overlay = DigestEntity3d::Overlay {
        id: Some(SceneEntityId(3)),
        parent: None,
        xy: [0., 0.],
        z: 0.,
        rotation_deg: 1.,
        scale_xy: [f32::NAN, 1.],
    };
    let failure = refused(&[pose(local, None), overlay]);
    assert_eq!(failure.path, "entities[3].scale_xy");
    assert_eq!(failure.index, Some(0));
}

#[test]
fn count_and_size_limits_are_checked_before_allocation() {
    let mut layout = Layout {
        count: u64::from(u32::MAX),
        bytes: HEADER_BYTES,
    };
    layout.add(51).unwrap();
    assert_eq!(layout.count, 1 << 32);
    for (count, bytes, width) in [
        (u64::MAX, 0, 35),
        (0, u64::MAX, 51),
        (0, 0, 1 << 32),
        (0, MAX_WORLD_DIGEST_BYTES - 1, 35),
    ] {
        let mut layout = Layout { count, bytes };
        assert_eq!(
            layout.add(width).unwrap_err().code,
            "world_digest_too_large"
        );
        assert_eq!((layout.count, layout.bytes), (count, bytes));
    }
}

#[test]
fn collect_digest_entities_and_content_identity_ignore_derived_glb_children_and_bind_static_edits()
{
    use crate::{ComponentRegistry, EntityRecord, PrefabRegistry, SceneDocument};
    use serde_json::json;
    use std::collections::BTreeMap;

    let reg = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::new();

    let mut doc = SceneDocument::new_3d("DigestWorld");
    doc.entities.insert(
        SceneEntityId(1),
        EntityRecord {
            id: SceneEntityId(1),
            prefab: None,
            components: BTreeMap::from([
                (
                    "engine.transform".into(),
                    json!({
                        "xy": [0.0, 2.0],
                        "z": 5.0,
                        "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
                        "scale_xy": [1.0, 1.0],
                        "scale_z": 1.0
                    }),
                ),
                ("engine.camera3d".into(), json!({ "order": 0 })),
            ]),
            extra: BTreeMap::new(),
        },
    );

    let mut prep_a = crate::prepare_play_scene_3d_with(&doc, &reg, &prefabs, |_, _| {
        unreachable!("camera-only map reads no .glb")
    })
    .unwrap();
    let world = prep_a.preview.world_mut();
    let clock = SceneClock::from_completed_ticks(0);
    let id_a = prep_a.content_identity;
    let hex_a = world_digest_3d_hex(id_a, &clock, &world).unwrap();
    assert_eq!(hex_a.len(), 64);

    // Derived GLB child node carries a gltf_node RenderOrderKey3d without SceneEntityId:
    // it is classified as VisualOnly and must not alter the simulation world digest.
    world.spawn((
        engine_core::RenderOrderKey3d::glb(1, 0, 0),
        Transform::from_xyz(3.0, 4.0, 5.0),
    ));
    assert_eq!(world_digest_3d_hex(id_a, &clock, &world).unwrap(), hex_a);

    // Untransformed bound entity gets pose tag 0 and never collides with an entity at origin:
    let mut world_no_tf = engine_core::World::new();
    let e_no_tf = crate::spawn::spawn_marked(&mut world_no_tf, crate::document::Space::ThreeD);
    world_no_tf
        .insert(
            e_no_tf,
            (SceneEntityId(9), engine_core::RenderOrderKey3d::root(9)),
        )
        .unwrap();
    let mut world_origin = engine_core::World::new();
    let e_origin = crate::spawn::spawn_marked(&mut world_origin, crate::document::Space::ThreeD);
    world_origin
        .insert(
            e_origin,
            (
                SceneEntityId(9),
                engine_core::RenderOrderKey3d::root(9),
                Transform::IDENTITY,
            ),
        )
        .unwrap();
    assert_ne!(
        world_digest_3d_hex(id_a, &clock, &world_no_tf).unwrap(),
        world_digest_3d_hex(id_a, &clock, &world_origin).unwrap()
    );

    // Changing static Camera3d settings changes prepare_play_scene_3d content_identity:
    doc.entities
        .get_mut(&SceneEntityId(1))
        .unwrap()
        .components
        .insert("engine.camera3d".into(), json!({ "order": 2 }));
    let id_b = crate::prepare_play_scene_3d_with(&doc, &reg, &prefabs, |_, _| {
        unreachable!("camera-only map reads no .glb")
    })
    .unwrap()
    .content_identity;
    assert_ne!(id_a, id_b);
    assert_ne!(world_digest_3d_hex(id_b, &clock, &world).unwrap(), hex_a);
}
