//! `engine.transform` in a 2D and in a 3D scene: which fields each uses, and that a 3D
//! rotation, depth and depth scale survive a write and a read bit for bit. Pure; run on native
//! and under Wasmtime.
use engine_core::{Entity, Transform, World};
use engine_scene::{
    ComponentDescriptor, ComponentRegistry,
    document::Space,
    spawn::{space_of, spawn_marked},
};
use serde_json::{Value, json};

fn transform() -> ComponentDescriptor {
    *ComponentRegistry::with_engine_defaults()
        .get("engine.transform")
        .unwrap()
}

fn attached(space: Space, value: &Value) -> (World, Entity) {
    let mut world = World::new();
    let entity = spawn_marked(&mut world, space);
    transform().attach(&mut world, entity, value).unwrap();
    (world, entity)
}

/// Code, field and axis of the refusal of `value`.
fn refused(space: Space, value: Value) -> (&'static str, String, Option<u32>) {
    let mut world = World::new();
    let entity = spawn_marked(&mut world, space);
    let error = transform()
        .attach(&mut world, entity, &value)
        .expect_err(&value.to_string());
    assert!(world.get::<&Transform>(entity).is_err(), "nothing attached");
    let refusal = error.field_refusal().expect("a typed refusal");
    (refusal.detail.code(), refusal.field.clone(), refusal.index)
}

#[test]
fn each_space_has_its_own_defaults() {
    assert_eq!(
        transform().default_for(Space::TwoD).to_string(),
        r#"{"rotation_deg":0.0,"scale_xy":[1.0,1.0],"xy":[0.0,0.0],"z":0.0}"#
    );
    let default = transform().default_for(Space::ThreeD);
    assert_eq!(
        default.to_string(),
        r#"{"rotation_xyzw":[0.0,0.0,0.0,1.0],"scale_xy":[1.0,1.0],"scale_z":1.0,"xy":[0.0,0.0],"z":0.0}"#
    );
    // A sparse object leaves every other setting at its default.
    let (world, entity) = attached(Space::ThreeD, &json!({}));
    assert_eq!(
        *world.get::<&Transform>(entity).unwrap(),
        Transform::default()
    );
    let stored = (transform().serialize_entity)(&world, entity).unwrap();
    assert_eq!(stored, default);
}

#[test]
fn a_3d_transform_is_read_and_written_bit_for_bit() {
    // Near-unit and negative rotations are kept as given: not normalized, sign and all.
    for q in [
        [0.5_f32, -0.5, 0.5, -0.5],
        [0.0, 0.0, 0.0, -1.0],
        [0.1, 0.2, 0.3, 0.927_36],
        [0.000_01, 0.0, 0.0, 1.000_01],
    ] {
        let given = json!({
            "xy": [1.25_f32, -9_999.9_f32], "z": 0.1_f32, "rotation_xyzw": q,
            "scale_xy": [0.001_f32, 2.5_f32], "scale_z": 3.3_f32,
        });
        let (mut world, entity) = attached(Space::ThreeD, &given);
        let bits = |world: &World| {
            let t = world.get::<&Transform>(entity).unwrap();
            let [x, y, z, w] = t.rotation.to_array();
            [
                t.position.x,
                t.position.y,
                t.position.z,
                x,
                y,
                z,
                w,
                t.scale.x,
                t.scale.y,
                t.scale.z,
            ]
            .map(f32::to_bits)
        };
        let before = bits(&world);
        assert_eq!(before[3..7], q.map(f32::to_bits));
        assert_eq!(before[9], 3.3_f32.to_bits());
        let read = (transform().serialize_entity)(&world, entity).unwrap();
        assert_eq!(read, given);
        transform().attach(&mut world, entity, &read).unwrap();
        assert_eq!(bits(&world), before);
    }
}

#[test]
fn a_2d_transform_is_stored_as_it_always_was() {
    let given =
        json!({"xy": [20_000.5, -3.0], "z": 4.0, "rotation_deg": 90.0, "scale_xy": [-2.0, 0.0]});
    let mut world = World::new();
    // Spawned by game code, without a marker, or for a 2D scene.
    for entity in [world.spawn(()), spawn_marked(&mut world, Space::TwoD)] {
        assert_eq!(space_of(&world, entity), Space::TwoD);
        transform().attach(&mut world, entity, &given).unwrap();
        assert_eq!(
            (transform().serialize_entity)(&world, entity).unwrap(),
            given
        );
        assert_eq!(world.get::<&Transform>(entity).unwrap().scale.z, 1.0);
    }
    let marked = spawn_marked(&mut world, Space::ThreeD);
    assert_eq!(space_of(&world, marked), Space::ThreeD);
    world.despawn(marked).unwrap();
    assert_eq!(space_of(&world, marked), Space::TwoD);
}

#[test]
fn each_space_refuses_the_others_fields_and_3d_bounds_every_axis() {
    let unused = |field: &str| ("space_unsupported", field.to_owned(), None);
    let q = json!([0.0, 0.0, 0.0, 1.0]);
    // Even at its default, and even beside the field that space does use.
    assert_eq!(
        refused(
            Space::TwoD,
            json!({"rotation_deg": 0.0, "rotation_xyzw": q})
        ),
        unused("rotation_xyzw")
    );
    assert_eq!(
        refused(Space::TwoD, json!({"scale_z": 1.0})),
        unused("scale_z")
    );
    assert_eq!(
        refused(
            Space::ThreeD,
            json!({"rotation_deg": 0.0, "rotation_xyzw": q})
        ),
        unused("rotation_deg")
    );
    for (value, field, axis) in [
        (json!({"xy": [0.0, 10_000.5]}), "xy", Some(1)),
        (json!({"xy": [-10_000.5, 0.0]}), "xy", Some(0)),
        (json!({"z": 10_000.5}), "z", None),
        (json!({"scale_xy": [1.0, 0.0]}), "scale_xy", Some(1)),
        (json!({"scale_xy": [-1.0, 1.0]}), "scale_xy", Some(0)),
        (json!({"scale_z": 0.0}), "scale_z", None),
        (json!({"scale_z": 10_000.5}), "scale_z", None),
    ] {
        assert_eq!(
            refused(Space::ThreeD, value),
            ("out_of_range", field.to_owned(), axis)
        );
    }
    assert_eq!(
        refused(
            Space::ThreeD,
            json!({"rotation_xyzw": [0.0, 0.0, 0.0, 2.0]})
        )
        .0,
        "quat_not_unit"
    );
}

/// `attach` refuses such a rotation by its field. Applied without that check it is refused too,
/// where building the matrix would panic.
#[test]
fn applying_a_rotation_that_is_none_is_an_error() {
    let mut world = World::new();
    let entity = spawn_marked(&mut world, Space::ThreeD);
    let bad = json!({"rotation_xyzw": [0.0, 0.0, 0.0, 2.0]});
    let error = (transform().apply_to_entity)(&mut world, entity, &bad).unwrap_err();
    assert!(error.contains("rotation_xyzw"), "{error}");
    assert!(world.get::<&Transform>(entity).is_err(), "nothing attached");
}
