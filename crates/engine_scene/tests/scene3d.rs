//! The 3D components: their defaults and bounds, the rules that span fields, and what they
//! attach. Pure; run on native and under Wasmtime.
#![cfg(feature = "mesh3d")]
use engine_core::World;
use engine_mesh::{AuthoredCamera3d, AuthoredMesh3d, Camera3d, Light3d, UNIT_VEC3_TOLERANCE};
use engine_scene::{
    ComponentDescriptor, ComponentRegistry, EntityRecord, PrefabDocument, PrefabRegistry,
    SceneDocument, SceneEntityId, UndoStack,
    command_bus::SceneEdit,
    document::Space,
    registry::{self, FieldDetail, FieldRefusal},
    scene3d::{AuthoredLinearMotion3d, CAMERA, LIGHT, LINEAR_MOTION, MESH},
    spawn::spawn_marked,
};
use serde_json::{Value, json};

const ALL: [&str; 4] = [CAMERA, MESH, LIGHT, LINEAR_MOTION];

fn descriptor(id: &str) -> ComponentDescriptor {
    *ComponentRegistry::with_engine_defaults().get(id).unwrap()
}

fn refusal(id: &str, value: &Value) -> FieldRefusal {
    let error = descriptor(id)
        .validate_resolved_object_in(Space::ThreeD, value)
        .expect_err(&format!("{id} {value}"));
    error.field_refusal().expect("a typed refusal").clone()
}

#[test]
fn every_field_default_is_the_component_default_and_every_default_is_valid() {
    for id in ALL {
        let desc = descriptor(id);
        let whole = desc.default_for(Space::ThreeD);
        assert_eq!(whole, (desc.default_json)(), "{id}");
        assert_eq!(whole.as_object().unwrap().len(), desc.fields.len(), "{id}");
        for field in desc.fields {
            assert_eq!(
                whole[field.name],
                (field.default_value)(),
                "{id}.{}",
                field.name
            );
            assert!(!field.label.is_empty() && !field.tooltip.is_empty(), "{id}");
        }
        assert!(
            desc.validate_resolved_object_in(Space::ThreeD, &whole)
                .is_ok()
        );
        assert!(
            desc.validate_resolved_object_in(Space::ThreeD, &json!({}))
                .is_ok()
        );
    }
    assert_eq!(UNIT_VEC3_TOLERANCE, registry::UNIT_VEC3_TOLERANCE);
}

#[test]
fn a_2d_document_refuses_each_component_and_every_field_of_it() {
    for id in ALL {
        let desc = descriptor(id);
        assert_eq!(desc.fields_in(Space::TwoD).count(), 0, "{id}");
        let mut world = World::new();
        let entity = world.spawn(());
        let error = desc.attach(&mut world, entity, &json!({})).unwrap_err();
        assert_eq!(
            error.field_refusal().unwrap().detail.code(),
            "space_unsupported"
        );
    }
}

#[test]
fn attaching_keeps_unused_settings_and_replaces_what_the_runtime_uses() {
    let mut world = World::new();
    let entity = spawn_marked(&mut world, Space::ThreeD);
    let mut put = |id: &str, value: Value| {
        let desc = descriptor(id);
        desc.attach(&mut world, entity, &value).unwrap();
        (desc.serialize_entity)(&world, entity).unwrap()
    };
    let mut camera = json!({
        "active": false, "order": -3, "projection": "orthographic", "fov_y_radians": 1.25,
        "vertical_size": 12.5, "near": 0.3, "far": 90.0, "exposure": 2.0, "sky_mode": "solid",
        "solid_color": [0.1, 0.2, 0.3, 1.0], "resolution": "native", "scale_factor": 1.5,
        "msaa_samples": 4,
    });
    assert_eq!(put(CAMERA, camera.clone()), camera);
    // The settings the new modes leave unused stay stored.
    camera["projection"] = json!("perspective");
    camera["resolution"] = json!("pixel_art");
    assert_eq!(put(CAMERA, camera.clone()), camera);
    let mesh = json!({"source": "sphere", "glb": "models/crate.glb", "tint": [1.0, 0.5, 0.25, 1.0],
        "cast_shadows": false, "receive_shadows": true});
    assert_eq!(put(MESH, mesh.clone()), mesh);
    let light = json!({"kind": "point", "color": [0.5, 1.0, 0.0, 1.0], "intensity": 2.0,
        "radius_m": 6.5, "direction": [0.0, 0.0, -1.0], "inner_deg": 10.0, "outer_deg": 20.0,
        "shadows": false});
    assert_eq!(put(LIGHT, light.clone()), light);
    // A sparse object is completed with defaults.
    assert_eq!(
        put(LINEAR_MOTION, json!({"delta_m": [0.0, 2.0, 0.0]})),
        json!({"delta_m": [0.0, 2.0, 0.0], "duration_ticks": 60})
    );

    let authored = *world.get::<&AuthoredCamera3d>(entity).unwrap();
    assert_eq!(
        *world.get::<&Camera3d>(entity).unwrap(),
        authored.derive_camera().unwrap()
    );
    assert_eq!(
        world
            .get::<&Light3d>(entity)
            .unwrap()
            .linear_rgb()
            .x
            .to_bits(),
        0x3e5b_2d9a
    );
    assert!(world.get::<&AuthoredMesh3d>(entity).is_ok());
    assert_eq!(
        world
            .get::<&AuthoredLinearMotion3d>(entity)
            .unwrap()
            .delta_m[1],
        2.0
    );

    // A camera that is refused leaves the stored settings and the runtime camera as they were.
    let bad = json!({"near": 5.0, "far": 5.0});
    let error = descriptor(CAMERA)
        .attach(&mut world, entity, &bad)
        .unwrap_err();
    let refusal = error.field_refusal().expect("a typed refusal");
    assert_eq!(
        (refusal.field.as_str(), refusal.detail.code()),
        ("far", "field_order_violation")
    );
    assert_eq!(*world.get::<&AuthoredCamera3d>(entity).unwrap(), authored);
    assert_eq!(
        *world.get::<&Camera3d>(entity).unwrap(),
        authored.derive_camera().unwrap()
    );
}

/// Each refusal names a field, an item, a code and the JSON it refused.
#[test]
fn field_bounds_and_rules_between_fields_are_refused_by_code() {
    for (id, value, field, index, code) in [
        (
            CAMERA,
            json!({"fov_y_radians": 3.2}),
            "fov_y_radians",
            None,
            "out_of_range",
        ),
        (
            CAMERA,
            json!({"msaa_samples": 2}),
            "msaa_samples",
            None,
            "not_one_of",
        ),
        (CAMERA, json!({"near": 0.0}), "near", None, "out_of_range"),
        (
            CAMERA,
            json!({"near": 250.0}),
            "far",
            None,
            "field_order_violation",
        ),
        (
            CAMERA,
            json!({"near": 2e38, "far": 3e38}),
            "far",
            None,
            "f32_overflow",
        ),
        (
            MESH,
            json!({"source": "glb"}),
            "glb",
            None,
            "required_in_mode",
        ),
        (
            MESH,
            json!({"glb": "models/crate.obj"}),
            "glb",
            None,
            "asset_extension",
        ),
        (
            LIGHT,
            json!({"color": [1.0, 1.0, 1.0, 0.5]}),
            "color",
            Some(3),
            "color_alpha_not_opaque",
        ),
        (
            LIGHT,
            json!({"direction": [0.0, 2.0, 0.0]}),
            "direction",
            None,
            "vec3_not_unit",
        ),
        (
            LIGHT,
            json!({"direction": [0.99995, 0.0, 0.0]}),
            "direction",
            None,
            "vec3_not_unit",
        ),
        (
            LIGHT,
            json!({"radius_m": 0.0}),
            "radius_m",
            None,
            "out_of_range",
        ),
        (
            LIGHT,
            json!({"inner_deg": 31.0}),
            "outer_deg",
            None,
            "field_order_violation",
        ),
        (
            LINEAR_MOTION,
            json!({"delta_m": [0.0, 0.0, 20_000.5]}),
            "delta_m",
            Some(2),
            "out_of_range",
        ),
    ] {
        let refused = refusal(id, &value);
        assert_eq!(
            (
                refused.component.as_str(),
                refused.field.as_str(),
                refused.index,
                refused.detail.code()
            ),
            (id, field, index, code),
            "{value}"
        );
        assert!(!refused.detail.hint().is_empty() && !refused.got.is_null());
    }
    // The words name the other field and what it allows.
    let cone = refusal(LIGHT, &json!({"inner_deg": 31.0}));
    assert_eq!(
        cone.detail,
        FieldDetail::FieldOrderViolation {
            other: "inner_deg",
            at_least: 31.0,
            after_f32: false
        }
    );
    assert_eq!(cone.got, json!(30.0));
    assert_eq!(
        cone.to_string(),
        "Invalid value for `engine.light3d.outer_deg`: value 30 is below 31, the least `inner_deg` allows"
    );
    // Wrong shapes and names outside a list keep the registry's own words.
    for (id, value) in [
        (CAMERA, json!({"order": 2_147_483_648_i64})),
        (CAMERA, json!({"projection": "fisheye"})),
        (MESH, json!({"glb": "../crate.glb"})),
        (LINEAR_MOTION, json!({"duration_ticks": 0})),
        (LINEAR_MOTION, json!({"duration_ticks": 4_294_967_296_i64})),
    ] {
        assert!(
            descriptor(id)
                .validate_object_in(Space::ThreeD, &value)
                .is_err(),
            "{value}"
        );
    }
}

/// A value no other field could make right is refused even on a component already broken, and
/// one that is right is still taken.
#[test]
fn a_broken_component_takes_no_value_that_is_wrong_on_its_own() {
    const ID: SceneEntityId = SceneEntityId(1);
    let registry = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::new();
    let glass = json!([1.0, 1.0, 1.0, 0.5]);
    let solid = json!([0.5, 0.5, 0.5, 1.0]);
    for (component, stored, field, wrong, right, code) in [
        (
            LIGHT,
            json!({"inner_deg": 60.0, "outer_deg": 30.0}),
            "color",
            glass.clone(),
            solid.clone(),
            "color_alpha_not_opaque",
        ),
        (
            LIGHT,
            json!({"intensity": -1.0}),
            "color",
            glass,
            solid,
            "color_alpha_not_opaque",
        ),
        (
            MESH,
            json!({"source": "glb"}),
            "glb",
            json!("models/crate.png"),
            json!("models/crate.glb"),
            "asset_extension",
        ),
    ] {
        let mut doc = SceneDocument::new_3d("Yard");
        doc.next_entity_id = 2;
        doc.entities.insert(
            ID,
            EntityRecord {
                id: ID,
                prefab: None,
                components: [(component.to_owned(), stored)].into(),
                extra: Default::default(),
            },
        );
        let start = doc.clone();
        let mut history = UndoStack::new();
        let set = |value: &Value| {
            let edit = json!({"op": "component.set", "entity": "1", "component": component,
                "field": field, "value": value});
            serde_json::from_value::<SceneEdit>(edit).unwrap()
        };
        let error = set(&wrong)
            .execute(&mut history, &mut doc, &registry, &prefabs, None)
            .unwrap_err();
        let refused = error.field_refusal().expect("a typed refusal");
        assert_eq!(
            (refused.field.as_str(), refused.detail.code()),
            (field, code)
        );
        assert_eq!((&doc, history.undo_len()), (&start, 0));
        set(&right)
            .execute(&mut history, &mut doc, &registry, &prefabs, None)
            .unwrap();
        assert_eq!(doc.entity(ID).unwrap().components[component][field], right);
    }
}

/// Nor does a new object of a prefab whose component is already broken.
#[test]
fn a_new_object_takes_no_value_that_is_wrong_on_its_own() {
    let registry = ComponentRegistry::with_engine_defaults();
    let mut prefabs = PrefabRegistry::new();
    prefabs.register(
        PrefabDocument::new_3d("prop.lamp", "Lamp", "Props")
            .with_component(LIGHT, json!({"intensity": -1.0})),
    );
    let mut doc = SceneDocument::new_3d("Yard");
    let start = doc.clone();
    let mut history = UndoStack::new();
    let spawn = |alpha: f64| {
        let edit = json!({"op": "entity.spawn", "prefab": "prop.lamp", "position": [0, 0, 0],
            "components": {LIGHT: {"color": [1.0, 1.0, 1.0, alpha]}}});
        serde_json::from_value::<SceneEdit>(edit).unwrap()
    };
    let error = spawn(0.5)
        .execute(&mut history, &mut doc, &registry, &prefabs, None)
        .unwrap_err();
    let refused = error.field_refusal().expect("a typed refusal");
    assert_eq!(refused.detail.code(), "color_alpha_not_opaque");
    assert_eq!((&doc, history.undo_len()), (&start, 0));
    spawn(1.0)
        .execute(&mut history, &mut doc, &registry, &prefabs, None)
        .unwrap();
}
