//! Pure CPU checks shared by native and Wasmtime.
use engine_mesh::{
    AuthoredLight3d, Light3d,
    LightKind3d::{Directional, Point, Spot},
    sanitize_spot_cone_cosines, srgb_channel_to_linear,
};
use glam::{Quat, Vec3};
use serde_json::json;

#[test]
fn named_wire_retains_all_fields_and_defaults_only_a_missing_shadow_flag() {
    let wire = r#"{"kind":"directional","color":[1.0,1.0,1.0,1.0],"intensity":1.0,"radius_m":4.0,"direction":[0.0,1.0,0.0],"inner_deg":15.0,"outer_deg":30.0,"shadows":true}"#;
    let authored: AuthoredLight3d = serde_json::from_str(wire).unwrap();
    assert_eq!(authored, AuthoredLight3d::default());
    assert_eq!(serde_json::to_string(&authored).unwrap(), wire);
    let mut fields = json!(authored);
    fields.as_object_mut().unwrap().remove("shadows");
    assert_eq!(
        serde_json::from_value::<AuthoredLight3d>(fields.clone()).unwrap(),
        authored
    );
    for (key, invalid) in [
        ("kind", json!("Spot")),
        ("kind", json!({"spot":null})),
        ("color", json!([1, 1, 1])),
        ("direction", json!([0, 1, 0, 0])),
        ("shadows", json!(null)),
        ("bands", json!(4)),
    ] {
        let mut bad = fields.clone();
        bad[key] = invalid;
        assert!(serde_json::from_value::<AuthoredLight3d>(bad).is_err());
    }
    let positional = json!(["point", [1, 1, 1, 1], 1, 4, [0, 1, 0], 15, 30, false]);
    assert!(serde_json::from_value::<AuthoredLight3d>(positional).is_err());
    fields.as_object_mut().unwrap().remove("inner_deg");
    assert!(serde_json::from_value::<AuthoredLight3d>(fields).is_err());
}

#[test]
fn color_is_linearized_once_and_inactive_fields_survive_kind_changes() {
    let mut source = AuthoredLight3d {
        color: [0.5, 0., 1., 1.],
        intensity: 2.,
        radius_m: 4.000_000_001,
        direction: [0., 0., -1.],
        inner_deg: 60.,
        outer_deg: 180.,
        ..Default::default()
    };
    for kind in [Point, Spot, Directional] {
        source.kind = kind;
        let light = Light3d::from_authored(source).unwrap();
        assert_eq!(light.kind(), kind);
        assert_eq!(*light.authored(), source);
        assert_eq!(
            serde_json::from_slice::<AuthoredLight3d>(
                &serde_json::to_vec(light.authored()).unwrap()
            )
            .unwrap(),
            source
        );
        assert_eq!(
            light.linear_rgb(),
            Vec3::new(srgb_channel_to_linear(0.5), 0., 1.)
        );
        assert_eq!(light.linear_rgb().x.to_bits(), 0x3e5b_2d9a);
        assert_eq!(light.intensity(), 2.);
        assert_eq!(light.radius_m(), 4.);
        assert_eq!(light.local_direction(), Vec3::NEG_Z);
        assert_eq!(light.cone_cosines(), (0.5, -1.));
        assert_eq!(light.casts_shadows(), kind == Directional);
    }
    source.shadows = false;
    assert!(!Light3d::from_authored(source).unwrap().casts_shadows());
}

#[test]
fn four_metre_local_attenuation_is_linear_without_distance_bands() {
    for kind in [Point, Spot] {
        let light = Light3d::from_authored(AuthoredLight3d {
            kind,
            ..Default::default()
        })
        .unwrap();
        for (metres, expected) in [
            (0., 1.),
            (1., 0.75),
            (1.5, 0.625),
            (3., 0.25),
            (4., 0.),
            (5., 0.),
            (f32::MAX, 0.),
        ] {
            assert_eq!(light.radial_attenuation(metres), Some(expected));
        }
        for bad in [-1., f32::NAN, f32::INFINITY] {
            assert_eq!(light.radial_attenuation(bad), None);
        }
    }
    let sun = Light3d::from_authored(AuthoredLight3d::default()).unwrap();
    assert_eq!(sun.radial_attenuation(0.), None);
    assert_eq!(sun.world_direction(Quat::IDENTITY).unwrap(), Vec3::Y);
}

#[test]
fn rotation_normalizes_only_the_derived_world_direction() {
    let source = AuthoredLight3d {
        kind: Spot,
        direction: [0.99996, 0., 0.],
        ..Default::default()
    };
    let light = Light3d::from_authored(source).unwrap();
    let rotation = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
    for q in [rotation, -rotation] {
        assert!(light.world_direction(q).unwrap().abs_diff_eq(Vec3::Y, 1e-6));
    }
    assert_eq!(light.local_direction(), Vec3::new(0.99996, 0., 0.));
    assert_eq!(*light.authored(), source);
    let error = light
        .world_direction(Quat::from_xyzw(0., 0., 0., 0.99))
        .unwrap_err();
    assert_eq!(
        (error.code, error.field),
        ("quat_not_unit", "rotation_xyzw")
    );
    let error = light
        .world_direction(Quat::from_xyzw(0., f32::NAN, 0., 1.))
        .unwrap_err();
    assert_eq!((error.code, error.index), ("non_finite", Some(1)));
}

#[test]
fn direction_must_be_unit_at_both_precisions_even_on_a_point() {
    for (length, stage) in [(0., "input"), (1.00006, "input"), (0.99995, "f32")] {
        let bad = AuthoredLight3d {
            kind: Point,
            direction: [length, 0., 0.],
            ..Default::default()
        };
        let err = Light3d::from_authored(bad).unwrap_err();
        assert_eq!(
            (err.code, err.field, err.index),
            ("vec3_not_unit", "direction", None)
        );
        assert_eq!(err.got, json!(bad.direction));
        assert!(err.expected.contains(stage));
    }
}

#[test]
fn validation_rejects_non_finite_and_overflowing_values_with_precise_locations() {
    let d = AuthoredLight3d::default();
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
        for (bad, field, index) in [
            (
                AuthoredLight3d {
                    color: [1., 1., value, 1.],
                    ..d
                },
                "color",
                Some(2),
            ),
            (
                AuthoredLight3d {
                    intensity: value,
                    ..d
                },
                "intensity",
                None,
            ),
            (
                AuthoredLight3d {
                    radius_m: value,
                    ..d
                },
                "radius_m",
                None,
            ),
            (
                AuthoredLight3d {
                    direction: [0., value, 0.],
                    ..d
                },
                "direction",
                Some(1),
            ),
            (
                AuthoredLight3d {
                    inner_deg: value,
                    ..d
                },
                "inner_deg",
                None,
            ),
            (
                AuthoredLight3d {
                    outer_deg: value,
                    ..d
                },
                "outer_deg",
                None,
            ),
        ] {
            let err = Light3d::from_authored(bad).unwrap_err();
            assert_eq!((err.field, err.index), (field, index));
            assert!(!err.expected.is_empty() && !err.hint.is_empty());
            if value.is_finite() {
                assert_eq!(err.code, "f32_overflow");
                assert_eq!(err.got, value);
            } else {
                assert_eq!(err.code, "non_finite");
                assert_eq!(err.got, value.to_string());
            }
        }
    }
}

#[test]
fn raw_limits_apply_before_rounding_including_for_inactive_fields() {
    let d = AuthoredLight3d::default();
    let at_limits = AuthoredLight3d {
        intensity: 0.,
        radius_m: 0.001,
        inner_deg: 0.,
        outer_deg: 0.01,
        ..d
    };
    let light = Light3d::from_authored(at_limits).unwrap();
    assert_eq!(light.intensity(), 0.);
    assert_eq!(light.radius_m(), 0.001);
    assert_eq!(light.cone_cosines(), (1., 1.));
    let thin = -f64::MIN_POSITIVE;
    for (bad, field, index) in [
        (
            AuthoredLight3d {
                color: [thin, 0., 0., 1.],
                ..d
            },
            "color",
            Some(0),
        ),
        (
            AuthoredLight3d {
                color: [0., 1.000_000_001, 0., 1.],
                ..d
            },
            "color",
            Some(1),
        ),
        (
            AuthoredLight3d {
                color: [0., 0., 0., 0.999_999_999],
                ..d
            },
            "color",
            Some(3),
        ),
        (
            AuthoredLight3d {
                intensity: thin,
                ..d
            },
            "intensity",
            None,
        ),
        (
            AuthoredLight3d {
                radius_m: 0.001_f64.next_down(),
                ..d
            },
            "radius_m",
            None,
        ),
        (
            AuthoredLight3d {
                inner_deg: thin,
                ..d
            },
            "inner_deg",
            None,
        ),
        (
            AuthoredLight3d {
                inner_deg: 180.000_000_001,
                ..d
            },
            "inner_deg",
            None,
        ),
        (
            AuthoredLight3d {
                outer_deg: 0.01_f64.next_down(),
                ..at_limits
            },
            "outer_deg",
            None,
        ),
        (
            AuthoredLight3d {
                outer_deg: 180.000_000_001,
                ..d
            },
            "outer_deg",
            None,
        ),
    ] {
        let err = Light3d::from_authored(bad).unwrap_err();
        assert_eq!(
            (err.code, err.field, err.index),
            ("out_of_range", field, index)
        );
        assert!(err.got.is_number());
    }
}

#[test]
fn inverted_angles_report_the_original_inner_value_before_legacy_conversion() {
    for kind in [Directional, Point, Spot] {
        for inner_deg in [31., 30.000_000_001] {
            let source = AuthoredLight3d {
                kind,
                inner_deg,
                outer_deg: 30.,
                ..Default::default()
            };
            let err = Light3d::from_authored(source).unwrap_err();
            assert_eq!(
                (err.code, err.field, err.index),
                ("field_order_violation", "inner_deg", None)
            );
            assert_eq!(err.got, inner_deg);
            assert!(err.expected.contains("outer_deg"));
        }
    }
}

#[test]
fn legacy_cones_still_tolerate_values_refused_by_authored_lights() {
    for (inner, outer) in [(f32::NAN, 30.), (20., f32::INFINITY), (0., 0.), (0., -1.)] {
        assert_eq!(sanitize_spot_cone_cosines(inner, outer), None);
    }
    assert_eq!(sanitize_spot_cone_cosines(-1., 270.), Some((1., -1.)));
    assert_eq!(sanitize_spot_cone_cosines(80., 60.), Some((0.5, 0.5)));
    let crisp = AuthoredLight3d {
        kind: Spot,
        inner_deg: 180.,
        outer_deg: 180.,
        ..Default::default()
    };
    assert_eq!(
        Light3d::from_authored(crisp).unwrap().cone_cosines(),
        (-1., -1.)
    );
}
