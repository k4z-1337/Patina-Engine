//! The resolved camera owner and its runtime view must agree on native and Wasm.
use engine_core::Color;
use engine_mesh::{
    AuthoredCamera3d, AuthoredProjection3d as Projection, AuthoredResolution3d as Resolution,
    AuthoredSkyMode3d as Sky, Camera3d, Camera3dError, Projection3d, RenderResolution3d, SkyMode3d,
};
use serde_json::{Value, json};

const DEFAULT_JSON: &str = concat!(
    r#"{"active":true,"order":0,"projection":"perspective","fov_y_radians":0.8726646259971648,"#,
    r#""vertical_size":10.0,"near":0.1,"far":250.0,"exposure":1.0,"sky_mode":"procedural","#,
    r#""solid_color":[0.0,0.0,0.0,1.0],"resolution":"pixel_art","scale_factor":1.0,"msaa_samples":1}"#,
);

#[test]
fn default_wire_bytes_and_runtime_match_the_existing_camera() {
    let owner = AuthoredCamera3d::default();
    assert_eq!(serde_json::to_string(&owner).unwrap(), DEFAULT_JSON);
    assert_eq!(
        serde_json::from_str::<AuthoredCamera3d>(DEFAULT_JSON).unwrap(),
        owner
    );
    assert_eq!(owner.derive_camera().unwrap(), Camera3d::default());
}

#[test]
fn resolved_wire_requires_all_named_fields_and_string_enums() {
    let full: Value = serde_json::from_str(DEFAULT_JSON).unwrap();
    for key in full.as_object().unwrap().keys() {
        let mut partial = full.clone();
        partial.as_object_mut().unwrap().remove(key);
        assert!(
            serde_json::from_value::<AuthoredCamera3d>(partial).is_err(),
            "{key}"
        );
    }
    let duplicate = DEFAULT_JSON.replacen('{', r#"{"order":1,"#, 1);
    assert!(serde_json::from_str::<AuthoredCamera3d>(&duplicate).is_err());
    let array = json!([
        true,
        0,
        "perspective",
        1.0,
        10.0,
        0.1,
        250.0,
        1.0,
        "procedural",
        [0, 0, 0, 1],
        "pixel_art",
        1.0,
        1
    ]);
    assert!(serde_json::from_value::<AuthoredCamera3d>(array).is_err());
    for (field, value) in [
        ("unknown", json!(false)),
        ("active", json!(1)),
        ("order", json!(2_147_483_648_i64)),
        ("order", json!(-2_147_483_649_i64)),
        ("projection", json!({"perspective":null})),
        ("projection", json!("Perspective")),
        ("sky_mode", json!({"solid":null})),
        ("resolution", json!({"native":null})),
        ("resolution", json!("pixel")),
        ("vertical_size", Value::Null),
        ("solid_color", json!([0, 0, 0])),
        ("solid_color", json!([0, 0, 0, 1, 0])),
        ("scale_factor", json!("1.0")),
        ("msaa_samples", json!(1.5)),
        ("msaa_samples", json!(4_294_967_297_u64)),
    ] {
        let mut modified = full.clone();
        modified[field] = value;
        assert!(
            serde_json::from_value::<AuthoredCamera3d>(modified).is_err(),
            "{field}"
        );
    }
}

#[test]
fn toggling_each_mode_round_trips_inactive_values_and_rebuilds_the_whole_camera() {
    let original = AuthoredCamera3d {
        active: false,
        order: -7,
        projection: Projection::Orthographic,
        fov_y_radians: 1.25,
        vertical_size: 12.5,
        near: 0.25,
        far: 125.0,
        exposure: 0.75,
        sky_mode: Sky::Solid,
        solid_color: [0.25, 0.5, 0.75, 0.625],
        resolution: Resolution::Native,
        scale_factor: 1.75,
        msaa_samples: 4,
    };
    let mut runtime = Camera3d::default();
    original.apply_to(&mut runtime).unwrap();
    let before = runtime.clone();
    assert_eq!(
        before,
        Camera3d {
            projection: Projection3d::Orthographic {
                vertical_size: 12.5,
                near: 0.25,
                far: 125.0
            },
            resolution: RenderResolution3d::Native {
                scale_factor: 1.75,
                msaa_samples: 4
            },
            sky_mode: SkyMode3d::SolidColor(Color::rgba(0.25, 0.5, 0.75, 0.625)),
            active: false,
            order: -7,
            exposure: 0.75,
        }
    );
    let mut owner = AuthoredCamera3d {
        projection: Projection::Perspective,
        sky_mode: Sky::Transparent,
        resolution: Resolution::PixelArt,
        ..original
    };
    owner.apply_to(&mut runtime).unwrap();
    assert_eq!(
        runtime,
        Camera3d {
            projection: Projection3d::Perspective {
                fov_y_radians: 1.25,
                near: 0.25,
                far: 125.0
            },
            resolution: RenderResolution3d::PixelArtSceneTarget,
            sky_mode: SkyMode3d::Transparent,
            ..before.clone()
        }
    );

    let bytes = serde_json::to_vec(&owner).unwrap();
    owner = serde_json::from_slice(&bytes).unwrap();
    owner.sky_mode = Sky::Procedural;
    owner.apply_to(&mut runtime).unwrap();
    assert_eq!(runtime.sky_mode, SkyMode3d::ProceduralAtmosphere);
    owner.sky_mode = Sky::Solid;
    owner.projection = Projection::Orthographic;
    owner.resolution = Resolution::Native;
    owner.apply_to(&mut runtime).unwrap();
    assert_eq!(owner, original);
    assert_eq!(runtime, before);
}

fn refused(owner: AuthoredCamera3d, code: &str, field: &str, index: Option<u32>) -> Camera3dError {
    let mut runtime = Camera3d {
        active: false,
        order: 31,
        ..Camera3d::default()
    };
    let before = runtime.clone();
    let error = owner.validate().unwrap_err();
    assert_eq!(error.code, code);
    assert_eq!(error.field, field);
    assert_eq!(error.index, index);
    assert!(!error.expected.is_empty() && !error.hint.is_empty());
    assert_eq!(owner.derive_camera().unwrap_err(), error);
    assert_eq!(owner.apply_to(&mut runtime).unwrap_err(), error);
    assert_eq!(runtime, before);
    error
}

#[test]
fn scalar_bounds_precede_rounding_and_cover_inactive_modes() {
    let base = AuthoredCamera3d {
        active: false,
        ..AuthoredCamera3d::default()
    };
    for (field, value) in [
        ("fov_y_radians", 0.01_f64.next_down()),
        ("fov_y_radians", (std::f64::consts::PI - 0.01).next_up()),
        ("vertical_size", 0.0001_f64.next_down()),
        ("near", 0.0001_f64.next_down()),
        ("exposure", 0.0001_f64.next_down()),
        ("exposure", 64_f64.next_up()),
        ("scale_factor", 0.25_f64.next_down()),
        ("scale_factor", 2_f64.next_up()),
    ] {
        let mut doc = serde_json::to_value(base).unwrap();
        if field == "fov_y_radians" {
            doc["projection"] = json!("orthographic");
        }
        doc[field] = json!(value);
        let owner = serde_json::from_value(doc).unwrap();
        let error = refused(owner, "out_of_range", field, None);
        assert_eq!(error.got, json!(value));
    }
    for msaa_samples in [0, 2, 3, 5, 8, u32::MAX] {
        let error = refused(
            AuthoredCamera3d {
                msaa_samples,
                ..base
            },
            "out_of_range",
            "msaa_samples",
            None,
        );
        assert_eq!(error.got, json!(msaa_samples));
    }
    for (index, raw) in [
        (0, -0.1),
        (1, 1.1),
        (2, 1_f64.next_up()),
        (3, -f64::MIN_POSITIVE),
    ] {
        let mut owner = base;
        owner.solid_color[usize::try_from(index).unwrap()] = raw;
        let error = refused(owner, "out_of_range", "solid_color", Some(index));
        assert_eq!(error.got, json!(raw));
    }
}

#[test]
fn nonfinite_and_first_f32_overflow_are_distinct() {
    for near in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        let invalid = AuthoredCamera3d {
            near,
            ..AuthoredCamera3d::default()
        };
        let error = refused(invalid, "non_finite", "near", None);
        assert_eq!(error.got, json!(near.to_string()));
    }
    let boundary = 2_f64.powi(128) - 2_f64.powi(103);
    for far in [f64::from(f32::MAX), boundary.next_down()] {
        let valid = AuthoredCamera3d {
            far,
            ..AuthoredCamera3d::default()
        };
        assert_eq!(
            valid.derive_camera().unwrap().projection.near_far().1,
            f32::MAX
        );
    }
    for far in [boundary, 1e39] {
        let invalid = AuthoredCamera3d {
            far,
            ..AuthoredCamera3d::default()
        };
        assert_eq!(
            refused(invalid, "f32_overflow", "far", None).got,
            json!(far)
        );
    }
    let inactive = AuthoredCamera3d {
        vertical_size: boundary,
        ..AuthoredCamera3d::default()
    };
    refused(inactive, "f32_overflow", "vertical_size", None);
}

#[test]
fn clip_planes_require_a_raw_gap_and_distinct_f32_values() {
    for (near, far) in [(0.25, 0.25), (0.25, 0.2509999999), (65_536.0, 65_536.001)] {
        let owner = AuthoredCamera3d {
            near,
            far,
            ..AuthoredCamera3d::default()
        };
        assert_eq!(
            refused(owner, "field_order_violation", "far", None).got,
            json!(far)
        );
    }
    // Recomputing near + 0.001 in f32 would move the authored far plane by one ULP.
    let owner = AuthoredCamera3d {
        near: 0.004,
        far: 0.005,
        ..AuthoredCamera3d::default()
    };
    let projection = owner.derive_camera().unwrap().projection;
    let Projection3d::Perspective { near, far, .. } = projection else {
        panic!("perspective camera expected")
    };
    assert_eq!((owner.near, owner.far), (0.004, 0.005));
    assert_eq!((near, far), (0.004, 0.005));
    assert_ne!(near + 0.001, far);
}

#[test]
fn actual_matrices_at_extremes_are_checked_in_both_modes() {
    for projection in [Projection::Orthographic, Projection::Perspective] {
        for settings in [
            AuthoredCamera3d {
                order: i32::MIN,
                fov_y_radians: 0.01,
                near: 0.0001,
                far: 0.0011,
                vertical_size: 0.0001,
                exposure: 0.0001,
                scale_factor: 0.25,
                ..AuthoredCamera3d::default()
            },
            AuthoredCamera3d {
                order: i32::MAX,
                fov_y_radians: std::f64::consts::PI - 0.01,
                near: 1e38,
                far: f64::from(f32::MAX),
                vertical_size: f64::from(f32::MAX),
                exposure: 64.0,
                scale_factor: 2.0,
                ..AuthoredCamera3d::default()
            },
        ] {
            let owner = AuthoredCamera3d {
                projection,
                resolution: Resolution::Native,
                ..settings
            };
            let camera = owner.derive_camera().unwrap();
            for aspect in [0.125, 1.0, 16.0 / 9.0] {
                assert!(camera.projection_matrix(aspect).is_finite());
            }
        }
        let invalid = AuthoredCamera3d {
            projection,
            near: 2e38,
            far: 3e38,
            ..AuthoredCamera3d::default()
        };
        let error = refused(invalid, "f32_overflow", "far", None);
        assert!(error.expected.contains("projection"));
        assert_eq!(error.got, json!(3e38));
    }
}
