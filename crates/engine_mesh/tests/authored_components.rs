//! The authored 3D camera, light and mesh, and what the runtime gets from them. Pure CPU
//! checks, run on native and under Wasmtime.
use engine_core::Color;
use engine_mesh::{
    Authored3dError, Authored3dProblem as Problem, AuthoredCamera3d, AuthoredLight3d,
    AuthoredMesh3d, AuthoredMeshSource3d, AuthoredProjection3d, AuthoredResolution3d,
    AuthoredSkyMode3d, Camera3d, Light3d,
    LightKind3d::{Directional, Point, Spot},
    MSAA_SAMPLES_3D, Projection3d, RenderResolution3d, SkyMode3d, UNIT_VEC3_TOLERANCE,
    sanitize_spot_cone_cosines, srgb_channel_to_linear,
};
use glam::Vec3;
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

/// The smallest magnitude whose nearest `f32` is infinite.
fn overflow() -> f64 {
    2_f64.powi(128) - 2_f64.powi(103)
}

fn camera(edit: impl FnOnce(&mut AuthoredCamera3d)) -> Result<Camera3d, Authored3dError> {
    let mut camera = AuthoredCamera3d::default();
    edit(&mut camera);
    camera.derive_camera()
}

fn light(edit: impl FnOnce(&mut AuthoredLight3d)) -> Result<Light3d, Authored3dError> {
    let mut light = AuthoredLight3d::default();
    edit(&mut light);
    Light3d::from_authored(light)
}

fn range(min: impl Into<Option<f64>>, max: impl Into<Option<f64>>) -> Problem {
    Problem::OutOfRange {
        min: min.into(),
        max: max.into(),
    }
}

#[track_caller]
fn refused<T: std::fmt::Debug>(
    result: Result<T, Authored3dError>,
    field: &str,
    index: Option<u32>,
    problem: Problem,
) {
    let error = result.unwrap_err();
    assert_eq!(
        (error.field, error.index, error.problem),
        (field, index, problem)
    );
    assert!(error.to_string().contains(field));
}

/// The default object, byte for byte, and a sparse one completed from it.
fn wire<T: Default + Serialize + DeserializeOwned + PartialEq + std::fmt::Debug>(text: &str) {
    assert_eq!(serde_json::to_string(&T::default()).unwrap(), text);
    let full: Value = serde_json::from_str(text).unwrap();
    for key in full.as_object().unwrap().keys() {
        let mut sparse = full.clone();
        sparse.as_object_mut().unwrap().remove(key);
        assert_eq!(
            serde_json::from_value::<T>(sparse).unwrap(),
            T::default(),
            "{key}"
        );
    }
    let mut unknown = full;
    unknown["bands"] = json!(1);
    assert!(serde_json::from_value::<T>(unknown).is_err());
}

#[test]
fn defaults_are_stored_byte_for_byte_and_fill_missing_fields() {
    wire::<AuthoredCamera3d>(concat!(
        r#"{"active":true,"order":0,"projection":"perspective","fov_y_radians":0.8726646259971648,"#,
        r#""vertical_size":10.0,"near":0.1,"far":250.0,"exposure":1.0,"sky_mode":"procedural","#,
        r#""solid_color":[0.0,0.0,0.0,1.0],"resolution":"pixel_art","scale_factor":1.0,"msaa_samples":1}"#,
    ));
    wire::<AuthoredLight3d>(concat!(
        r#"{"kind":"directional","color":[1.0,1.0,1.0,1.0],"intensity":1.0,"radius_m":4.0,"#,
        r#""direction":[0.0,1.0,0.0],"inner_deg":15.0,"outer_deg":30.0,"shadows":true}"#,
    ));
    wire::<AuthoredMesh3d>(concat!(
        r#"{"source":"box","glb":"","tint":[1.0,1.0,1.0,1.0],"cast_shadows":true,"#,
        r#""receive_shadows":true}"#,
    ));
    assert_eq!(camera(|_| {}).unwrap(), Camera3d::default());
}

#[test]
fn switching_camera_modes_keeps_unused_settings_and_rebuilds_the_whole_camera() {
    let native = AuthoredCamera3d {
        active: false,
        order: -7,
        projection: AuthoredProjection3d::Orthographic,
        fov_y_radians: 1.25,
        vertical_size: 12.5,
        near: 0.25,
        far: 125.0,
        exposure: 0.75,
        sky_mode: AuthoredSkyMode3d::Solid,
        solid_color: [0.25, 0.5, 0.75, 0.625],
        resolution: AuthoredResolution3d::Native,
        scale_factor: 1.75,
        msaa_samples: 4,
    };
    let runtime = Camera3d {
        projection: Projection3d::Orthographic {
            vertical_size: 12.5,
            near: 0.25,
            far: 125.0,
        },
        resolution: RenderResolution3d::Native {
            scale_factor: 1.75,
            msaa_samples: 4,
        },
        sky_mode: SkyMode3d::SolidColor(Color::rgba(0.25, 0.5, 0.75, 0.625)),
        active: false,
        order: -7,
        exposure: 0.75,
    };
    assert_eq!(native.derive_camera().unwrap(), runtime);
    let switched = AuthoredCamera3d {
        projection: AuthoredProjection3d::Perspective,
        sky_mode: AuthoredSkyMode3d::Transparent,
        resolution: AuthoredResolution3d::PixelArt,
        ..native
    };
    assert_eq!(
        switched.derive_camera().unwrap(),
        Camera3d {
            projection: Projection3d::Perspective {
                fov_y_radians: 1.25,
                near: 0.25,
                far: 125.0
            },
            resolution: RenderResolution3d::PixelArtSceneTarget,
            sky_mode: SkyMode3d::Transparent,
            ..runtime.clone()
        }
    );
    let stored = serde_json::to_string(&switched).unwrap();
    let back = AuthoredCamera3d {
        projection: native.projection,
        sky_mode: native.sky_mode,
        resolution: native.resolution,
        ..serde_json::from_str(&stored).unwrap()
    };
    assert_eq!(back, native);
}

#[test]
fn camera_bounds_apply_to_the_number_as_authored_and_to_unused_settings() {
    let fov = range(0.01, std::f64::consts::PI - 0.01);
    for (raw, field, problem) in [
        (0.01_f64.next_down(), "fov_y_radians", fov),
        (
            (std::f64::consts::PI - 0.01).next_up(),
            "fov_y_radians",
            fov,
        ),
        (0.0001_f64.next_down(), "vertical_size", range(0.0001, None)),
        (0.0001_f64.next_down(), "near", range(0.0001, None)),
        (0.0001_f64.next_down(), "exposure", range(0.0001, 64.0)),
        (64_f64.next_up(), "exposure", range(0.0001, 64.0)),
        (0.25_f64.next_down(), "scale_factor", range(0.25, 2.0)),
        (2_f64.next_up(), "scale_factor", range(0.25, 2.0)),
        (overflow(), "vertical_size", Problem::F32Overflow),
        (overflow(), "far", Problem::F32Overflow),
        (f64::NAN, "near", Problem::NonFinite),
        (f64::INFINITY, "far", Problem::NonFinite),
    ] {
        refused(
            camera(|c| {
                *match field {
                    "fov_y_radians" => &mut c.fov_y_radians,
                    "vertical_size" => &mut c.vertical_size,
                    "near" => &mut c.near,
                    "far" => &mut c.far,
                    "exposure" => &mut c.exposure,
                    _ => &mut c.scale_factor,
                } = raw;
            }),
            field,
            None,
            problem,
        );
    }
    for samples in [0, 2, 3, 5, 8, u32::MAX] {
        refused(
            camera(|c| c.msaa_samples = samples),
            "msaa_samples",
            None,
            Problem::NotOneOf {
                allowed: MSAA_SAMPLES_3D,
            },
        );
    }
    for (index, raw) in [(0, -0.1), (2, 1_f64.next_up()), (3, -f64::MIN_POSITIVE)] {
        refused(
            camera(|c| c.solid_color[usize::try_from(index).unwrap()] = raw),
            "solid_color",
            Some(index),
            range(0.0, 1.0),
        );
    }
    let far = camera(|c| c.far = overflow().next_down()).unwrap();
    assert_eq!(far.projection.near_far().1, f32::MAX);
}

#[test]
fn clip_planes_keep_a_gap_as_authored_and_after_rounding() {
    for (near, far, after_f32) in [
        (0.25, 0.25, false),
        (0.25, 0.250_999_999_9, false),
        (65_536.0, 65_536.001_5, true),
    ] {
        refused(
            camera(|c| (c.near, c.far) = (near, far)),
            "far",
            None,
            Problem::OrderViolation {
                other: "near",
                at_least: near + 0.001,
                after_f32,
            },
        );
    }
    let said = |near, far| {
        let refused = camera(|c| (c.near, c.far) = (near, far)).unwrap_err();
        refused.to_string()
    };
    assert_eq!(
        said(0.25, 0.25),
        "`far`: must be at least 0.251, which `near` sets"
    );
    // Its authored values are far enough apart, so naming a least value would mislead.
    assert_eq!(
        said(65_536.0, 65_536.001_5),
        "`far`: must stay above `near` once both are rounded to f32"
    );
    // Too large for the gap to change `near`: still refused as authored, and the least it
    // names is above `near`.
    refused(
        camera(|c| (c.near, c.far) = (1e16, 1e16)),
        "far",
        None,
        Problem::OrderViolation {
            other: "near",
            at_least: 1e16_f64.next_up(),
            after_f32: false,
        },
    );
    // The planes are ordered, but no f32 projection matrix holds their depth terms.
    refused(
        camera(|c| (c.near, c.far) = (2e38, 3e38)),
        "far",
        None,
        Problem::F32Overflow,
    );
    for (near, far) in [
        (0.004, 0.005),
        (0.0001, 0.0011),
        (1e38, f64::from(f32::MAX)),
    ] {
        let camera = camera(|c| (c.near, c.far) = (near, far)).unwrap();
        for aspect in [0.125, 1.0, 16.0 / 9.0] {
            assert!(camera.projection_matrix(aspect).is_finite());
        }
    }
}

#[test]
fn a_light_decodes_its_colour_once_and_keeps_unused_settings() {
    let mut source = AuthoredLight3d {
        color: [0.5, 0.0, 1.0, 1.0],
        intensity: 2.0,
        radius_m: 4.000_000_001,
        direction: [0.0, 0.0, -1.0],
        inner_deg: 60.0,
        outer_deg: 180.0,
        ..Default::default()
    };
    for kind in [Point, Spot, Directional] {
        source.kind = kind;
        let light = Light3d::from_authored(source).unwrap();
        assert_eq!((light.kind(), *light.authored()), (kind, source));
        assert_eq!(
            light.linear_rgb(),
            Vec3::new(srgb_channel_to_linear(0.5), 0.0, 1.0)
        );
        assert_eq!(light.linear_rgb().x.to_bits(), 0x3e5b_2d9a);
        assert_eq!((light.intensity(), light.radius_m()), (2.0, 4.0));
        assert_eq!(light.local_direction(), Vec3::NEG_Z);
        assert_eq!(light.cone_cosines(), (0.5, -1.0));
        assert_eq!(light.casts_shadows(), kind == Directional);
    }
    assert!(!light(|l| l.shadows = false).unwrap().casts_shadows());
}

#[test]
fn light_bounds_apply_to_the_number_as_authored_whatever_the_kind() {
    let edge = light(|l| {
        (l.intensity, l.radius_m, l.inner_deg, l.outer_deg) = (0.0, 0.001, 0.0, 0.01);
    })
    .unwrap();
    assert_eq!((edge.intensity(), edge.radius_m()), (0.0, 0.001));
    let below = -f64::MIN_POSITIVE;
    for (raw, field, problem) in [
        (below, "intensity", range(0.0, None)),
        (0.001_f64.next_down(), "radius_m", range(0.001, None)),
        (below, "inner_deg", range(0.0, 180.0)),
        (180_f64.next_up(), "inner_deg", range(0.0, 180.0)),
        (0.01_f64.next_down(), "outer_deg", range(0.01, 180.0)),
        (180_f64.next_up(), "outer_deg", range(0.01, 180.0)),
        (overflow(), "intensity", Problem::F32Overflow),
        (f64::NAN, "radius_m", Problem::NonFinite),
    ] {
        for kind in [Directional, Point, Spot] {
            refused(
                light(|l| {
                    l.kind = kind;
                    *match field {
                        "intensity" => &mut l.intensity,
                        "radius_m" => &mut l.radius_m,
                        "inner_deg" => &mut l.inner_deg,
                        _ => &mut l.outer_deg,
                    } = raw;
                }),
                field,
                None,
                problem,
            );
        }
    }
    refused(
        light(|l| l.color[1] = 1_f64.next_up()),
        "color",
        Some(1),
        range(0.0, 1.0),
    );
    for alpha in [0.0, 0.5, 1_f64.next_down()] {
        refused(
            light(|l| l.color[3] = alpha),
            "color",
            Some(3),
            Problem::AlphaNotOpaque,
        );
    }
}

#[test]
fn a_light_direction_is_a_unit_vector_as_authored_and_after_rounding() {
    // 0.99995 passes in f64; the nearest f32 is just too short.
    for (length, after_f32) in [(0.0, false), (1.000_06, false), (0.999_95, true)] {
        let squared: f64 = if after_f32 {
            #[allow(clippy::cast_possible_truncation)]
            let rounded = f64::from(length as f32);
            rounded * rounded
        } else {
            length * length
        };
        refused(
            light(|l| (l.kind, l.direction) = (Point, [length, 0.0, 0.0])),
            "direction",
            None,
            Problem::NotUnit {
                squared_norm: squared,
                tolerance: UNIT_VEC3_TOLERANCE,
                after_f32,
            },
        );
    }
    refused(
        light(|l| l.direction = [0.0, f64::NAN, 0.0]),
        "direction",
        Some(1),
        Problem::NonFinite,
    );
    // Near enough to unit: kept as authored, not normalized.
    let light = light(|l| l.direction = [0.999_96, 0.0, 0.0]).unwrap();
    assert_eq!(light.local_direction(), Vec3::new(0.999_96, 0.0, 0.0));
}

#[test]
fn a_reversed_cone_names_the_later_angle() {
    for inner in [31.0, 30_f64.next_up()] {
        for kind in [Directional, Point, Spot] {
            refused(
                light(|l| (l.kind, l.inner_deg) = (kind, inner)),
                "outer_deg",
                None,
                Problem::OrderViolation {
                    other: "inner_deg",
                    at_least: inner,
                    after_f32: false,
                },
            );
        }
    }
    let crisp = light(|l| (l.inner_deg, l.outer_deg) = (180.0, 180.0)).unwrap();
    assert_eq!(crisp.cone_cosines(), (-1.0, -1.0));
}

/// The 2D lights keep the forgiving conversion the renderer has always used.
#[test]
fn the_renderers_cone_conversion_still_repairs_what_an_authored_light_refuses() {
    for (inner, outer) in [(f32::NAN, 30.0), (20.0, f32::INFINITY), (0.0, 0.0)] {
        assert_eq!(sanitize_spot_cone_cosines(inner, outer), None);
    }
    assert_eq!(sanitize_spot_cone_cosines(-1.0, 270.0), Some((1.0, -1.0)));
    assert_eq!(sanitize_spot_cone_cosines(80.0, 60.0), Some((0.5, 0.5)));
}

#[test]
fn a_mesh_needs_a_glb_path_only_while_its_source_is_glb() {
    let mesh = |source, glb: &str| {
        AuthoredMesh3d {
            source,
            glb: glb.to_owned(),
            ..Default::default()
        }
        .validate()
    };
    use AuthoredMeshSource3d::{Box, Glb, Plane, Sphere};
    refused(
        mesh(Glb, ""),
        "glb",
        None,
        Problem::RequiredInMode {
            mode_field: "source",
            mode: "glb",
        },
    );
    for source in [Box, Plane, Sphere, Glb] {
        // A stored path is kept and checked whatever the source.
        assert_eq!(mesh(source, "models/crate.glb"), Ok(()));
        assert_eq!(mesh(source, "models/CRATE.GLB"), Ok(()));
        for path in [
            "models/crate.gltf",
            "models/glb",
            "models/.glb",
            "models\\.glb",
            "models/crate.glb/",
            "models/crate.glb/.",
        ] {
            refused(
                mesh(source, path),
                "glb",
                None,
                Problem::WrongExtension { expected: ".glb" },
            );
        }
    }
    let faint = AuthoredMesh3d {
        tint: [1.0, 1.0, 1.0, 1.5],
        ..Default::default()
    };
    refused(faint.validate(), "tint", Some(3), range(0.0, 1.0));
}
