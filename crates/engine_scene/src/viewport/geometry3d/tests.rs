use super::*;
use std::f64::consts::{FRAC_PI_2, PI};

const IDENTITY: [f64; 4] = [0., 0., 0., 1.];
const YAW: [f64; 4] = [0., 0.6, 0., 0.8];

fn aperture() -> Aperture3d {
    // Intentionally stretched, with a fractional origin in the display.
    Aperture3d {
        origin: DVec2::new(17.25, 53.5),
        size: DVec2::new(713., 413.),
        raster: [1000, 500],
    }
}

fn view() -> View3d {
    View3d {
        pose: EditorPose3d {
            position_m: [0., 0., 10.],
            rotation_xyzw: IDENTITY,
        },
        lens: Lens3d::Perspective {
            fov_y_radians: FRAC_PI_2,
        },
        near: 1.,
        far: 20.,
        aperture: aperture(),
    }
}

fn screen(u: f64, v: f64) -> DVec2 {
    aperture().origin + aperture().size * DVec2::new(u, v)
}

fn cube(id: u64) -> PickBox3d {
    PickBox3d {
        entity: SceneEntityId(id),
        position_m: DVec3::ZERO,
        rotation_xyzw: IDENTITY,
        scale: DVec3::ONE,
        local_min: -DVec3::ONE,
        local_max: DVec3::ONE,
    }
}

fn near(a: DVec3, b: DVec3) {
    assert!(a.abs_diff_eq(b, 1e-10), "{a} vs {b}");
}

#[test]
fn checked_pose_keeps_signed_components_and_checks_both_quaternion_precisions() {
    let pose = EditorPose3d {
        position_m: [-10_000., 0., 10_000.],
        rotation_xyzw: [0.5, 0.5, -0.5, -0.5],
    };
    assert_eq!(
        pose.as_f32().unwrap(),
        ([-10_000., 0., 10_000.], [0.5, 0.5, -0.5, -0.5])
    );
    // A near-unit quaternion keeps its original sign and length.
    let valid = EditorPose3d {
        rotation_xyzw: [0., 0., 0., -1.00001],
        ..pose
    };
    assert_eq!(valid.as_f32().unwrap().1[3], -1.00001);

    // Check squared length. The final two pass in f64 and fail after f32 rounding.
    for (rotation_xyzw, stage) in [
        ([0.; 4], "input"),
        ([0., 0., 0., 1.00006], "input"),
        ([0., 0., 0., 0.99995], "f32"),
        ([0., 0., 0.5, 0.866_083_136], "f32"),
    ] {
        let invalid = EditorPose3d {
            rotation_xyzw,
            ..pose
        };
        let error = invalid.validate().unwrap_err();
        assert_eq!((error.code, error.path), ("quat_not_unit", "rotation_xyzw"));
        assert!(error.got.contains(stage), "{error:?}");
    }
}

#[test]
fn checked_pose_refuses_out_of_range_and_nonfinite_fields_before_using_them() {
    let pose = view().pose;
    for x in [10_000.000_000_1, -10_000.000_000_1] {
        // Both would round to a legal f32 position.
        let bad = EditorPose3d {
            position_m: [x, 0., 0.],
            ..pose
        };
        let error = bad.validate().unwrap_err();
        assert_eq!((error.code, error.path), ("out_of_range", "position_m[0]"));
    }
    let overflow = EditorPose3d {
        rotation_xyzw: [1e39, 0., 0., 1.],
        ..pose
    };
    let error = overflow.as_f32().unwrap_err();
    assert_eq!(
        (error.code, error.path),
        ("f32_overflow", "rotation_xyzw[0]")
    );
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad = pose;
        bad.position_m[2] = v;
        let error = bad.validate().unwrap_err();
        assert_eq!((error.code, error.path), ("non_finite", "position_m[2]"));
        bad.position_m = pose.position_m;
        bad.rotation_xyzw[1] = v;
        let error = bad.validate().unwrap_err();
        assert_eq!((error.code, error.path), ("non_finite", "rotation_xyzw[1]"));
    }
}

#[test]
fn default_eye_looks_at_origin_with_positive_y_up_and_negative_z_forward() {
    let camera = View3d::new(EditorPose3d::default(), aperture());
    assert_eq!(camera.pose.position_m, [0., 5., 10.]);
    assert_eq!((camera.near, camera.far), (0.1, 250.));
    assert_eq!(
        camera.lens,
        Lens3d::Perspective {
            fov_y_radians: 50_f64.to_radians()
        }
    );
    let center = screen(0.5, 0.5);
    assert!(
        camera
            .world_to_screen(DVec3::ZERO)
            .unwrap()
            .unwrap()
            .abs_diff_eq(center, 1e-10)
    );
    assert!(camera.world_to_screen(DVec3::Y).unwrap().unwrap().y < center.y);
    let ray = camera.screen_to_ray(center).unwrap().unwrap();
    let eye = DVec3::from_array(camera.pose.position_m);
    near(ray.direction(), -eye.normalize());
    near(ray.origin_m(), eye - eye.normalize() * 0.1);
    near(
        ray.plane_hit(DVec3::ZERO, DVec3::Y).unwrap().unwrap(),
        DVec3::ZERO,
    );
}

#[test]
fn perspective_uses_raster_aspect_display_scale_and_off_axis_clip_distances() {
    let camera = view();
    let pixel = screen(0.75, 0.25);
    let point = DVec3::new(10., 5., 0.);
    assert!(
        camera
            .world_to_screen(point)
            .unwrap()
            .unwrap()
            .abs_diff_eq(pixel, 1e-10)
    );
    let ray = camera.screen_to_ray(pixel).unwrap().unwrap();
    near(ray.origin_m(), DVec3::new(1., 0.5, 9.));
    near(ray.direction(), DVec3::new(2., 1., -2.) / 3.);
    assert!((ray.length_m() - 28.5).abs() < 1e-10);
    near(ray.plane_hit(point, DVec3::Z).unwrap().unwrap(), point);
    assert!(ray.plane_hit(DVec3::Z * 9.1, DVec3::Z).unwrap().is_none());
    assert!(ray.plane_hit(DVec3::Z * -10.1, DVec3::Z).unwrap().is_none());
    for p in [
        DVec3::Z * 11.,
        DVec3::Z * 9.5,
        DVec3::Z * -11.,
        DVec3::Y * 12.,
    ] {
        assert_eq!(camera.world_to_screen(p).unwrap(), None);
    }
    for p in [
        screen(-0.001, 0.),
        screen(0., -0.001),
        screen(1., 0.),
        screen(0., 1.),
    ] {
        assert_eq!(camera.screen_to_ray(p).unwrap(), None);
    }
    assert!(camera.screen_to_ray(screen(0., 0.)).unwrap().is_some());
}

#[test]
fn orthographic_rays_are_parallel_and_share_the_same_half_open_aperture() {
    let camera = View3d {
        lens: Lens3d::Orthographic { vertical_size: 8. },
        ..view()
    };
    let screen_point = screen(0.75, 0.25);
    let ray = camera.screen_to_ray(screen_point).unwrap().unwrap();
    near(ray.origin_m(), DVec3::new(4., 2., 9.));
    near(ray.direction(), DVec3::NEG_Z);
    assert_eq!(ray.length_m(), 19.);
    for z in [-10., 0., 9.] {
        assert_eq!(
            camera.world_to_screen(DVec3::new(4., 2., z)).unwrap(),
            Some(screen_point)
        );
        assert_eq!(
            camera.world_to_screen(DVec3::new(-8., 4., z)).unwrap(),
            Some(screen(0., 0.))
        );
        assert_eq!(camera.world_to_screen(DVec3::new(8., 0., z)).unwrap(), None);
        assert_eq!(
            camera.world_to_screen(DVec3::new(0., -4., z)).unwrap(),
            None
        );
    }
    let other = camera.screen_to_ray(screen(0., 0.)).unwrap().unwrap();
    near(other.direction(), ray.direction());
    near(other.origin_m(), DVec3::new(-8., 4., 9.));
}

#[test]
fn displayed_orthographic_pick_uses_the_rounded_eye_and_preserves_the_analytical_view() {
    let mut camera = view();
    camera.pose.position_m = [8192.0004, 0., 1.];
    camera.lens = Lens3d::Orthographic {
        vertical_size: 0.0005,
    };
    camera.near = 0.1;
    let point = DVec3::new(8192., 0., 0.);
    let center = screen(0.5, 0.5);
    let analytic = camera.world_to_screen(point).unwrap().unwrap();
    assert!(analytic.distance(center) > 200.);
    let displayed = camera.displayed().unwrap();
    assert_eq!(displayed.world_to_screen(point).unwrap(), Some(center));
    let ray = displayed.screen_to_ray(center).unwrap().unwrap();
    assert_eq!(ray.plane_hit(point, DVec3::Z).unwrap(), Some(point));

    // Only the rounded centre ray crosses the thin foreground box.
    // The broad box behind it intersects both rays and has the lower ID.
    let half = DVec3::new(1. / 8192., 0.125, 0.125);
    let foreground = PickBox3d {
        position_m: point,
        local_min: -half,
        local_max: half,
        ..cube(2)
    };
    let background = PickBox3d {
        position_m: point - DVec3::Z * 2.,
        ..cube(1)
    };
    let analytical = camera.screen_to_ray(center).unwrap().unwrap();
    for boxes in [[background, foreground], [foreground, background]] {
        let hit = ray.closest(&boxes).unwrap().unwrap();
        assert_eq!(hit.entity, foreground.entity);
        assert_eq!(hit.point_m, point + DVec3::Z * 0.125);
        assert_eq!(
            analytical.closest(&boxes).unwrap().unwrap().entity,
            background.entity
        );
    }
    assert_eq!(camera.pose.position_m[0], 8192.0004);
    assert_eq!(camera.world_to_screen(point).unwrap(), Some(analytic));
}

#[test]
fn displayed_view_uses_narrowed_lens_and_accepts_rounded_boundary_values() {
    // The authored interval is legal even though subtracting its rounded
    // endpoints gives less than 0.001. The minimum FOV also rounds down.
    let camera = View3d {
        lens: Lens3d::Perspective {
            fov_y_radians: 0.01,
        },
        near: 0.004,
        far: 0.005,
        ..view()
    };
    let displayed = camera.displayed().unwrap();
    let ray = displayed.screen_to_ray(screen(0.5, 0.25)).unwrap().unwrap();
    let slope = libm::tan(f64::from(0.01_f32) * 0.5) * 0.5;
    assert!((ray.direction().y / -ray.direction().z - slope).abs() < 1e-15);
    let clip_span = f64::from(0.005_f32) - f64::from(0.004_f32);
    assert!((ray.length_m() * -ray.direction().z - clip_span).abs() < 1e-15);
}

#[test]
fn both_lenses_reject_a_raster_that_rounds_down_to_the_minimum_aspect() {
    // In f64 the aspect exceeds 0.0001, but 99_999_999 rounds to 100_000_000
    // in f32 and the resulting ratio equals the excluded lower bound.
    let thin = Aperture3d {
        raster: [10_000, 99_999_999],
        ..aperture()
    };
    for lens in [view().lens, Lens3d::Orthographic { vertical_size: 8. }] {
        let mut camera = View3d {
            lens,
            aperture: thin,
            ..view()
        };
        for error in [
            camera.validate().unwrap_err(),
            camera.displayed().unwrap_err(),
        ] {
            assert_eq!(
                (error.code, error.path),
                ("invalid_view_aperture", "aperture")
            );
        }
        camera.aperture.raster[0] = 10_001;
        camera.displayed().unwrap();
    }
}

#[test]
fn orthographic_horizontal_reciprocal_must_remain_nonzero_after_narrowing() {
    let mut camera = View3d {
        aperture: Aperture3d {
            raster: [16_777_216, 1],
            ..aperture()
        },
        lens: Lens3d::Orthographic { vertical_size: 8. },
        ..view()
    };
    camera.displayed().unwrap();
    // The size alone fits f32. At this aspect, 2 / (size * aspect) rounds to zero.
    camera.lens = Lens3d::Orthographic {
        vertical_size: 3e38,
    };
    for error in [
        camera.validate().unwrap_err(),
        camera.displayed().unwrap_err(),
    ] {
        assert_eq!((error.code, error.path), ("f32_underflow", "vertical_size"));
    }
}

#[test]
fn centre_ray_endpoints_reproject_on_both_clip_planes_for_both_lenses() {
    let camera = View3d::new(view().pose, aperture());
    let center = screen(0.5, 0.5);
    let check = |ray: PickRay3d, near_m: f64, project: &dyn Fn(DVec3) -> Option<DVec2>| {
        let start = ray.origin_m();
        let end = start + ray.direction() * ray.length_m();
        near(start, DVec3::Z * (10. - near_m));
        near(end, DVec3::Z * -240.);
        // Recovering 0.1 as 10 - (10 - 0.1) loses precision at the near plane.
        assert_eq!(project(start), Some(center));
        assert_eq!(project(end), Some(center));
        assert_eq!(project(start + DVec3::Z * 1e-6), None);
        assert_eq!(project(end - DVec3::Z * 1e-6), None);
    };
    for lens in [camera.lens, Lens3d::Orthographic { vertical_size: 8. }] {
        let camera = View3d { lens, ..camera };
        let displayed = camera.displayed().unwrap();
        check(camera.screen_to_ray(center).unwrap().unwrap(), 0.1, &|p| {
            camera.world_to_screen(p).unwrap()
        });
        check(
            displayed.screen_to_ray(center).unwrap().unwrap(),
            f64::from(0.1_f32),
            &|p| displayed.world_to_screen(p).unwrap(),
        );
        for (edge, inside) in [
            (screen(0., 0.), true),
            (screen(1., 0.5), false),
            (screen(0.5, 1.), false),
        ] {
            assert_eq!(camera.screen_to_ray(edge).unwrap().is_some(), inside);
            assert_eq!(displayed.screen_to_ray(edge).unwrap().is_some(), inside);
        }
    }
}

fn scaled_off_centre_box(rotation_xyzw: [f64; 4]) -> PickBox3d {
    PickBox3d {
        // Local (x,y,z) axes cycle to (z,x,y) after scaling.
        rotation_xyzw,
        scale: DVec3::new(3., 0.25, 2.),
        local_min: DVec3::new(1., -1., -0.5),
        local_max: DVec3::new(2., 1., 0.5),
        ..cube(7)
    }
}

#[test]
fn oriented_slab_uses_local_extents_and_includes_parallel_faces_inside_and_flat_hits() {
    let rotated = scaled_off_centre_box([0.5; 4]);
    let ray = |x, y, z| PickRay3d::new(DVec3::new(x, y, z), DVec3::NEG_Z, 10.).unwrap();
    let hit = ray(0.5, 4.5, 9.).closest(&[rotated]).unwrap().unwrap();
    assert_eq!(hit.distance_m, 8.75);
    assert_eq!(hit.point_m, DVec3::new(0.5, 4.5, 0.25));
    assert!(ray(1., 6., 9.).closest(&[rotated]).unwrap().is_some());
    assert!(ray(1.01, 6., 9.).closest(&[rotated]).unwrap().is_none());
    assert!(ray(0., 0., 9.).closest(&[rotated]).unwrap().is_none());
    assert!(ray(0., 4., -2.).closest(&[rotated]).unwrap().is_none());
    assert!(ray(0., 4., 11.).closest(&[rotated]).unwrap().is_none());
    let inside = ray(0., 4., 0.).closest(&[rotated]).unwrap().unwrap();
    assert_eq!(inside.distance_m, 0.);
    let plane = PickBox3d {
        local_max: DVec3::new(1., 1., -1.),
        ..cube(3)
    };
    assert_eq!(
        ray(0., 0., 9.)
            .closest(&[plane])
            .unwrap()
            .unwrap()
            .distance_m,
        10.
    );
}

#[test]
fn near_unit_box_rotation_keeps_the_scaled_hit_in_world_metres() {
    // Construct the ray independently of the camera's rotation.
    let ray = PickRay3d::new(DVec3::new(0.5, 4.5, 9.), DVec3::NEG_Z, 10.).unwrap();
    for sign in [-1., 1.] {
        let item = scaled_off_centre_box([sign * 0.50002; 4]);
        let hit = ray.closest(&[item]).unwrap().unwrap();
        assert!((hit.distance_m - 8.75).abs() < 1e-10);
        near(hit.point_m, DVec3::new(0.5, 4.5, 0.25));
    }
}

#[test]
fn distances_use_world_metres_and_numeric_id_ties_survive_reordered_input() {
    let near = PickBox3d {
        position_m: DVec3::new(0., 0., 5.),
        scale: DVec3::new(1., 1., 0.25),
        // These adjacent IDs above 2^53 coincide as f64, and their low u32
        // words sort in the opposite order from the full IDs.
        ..cube((1_u64 << 54) - 1)
    };
    let far = PickBox3d {
        scale: DVec3::new(1., 1., 4.),
        ..cube(1)
    };
    let tie = PickBox3d {
        entity: SceneEntityId(1_u64 << 54),
        ..near
    };
    let ray = view().screen_to_ray(screen(0.5, 0.5)).unwrap().unwrap();
    let highest = PickBox3d {
        entity: SceneEntityId(u64::MAX),
        ..near
    };
    for order in [[near, tie, highest, far], [far, highest, tie, near]] {
        let hit = ray.closest(&order).unwrap().unwrap();
        assert_eq!(hit.entity, near.entity);
        assert_eq!(hit.distance_m, 3.75);
    }
    assert!(ray.closest(&[]).unwrap().is_none());
    let flat_scale = PickBox3d {
        scale: DVec3::ZERO,
        ..far
    };
    let error = ray.closest(&[near, flat_scale]).unwrap_err();
    assert!(error.got.contains("entity 1"));
    assert_eq!(error.path, "scale[0]");
    let inverted = PickBox3d {
        local_max: DVec3::splat(-2.),
        ..far
    };
    assert_eq!(
        ray.closest(&[inverted]).unwrap_err().code,
        "invalid_local_bounds"
    );
}

#[test]
fn bounds_must_fit_finite_f32_even_when_an_earlier_box_hits() {
    let ray = view().screen_to_ray(screen(0.5, 0.5)).unwrap().unwrap();
    let large = PickBox3d {
        local_max: DVec3::splat(f64::from(f32::MAX)),
        ..cube(1)
    };
    assert_eq!(ray.closest(&[large]).unwrap().unwrap().distance_m, 0.);
    for x in [1e39, f64::INFINITY, f64::NAN] {
        let bad = PickBox3d {
            local_max: DVec3::new(x, 1., 1.),
            ..cube(2)
        };
        let error = ray.closest(&[large, bad]).unwrap_err();
        assert_eq!(
            (error.code, error.path),
            ("invalid_local_bounds", "local_bounds")
        );
        assert!(error.got.contains("entity 2"));
    }
}

#[test]
fn strict_box_queries_keep_the_first_rejection_and_the_full_numeric_id() {
    let ray = view().screen_to_ray(screen(0.5, 0.5)).unwrap().unwrap();
    let valid = cube(1);
    let mirrored = PickBox3d {
        scale: DVec3::new(1., -1., 1.),
        ..cube(u64::MAX)
    };
    let distant = PickBox3d {
        position_m: DVec3::X * 10_001.,
        ..cube(2)
    };
    for order in [[valid, mirrored, distant], [mirrored, valid, distant]] {
        let failure = ray.closest_detailed(&order).unwrap_err();
        assert_eq!(failure.entity, mirrored.entity);
        assert_eq!(failure.error.code, "out_of_range");
        assert_eq!(failure.error.path, "scale[1]");
        assert_eq!(failure.error.got, "-1");
        let legacy = ray.closest(&order).unwrap_err();
        assert_eq!(legacy.got, "entity 18446744073709551615: -1");
        assert_eq!(legacy.code, failure.error.code);
        assert_eq!(legacy.path, failure.error.path);
        assert_eq!(legacy.expected, failure.error.expected);
        assert_eq!(legacy.hint, failure.error.hint);
    }
    let failure = ray.closest_detailed(&[distant, mirrored]).unwrap_err();
    assert_eq!(failure.entity, distant.entity);
    assert_eq!(failure.error.path, "position_m[0]");
    assert_eq!(failure.error.got, "10001");
    assert_eq!(
        ray.closest_detailed(&[valid]).unwrap(),
        ray.closest(&[valid]).unwrap()
    );
    assert_eq!(ray.closest_detailed(&[]).unwrap(), None);
}

#[test]
fn only_the_reporting_query_prefers_visible_entries_to_enclosing_boxes() {
    let eye_only = PickBox3d {
        position_m: DVec3::Z * 10.,
        scale: DVec3::splat(0.25),
        ..cube(1)
    };
    let room = PickBox3d {
        scale: DVec3::splat(12.),
        ..cube(2)
    };
    let near_only = PickBox3d {
        position_m: DVec3::Z * 9.,
        scale: DVec3::splat(0.25),
        ..cube(3)
    };
    let object = PickBox3d {
        position_m: DVec3::Z * 5.,
        ..cube(u64::MAX)
    };
    for lens in [view().lens, Lens3d::Orthographic { vertical_size: 8. }] {
        let camera = View3d { lens, ..view() };
        let ray = camera.screen_to_ray(screen(0.5, 0.5)).unwrap().unwrap();
        assert_eq!(ray.origin_m(), near_only.position_m);
        assert_eq!(ray.closest(&[eye_only]).unwrap(), None);
        let miss = ray.pick_with_report(&[eye_only]);
        assert!(miss.hit.is_none() && miss.rejected.is_empty());
        for order in [[room, near_only], [near_only, room]] {
            let enclosing = Hit3d {
                entity: room.entity,
                distance_m: 0.,
                point_m: ray.origin_m(),
            };
            assert_eq!(ray.pick_with_report(&order).hit, Some(enclosing));
            let boxes = [order[0], object, eye_only, order[1], cube(4)];
            assert_eq!(ray.closest(&boxes).unwrap(), Some(enclosing));
            assert_eq!(ray.closest_detailed(&boxes).unwrap(), Some(enclosing));
            let report = ray.pick_with_report(&boxes);
            assert!(report.rejected.is_empty());
            assert_eq!(
                report.hit,
                Some(Hit3d {
                    entity: object.entity,
                    distance_m: 3.,
                    point_m: DVec3::Z * 6.,
                })
            );
        }
    }
}

#[test]
fn face_and_flat_contacts_at_the_origin_are_surface_hits() {
    let origin = DVec3::Z * 9.;
    let room = PickBox3d {
        position_m: origin,
        ..cube(1)
    };
    let flat = PickBox3d {
        position_m: origin,
        local_min: DVec3::new(-1., -1., 0.),
        local_max: DVec3::new(1., 1., 0.),
        ..cube(2)
    };
    let parallel = PickBox3d {
        position_m: origin + DVec3::X,
        ..cube(2)
    };
    for lens in [view().lens, Lens3d::Orthographic { vertical_size: 8. }] {
        let camera = View3d { lens, ..view() };
        let ray = camera.screen_to_ray(screen(0.5, 0.5)).unwrap().unwrap();
        for face in [
            flat,
            parallel,
            PickBox3d {
                position_m: origin - DVec3::Z,
                ..cube(2)
            },
            PickBox3d {
                position_m: origin + DVec3::Z,
                ..cube(2)
            },
        ] {
            let tie = PickBox3d {
                entity: SceneEntityId(3),
                ..face
            };
            for boxes in [[room, face, tie], [tie, face, room]] {
                assert_eq!(ray.closest(&boxes).unwrap().unwrap().entity, room.entity);
                let report = ray.pick_with_report(&boxes);
                assert!(report.rejected.is_empty());
                assert_eq!(
                    report.hit,
                    Some(Hit3d {
                        entity: face.entity,
                        distance_m: 0.,
                        point_m: origin,
                    })
                );
            }
        }
        let inside = PickBox3d {
            position_m: origin + DVec3::X * 1_f64.next_down(),
            ..parallel
        };
        assert_eq!(
            ray.pick_with_report(&[inside, cube(4)]).hit.unwrap().entity,
            SceneEntityId(4)
        );
    }
}

#[test]
fn quarter_turns_keep_outward_faces_distinct_from_adjacent_points() {
    let a = std::f64::consts::FRAC_1_SQRT_2;
    for component in [a, a.next_down().next_down()] {
        let face = PickBox3d {
            rotation_xyzw: [0., component, 0., component],
            ..cube(1)
        };
        let beyond = PickBox3d {
            position_m: DVec3::NEG_Z * 4.,
            ..cube(2)
        };
        for distance in [1., 1_f64.next_down(), 1_f64.next_up()] {
            let origin = DVec3::NEG_Z * distance;
            let ray = PickRay3d::new(origin, DVec3::NEG_Z, 5.).unwrap();
            let hit = Hit3d {
                entity: face.entity,
                distance_m: 0.,
                point_m: origin,
            };
            assert_eq!(
                ray.closest(&[face]).unwrap(),
                (distance <= 1.).then_some(hit)
            );
            let expected = if distance == 1. {
                Some(hit)
            } else {
                ray.closest(&[beyond]).unwrap()
            };
            assert_eq!(ray.pick_with_report(&[face, beyond]).hit, expected);
        }
    }
}

#[test]
fn exact_axis_permutations_keep_surface_priority() {
    // A rounded quarter turn whose normalized components shrink the box.
    let a = 0.707_106_781_186_548_1;
    let quarter = PickBox3d {
        rotation_xyzw: [0., 0., a, a],
        ..cube(1)
    };
    let cyclic = PickBox3d {
        rotation_xyzw: [0.5; 4],
        scale: DVec3::new(1., 4., 1.),
        ..cube(1)
    };
    for (face, origin, direction) in [
        (quarter, DVec3::X, DVec3::Z),
        (cyclic, DVec3::new(0., 1., 3_f64.next_up()), DVec3::Y),
    ] {
        let ray = PickRay3d::new(origin, direction, 5.).unwrap();
        let beyond = PickBox3d {
            position_m: origin + direction * 3.,
            ..cube(2)
        };
        let hit = ray.pick_with_report(&[beyond, face]).hit.unwrap();
        assert_eq!(
            (hit.entity, hit.distance_m, hit.point_m),
            (face.entity, 0., origin)
        );
    }
}

#[test]
fn oblique_box_axes_preserve_world_distances_for_both_quaternion_signs() {
    // The columns of the rotation for [1, 2, 3, 4] / sqrt(30) are rational.
    // A small accepted change in norm must leave all three axes unchanged.
    for sign in [-1., 1.] {
        let k = sign * 1.00004 / 30_f64.sqrt();
        let item = PickBox3d {
            rotation_xyzw: [k, 2. * k, 3. * k, 4. * k],
            scale: DVec3::new(2., 1., 0.5),
            ..cube(1)
        };
        for (axis, extent) in [
            (DVec3::new(2., 14., -5.) / 15., 2.),
            (DVec3::new(-2., 1., 2.) / 3., 1.),
            (DVec3::new(11., 2., 10.) / 15., 0.5),
        ] {
            let ray = PickRay3d::new(axis * 5., -axis, 6.).unwrap();
            let hit = ray.closest(&[item]).unwrap().unwrap();
            near(hit.point_m, axis * extent);
            assert!((hit.distance_m - (5. - extent)).abs() < 1e-12);
            assert_eq!(ray.pick_with_report(&[item]).hit, Some(hit));
        }
    }
}

#[test]
fn reporting_uses_scaled_local_bounds_and_full_numeric_ties() {
    // The ray starts two metres along the box's local X axis.
    let rotated = PickBox3d {
        rotation_xyzw: [0.5; 4],
        scale: DVec3::new(2.5, 0.25, 0.5),
        ..cube(1)
    };
    let ray = PickRay3d::new(DVec3::Y * 2., DVec3::Z, 8.).unwrap();
    let small = PickBox3d {
        position_m: DVec3::new(0., 2., 4.),
        ..cube((1_u64 << 54) - 1)
    };
    let tie = PickBox3d {
        entity: SceneEntityId(1_u64 << 54),
        ..small
    };
    for order in [[rotated, small, tie], [tie, small, rotated]] {
        assert_eq!(ray.closest(&order).unwrap().unwrap().entity, rotated.entity);
        let hit = ray.pick_with_report(&order).hit.unwrap();
        assert_eq!((hit.entity, hit.distance_m), (small.entity, 3.));
    }
    let face = PickBox3d {
        scale: DVec3::new(2., 0.25, 0.5),
        ..rotated
    };
    assert_eq!(
        ray.pick_with_report(&[small, face]).hit.unwrap().entity,
        face.entity
    );
}

#[test]
fn report_retains_every_rejection_in_numeric_order_even_after_a_hit() {
    let ray = view().screen_to_ray(screen(0.5, 0.5)).unwrap().unwrap();
    let valid = cube(1);
    let mirrored = PickBox3d {
        scale: -DVec3::ONE,
        ..cube(u64::MAX)
    };
    let distant = PickBox3d {
        position_m: DVec3::X * 10_001.,
        ..cube(10)
    };
    let inverted = PickBox3d {
        local_max: DVec3::splat(-2.),
        ..cube(2)
    };
    let rotated = PickBox3d {
        rotation_xyzw: [0.; 4],
        ..cube(10)
    };
    let scaled = PickBox3d {
        scale: DVec3::ZERO,
        ..cube(u64::MAX)
    };
    let mut boxes = [mirrored, distant, valid, inverted, rotated, scaled];
    for _ in 0..2 {
        let report = ray.pick_with_report(&boxes);
        assert_eq!(report.hit, ray.closest(&[valid]).unwrap());
        let errors = report
            .rejected
            .iter()
            .map(|failure| (failure.entity.0, failure.error.path, failure.error.code))
            .collect::<Vec<_>>();
        assert_eq!(
            errors,
            [
                (2, "local_bounds", "invalid_local_bounds"),
                (10, "position_m[0]", "out_of_range"),
                (10, "rotation_xyzw", "quat_not_unit"),
                (u64::MAX, "scale[0]", "out_of_range"),
                (u64::MAX, "scale[0]", "out_of_range"),
            ]
        );
        assert_eq!(report.rejected[1].error.got, "10001");
        assert_eq!(report.rejected[3].error.got, "-1");
        assert_eq!(report.rejected[4].error.got, "0");
        boxes.reverse();
    }
    let invalid = ray.pick_with_report(&[mirrored, inverted]);
    assert!(invalid.hit.is_none());
    assert_eq!(invalid.rejected.len(), 2);
    let empty = ray.pick_with_report(&[]);
    assert!(empty.hit.is_none() && empty.rejected.is_empty());
}

#[test]
fn an_unbounded_intermediate_slab_distance_is_not_a_box_error() {
    // Dividing a metre by the tiny X component overflows. Both X faces
    // are beyond the finite segment, so the Z slab decides the hit.
    let ray = PickRay3d::new(DVec3::ZERO, DVec3::new(1e-310, 0., 1.), 4.).unwrap();
    let front = PickBox3d {
        position_m: DVec3::Z * 3.,
        ..cube(2)
    };
    let miss = PickBox3d {
        position_m: front.position_m + 2. * DVec3::X,
        ..cube(1)
    };
    let report = ray.pick_with_report(&[front, miss]);
    assert!(report.rejected.is_empty());
    assert_eq!(report.hit, ray.closest(&[front, miss]).unwrap());
    assert_eq!(report.hit.unwrap().distance_m, 2.);
    assert_eq!(ray.pick_with_report(&[miss]).hit, None);
}

#[test]
fn axis_and_plane_intersections_are_clipped_and_reject_nearly_parallel_rays() {
    let anchor = DVec3::new(2., 0., 0.);
    let toward = |x| PickRay3d::new(DVec3::Z * 6., DVec3::new(x, 0., -6.), 20.).unwrap();
    let start = toward(-1.);
    let current = toward(4.);
    let axis = DVec3::X * 2.;
    let at_start = start.axis_parameter(anchor, axis).unwrap().unwrap();
    let at_current = current.axis_parameter(anchor, axis).unwrap().unwrap();
    assert!((at_start + 3.).abs() < 1e-10);
    assert!((at_current - at_start - 5.).abs() < 1e-10);
    let plane_start = start.plane_hit(anchor, DVec3::Z).unwrap().unwrap();
    let plane_end = current.plane_hit(anchor, DVec3::Z).unwrap().unwrap();
    near(plane_end - plane_start, DVec3::X * 5.);
    let center = toward(0.);
    for depth in [7., -15.] {
        assert_eq!(center.axis_parameter(DVec3::Z * depth, axis).unwrap(), None);
        assert_eq!(center.plane_hit(DVec3::Z * depth, DVec3::Z).unwrap(), None);
    }
    for eps in [0., 1e-10] {
        assert_eq!(
            center
                .axis_parameter(anchor, DVec3::new(eps, 0., 1.))
                .unwrap(),
            None
        );
        assert_eq!(
            center.plane_hit(anchor, DVec3::new(1., 0., eps)).unwrap(),
            None
        );
    }
    assert!(center.plane_hit(anchor, DVec3::ZERO).is_err());
    assert!(center.axis_parameter(anchor, DVec3::ZERO).is_err());
}

#[test]
fn finite_clip_planes_must_produce_representable_depth_coefficients() {
    let invalid = View3d {
        near: 2e38,
        far: 3e38,
        ..view()
    };
    let error = invalid.validate().unwrap_err();
    assert_eq!((error.code, error.path), ("f32_overflow", "far"));
    View3d {
        near: 1.,
        ..invalid
    }
    .validate()
    .unwrap();
}

#[test]
fn invalid_lenses_apertures_and_rays_are_refused() {
    let camera = view();
    for lens in [
        Lens3d::Perspective {
            fov_y_radians: 0.009,
        },
        Lens3d::Perspective { fov_y_radians: PI },
        Lens3d::Orthographic { vertical_size: -1. },
        Lens3d::Orthographic {
            vertical_size: 1e39,
        },
    ] {
        assert!(View3d { lens, ..camera }.validate().is_err());
    }
    for (near, far) in [
        (0., 1.),
        (1., 1.0009),
        (100_000., 100_000.002),
        (1., f64::MAX),
    ] {
        assert!(
            View3d {
                near,
                far,
                ..camera
            }
            .validate()
            .is_err()
        );
    }
    for aperture in [
        Aperture3d {
            raster: [0, 1],
            ..aperture()
        },
        Aperture3d {
            raster: [1, 0],
            ..aperture()
        },
        Aperture3d {
            size: DVec2::ZERO,
            ..aperture()
        },
        Aperture3d {
            origin: DVec2::splat(f64::MAX),
            size: DVec2::splat(f64::MAX),
            ..aperture()
        },
        Aperture3d {
            origin: DVec2::splat(f64::INFINITY),
            ..aperture()
        },
    ] {
        assert!(View3d { aperture, ..camera }.validate().is_err());
    }
    assert!(camera.world_to_screen(DVec3::NAN).is_err());
    assert!(camera.screen_to_ray(DVec2::NAN).is_err());
    assert!(PickRay3d::new(DVec3::ZERO, DVec3::ZERO, 1.).is_err());
    assert!(PickRay3d::new(DVec3::ZERO, DVec3::X, 0.).is_err());
    assert!(PickRay3d::new(DVec3::ZERO, DVec3::X, f64::INFINITY).is_err());
    let overflow = PickRay3d::new(DVec3::X * f64::MAX, DVec3::X, f64::MAX).unwrap_err();
    assert_eq!(overflow.code, "invalid_ray_length");
}

#[test]
fn invalid_coordinates_report_the_complete_input_at_the_query_path() {
    let point = view()
        .world_to_screen(DVec3::new(3., f64::NAN, -7.))
        .unwrap_err();
    assert_eq!((point.code, point.path), ("non_finite", "point_m"));
    assert_eq!(point.got, "[3, NaN, -7]");
    let pixel = view()
        .screen_to_ray(DVec2::new(17., f64::INFINITY))
        .unwrap_err();
    assert_eq!((pixel.code, pixel.path), ("non_finite", "screen"));
    assert_eq!(pixel.got, "[17, inf]");
    let mut camera = view();
    camera.aperture.raster[0] = 0;
    let error = camera.validate().unwrap_err();
    assert_eq!(error.path, "aperture");
    assert_eq!(
        error.got,
        "origin [17.25, 53.5], size [713, 413], raster 0 × 500"
    );
}

#[test]
fn coincident_flat_boxes_keep_the_numeric_tie_across_different_normal_scales() {
    let ray = PickRay3d::new(DVec3::ZERO, DVec3::Z, 4.).unwrap();
    let flat = PickBox3d {
        position_m: DVec3::Z * 3.,
        local_min: DVec3::new(-1., -1., 0.),
        local_max: DVec3::new(1., 1., 0.),
        ..cube(2)
    };
    // Scaling the zero-thickness axis leaves the surface at exactly three metres.
    // Dividing both ray terms by ten would instead compare 0.3 / 0.1 against 3.
    let scaled = PickBox3d {
        entity: SceneEntityId(10),
        scale: DVec3::new(1., 1., 10.),
        ..flat
    };
    for order in [[flat, scaled], [scaled, flat]] {
        let hit = ray.closest(&order).unwrap().unwrap();
        assert_eq!(hit.entity, flat.entity);
        assert_eq!(hit.distance_m, 3.);
        assert_eq!(hit.point_m, flat.position_m);
    }
    // A genuinely nearer surface still wins, even at a one-ULP separation.
    let nearer = PickBox3d {
        position_m: DVec3::Z * 3_f64.next_down(),
        ..scaled
    };
    let hit = ray.closest(&[flat, nearer]).unwrap().unwrap();
    assert_eq!(hit.entity, nearer.entity);
    assert_eq!(hit.distance_m, nearer.position_m.z);
}

#[test]
fn shifting_the_axis_anchor_keeps_the_same_nearly_end_on_intersection() {
    let axis = DVec3::new(1., 1., 0.);
    let ray = PickRay3d::new(DVec3::ZERO, DVec3::new(1., 1., 2e-7), 10.).unwrap();
    // The line intersects the ray at its origin for every anchor along it.
    for shift in [0., 1000., -1000.] {
        let anchor = axis * shift;
        let distance = ray.axis_parameter(anchor, axis).unwrap().unwrap();
        near(anchor + axis.normalize() * distance, DVec3::ZERO);
    }
}

#[test]
fn finite_direction_magnitude_does_not_change_ray_plane_or_axis_distances() {
    let origin = DVec3::new(3., 0., 4.);
    let anchor = DVec3::X;
    // Squaring these can underflow, round to a subnormal or overflow.
    for magnitude in [f64::from_bits(1), 1e-250, 2e-162, 1e250, f64::MAX] {
        let ray = PickRay3d::new(origin, DVec3::NEG_Z * magnitude, 8.).unwrap();
        near(ray.direction(), DVec3::NEG_Z);
        for sign in [-1., 1.] {
            let normal = DVec3::Z * (sign * magnitude);
            near(
                ray.plane_hit(anchor, normal).unwrap().unwrap(),
                DVec3::X * 3.,
            );
            let axis = DVec3::X * (sign * magnitude);
            let distance = ray.axis_parameter(anchor, axis).unwrap().unwrap();
            assert!((distance - sign * 2.).abs() < 1e-10, "{distance}");
        }
    }
}

#[test]
fn overflowing_anchor_offsets_report_structured_errors_instead_of_misses() {
    let ray = PickRay3d::new(DVec3::NEG_X * f64::MAX, DVec3::Y, 4.).unwrap();
    let anchor = DVec3::new(f64::MAX, 2., 0.);
    for (error, path) in [
        (
            ray.plane_hit(anchor, DVec3::Y).unwrap_err(),
            "plane_offset_m",
        ),
        (
            ray.axis_parameter(anchor, DVec3::X).unwrap_err(),
            "axis_offset_m",
        ),
    ] {
        assert_eq!((error.code, error.path), ("geometry_overflow", path));
        assert_eq!(error.got, "[inf, 2, 0]");
        assert!(!error.expected.is_empty());
        assert!(!error.hint.is_empty());
    }
    let bad = ray.plane_hit(DVec3::NAN, DVec3::Y).unwrap_err();
    assert_eq!((bad.code, bad.path), ("non_finite", "point_m"));
    assert_eq!(ray.plane_hit(anchor, DVec3::Z).unwrap(), None);
    assert_eq!(ray.axis_parameter(anchor, DVec3::Y).unwrap(), None);
}

#[test]
fn overflowing_distances_are_distinct_from_bad_directions_and_misses() {
    let ray = |dir| PickRay3d::new(DVec3::ZERO, dir, 2.).unwrap();
    let oblique = DVec3::new(1., 2., 0.);
    let plane = ray(DVec3::X)
        .plane_hit(DVec3::Y * f64::MAX, oblique)
        .unwrap_err();
    let along_ray = ray(oblique)
        .axis_parameter(DVec3::X * f64::MAX, DVec3::Y)
        .unwrap_err();
    // The closest point on the ray is in range at t=1. Only the final
    // signed coordinate along the handle overflows.
    let along_axis = ray(DVec3::Z)
        .axis_parameter(DVec3::new(f64::MAX, f64::MAX, 1.), DVec3::X + DVec3::Y)
        .unwrap_err();
    for (error, path, got) in [
        (plane, "plane_distance_m", "inf"),
        (along_ray, "axis_ray_distance_m", "inf"),
        (along_axis, "axis_parameter_m", "-inf"),
    ] {
        assert_eq!((error.code, error.path), ("geometry_overflow", path));
        assert_eq!(error.got, got);
    }
    let bad = ray(DVec3::X)
        .axis_parameter(DVec3::Y, DVec3::ZERO)
        .unwrap_err();
    assert_eq!((bad.code, bad.path), ("invalid_direction", "axis"));
    assert_eq!(
        ray(DVec3::X).plane_hit(DVec3::X * 3., oblique).unwrap(),
        None
    );
}

#[test]
fn overflowing_rotations_name_the_derived_coordinates() {
    let rotation_xyzw = [0., 0., 0.6, 0.8];
    let camera = View3d::new(
        EditorPose3d {
            position_m: [0.; 3],
            rotation_xyzw,
        },
        aperture(),
    );
    let point = DVec3::new(f64::MAX, f64::MAX, 0.);
    let local = camera.world_to_screen(point).unwrap_err();
    assert_eq!(
        (local.code, local.path),
        ("geometry_overflow", "local_point_m")
    );
    assert!(local.got.contains("inf"));

    let ray = PickRay3d::new(point, DVec3::Z, 1.).unwrap();
    let item = PickBox3d {
        rotation_xyzw,
        ..cube(u64::MAX)
    };
    let error = ray.closest(&[item]).unwrap_err();
    assert_eq!(
        (error.code, error.path),
        ("geometry_overflow", "local_origin_m")
    );
    assert!(error.got.starts_with("entity 18446744073709551615: "));
    let failure = ray.closest_detailed(&[item]).unwrap_err();
    assert_eq!(failure.entity, item.entity);
    assert_eq!(failure.error.path, "local_origin_m");
    assert_eq!(failure.error.code, "geometry_overflow");
    assert_eq!(failure.error.got, local.got);
    let report = ray.pick_with_report(&[cube(1), item]);
    assert!(report.hit.is_none());
    assert_eq!(report.rejected.len(), 1);
    assert_eq!(report.rejected[0].entity, item.entity);
    assert_eq!(report.rejected[0].error.path, "local_origin_m");
    assert_eq!(report.rejected[0].error.got, local.got);
}

#[test]
fn translated_view_includes_its_top_left_corner_after_reprojection() {
    let camera = View3d {
        pose: EditorPose3d {
            position_m: [10., 10., 10.],
            rotation_xyzw: [0., 0., 1., 0.],
        },
        lens: Lens3d::Orthographic { vertical_size: 0.4 },
        ..view()
    };
    let corner = screen(0., 0.);
    let ray = camera.screen_to_ray(corner).unwrap().unwrap();
    let top_left = ray.origin_m();
    near(top_left, DVec3::new(10.4, 9.8, 9.));
    let projected = camera.world_to_screen(top_left).unwrap().unwrap();
    assert!(projected.abs_diff_eq(corner, 1e-10));
    for offset in [DVec3::X, DVec3::NEG_Y] {
        assert_eq!(
            camera.world_to_screen(top_left + offset * 1e-10).unwrap(),
            None
        );
    }
    for edge in [DVec3::new(9.6, 10., 9.), DVec3::new(10., 10.2, 9.)] {
        assert_eq!(camera.world_to_screen(edge).unwrap(), None);
        let inside = edge.lerp(DVec3::new(10., 10., 9.), 1e-10);
        assert!(camera.world_to_screen(inside).unwrap().is_some());
    }
}

fn check_rotated_rays(camera: View3d) {
    for v in [camera.analytical().unwrap(), camera.displayed().unwrap()] {
        let forward = v.rotation * DVec3::NEG_Z;
        for pixel in [
            screen(0., 0.),
            screen(0.375, 0.),
            screen(0., 0.875),
            screen(0.125, 0.5),
            screen(0.875, 0.5),
            screen(0.875, 1. - 1e-6),
            screen(1. - 1e-6, 0.875),
        ] {
            let ray = v.screen_to_ray(pixel).unwrap().unwrap();
            for t in [0., 0.5 * ray.length_m(), ray.length_m()] {
                let projected = v.world_to_screen(ray.point_at(t)).unwrap();
                assert!(
                    projected.is_some_and(|p| p.abs_diff_eq(pixel, 1e-8)),
                    "{v:?}, t={t}, expected {pixel}, got {projected:?}"
                );
            }
            let before = ray.origin_m() - forward * 1e-6;
            let beyond = ray.point_at(ray.length_m()) + forward * 1e-6;
            assert_eq!(v.world_to_screen(before).unwrap(), None);
            assert_eq!(v.world_to_screen(beyond).unwrap(), None);
        }
        assert_eq!(v.world_to_screen(v.eye - forward).unwrap(), None);
        // At depth one, the right and bottom edges are excluded in both lenses.
        // Rotate unit vectors independently. Applying the quaternion to
        // the entire corner can already move the test point inside.
        let right = (v.rotation * DVec3::X) * v.unit.x;
        let down = (v.rotation * DVec3::NEG_Y) * v.unit.y;
        for edge in [right + 0.75 * down, down + 0.75 * right] {
            let point = v.eye + forward + edge;
            assert_eq!(v.world_to_screen(point).unwrap(), None, "{v:?}, {point}");
        }
    }
}

#[test]
fn default_tilted_eye_reprojects_left_and_top_edge_rays_through_both_lenses() {
    let camera = View3d::new(EditorPose3d::default(), aperture());
    for lens in [camera.lens, Lens3d::Orthographic { vertical_size: 7. }] {
        check_rotated_rays(View3d { lens, ..camera });
    }
}

fn rotated_camera(rotation_xyzw: [f64; 4]) -> View3d {
    View3d::new(
        EditorPose3d {
            position_m: [0.; 3],
            rotation_xyzw,
        },
        aperture(),
    )
}

#[test]
fn wide_fields_of_view_preserve_rotated_ray_endpoints() {
    let tilted = View3d::new(EditorPose3d::default(), aperture());
    for camera in [tilted, rotated_camera(YAW)] {
        for fov_y_radians in [179_f64.to_radians(), 175_f64.to_radians(), PI - 0.01] {
            check_rotated_rays(View3d {
                lens: Lens3d::Perspective { fov_y_radians },
                ..camera
            });
        }
    }
}

#[test]
fn a_rolled_orthographic_view_keeps_its_top_left_corner_after_cancellation() {
    // At the top left, the two large lateral terms nearly cancel in
    // world X and Z. Rounding the angles can hide the depth error.
    let camera = View3d {
        pose: EditorPose3d {
            position_m: [0.; 3],
            rotation_xyzw: [
                -0.193_196_026_932_625_94,
                0.330_336_047_963_546_2,
                -0.466_416_468_417_343_24,
                0.797_501_767_134_322_5,
            ],
        },
        lens: Lens3d::Orthographic { vertical_size: 20. },
        near: 0.1,
        far: 250.,
        aperture: Aperture3d {
            origin: DVec2::ZERO,
            size: DVec2::new(1920., 1080.),
            raster: [1920, 1080],
        },
    };
    for v in [camera.analytical().unwrap(), camera.displayed().unwrap()] {
        let ray = v.screen_to_ray(DVec2::ZERO).unwrap().unwrap();
        let end = ray.point_at(ray.length_m());
        let step = ray.direction() * 1e-7;
        for (location, point) in [
            ("near", ray.origin_m()),
            ("inside near", ray.origin_m() + step),
            ("inside far", end - step),
            ("far", end),
        ] {
            let projected = v.world_to_screen(point).unwrap();
            assert!(
                projected.is_some_and(|p| p.abs_diff_eq(DVec2::ZERO, 1e-8)),
                "{v:?}, {location} {point}, expected the top left, got {projected:?}"
            );
        }
        for point in [ray.origin_m() - step, end + step] {
            assert_eq!(v.world_to_screen(point).unwrap(), None);
        }
    }
}

#[test]
fn wide_rasters_preserve_rotated_ray_endpoints_in_both_lenses() {
    // Roll mixes X into Y, yaw mixes X into depth. The last two rotations
    // map Z onto X exactly and almost exactly at f64 precision.
    for rotation in [
        [0., 0., 0.6, 0.8],
        YAW,
        [0.5; 4],
        [0.7, 0.1, 0.7, 0.1],
        [0.7, 0.1, 0.7, 0.100_000_000_000_000_06],
    ] {
        for lens in [view().lens, Lens3d::Orthographic { vertical_size: 8. }] {
            check_rotated_rays(View3d {
                lens,
                aperture: Aperture3d {
                    raster: [4093, 1],
                    ..aperture()
                },
                ..rotated_camera(rotation)
            });
        }
    }
}

fn wide_orthographic_camera(rotation_xyzw: [f64; 4]) -> View3d {
    View3d {
        lens: Lens3d::Orthographic {
            vertical_size: 2048.,
        },
        aperture: Aperture3d {
            raster: [4093, 1],
            ..aperture()
        },
        ..rotated_camera(rotation_xyzw)
    }
}

#[test]
fn a_quarter_turn_keeps_the_long_axis_out_of_the_ray_origin_depth() {
    // A 90° yaw maps (x, 0, -near) to (-near, 0, -x). Computing the
    // diagonal as 1 - 2h² would move the origin in X by over 1e-10 m.
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let camera = wide_orthographic_camera([0., h, 0., h]);
    for v in [camera.analytical().unwrap(), camera.displayed().unwrap()] {
        let ray = v.screen_to_ray(screen(0.875, 0.5)).unwrap().unwrap();
        let origin = ray.origin_m();
        assert!((origin.x + v.near).abs() < 1e-12, "{v:?}, {origin}");
        assert_eq!(origin.y, 0.);
        assert!((origin.z + 3_143_424.).abs() < 1e-8);
    }
}

#[test]
fn an_axis_permutation_preserves_tiny_depth_beside_a_large_offset() {
    // Both camera precisions can represent this near distance. The last
    // bit disappears if the rotation adds it to the lateral coordinate.
    let step = 2_f64.powi(-33);
    let camera = View3d {
        near: 2_f64.powi(-10) + step,
        ..wide_orthographic_camera([0.5; 4])
    };
    let pixel = screen(0.875, 0.5);
    // The rotation sends local (x, y, z) to world (z, x, y).
    let point = |depth: f64| DVec3::new(-depth, 3_143_424., 0.);
    for v in [camera.analytical().unwrap(), camera.displayed().unwrap()] {
        assert_eq!(v.near, camera.near);
        let ray = v.screen_to_ray(pixel).unwrap().unwrap();
        assert_eq!(ray.origin_m(), point(v.near));
        assert_eq!(ray.point_at(ray.length_m()), point(v.far));
        for depth in [v.near, v.far] {
            assert_eq!(v.world_to_screen(point(depth)).unwrap(), Some(pixel));
        }
        for depth in [v.near - step, v.far + step] {
            assert_eq!(v.world_to_screen(point(depth)).unwrap(), None);
        }
    }
}

#[test]
fn lateral_extent_alone_cannot_widen_the_depth_or_edge_tolerance() {
    let ortho = View3d {
        lens: Lens3d::Orthographic {
            vertical_size: 1e16,
        },
        ..view()
    };
    let wide = View3d {
        aperture: Aperture3d {
            raster: [1_048_576, 1],
            ..aperture()
        },
        ..view()
    };
    for rotation in [IDENTITY, [0., 0., 0.6, 0.8]] {
        let mut camera = ortho;
        camera.pose.rotation_xyzw = rotation;
        for v in [camera.analytical().unwrap(), camera.displayed().unwrap()] {
            for z in [9. + 1e-9, -10. - 1e-9] {
                assert_eq!(v.world_to_screen(DVec3::new(1e15, 0., z)).unwrap(), None);
            }
        }
    }
    for v in [wide.analytical().unwrap(), wide.displayed().unwrap()] {
        let pixel = screen(1. - 1e-10, 0.5);
        let ray = v.screen_to_ray(pixel).unwrap().unwrap();
        let point = v.world_to_screen(ray.origin_m()).unwrap().unwrap();
        assert!(point.abs_diff_eq(pixel, 1e-10));
    }
}

#[test]
fn a_large_rotated_offset_cannot_swallow_a_short_clip_interval() {
    let camera = View3d {
        lens: Lens3d::Orthographic {
            vertical_size: 1e12,
        },
        near: 10_000.,
        far: 10_000.001,
        ..rotated_camera(YAW)
    };
    for v in [camera.analytical().unwrap(), camera.displayed().unwrap()] {
        for depth in [v.near - 1e-5, v.far + 1e-5] {
            let point = v.rotation * DVec3::new(1e10, 0., -depth);
            assert_eq!(v.world_to_screen(point).unwrap(), None);
        }
    }
}

#[test]
fn finite_ray_must_still_have_a_distinct_endpoint() {
    let origin = DVec3::X * 1e20;
    let error = PickRay3d::new(origin, DVec3::X, 1.).unwrap_err();
    assert_eq!((error.code, error.path), ("invalid_ray_length", "length_m"));
    PickRay3d::new(origin, DVec3::Y, 1.).unwrap();
}

#[test]
fn ray_endpoint_remains_inclusive_when_subtraction_rounds_the_distance_up() {
    let ray = PickRay3d::new(DVec3::X, DVec3::X, 0.1).unwrap();
    let end = ray.origin_m() + ray.direction() * ray.length_m();
    assert!(end.x - ray.origin_m().x > ray.length_m());
    let face = |position_m| PickBox3d {
        position_m,
        local_min: DVec3::new(0., -1., -1.),
        local_max: DVec3::new(0., 1., 1.),
        ..cube(1)
    };
    assert_eq!(ray.plane_hit(end, DVec3::X).unwrap(), Some(end));
    assert_eq!(ray.axis_parameter(end, DVec3::Y).unwrap(), Some(0.));
    let hit = ray.closest(&[face(end)]).unwrap().unwrap();
    assert_eq!((hit.distance_m, hit.point_m), (ray.length_m(), end));
    let beyond = DVec3::X * end.x.next_up();
    assert_eq!(ray.plane_hit(beyond, DVec3::X).unwrap(), None);
    assert_eq!(ray.axis_parameter(beyond, DVec3::Y).unwrap(), None);
    assert_eq!(ray.closest(&[face(beyond)]).unwrap(), None);
}

#[test]
fn a_parallel_ray_grazes_a_quarter_turned_box_without_widening_a_clear_miss() {
    let a = std::f64::consts::FRAC_1_SQRT_2.next_down();
    let cube = PickBox3d {
        rotation_xyzw: [0., 0., a, a],
        ..cube(1)
    };
    let pick = |x| {
        PickRay3d::new(DVec3::new(x, 0., 2.), DVec3::NEG_Z, 4.)
            .unwrap()
            .closest(&[cube])
            .unwrap()
    };
    for sign in [1., -1.] {
        near(pick(sign).unwrap().point_m, DVec3::new(sign, 0., 1.));
        assert_eq!(pick(sign * (1. + 1e-10)), None);
    }
}

#[test]
fn displayed_aspect_uses_the_visible_destination_before_native_resolution_scaling() {
    let camera = View3d {
        aperture: Aperture3d {
            raster: [853, 479],
            ..aperture()
        },
        lens: Lens3d::Orthographic { vertical_size: 2. },
        ..view()
    };
    let point = screen(0.75, 0.5);
    let analytical = camera.screen_to_ray(point).unwrap().unwrap();
    let rounded = camera
        .displayed()
        .unwrap()
        .screen_to_ray(point)
        .unwrap()
        .unwrap();
    assert_eq!(analytical.origin_m().x, 0.5 * (853. / 479.));
    assert_eq!(rounded.origin_m().x, 0.5 * f64::from(853_f32 / 479.));
    // A half-scale target rounds to 427 × 240. Its aspect would shift the pick.
    assert_ne!(rounded.origin_m().x, 0.5 * f64::from(427_f32 / 240.));
}

#[test]
fn near_unit_camera_rotation_preserves_ray_origins_and_signed_inputs() {
    // The off-axis orthographic origin exposes an accidental scale even
    // when normalizing the final ray direction would hide it.
    for sign in [-1., 1.] {
        let pose = EditorPose3d {
            position_m: [3., -2., 5.],
            rotation_xyzw: [sign * 0.50002; 4],
        };
        let camera = View3d { pose, ..view() };
        let ortho = View3d {
            lens: Lens3d::Orthographic { vertical_size: 8. },
            ..camera
        };
        let pixel = screen(0.75, 0.25);
        for v in [ortho.analytical().unwrap(), ortho.displayed().unwrap()] {
            let ray = v.screen_to_ray(pixel).unwrap().unwrap();
            near(ray.origin_m(), DVec3::new(2., 2., 7.));
            near(ray.direction(), DVec3::NEG_X);
            let point = v.world_to_screen(DVec3::new(-7., 2., 7.)).unwrap().unwrap();
            assert!(point.abs_diff_eq(pixel, 1e-10));
        }
        for v in [camera.analytical().unwrap(), camera.displayed().unwrap()] {
            let ray = v.screen_to_ray(screen(0.5, 0.5)).unwrap().unwrap();
            near(ray.origin_m(), DVec3::new(2., -2., 5.));
        }
        assert_eq!(camera.pose, pose);
        let rounded = if sign < 0. { -0.50002_f32 } else { 0.50002_f32 };
        assert_eq!(pose.as_f32().unwrap().1, [rounded; 4]);
    }
}

#[test]
fn both_lenses_pick_in_world_space_after_the_camera_turns() {
    let pixel = screen(0.75, 0.25);
    for sign in [1., -1.] {
        // A third-turn about (1, 1, 1) maps local (x, y, z) to world (z, x, y).
        let pose = EditorPose3d {
            position_m: [3., -2., 5.],
            rotation_xyzw: [sign * 0.5; 4],
        };
        for (lens, point, distance) in [
            (view().lens, DVec3::new(-7., 8., 10.), 13.5),
            (
                Lens3d::Orthographic { vertical_size: 8. },
                DVec3::new(-7., 2., 7.),
                9.,
            ),
        ] {
            let camera = View3d {
                pose,
                lens,
                ..view()
            };
            let projected = camera.world_to_screen(point).unwrap().unwrap();
            assert!(projected.abs_diff_eq(pixel, 1e-10));
            let ray = camera.screen_to_ray(pixel).unwrap().unwrap();
            let face = PickBox3d {
                position_m: point,
                local_min: DVec3::new(0., -1., -1.),
                local_max: DVec3::new(0., 1., 1.),
                ..cube(4)
            };
            let hit = ray.closest(&[face]).unwrap().unwrap();
            assert!((hit.distance_m - distance).abs() < 1e-10);
            near(hit.point_m, point);
            let beyond = PickBox3d {
                position_m: ray.origin_m() + ray.direction() * (ray.length_m() + 0.5),
                ..face
            };
            assert_eq!(ray.closest(&[beyond]).unwrap(), None);
        }
    }
}
