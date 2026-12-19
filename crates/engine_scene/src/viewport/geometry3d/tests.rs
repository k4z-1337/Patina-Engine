use super::*;
use std::f64::consts::{FRAC_PI_2, PI};

const IDENTITY: [f64; 4] = [0., 0., 0., 1.];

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
fn camera_pose_requires_a_strict_checked_object_and_preserves_the_signed_quaternion() {
    let wire = r#"{"position_m":[-10000.0,0.0,10000.0],"rotation_xyzw":[0.5,0.5,-0.5,-0.5]}"#;
    let pose: EditorPose3d = serde_json::from_str(wire).unwrap();
    assert_eq!(serde_json::to_string(&pose).unwrap(), wire);
    assert_eq!(
        pose.as_f32().unwrap(),
        ([-10_000., 0., 10_000.], [0.5, 0.5, -0.5, -0.5])
    );
    for bad in [
        r#"[[0,0,0],[0,0,0,1]]"#,
        r#"{"position_m":[0,0,0]}"#,
        r#"{"position_m":[0,0,0],"rotation_xyzw":[0,0,0,1],"unknown":0}"#,
        r#"{"position_m":[0,0,0],"position_m":[0,0,0],"rotation_xyzw":[0,0,0,1]}"#,
        r#"{"position_m":[10000.0000001,0,0],"rotation_xyzw":[0,0,0,1]}"#,
        r#"{"position_m":[0,0,0],"rotation_xyzw":[0,0,0,0]}"#,
    ] {
        assert!(serde_json::from_str::<EditorPose3d>(bad).is_err(), "{bad}");
    }

    for (w, stage) in [(1.00006, "input"), (0.99995, "f32")] {
        let bad = EditorPose3d {
            rotation_xyzw: [0., 0., 0., w],
            ..pose
        };
        let err = bad.validate().unwrap_err();
        assert_eq!(err.code, "quat_not_unit");
        assert!(err.got.contains(stage));
        assert!(serde_json::to_string(&bad).is_err());
    }
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad = pose;
        bad.position_m[2] = v;
        assert_eq!(bad.validate().unwrap_err().path, "position_m[2]");
        assert!(serde_json::to_value(bad).is_err());
        bad.position_m = pose.position_m;
        bad.rotation_xyzw[1] = v;
        assert_eq!(bad.validate().unwrap_err().path, "rotation_xyzw[1]");
    }
    let valid = EditorPose3d {
        rotation_xyzw: [0., 0., 0., -1.00001],
        ..pose
    };
    assert_eq!(valid.as_f32().unwrap().1[3], -1.00001);
    assert_eq!(valid.orbit(DVec3::ZERO, 0., 0.).unwrap(), valid);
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
fn displayed_orthographic_view_uses_the_renderer_eye_without_rewriting_the_command() {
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
fn frozen_navigation_preserves_pivot_through_poles_and_pixel_drag_in_both_lenses() {
    let start = view().pose;
    let pivot = DVec3::new(0., 0., 2.);
    let right = start.orbit(pivot, FRAC_PI_2, 0.).unwrap();
    near(DVec3::from_array(right.position_m), DVec3::new(8., 0., 2.));
    near(
        DVec3::from_array(right.dolly(2.).unwrap().position_m),
        DVec3::new(6., 0., 2.),
    );
    near(
        DVec3::from_array(right.pan(DVec2::new(1., 2.)).unwrap().position_m),
        DVec3::new(8., 2., 1.),
    );
    for pitch in [FRAC_PI_2 - 0.01, FRAC_PI_2, FRAC_PI_2 + 0.01, -FRAC_PI_2] {
        let pose = start.orbit(pivot, 0.7, pitch).unwrap();
        assert!((DVec3::from_array(pose.position_m).distance(pivot) - 8.).abs() < 1e-10);
        let screen_pivot = View3d::new(pose, aperture())
            .world_to_screen(pivot)
            .unwrap()
            .unwrap();
        assert!(screen_pivot.abs_diff_eq(screen(0.5, 0.5), 1e-10));
    }
    for lens in [view().lens, Lens3d::Orthographic { vertical_size: 16. }] {
        let frozen = View3d {
            lens,
            ..View3d::new(EditorPose3d::default(), aperture())
        };
        let drag = DVec2::new(-38.25, 27.5);
        let anchor = DVec3::new(2., 1., 0.);
        let before = frozen.world_to_screen(anchor).unwrap().unwrap();
        let next = View3d {
            pose: frozen.pan_pixels(drag, anchor).unwrap(),
            ..frozen
        };
        let after = next.world_to_screen(anchor).unwrap().unwrap();
        assert!((after - before).abs_diff_eq(drag, 1e-10));
    }
}

#[test]
fn framing_fits_all_oriented_corners_in_a_portrait_aperture_and_refuses_impossible_depth() {
    let objects = [
        PickBox3d {
            position_m: DVec3::new(-3., -2., 5.),
            scale: DVec3::new(1., 3., 0.25),
            local_min: DVec3::new(1., 2., 3.),
            local_max: DVec3::new(2., 4., 5.),
            rotation_xyzw: [0.5; 4],
            ..cube(2)
        },
        PickBox3d {
            position_m: DVec3::new(6., 4., -1.),
            ..cube(1)
        },
    ];
    for lens in [view().lens, Lens3d::Orthographic { vertical_size: 0.1 }] {
        let source = View3d {
            lens,
            aperture: Aperture3d {
                raster: [300, 600],
                ..aperture()
            },
            ..View3d::new(EditorPose3d::default(), aperture())
        };
        let framed = source.frame_selection(&objects).unwrap();
        assert_eq!(framed.pose.rotation_xyzw, source.pose.rotation_xyzw);
        assert_eq!(
            source.frame_selection(&[objects[1], objects[0]]).unwrap(),
            framed
        );
        for item in objects {
            let basis = DQuat::from_array(item.rotation_xyzw);
            for local in item.corners() {
                let corner = item.position_m + basis * (item.scale * local);
                assert!(
                    framed.world_to_screen(corner).unwrap().is_some(),
                    "{corner}"
                );
            }
        }
        let point = PickBox3d {
            local_min: DVec3::ZERO,
            local_max: DVec3::ZERO,
            ..cube(7)
        };
        let at_point = source.frame_selection(&[point]).unwrap();
        assert!(at_point.world_to_screen(DVec3::ZERO).unwrap().is_some());
    }
    assert_eq!(
        view().frame_selection(&[]).unwrap_err().code,
        "empty_selection"
    );
    let deep = PickBox3d {
        scale: DVec3::new(1., 1., 11.),
        ..cube(1)
    };
    assert_eq!(
        view().frame_selection(&[deep]).unwrap_err().code,
        "selection_clipped"
    );
}

#[test]
fn oriented_slab_uses_local_extents_and_includes_parallel_faces_inside_and_flat_hits() {
    let rotated = PickBox3d {
        // Local (x,y,z) axes cycle to (z,x,y) after scaling.
        rotation_xyzw: [0.5; 4],
        scale: DVec3::new(3., 0.25, 2.),
        local_min: DVec3::new(1., -1., -0.5),
        local_max: DVec3::new(2., 1., 0.5),
        ..cube(7)
    };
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
fn distances_use_world_metres_and_numeric_id_ties_survive_reordered_input() {
    let near = PickBox3d {
        position_m: DVec3::new(0., 0., 5.),
        scale: DVec3::new(1., 1., 0.25),
        ..cube(10)
    };
    let far = PickBox3d {
        scale: DVec3::new(1., 1., 4.),
        ..cube(1)
    };
    let tie = PickBox3d {
        entity: SceneEntityId(u64::MAX),
        ..near
    };
    let ray = view().screen_to_ray(screen(0.5, 0.5)).unwrap().unwrap();
    for order in [[near, tie, far], [far, tie, near]] {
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
fn handle_coordinates_derive_from_a_frozen_line_and_plane_without_parallel_jumps() {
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
fn invalid_lenses_coordinates_and_movements_are_refused_instead_of_clamped() {
    let camera = view();
    for lens in [
        Lens3d::Perspective {
            fov_y_radians: 0.009,
        },
        Lens3d::Perspective { fov_y_radians: PI },
        Lens3d::Orthographic { vertical_size: -1. },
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
            origin: DVec2::splat(f64::INFINITY),
            ..aperture()
        },
    ] {
        assert!(View3d { aperture, ..camera }.validate().is_err());
    }
    assert!(camera.world_to_screen(DVec3::NAN).is_err());
    assert!(camera.screen_to_ray(DVec2::NAN).is_err());
    assert!(camera.pose.dolly(-10_000.).is_err());
    assert!(camera.pose.pan(DVec2::new(10_001., 0.)).is_err());
    assert!(camera.pose.orbit(DVec3::ZERO, f64::NAN, 0.).is_err());
    assert!(camera.pan_pixels(DVec2::ONE, DVec3::Z * 12.).is_err());
    assert!(PickRay3d::new(DVec3::ZERO, DVec3::ZERO, 1.).is_err());
    assert!(PickRay3d::new(DVec3::ZERO, DVec3::X, 0.).is_err());
    assert!(PickRay3d::new(DVec3::ZERO, DVec3::X, f64::INFINITY).is_err());
}
