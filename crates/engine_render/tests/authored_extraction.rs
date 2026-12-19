//! CPU-only checks of the public extract boundary. Reuse the render world
//! between frames so stale camera choices and diagnostics are observable.
#![cfg(feature = "mesh3d")]

use engine_assets::AssetServer;
use engine_core::{
    Color, InheritedVisibility, RenderOrderContract3d, RenderOrderError3d, RenderOrderKey3d as Key,
    Resources, Transform, Visibility, World, world_space::PixelsPerMeter,
};
use engine_mesh::{
    AuthoredLight3d, Camera3d, Light3d, LightKind3d, Mesh3d, RenderResolution3d,
    StandardMaterial3d, box_mesh, srgb_channel_to_linear,
};
use engine_render::{
    DirectionalLight, LightHeight, PointLight2d, SpotLight,
    mesh3d::{
        Camera3dOverride, CameraRef3d, ExtractedLocalLightKind3d, ExtractedScene3d,
        ExtractionReport3d, extract_mesh3d,
    },
};
use glam::{Quat, Vec3};

fn authored() -> Resources {
    let mut resources = Resources::new();
    resources.insert(RenderOrderContract3d);
    resources
}

fn mesh(assets: &mut AssetServer) -> Mesh3d {
    Mesh3d::single(
        assets.insert(box_mesh(Vec3::ONE)),
        assets.insert(StandardMaterial3d::default()),
    )
}

fn light(kind: LightKind3d) -> Light3d {
    Light3d::from_authored(AuthoredLight3d {
        kind,
        ..Default::default()
    })
    .unwrap()
}

fn extract<'a>(
    world: &World,
    resources: &Resources,
    out: &'a mut Resources,
) -> &'a ExtractedScene3d {
    extract_mesh3d(world, resources, out);
    let scene = out.get::<ExtractedScene3d>().unwrap();
    assert!(scene.report.authored);
    assert_eq!(out.get::<ExtractionReport3d>(), Some(&scene.report));
    assert_eq!(scene.report.camera.as_ref(), Some(&scene.camera.camera_ref));
    scene
}

#[test]
fn camera_ties_and_draw_and_light_order_ignore_spawn_order() {
    let mut assets = AssetServer::default();
    let cube = mesh(&mut assets);
    let mesh_keys = [
        Key::root(7),
        Key::glb(7, 0, 0),
        Key::glb(7, 0, u32::MAX),
        Key::glb(7, u32::MAX, 0),
        Key::root(u64::MAX),
    ];
    // Competing IDs differ by one bit beyond f64's integer precision.
    let winner = 1_u64 << 63;
    let mut out = Resources::new();
    for reversed in [false, true] {
        let mut world = World::new();
        let mut keys = mesh_keys;
        let mut roles = [
            (winner, 6., 33, 53, LightKind3d::Point),
            (winner + 1, 7., 34, 54, LightKind3d::Spot),
        ];
        if reversed {
            keys.reverse();
            roles.reverse();
        }
        // The lowest scene ID loses on camera priority.
        world.spawn((Key::root(1), Transform::IDENTITY, Camera3d::default()));
        for (camera, x, sun, lamp, kind) in roles {
            world.spawn((
                Key::root(camera),
                Transform::from_xyz(x, 0., 0.),
                Camera3d {
                    order: -1,
                    ..Default::default()
                },
            ));
            world.spawn((
                Key::root(sun),
                Transform::IDENTITY,
                light(LightKind3d::Directional),
            ));
            world.spawn((Key::root(lamp), Transform::IDENTITY, light(kind)));
        }
        for key in keys {
            world.spawn((key, Transform::IDENTITY, cube.clone()));
        }

        let scene = extract(&world, &authored(), &mut out);
        assert_eq!(
            scene.camera.camera_ref,
            CameraRef3d::Authored(Key::root(winner))
        );
        assert_eq!(
            scene.camera.camera_ref.camera_id().as_deref(),
            Some("9223372036854775808")
        );
        assert_eq!(scene.camera.transform.position.x, 6.);
        assert!(scene.meshes.iter().map(|m| m.order_key).eq(mesh_keys));
        assert!(
            scene
                .lights
                .directionals
                .iter()
                .map(|d| d.order_key)
                .eq([Key::root(33), Key::root(34)])
        );
        assert!(
            scene
                .lights
                .locals
                .iter()
                .map(|l| l.order_key)
                .eq([Key::root(53), Key::root(54)])
        );
        let report = &scene.report;
        assert_eq!((report.cameras, report.eligible_cameras), (3, 3));
        assert_eq!((report.meshes, report.eligible_meshes), (5, 5));
        assert_eq!((report.directionals, report.eligible_directionals), (2, 2));
        assert_eq!((report.locals, report.eligible_locals), (2, 2));
        assert_eq!(report.render_order_rejected, 0);
        assert_eq!(report.first_error, None);
    }
}

#[test]
fn hidden_or_inactive_candidates_cannot_win_and_no_winner_clears_the_scene() {
    let mut world = World::new();
    let res = authored();
    let mut out = Resources::new();
    let mut assets = AssetServer::default();
    let winner = world.spawn((Key::root(4), Transform::IDENTITY, Camera3d::default()));
    world.spawn((
        Key::root(1),
        Transform::IDENTITY,
        Camera3d::default(),
        Visibility::HIDDEN,
        mesh(&mut assets),
        light(LightKind3d::Point),
    ));
    world.spawn((
        Key::root(2),
        Transform::IDENTITY,
        Camera3d::default(),
        InheritedVisibility(false),
        light(LightKind3d::Directional),
    ));
    world.spawn((
        Key::root(3),
        Transform::IDENTITY,
        Camera3d {
            active: false,
            ..Default::default()
        },
    ));
    let scene = extract(&world, &res, &mut out);
    assert_eq!(scene.camera.camera_ref, CameraRef3d::Authored(Key::root(4)));
    let r = &scene.report;
    assert_eq!((r.cameras, r.eligible_cameras), (4, 1));
    assert_eq!((r.meshes, r.eligible_meshes), (1, 0));
    assert_eq!((r.directionals, r.eligible_directionals), (1, 0));
    assert_eq!((r.locals, r.eligible_locals), (1, 0));
    assert!(
        scene.lights.locals.is_empty()
            && scene.lights.directionals.is_empty()
            && scene.meshes.is_empty()
    );

    world.get::<&mut Camera3d>(winner).unwrap().active = false;
    let missing = world.spawn((Transform::IDENTITY, light(LightKind3d::Spot)));
    extract_mesh3d(&world, &res, &mut out);
    assert!(!out.contains::<ExtractedScene3d>());
    let r = out.get::<ExtractionReport3d>().unwrap();
    assert!(r.authored);
    assert_eq!(r.camera, None);
    assert_eq!((r.cameras, r.eligible_cameras), (4, 0));
    assert_eq!(r.render_order_rejected, 1);
    assert_eq!(
        r.first_error,
        Some(RenderOrderError3d::Missing { entity: missing })
    );
}

#[test]
fn duplicate_and_missing_keys_exclude_all_roles_once_per_offender() {
    let mut world = World::new();
    let res = authored();
    let mut out = Resources::new();
    let mut assets = AssetServer::default();
    let cube = mesh(&mut assets);
    let key = Key::root(2);
    let duplicate = world.spawn((key, Transform::IDENTITY, Camera3d::default(), cube.clone()));
    world.spawn((key, Transform::IDENTITY, light(LightKind3d::Point)));
    let missing = world.spawn((
        Transform::IDENTITY,
        light(LightKind3d::Directional),
        cube.clone(),
    ));
    // Three roles on one valid entity are not three owners of the key.
    let kept = Key::root(8);
    world.spawn((
        kept,
        Transform::IDENTITY,
        Camera3d::default(),
        cube,
        light(LightKind3d::Spot),
    ));

    let scene = extract(&world, &res, &mut out);
    assert_eq!(scene.report.render_order_rejected, 3);
    assert_eq!(
        scene.report.first_error,
        Some(RenderOrderError3d::Missing { entity: missing })
    );
    assert_eq!(scene.camera.camera_ref, CameraRef3d::Authored(kept));
    assert!(scene.meshes.iter().map(|m| m.order_key).eq([kept]));
    assert!(scene.lights.locals.iter().map(|l| l.order_key).eq([kept]));
    assert!(scene.lights.directionals.is_empty());

    world.despawn(missing).unwrap();
    let scene = extract(&world, &res, &mut out);
    assert_eq!(scene.report.render_order_rejected, 2);
    assert_eq!(
        scene.report.first_error,
        Some(RenderOrderError3d::Duplicate { key })
    );
    assert_eq!(scene.camera.camera_ref, CameraRef3d::Authored(kept));

    world.despawn(duplicate).unwrap();
    let scene = extract(&world, &res, &mut out);
    assert_eq!(scene.report.render_order_rejected, 0);
    assert_eq!(scene.report.first_error, None);
    assert!(
        scene
            .lights
            .locals
            .iter()
            .map(|l| l.order_key)
            .eq([key, kept])
    );
}

#[test]
fn editor_override_works_without_a_camera_and_releases_to_the_game_view() {
    let mut world = World::new();
    let mut res = authored();
    let mut out = Resources::new();
    res.insert(Camera3dOverride::default());
    let scene = extract(&world, &res, &mut out);
    let eye = Vec3::new(0., 5., 10.);
    let pose = scene.camera.transform;
    assert_eq!(pose.position, eye);
    assert!((pose.rotation * Vec3::NEG_Z).abs_diff_eq(-eye.normalize(), 1e-6));
    assert_eq!(scene.camera.camera_ref, CameraRef3d::Editor);
    assert_eq!(
        scene.camera.camera_ref.camera_id().as_deref(),
        Some("editor")
    );
    assert_eq!(
        scene.camera.camera.resolution,
        RenderResolution3d::Native {
            scale_factor: 1.,
            msaa_samples: 1
        }
    );

    let game = Transform::from_xyz(4., 0., 6.);
    let entity = world.spawn((Key::root(20), game, Camera3d::default()));
    let moved = Transform::from_xyz(-2., 5., 10.);
    res.insert(Camera3dOverride::editor(moved));
    let scene = extract(&world, &res, &mut out);
    assert_eq!(scene.camera.camera_ref, CameraRef3d::Editor);
    assert_eq!(scene.camera.transform, moved);
    assert_eq!(*world.get::<&Transform>(entity).unwrap(), game);

    res.remove::<Camera3dOverride>();
    let scene = extract(&world, &res, &mut out);
    assert_eq!(
        scene.camera.camera_ref,
        CameraRef3d::Authored(Key::root(20))
    );
    assert_eq!(scene.camera.transform, game);
}

#[test]
fn scaled_parent_moves_cameras_and_lights_without_skewing_their_directions() {
    use engine_ecs::Parent;
    let mut world = World::new();
    let res = authored();
    let mut out = Resources::new();
    let root = world.spawn((Transform::IDENTITY,));
    let q = Quat::from_rotation_z(std::f32::consts::FRAC_PI_4);
    let child = Transform {
        rotation: q,
        position: Vec3::X,
        ..Transform::IDENTITY
    };
    world.spawn((Key::root(1), Parent(root), child, Camera3d::default()));
    world.spawn((
        Key::root(2),
        Parent(root),
        child,
        light(LightKind3d::Directional),
    ));
    world.spawn((Key::root(3), Parent(root), child, light(LightKind3d::Point)));
    for sx in [1., 4.] {
        world.get::<&mut Transform>(root).unwrap().scale.x = sx;
        let scene = extract(&world, &res, &mut out);
        assert_eq!(scene.report.invalid_transforms, 0);
        let position = Vec3::X * sx;
        assert_eq!(scene.camera.transform.position, position);
        assert_eq!(scene.lights.locals[0].position_yup, position);
        assert!((scene.camera.transform.rotation * Vec3::Y).abs_diff_eq(q * Vec3::Y, 1e-6));
        assert!(
            scene.lights.directionals[0]
                .direction_yup
                .abs_diff_eq(q * Vec3::Y, 1e-6)
        );
    }
}

#[test]
fn missing_ancestor_excludes_all_affected_draws_and_lights() {
    use engine_ecs::Parent;
    let mut world = World::new();
    let mut out = Resources::new();
    let mut assets = AssetServer::default();
    world.spawn((Key::root(1), Transform::IDENTITY, Camera3d::default()));
    let root = world.spawn((Transform::IDENTITY,));
    let mid = world.spawn((Parent(root), Transform::IDENTITY));
    world.spawn((
        Key::root(2),
        Parent(mid),
        Transform::IDENTITY,
        light(LightKind3d::Point),
    ));
    world.spawn((
        Key::root(3),
        Parent(mid),
        Transform::IDENTITY,
        mesh(&mut assets),
    ));
    world.despawn(root).unwrap();
    let scene = extract(&world, &authored(), &mut out);
    assert_eq!(scene.report.invalid_transforms, 2);
    assert!(scene.meshes.is_empty());
    assert!(scene.lights.locals.is_empty());
}

#[test]
fn authored_camera_rejects_broken_parent_chains_even_with_a_cached_global() {
    use engine_core::GlobalTransform;
    use engine_ecs::Parent;

    let mut world = World::new();
    let res = authored();
    let mut out = Resources::new();
    let root = world.spawn((Transform::from_xyz(3., 4., 5.),));
    let key = Key::root(1);
    let entity = world.spawn((
        key,
        Parent(root),
        Transform::IDENTITY,
        GlobalTransform(Transform::from_xyz(1., 2., 3.).compute_matrix()),
        Camera3d::default(),
    ));
    world.spawn((Key::root(2), Transform::IDENTITY, Camera3d::default()));
    let clean = extract(&world, &res, &mut out).report;
    assert_eq!(clean.invalid_transforms, 0);
    let gone = world.spawn(());
    world.despawn(gone).unwrap();
    for bad in [entity, gone] {
        world.insert_one(root, Parent(bad)).unwrap();
        extract_mesh3d(&world, &res, &mut out);
        assert!(!out.contains::<ExtractedScene3d>(), "{bad:?}");
        let report = out.get::<ExtractionReport3d>().unwrap();
        assert_eq!(report.camera, Some(CameraRef3d::Authored(key)));
        assert_eq!(report.invalid_transforms, 1);

        world.remove_one::<Parent>(root).unwrap();
        let recovered = extract(&world, &res, &mut out);
        assert_eq!(recovered.report, clean);
        assert_eq!(recovered.camera.transform.position, Vec3::new(3., 4., 5.));
    }
}

#[test]
fn invalid_selected_camera_or_editor_pose_clears_the_scene_until_recovery() {
    let mut world = World::new();
    let mut res = authored();
    let mut out = Resources::new();
    let key = Key::root(7);
    let valid = Transform::from_xyz(1., 2., 3.);
    let entity = world.spawn((key, valid, Camera3d::default()));
    // A second eligible camera must not silently replace the selected one.
    world.spawn((Key::root(8), Transform::IDENTITY, Camera3d::default()));
    let clean = extract(&world, &res, &mut out).report;
    assert_eq!(clean.camera, Some(CameraRef3d::Authored(key)));
    assert_eq!(clean.invalid_transforms, 0);

    for invalid in [
        Transform {
            rotation: Quat::from_xyzw(0., 0., 0., 0.),
            ..valid
        },
        Transform::from_xyz(f32::NAN, 0., 1.),
    ] {
        for editor in [false, true] {
            let chosen = if editor {
                res.insert(Camera3dOverride::editor(invalid));
                CameraRef3d::Editor
            } else {
                *world.get::<&mut Transform>(entity).unwrap() = invalid;
                CameraRef3d::Authored(key)
            };
            extract_mesh3d(&world, &res, &mut out);
            assert!(
                !out.contains::<ExtractedScene3d>(),
                "{chosen:?} {invalid:?}"
            );
            let report = out.get::<ExtractionReport3d>().unwrap();
            assert_eq!(report.camera, Some(chosen));
            assert_eq!(report.invalid_transforms, 1);

            res.remove::<Camera3dOverride>();
            *world.get::<&mut Transform>(entity).unwrap() = valid;
            let recovered = extract(&world, &res, &mut out);
            assert_eq!(recovered.report, clean);
            assert_eq!(recovered.camera.transform, valid);
        }
    }
}

#[test]
fn authored_lights_rotate_local_directions_and_keep_y_up_metres_and_linear_intensity() {
    let mut world = World::new();
    let mut res = authored();
    res.insert(PixelsPerMeter::new(16).unwrap());
    let mut out = Resources::new();
    world.spawn((Key::root(1), Transform::IDENTITY, Camera3d::default()));
    // Rotation sends +Y toward +Z, -Z toward +Y. Neither scale nor the
    // shared 2D pixel density should change an authored radius or direction.
    let pose = Transform {
        position: Vec3::new(1., 2., -3.),
        rotation: Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
        scale: Vec3::new(2., 3., 4.),
    };
    let source = AuthoredLight3d {
        color: [0.5, 0., 1., 1.],
        intensity: 2.,
        shadows: false,
        ..Default::default()
    };
    let sun = Light3d::from_authored(source).unwrap();
    let spot = Light3d::from_authored(AuthoredLight3d {
        kind: LightKind3d::Spot,
        direction: [0., 0., -1.],
        inner_deg: 30.,
        outer_deg: 60.,
        ..source
    })
    .unwrap();
    world.spawn((Key::root(2), pose, sun));
    world.spawn((Key::root(3), pose, spot));
    world.spawn((Key::root(4), pose, light(LightKind3d::Point)));

    let scene = extract(&world, &res, &mut out);
    let [sun] = scene.lights.directionals.as_slice() else {
        panic!("expected one sun")
    };
    let rgb = Vec3::new(srgb_channel_to_linear(0.5) * 2., 0., 2.);
    assert_eq!(sun.color_times_intensity, rgb);
    assert_eq!(sun.intensity, 2.);
    assert!(sun.direction_yup.abs_diff_eq(Vec3::Z, 1e-6));
    assert!(!sun.shadows);
    let [cone, point] = scene.lights.locals.as_slice() else {
        panic!("expected a spot and a point")
    };
    for lamp in [cone, point] {
        assert_eq!(lamp.position_yup, pose.position);
        assert_eq!(lamp.radius_m, 4.);
        assert_eq!(lamp.bands, 0);
    }
    assert_eq!(point.kind, ExtractedLocalLightKind3d::Point);
    assert_eq!(cone.color_times_intensity, rgb);
    let ExtractedLocalLightKind3d::Spot {
        direction_yup,
        cos_inner,
        cos_outer,
    } = cone.kind
    else {
        panic!("lost spot cone")
    };
    assert!(direction_yup.abs_diff_eq(Vec3::Y, 1e-6));
    assert_eq!((cos_inner, cos_outer), spot.cone_cosines());
    assert_eq!(
        (scene.report.invalid_lights, scene.report.invalid_transforms),
        (0, 0)
    );
}

#[test]
fn invalid_geometry_and_malformed_cones_are_counted_but_an_unlit_lamp_is_valid() {
    let mut world = World::new();
    let mut assets = AssetServer::default();
    let mut out = Resources::new();
    let res = authored();
    world.spawn((Key::root(1), Transform::IDENTITY, Camera3d::default()));
    world.spawn((
        Key::root(2),
        Transform::from_xyz(f32::NAN, 0., 0.),
        mesh(&mut assets),
    ));
    let mut malformed = SpotLight::new(Color::WHITE, 32., Vec3::NEG_Z);
    malformed.outer_deg = 0.;
    world.spawn((Key::root(3), Transform::IDENTITY, malformed));
    let off = Light3d::from_authored(AuthoredLight3d {
        kind: LightKind3d::Point,
        intensity: 0.,
        ..Default::default()
    })
    .unwrap();
    world.spawn((Key::root(4), Transform::IDENTITY, off));
    let scene = extract(&world, &res, &mut out);
    assert!(scene.meshes.is_empty() && scene.lights.locals.is_empty());
    let r = &scene.report;
    assert_eq!((r.invalid_transforms, r.invalid_lights), (1, 1));
    assert_eq!((r.meshes, r.eligible_meshes), (1, 0));
    assert_eq!((r.locals, r.eligible_locals), (2, 0));
    assert_eq!(r.render_order_rejected, 0);
}

#[test]
fn unmarked_world_uses_ecs_ties_and_legacy_xyh_light_units_and_bands() {
    let mut world = World::new();
    let mut res = Resources::new();
    let mut out = Resources::new();
    res.insert(PixelsPerMeter::new(16).unwrap());
    let first = world.spawn((Camera3d::default(), Transform::IDENTITY, Key::root(99)));
    let second = world.spawn((Camera3d::default(), Transform::IDENTITY, Key::root(1)));
    let winning_bits = first.to_bits().get().min(second.to_bits().get());
    world.spawn((DirectionalLight::new(Vec3::Z),));
    let mut point = PointLight2d::new(Color::WHITE, 64.);
    let mut spot = SpotLight::new(Color::WHITE, 64., Vec3::NEG_Z);
    // Set the raw fields. with_bands would perform its own minimum check.
    point.bands = 0;
    spot.bands = 0;
    let pose = Transform::from_xyz(16., 32., 0.);
    let height = LightHeight::ground(48.);
    world.spawn((pose, height, point));
    world.spawn((pose, height, spot));
    world.spawn((
        pose,
        height,
        PointLight2d::new(Color::WHITE, 64.).with_bands(7),
    ));
    extract_mesh3d(&world, &res, &mut out);
    let scene = out.get::<ExtractedScene3d>().unwrap();
    assert!(!scene.report.authored);
    assert_eq!(scene.report.render_order_rejected, 0);
    assert_eq!(scene.camera.camera_ref, CameraRef3d::Unkeyed(winning_bits));
    assert_eq!(scene.camera.camera_ref.camera_id(), None);
    let [sun] = scene.lights.directionals.as_slice() else {
        panic!("expected one legacy sun")
    };
    assert_eq!(sun.direction_yup, Vec3::Y);
    assert_eq!(scene.lights.locals.len(), 3);
    for lamp in &scene.lights.locals {
        assert_eq!(lamp.position_yup, Vec3::new(1., 3., 2.));
        assert_eq!(lamp.radius_m, 4.);
    }
    let mut bands: Vec<_> = scene.lights.locals.iter().map(|l| l.bands).collect();
    bands.sort_unstable();
    assert_eq!(bands, [1, 1, 7]);

    world.despawn(first).unwrap();
    world.despawn(second).unwrap();
    extract_mesh3d(&world, &res, &mut out);
    assert!(!out.contains::<ExtractedScene3d>());
}
