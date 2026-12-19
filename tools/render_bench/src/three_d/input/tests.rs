use super::*;
use engine_mesh::{BoundingSphere3d, Camera3d, Frustum3d, IndexBuffer3d, Projection3d};

#[test]
fn workload_sizes_and_ordinary_draw_ranges() {
    for (name, size, meshes, items, lights, triangles) in [
        ("flat", [320, 180], 11, 22, 0, 3114),
        ("lit", [320, 180], 11, 22, 4, 3114),
        ("motion", [320, 180], 11, 22, 0, 3114),
        ("fog", [320, 180], 10, 21, 5, 3112),
        ("clear", [320, 180], 10, 21, 5, 3112),
        ("grid", [1280, 720], 2, 1025, 0, 12290),
        ("objects64", [1280, 720], 1, 64, 0, 768),
        ("objects65", [1280, 720], 1, 65, 0, 780),
        ("lights48", [240, 160], 1, 1, 48, 2),
    ] {
        let f = build(name, 0).unwrap();
        assert_eq!([f.width, f.height], size, "{name}");
        assert_eq!(f.meshes.len(), meshes, "{name}");
        assert_eq!(f.items.len(), items, "{name}");
        assert_eq!(f.lights.len(), lights, "{name}");
        assert_eq!(f.triangles, triangles, "{name}");
        for (id, item) in (1_u32..).zip(&f.items) {
            assert_eq!(item.id, id);
        }
        for mesh in f.meshes {
            assert!(mesh.vertices.iter().all(|v| v.color0 == [1.0; 4]));
            let [sub] = mesh.submeshes.as_slice() else {
                panic!("{name} requires one submesh per mesh")
            };
            assert_eq!(
                (sub.first_index, sub.base_vertex, sub.material_slot),
                (0, 0, 0)
            );
            assert_eq!(
                usize::try_from(sub.index_count).unwrap(),
                mesh.indices.len()
            );
        }
    }
    assert!(build("unknown", 0).is_err());
}

#[test]
fn opaque_controls_keep_the_original_courtyard_and_mirrored_winding() {
    let fog = build("fog", 0).unwrap();
    let clear = build("clear", 0).unwrap();
    assert_eq!(fog.items, clear.items);
    assert_eq!(fog.lights, clear.lights);
    assert_eq!(fog.normal_map, clear.normal_map);
    assert_eq!(fog.normal_map.len(), 32 * 32 * 4);
    assert_eq!(fog.items.iter().filter(|m| m.cast_shadow).count(), 10);
    assert_eq!(fog.items[4].opacity, 0.42);
    assert_eq!(fog.items[12].scale, [-1.0, 1.0, 1.0]);
    assert!(fog.lights[4].spot);
    assert_ne!(fog.digest, clear.digest);
    for name in ["flat", "lit"] {
        let f = build(name, 0).unwrap();
        assert!(f.normal_map.is_empty());
        assert_eq!(f.lights, &fog.lights[..f.lights.len()]);
        for (control, original) in f.items.iter().zip(&fog.items) {
            assert_eq!(control.mesh, original.mesh);
            assert_eq!(control.translation, original.translation);
            assert_eq!(control.rotation, original.rotation);
            assert_eq!(control.scale, original.scale);
            assert_eq!(control.color, original.color);
            assert_eq!(control.unlit, name == "flat");
            assert_eq!(
                (control.opacity, control.metallic, control.roughness),
                (1.0, 0.0, 0.5)
            );
            assert_eq!(control.emissive, [0.0; 3]);
            assert!(!control.cast_shadow);
        }
    }
}

#[test]
fn courtyard_depth_landmarks_and_fin_orientation() {
    let f = build("flat", 0).unwrap();
    let projection = Projection3d::Perspective {
        fov_y_radians: f.fov_y,
        near: f.near,
        far: f.far,
    }
    .matrix(16.0 / 9.0);
    assert!(projection.project_point3(Vec3::NEG_Z * f.near).z.abs() < 1e-6);
    assert!((projection.project_point3(Vec3::NEG_Z * f.far).z - 1.0).abs() < 1e-6);
    let vp = projection * Camera3d::view_matrix(&f.camera_transform());
    // Project the orb centres in top-left pixel coordinates before rasterization.
    for (index, x) in [(6, 94.7), (10, 225.3)] {
        let p = vp.project_point3(Vec3::from_array(f.items[index].translation));
        assert!((160.0 * (1.0 + p.x) - x).abs() < 0.2);
        assert!((90.0 * (1.0 - p.y) - 120.0).abs() < 0.2);
        assert!((0.0..1.0).contains(&p.z));
    }
    for (index, mirrored) in [(8, false), (12, true)] {
        let fin = f.items[index];
        let model = glam::Mat4::from_scale_rotation_translation(
            Vec3::from_array(fin.scale),
            Quat::from_array(fin.rotation),
            Vec3::from_array(fin.translation),
        );
        assert_eq!(engine_mesh::is_mirrored_winding(model), mirrored);
    }
}

#[test]
fn full_grid_is_visible_and_capacity_does_not_truncate_the_extra_box() {
    let grid = build("grid", 0).unwrap();
    // Canonical input bytes before upload, independent of GPU output and ABI layout.
    assert_eq!(
        grid.digest,
        "51369bd1690fcf9cfa2ebea22520209c17dd31825fc0d8356b939bcc38f02e26"
    );
    let limit = build("objects64", 0).unwrap();
    let over = build("objects65", 0).unwrap();
    assert_eq!(limit.items, &grid.items[..64]);
    assert_eq!(limit.items, &over.items[..64]);
    assert_eq!(over.items[64].translation, [0.0; 3]);
    assert_eq!(over.items[64].color, [1.0, 0.0, 0.0]);
    assert_eq!(grid.ortho_height, Some(9.0));
    for (n, item) in (0_u16..1024).zip(&grid.items) {
        let [x, y, z] = item.translation;
        assert_eq!(item.mesh, 0);
        assert_eq!(item.color, [0.25, 0.5, 0.75]);
        assert_eq!(x, (f32::from(n % 32) - 15.5) * 0.425);
        assert_eq!(y, (15.5 - f32::from(n / 32)) * 0.225);
        assert!(x.abs() + 0.15 < 8.0 && y.abs() + 0.09 < 4.5 && z == 0.0);
    }
}

#[test]
fn m5_candidates_reach_the_cutoff_with_a_red_blue_tie() {
    let f = build("lights48", 0).unwrap();
    let projection = Projection3d::Perspective {
        fov_y_radians: f.fov_y,
        near: f.near,
        far: f.far,
    };
    let view = Camera3d::view_matrix(&f.camera_transform());
    let frustum = Frustum3d::from_view_proj(projection.matrix(1.5) * view);
    let mut candidates = Vec::new();
    for (id, light) in (0_u32..).zip(&f.lights) {
        let center = Vec3::from_array(light.position);
        let visible = frustum.intersects_sphere(BoundingSphere3d {
            center,
            radius: light.radius,
        });
        assert_eq!(visible, id >= 8);
        if visible {
            candidates.push((center.distance_squared(Vec3::from_array(f.eye)), id));
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    assert_eq!(candidates.len(), 40);
    assert_eq!(candidates[31].0, candidates[32].0);
    assert_eq!((candidates[31].1, candidates[32].1), (39, 40));
    assert_eq!(f.lights[39].color, linear([255, 40, 40]));
    assert_eq!(f.lights[40].color, linear([40, 90, 255]));
}

#[test]
fn motion_moves_the_camera_and_backdrop_but_keeps_geometry_fixed() {
    let flat = build("flat", 0).unwrap();
    for (tick, x) in [
        (0, 0.0),
        (30, 0.1),
        (75, 0.25),
        (150, 0.0),
        (225, -0.25),
        (300, 0.0),
    ] {
        let f = build("motion", tick).unwrap();
        assert_eq!((f.eye[0], f.target[0]), (x, x));
        assert_eq!(&f.items[..21], &flat.items[..21]);
        let quad = f.items.last().unwrap();
        let to_eye = Vec3::from_array(f.eye) - Vec3::from_array(quad.translation);
        assert!((to_eye.length() - 55.0).abs() < 1e-4);
        assert!((Quat::from_array(quad.rotation) * Vec3::Y).dot(to_eye.normalize()) > 0.9999);
        assert!(quad.unlit && quad.color == [0.0; 3]);
        if tick == 300 {
            assert_eq!(f.items, flat.items);
        }
    }
    assert!(build("motion", 301).is_err());
    assert!(build("motion", u64::MAX).is_err());
}

#[test]
fn digest_covers_full_width_ticks_geometry_materials_and_light_order() {
    let f = build("fog", 0).unwrap();
    assert_eq!(f.digest, build("fog", 0).unwrap().digest);
    let changed = |edit: fn(&mut Fixture)| {
        let mut g = f.clone();
        edit(&mut g);
        assert_ne!(digest::compute(&g).unwrap(), f.digest);
    };
    changed(|g| g.tick = 1_u64 << 32);
    changed(|g| g.eye[0] += 0.25);
    changed(|g| g.items[5].id += 100);
    changed(|g| g.items[4].opacity = 1.0);
    changed(|g| g.meshes[0].vertices[0].uv0[0] += 0.1);
    changed(|g| g.normal_map[0] ^= 1);
    changed(|g| g.lights.swap(0, 1));
    let mut bad = f;
    bad.sun_intensity = f32::NAN;
    assert!(digest::compute(&bad).is_err());
    bad.sun_intensity = 0.0;
    bad.meshes[0].indices = IndexBuffer3d::U32(vec![u32::MAX, 0, 1]);
    assert!(digest::compute(&bad).is_err());
}
