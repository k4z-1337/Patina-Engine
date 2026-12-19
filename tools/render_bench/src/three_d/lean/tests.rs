use super::scene;
use crate::input::build;
use engine_gpu_3d::TonemapMode;
use glam::Vec3;

#[test]
fn rigid_conversion_preserves_source_attributes_and_rejects_hidden_changes() {
    let mut flat = build("flat", 0).unwrap();
    for mesh in &flat.meshes {
        let converted = scene::mesh_data(mesh).unwrap();
        assert_eq!(converted.indices, mesh.indices.to_u32_vec());
        assert_eq!(converted.vertices.len(), mesh.vertices.len());
        for (v, src) in converted.vertices.iter().zip(&mesh.vertices) {
            assert_eq!(v.position, src.position);
            assert_eq!(v.normal, src.normal);
            assert_eq!(v.uv, src.uv0);
            assert_eq!(v.tangent, src.tangent);
        }
    }
    let mesh = &mut flat.meshes[0];
    mesh.vertices[0].color0[0] = 0.25;
    assert!(scene::mesh_data(mesh).is_err());
    mesh.vertices[0].color0 = [1.0; 4];
    mesh.submeshes[0].material_slot = 1;
    assert!(scene::mesh_data(mesh).is_err());
    mesh.submeshes[0].material_slot = 0;
    mesh.submeshes[0].base_vertex = 1;
    assert!(scene::mesh_data(mesh).is_err());
}

#[test]
fn projected_centres_and_clip_depths_match_the_shared_camera() {
    use engine_mesh::{Camera3d, Projection3d};
    for (name, tick) in [("flat", 0), ("grid", 0), ("lights48", 0), ("motion", 225)] {
        let f = build(name, tick).unwrap();
        let (cam, mode) = scene::camera(&f);
        let (near, far) = (f.near, f.far);
        let aspect = f32::from(u16::try_from(f.width).unwrap())
            / f32::from(u16::try_from(f.height).unwrap());
        let projection = match f.ortho_height {
            Some(vertical_size) => Projection3d::Orthographic {
                vertical_size,
                near,
                far,
            },
            None => Projection3d::Perspective {
                fov_y_radians: f.fov_y,
                near,
                far,
            },
        };
        let expected = projection.matrix(aspect) * Camera3d::view_matrix(&f.camera_transform());
        let relative = cam.view_proj_camera_relative_with_projection(aspect, mode);
        for item in &f.items {
            let world = Vec3::from_array(item.translation);
            let projected =
                relative.project_point3(cam.relative_position(item.translation.map(f64::from)));
            assert!(
                projected.abs_diff_eq(expected.project_point3(world), 2e-5),
                "{name} item {}",
                item.id
            );
        }
        let proj = cam.proj_matrix_with_projection(aspect, mode);
        assert!(proj.project_point3(Vec3::NEG_Z * near).z.abs() < 1e-6);
        assert!((proj.project_point3(Vec3::NEG_Z * far).z - 1.0).abs() < 1e-6);
    }
}

#[test]
fn checks_batch_equality_and_preserves_both_over_capacity_controls() {
    let mut grid = build("grid", 0).unwrap();
    scene::validate(&grid).unwrap();
    grid.items[1023].color[0] = 1.0;
    assert!(scene::validate(&grid).is_err());
    for name in ["objects65", "lights48"] {
        let mut fixture = build(name, 0).unwrap();
        scene::validate(&fixture).unwrap();
        fixture.name = "lit".to_string();
        assert!(scene::validate(&fixture).is_err());
    }
}

#[test]
fn timed_ambient_is_black_and_reference_fog_leaves_the_sky_unchanged() {
    for name in ["grid", "lit", "flat"] {
        let s = scene::environment(&build(name, 0).unwrap());
        assert_eq!(s.custom_sh_irradiance.unwrap().coeffs, [[0.0; 4]; 9]);
        assert_eq!(
            s.tonemap_mode,
            if name == "lit" {
                TonemapMode::PbrNeutral
            } else {
                TonemapMode::None
            }
        );
        assert!(!s.fog.enabled);
    }
    let mut fog = scene::environment(&build("fog", 0).unwrap());
    let clear = scene::environment(&build("clear", 0).unwrap());
    assert_eq!(fog.sky_atmosphere, clear.sky_atmosphere);
    let sh = fog.custom_sh_irradiance.unwrap();
    assert!(
        sh.evaluate(Vec3::Y)
            .abs_diff_eq(Vec3::new(0.32, 0.54, 0.92) * 0.72, 1e-6)
    );
    assert!(
        sh.evaluate(Vec3::NEG_Y)
            .abs_diff_eq(Vec3::new(0.13, 0.12, 0.11) * 0.72, 1e-6)
    );
    assert_eq!(fog.fog.density, 0.115 * 0.85);
    fog.fog.density = 0.0;
    assert_eq!(fog.fog, clear.fog);
}

#[test]
#[cfg(not(target_family = "wasm"))]
#[ignore = "requires a real explicitly selected native test adapter"]
fn external_capture_matches_encoded_grid_and_tears_down() {
    use super::Lean;
    use engine_gpu::{CaptureRing, GpuDevice, NegotiationPolicy};
    std::env::var("PATINA_EXPECT_GPU_BACKEND").expect("select the backend explicitly");
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy {
        request_timestamps: false,
        ..NegotiationPolicy::default()
    })
    .unwrap();
    let f = build("grid", 0).unwrap();
    let mut lean = Lean::new(&mut gpu, &f).unwrap();
    lean.prepare(&f).unwrap();
    let mut enc = gpu.create_encoder("grid proof");
    let stats = lean.encode(&mut gpu, &mut enc).unwrap();
    let passes = enc.resolve_timestamps(&gpu);
    gpu.try_submit(enc).unwrap();
    let names: Vec<_> = gpu
        .readback_timings(&passes)
        .unwrap()
        .passes
        .into_iter()
        .map(|p| p.pass_name)
        .collect();
    let evidence = lean.counters(&stats).unwrap();
    assert_eq!(
        evidence["expected_external_passes"],
        serde_json::json!(names)
    );
    assert_eq!(stats.forward_draws, 2);
    assert_eq!(stats.instanced_batches_drawn, 1);
    assert_eq!(stats.instanced_instances_drawn, 1024);
    assert_eq!(evidence["regular_accepted_inferred"], 1);
    assert_eq!(evidence["instances_offered"], 1024);
    assert_eq!(evidence["objects_capped_inferred"], 0);
    assert_eq!(evidence["draws_estimate"], 5); // two forward, sky, two tone
    let image = gpu
        .readback_rgba8_canonical(lean.target.texture, 0)
        .unwrap();
    assert_eq!(image.pixel_rgba8(0, 0), Some([0, 0, 0, 255]));
    // 9 m high at 720 px. Centres are spaced 34 × 18 px, gaps 10 × 3.6 px.
    for row in 0..32 {
        for col in 0..32 {
            let centre = image.pixel_rgba8(113 + col * 34, 81 + row * 18).unwrap();
            assert!(
                centre
                    .into_iter()
                    .zip([137, 188, 225, 255])
                    .all(|(a, b)| a.abs_diff(b) <= 2),
                "row {row}, col {col}: {centre:?}"
            );
            assert_eq!(
                image.pixel_rgba8(130 + col * 34, 81 + row * 18),
                Some([0, 0, 0, 255])
            );
        }
    }
    let mut ring = CaptureRing::new(1);
    let frame = u64::from(u32::MAX) + 1;
    assert!(lean.capture(&mut gpu, &mut ring, frame, 1).is_err());
    let proof_stats = lean.capture(&mut gpu, &mut ring, frame, f.tick).unwrap();
    assert_eq!(proof_stats, stats);
    let ready = ring.flush_ready_blocking(&gpu).unwrap();
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].tag.frame_index, frame);
    assert_eq!(ready[0].tag.sim_tick, f.tick);
    assert_eq!(ready[0].tag.size, [f.width, f.height]);
    assert_eq!(ready[0].image.sha256_hex(), image.sha256_hex());
    ring.destroy(&mut gpu);
    let teardown = lean.destroy(&mut gpu).unwrap();
    assert_eq!(teardown["matched"], true, "{teardown}");
}
